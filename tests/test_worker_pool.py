"""Tests for the pooled persistent workers: the serve protocol at `isolation.py`'s level, the
song session that owns a run's workers, and the port the render requests carry.

The plugin-free tests drive a stub child program, as `test_isolation.py` does, and count the
children it spawns by wrapping `subprocess.Popen`. A pool's workers all spawn on the thread
that builds their set, so the counting wrapper also records the spawning thread.
"""

import functools
import importlib
import inspect
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import cast

import numpy as np
import pytest
from fakes import FakeInstrument, FakeRenderStore, FakeSound

from poser.adapters.isolation import (
    CHILD_CODE,
    SERVE_FLAG,
    PooledWorker,
    WorkerCrashedError,
    WorkerPool,
    WorkerTimedOutError,
    _WorkerSet,
)
from poser.compose import Composition, adapter_context, parse_config
from poser.core import session as session_module
from poser.core.audio import Audio
from poser.core.jsonvalue import Json, JsonValue, json_object
from poser.core.names import Identifier, SongId
from poser.core.performance import NoteOff, NoteOn, Performance, performance_to_data
from poser.core.ports import (
    EffectRenderRequest,
    RenderRequest,
    ResolvedEffect,
    ResolvedSound,
    WorkerReport,
)
from poser.core.ports import (
    WorkerPool as WorkerPoolPort,
)
from poser.core.session import register_workers, run_workers, song_session
from poser.core.sounds import SoundRef
from poser.core.watching import Watch

WORKERS = """
import os
import time

_SERVED = 0


def job(job, report):
    # One target for every stub job, as a real serve worker serves one target per key.
    global _SERVED
    kind = job["kind"]
    _SERVED += 1
    if kind == "note":
        with open(job["log"], "a", encoding="utf-8") as file:
            file.write(f"{os.getpid()} {job.get('name', '')}\\n")
        time.sleep(job.get("delay_s", 0.0))
        return {"pid": os.getpid(), "name": job.get("name", "")}
    if kind == "echo":
        return {"job": {name: value for name, value in job.items() if name != "kind"}}
    if kind == "steps":
        for step in range(job["steps"]):
            time.sleep(job["seconds"])
            report("work", step + 1, job["steps"])
        return {"done": True}
    if kind == "fail":
        raise RuntimeError("the target broke")
    if kind == "hang":
        report("work", 1, 2)
        time.sleep(60)
    if kind == "die_on_revisit":
        if _SERVED > 1:
            os._exit(0)
        return {"done": True}
    raise ValueError(f"unknown kind {kind!r}")
"""

KEY = "probe"
# A watch no stub job passes unless it hangs: the test then fails instead of waiting forever.
PATIENT = Watch(start_s=30, phases=(("load", 30), ("work", 30)), total_s=120)


class StubPool:
    """A WorkerPool port double: it records every job submitted through it."""

    def __init__(self) -> None:
        self.jobs: list[tuple[object, str, JsonValue, Watch | None]] = []
        self.closed = False

    def run(self, target: object, key: str, job: JsonValue, watch: Watch | None) -> JsonValue:
        self.jobs.append((target, key, job, watch))
        return {"stub": True}

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import a worker module from a folder on both the test's and the child's path."""
    folder = tmp_path / "workers"
    folder.mkdir()
    (folder / "pool_workers.py").write_text(WORKERS, encoding="utf-8", newline="\n")
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.setenv("PYTHONPATH", str(folder))
    monkeypatch.delitem(sys.modules, "pool_workers", raising=False)
    return importlib.import_module("pool_workers")


@pytest.fixture
def spawns(monkeypatch: pytest.MonkeyPatch) -> list[threading.Thread]:
    """The threads that spawned serve workers, in spawn order, while the fixture is up."""

    # Through a partial, so this test passes keywords through no `Popen` call itself.
    real = functools.partial(subprocess.Popen)
    serve: list[threading.Thread] = []

    def counting(command: list[str], *args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        if SERVE_FLAG in command:
            serve.append(threading.current_thread())
        created = real(command, *args, **kwargs)
        return cast("subprocess.Popen[bytes]", created)

    monkeypatch.setattr(subprocess, "Popen", counting)
    return serve


def target(module: ModuleType, name: str) -> Callable[[JsonValue, object], JsonValue]:
    return cast("Callable[[JsonValue, object], JsonValue]", getattr(module, name))


def served(result: JsonValue) -> dict[str, int]:
    """A pool result as the stub target makes it: one JSON object holding an int `pid`."""
    fields = json_object(result)
    assert fields is not None
    return {"pid": cast("int", fields["pid"]), "name": cast("int", fields.get("name", 0))}


Job = Callable[[JsonValue, object], JsonValue]


@pytest.fixture
def job(workers: ModuleType) -> Job:
    """The stub's one target, which every job of the tests' one key serves through."""
    return target(workers, "job")


def exists(pid: int) -> bool:
    """Whether `pid` is a running process, as `test_isolation.exists` checks."""
    if sys.platform == "win32":
        import _winapi

        try:
            handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
        except OSError:
            return False
        try:
            return _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT
        finally:
            _winapi.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_until_gone(pid: int) -> None:
    deadline = time.monotonic() + 30
    while exists(pid):
        assert time.monotonic() < deadline, f"process {pid} is still running"
        time.sleep(0.05)


def test_a_serve_worker_serves_three_jobs_sequentially(
    job: Job, spawns: list[threading.Thread]
) -> None:
    pool = WorkerPool()
    try:
        first = pool.run(job, KEY, {"kind": "echo", "n": 1}, PATIENT)
        second = pool.run(
            job, KEY, {"kind": "echo", "n": 2, "deep": {"é": [1, 2.5, None]}}, PATIENT
        )
        third = pool.run(job, KEY, {"kind": "echo", "n": 3}, PATIENT)
    finally:
        pool.close()
    assert first == {"job": {"n": 1}}
    assert second == {"job": {"n": 2, "deep": {"é": [1, 2.5, None]}}}
    assert third == {"job": {"n": 3}}
    assert len(spawns) == 1  # one child served all three, honoring the one-line protocol


def test_three_jobs_of_one_key_spawn_one_child(
    job: Job, spawns: list[threading.Thread], tmp_path: Path
) -> None:
    log = tmp_path / "serve.log"
    pool = WorkerPool()
    try:
        pids = {
            served(
                pool.run(job, KEY, {"kind": "note", "log": str(log), "name": str(index)}, PATIENT)
            )["pid"]
            for index in range(3)
        }
    finally:
        pool.close()
    assert len(pids) == 1
    assert len(spawns) == 1
    lines = log.read_text(encoding="utf-8").splitlines()
    assert [line.split()[1] for line in lines] == ["0", "1", "2"]


def test_width_two_pre_warms_two_children_and_serves_from_both(
    job: Job, spawns: list[threading.Thread], tmp_path: Path
) -> None:
    log = tmp_path / "serve.log"
    pool = WorkerPool(width=lambda key: 2)
    try:
        worker = pool.acquire(job, KEY)
        # Pre-warmed before any job ran: both children exist at the first acquire, and the
        # acquire returned one of them instead of spawning inside a job.
        assert len(spawns) == 2
        pool.release(worker)
        results: list[int] = []

        def render(name: str) -> None:
            rendered = pool.run(
                job,
                KEY,
                {"kind": "note", "log": str(log), "name": name, "delay_s": 0.4},
                PATIENT,
            )
            results.append(served(rendered)["pid"])

        threads = [threading.Thread(target=render, args=(str(index),)) for index in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        assert len(results) == 2
        assert len(set(results)) == 2  # distributed, no third child
    finally:
        pool.close()
    assert len(spawns) == 2
    assert all(thread is threading.main_thread() for thread in spawns)


def test_jobs_from_worker_threads_spawn_nothing_new(
    job: Job, spawns: list[threading.Thread]
) -> None:
    """Jobs that threads submit for keys the pool already serves spawn nothing: a key's set is
    built at its first acquire, on the session's main thread, and that is where every worker
    of the key spawns."""
    pool = WorkerPool()
    try:
        pool.run(job, KEY, {"kind": "echo", "n": 0}, PATIENT)  # establishes the key
        assert len(spawns) == 1
        threads: list[threading.Thread] = []

        def render(name: str) -> None:
            pool.run(job, KEY, {"kind": "echo", "n": name}, PATIENT)

        for index in range(3):
            thread = threading.Thread(target=render, args=(str(index),))
            threads.append(thread)
            thread.start()
        for thread in threads:
            thread.join(30)
    finally:
        pool.close()
    assert len(spawns) == 1


def test_a_job_submitted_while_the_worker_is_busy_waits_and_completes_after(
    job: Job, spawns: list[threading.Thread]
) -> None:
    order: list[str] = []
    pool = WorkerPool()

    def slow() -> None:
        order.append("slow start")
        pool.run(
            job, KEY, {"kind": "note", "log": "unused", "name": "slow", "delay_s": 0.8}, PATIENT
        )
        order.append("slow done")

    def queued() -> None:
        time.sleep(0.05)
        pool.run(job, KEY, {"kind": "note", "log": "unused", "name": "queued"}, PATIENT)
        order.append("queued done")

    try:
        busy = threading.Thread(target=slow)
        waiting = threading.Thread(target=queued)
        busy.start()
        waiting.start()
        busy.join(30)
        waiting.join(30)
    finally:
        pool.close()
    assert order == ["slow start", "slow done", "queued done"]
    assert len(spawns) == 1


def test_a_worker_that_dies_mid_job_is_replaced_and_the_job_completes_fresh(
    job: Job, spawns: list[threading.Thread], tmp_path: Path
) -> None:
    log = tmp_path / "serve.log"
    pool = WorkerPool()
    try:
        warm = served(
            pool.run(job, KEY, {"kind": "note", "log": str(log), "name": "warm"}, PATIENT)
        )["pid"]
        result = pool.run(job, KEY, {"kind": "die_on_revisit"}, PATIENT)
        assert result == {"done": True}  # the one-shot path completed the job
        after = served(
            pool.run(job, KEY, {"kind": "note", "log": str(log), "name": "after"}, PATIENT)
        )["pid"]
    finally:
        pool.close()
    assert after != warm  # the dead worker's replacement serves the run
    assert len(spawns) == 2  # the warm worker and its pre-warmed replacement; the one-shot
    # retry that completed the job spawns a non-serve child the fixture does not count
    assert [line.split()[1] for line in log.read_text(encoding="utf-8").splitlines()] == [
        "warm",
        "after",
    ]


def test_a_timed_out_worker_is_stopped_and_replaced(
    job: Job, spawns: list[threading.Thread], tmp_path: Path
) -> None:
    log = tmp_path / "serve.log"
    pool = WorkerPool()
    try:
        warm = served(
            pool.run(job, KEY, {"kind": "note", "log": str(log), "name": "warm"}, PATIENT)
        )["pid"]
        with pytest.raises(WorkerTimedOutError):
            pool.run(
                job,
                KEY,
                {"kind": "hang"},
                Watch(start_s=30, phases=(("load", 30), ("work", 0.5)), total_s=120),
            )
        after = served(
            pool.run(job, KEY, {"kind": "note", "log": str(log), "name": "after"}, PATIENT)
        )["pid"]
    finally:
        pool.close()
    assert after != warm
    wait_until_gone(warm)
    assert len(spawns) == 2


def test_a_failed_job_is_a_crash_and_keeps_the_worker(job: Job) -> None:
    pool = WorkerPool()
    try:
        pool.run(job, KEY, {"kind": "echo", "n": 0}, PATIENT)
        with pytest.raises(WorkerCrashedError, match=r"the target broke$"):
            pool.run(job, KEY, {"kind": "fail"}, PATIENT)
        after = pool.run(job, KEY, {"kind": "echo", "n": 1}, PATIENT)
    finally:
        pool.close()
    assert after == {"job": {"n": 1}}  # the worker survived the failed job and served again


def test_a_pool_refuses_work_after_it_is_closed(job: Job) -> None:
    pool = WorkerPool()
    pool.run(job, KEY, {"kind": "echo", "n": 0}, PATIENT)
    pool.close()
    pool.close()  # closing twice changes nothing
    with pytest.raises(WorkerCrashedError, match="closed"):
        pool.run(job, KEY, {"kind": "echo", "n": 1}, PATIENT)


def test_closing_a_set_wakes_a_blocked_acquire_which_raises(job: Job) -> None:
    """An acquire waiting for a worker of a closed set wakes and raises, instead of waiting on
    workers nothing will ever lend again."""
    workers = _WorkerSet(job, KEY, 1)
    workers.acquire()  # the one worker is lent, so the next acquire waits
    raised: list[WorkerCrashedError] = []

    def blocked() -> None:
        try:
            workers.acquire()
        except WorkerCrashedError as error:
            raised.append(error)

    waiting = threading.Thread(target=blocked)
    waiting.start()
    time.sleep(0.2)
    assert waiting.is_alive(), "the second acquire did not wait for a worker"
    workers.close()
    waiting.join(30)
    assert raised, "the blocked acquire hung past close"


def test_retire_after_close_spawns_nothing_and_acquire_raises(
    job: Job, spawns: list[threading.Thread]
) -> None:
    """A set closed under a loss replaces no worker: a spawned orphan would have nothing to
    reap it. An acquire after the close raises, as the pool's does."""
    workers = _WorkerSet(job, KEY, 1)
    lent = workers.acquire()
    assert len(spawns) == 1
    workers.close()
    workers.retire(lent)  # killing twice is idempotent; a closed set spawns no orphan
    assert len(spawns) == 1
    with pytest.raises(WorkerCrashedError, match="closed"):
        workers.acquire()


def test_a_base_exception_mid_job_kills_the_worker_and_the_pool_stays_consistent(
    job: Job,
    spawns: list[threading.Thread],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A KeyboardInterrupt unwinding `run` mid-job kills the still-busy worker instead of
    lending it out again, where the next job would consume the orphan's marker; its set
    replaces it, so the pool serves on."""
    log = tmp_path / "serve.log"
    pool = WorkerPool()
    try:
        warm = served(
            pool.run(job, KEY, {"kind": "note", "log": str(log), "name": "warm"}, PATIENT)
        )["pid"]

        def interrupted(self: PooledWorker, progress: object) -> str:
            raise KeyboardInterrupt

        with monkeypatch.context() as patched:
            patched.setattr(PooledWorker, "_await_marker", interrupted)
            with pytest.raises(KeyboardInterrupt):
                pool.run(job, KEY, {"kind": "hang"}, PATIENT)
        wait_until_gone(warm)  # the interrupted child is not left rendering
        after = served(
            pool.run(job, KEY, {"kind": "note", "log": str(log), "name": "after"}, PATIENT)
        )["pid"]
        assert after != warm
    finally:
        pool.close()
    assert len(spawns) == 2  # the warm worker, and the replacement the interrupt pre-warmed;
    # the after job served on it


def test_the_serve_child_reads_job_specs_as_utf8(
    job: Job, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child decodes the spec line as UTF-8, whatever stdio encoding it inherited, as the
    fresh path's files already are: Windows's ANSI pipe stdio would otherwise break a pooled
    render whose job spec names a non-ASCII path. Windows behavior cannot run here, so the
    test poisons the child's stdio encoding and reaches stdin through a non-ASCII scratch
    directory instead."""
    assert "sys.stdin.reconfigure(encoding='utf-8'" in CHILD_CODE
    scratch = tmp_path / "é"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    pool = WorkerPool()
    try:
        result = pool.run(job, KEY, {"kind": "echo", "n": "é"}, PATIENT)
    finally:
        pool.close()
    assert result == {"job": {"n": "é"}}


def test_the_windows_spawn_never_names_an_unbound_process() -> None:
    """`_spawn_in_job` binds `process` before the spawn's try, so a failed `Popen` unwinds the
    handler without naming it unbound and without skipping the job's close. Windows behavior
    cannot run here, so this holds the pattern in place."""
    source = inspect.getsource(PooledWorker._spawn_in_job)
    assert "process: subprocess.Popen[bytes] | None = None" in source
    assert "if process is not None:" in source


def test_the_song_session_terminates_the_run_s_workers(job: Job, tmp_path: Path) -> None:
    log = tmp_path / "serve.log"
    with song_session(FakeRenderStore(tmp_path / "renders"), SongId("song")):
        pool = register_workers(WorkerPool)
        assert pool is not None
        assert register_workers(WorkerPool) is pool  # the session's one registry
        pid = served(
            pool.run(job, KEY, {"kind": "note", "log": str(log), "name": "inside"}, PATIENT)
        )["pid"]
    wait_until_gone(pid)
    assert run_workers() is None  # outside a session nothing is registered


def test_run_workers_is_none_outside_a_session_and_nothing_offers_one() -> None:
    """`run_workers` is the core-internal accessor, and it registers nothing: without a
    session there is no owner to close a pool. The adapter-facing offer is gone, so the only
    way a pool reaches an adapter is the request that carries it."""
    assert session_module.run_workers() is None
    assert not hasattr(session_module, "offer_workers")


def test_a_render_request_carries_the_pool_and_the_instrument_receives_it() -> None:
    pool = StubPool()
    fake = FakeInstrument("probe", {None: FakeSound()})
    sound = fake.resolve(SoundRef(Identifier("probe"), None))
    assert isinstance(sound, ResolvedSound), sound
    performance = Performance(64, (NoteOn(0, 60, 100), NoteOff(32, 60)))
    request = RenderRequest(sound, performance, Path("out.npy"), workers=pool)
    assert fake.render(request) is None
    assert fake.renders[-1].workers is pool


@pytest.mark.parametrize(
    "request_of",
    [
        lambda sound, workers: RenderRequest(
            sound, _performance(), Path("out.npy"), workers=workers
        ),
        lambda sound, workers: EffectRenderRequest(
            _audio(), _effect(), Path("out.npy"), workers=workers
        ),
    ],
    ids=["render", "effect"],
)
def test_the_port_refuses_a_value_that_is_not_a_pool(
    request_of: Callable[[ResolvedSound, object], object],
) -> None:
    fake = FakeInstrument("probe", {None: FakeSound()})
    sound = fake.resolve(SoundRef(Identifier("probe"), None))
    assert isinstance(sound, ResolvedSound), sound
    with pytest.raises(ValueError, match="workers must be a WorkerPool"):
        request_of(sound, object())


def test_a_stub_pool_meets_the_port() -> None:
    assert isinstance(StubPool(), WorkerPoolPort)


def _performance() -> Performance:
    return Performance(64, (NoteOn(0, 60, 100), NoteOff(32, 60)))


def _effect() -> ResolvedEffect:
    return ResolvedEffect("drive", "identity", Json.of({"builtin": "Gain"}))


def _audio() -> Audio:
    return Audio(np.zeros((2, 64), dtype=np.float32))


PROBE_CONFIG = '[instruments.x]\nadapter = "poser.probe:create"\npath = "a.vst3"\n'


@pytest.mark.parametrize(
    ("table", "pool"),
    [
        ("", True),
        ("[render]\n", True),
        ("[render]\npool = false\n", False),
        ("[render]\npool = true\n", True),
        ("[render]\npool = false\npatience = 2\n", False),
    ],
)
def test_the_render_pool_option_reaches_the_composition(table: str, pool: bool) -> None:
    config = parse_config(PROBE_CONFIG + table, Path("poser.toml"))
    composition = Composition(config, adapter_context(Path(), Path(), Path()))
    assert composition.config.pool is pool
    assert composition.context.pool is pool


def test_the_render_pool_option_refuses_a_non_boolean(tmp_path: Path) -> None:
    text = PROBE_CONFIG + '[render]\npool = "no"\n'
    with pytest.raises(Exception, match=r"render\.pool: must be a boolean") as raised:
        parse_config(text, tmp_path / "poser.toml")
    assert "got 'no'" in str(raised.value)


class FakePlugin:
    """A stand-in for a loaded pedalboard plugin: it renders silence raised by a marker of
    its state, plus a drift that grows with its calls unless its plugin restorable."""

    def __init__(self, restorable: bool, default_state: bytes) -> None:
        self.is_instrument = True
        self.restorable = restorable
        self.default_state = default_state
        self._state = default_state
        self._calls = 0

    @property
    def raw_state(self) -> bytes:
        return self._state

    @raw_state.setter
    def raw_state(self, value: bytes) -> None:
        self._state = bytes(value)
        self._since_restore = 0

    def __call__(
        self,
        messages: list[object],
        *,
        duration: float,
        sample_rate: int,
        num_channels: int,
        buffer_size: int,
        reset: bool,
    ) -> np.ndarray:
        del messages, buffer_size, reset
        # Pedalboard truncates the float32 product, as `render_duration_s` counts on.
        frames = int(np.float32(duration) * np.float32(sample_rate))
        # The drift grows with every call since the instance was created, which a state
        # restore cannot reset: a per-instance clock, as a real plugin's oscillator phase is.
        self._calls = getattr(self, "_calls", 0) + 1
        marker = (self._state[0] % 64) / 64 * 0.5 + 0.1
        drift = 0.0 if self.restorable else min(self._calls, 10) * 0.01
        return np.full((num_channels, frames), marker + drift, dtype=np.float32)


def _render_job(
    job: dict[str, JsonValue], path: Path, report: WorkerReport
) -> dict[str, JsonValue]:
    from poser.adapters.pedalboard.worker import render_job

    job = dict(job)
    job["audio_path"] = str(path)
    result = render_job(cast("JsonValue", job), report)
    assert isinstance(result, dict), result
    return result


@pytest.mark.parametrize(
    ("plugin_name", "restorable"),
    [("restorable.vst3", True), ("plain.vst3", False)],
    ids=["restorable", "plain"],
)
def test_a_declared_keep_renders_byte_identically(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, plugin_name: str, restorable: bool
) -> None:
    """With `keep`, a worker keeps the plugin between jobs, and the probe demotes a plugin
    whose restore diverges from a fresh load to per-job fresh loads."""
    from poser.adapters.pedalboard import worker
    from poser.core.audio import read_raw_audio

    loads = {"count": 0}

    def fake_load(path: str, plugin_name: str | None, state: bytes | None) -> FakePlugin:
        loads["count"] += 1
        return FakePlugin(restorable=restorable, default_state=b"\x10")

    monkeypatch.setattr(worker, "load", fake_load)
    monkeypatch.setattr(worker._SLOT, "kept", None, raising=False)
    monkeypatch.setattr(worker._SLOT, "restorable", None, raising=False)
    monkeypatch.setattr(worker._SLOT, "default_state", None, raising=False)

    job: dict[str, JsonValue] = {
        "path": f"/plugins/{plugin_name}",
        "plugin_name": None,
        "state": None,
        "performance": performance_to_data(Performance(480, ())),
        "settle_s": 0.0,
        "keep": True,
    }
    phases: list[str] = []

    def report(phase: str, done: int = 0, total: int | None = None) -> None:
        phases.append(phase)

    results: list[dict[str, JsonValue]] = []
    for index in range(3):
        results.append(_render_job(job, tmp_path / f"{index}.npy", report))
        assert results[-1] == {"status": "ok"}
        audio = read_raw_audio(tmp_path / f"{index}.npy", 480)
        assert isinstance(audio, Audio), audio
    if restorable:
        assert phases.count("load") == 1  # one reported load; the probe's re-load is silent
    else:
        assert phases.count("load") == 3  # the probe demoted the plugin to per-job fresh loads
    assert results[0] == results[1] == results[2]


def test_without_keep_every_job_loads_fresh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The default: no declared keep, so every job loads fresh in the pooled process, and the
    bytes are the fresh path's by construction."""
    from poser.adapters.pedalboard import worker
    from poser.core.audio import read_raw_audio

    loads = {"count": 0}

    def fake_load(path: str, plugin_name: str | None, state: bytes | None) -> FakePlugin:
        loads["count"] += 1
        return FakePlugin(restorable=True, default_state=b"\x10")

    monkeypatch.setattr(worker, "load", fake_load)
    monkeypatch.setattr(worker._SLOT, "kept", None, raising=False)
    monkeypatch.setattr(worker._SLOT, "restorable", None, raising=False)
    monkeypatch.setattr(worker._SLOT, "default_state", None, raising=False)

    job: dict[str, JsonValue] = {
        "path": "/plugins/restorable.vst3",
        "plugin_name": None,
        "state": None,
        "performance": performance_to_data(Performance(480, ())),
        "settle_s": 0.0,
        "keep": False,
    }
    phases: list[str] = []

    def report(phase: str, done: int = 0, total: int | None = None) -> None:
        phases.append(phase)

    outputs = []
    for index in range(3):
        result = _render_job(job, tmp_path / f"{index}.npy", report)
        assert result == {"status": "ok"}
        audio = read_raw_audio(tmp_path / f"{index}.npy", 480)
        assert isinstance(audio, Audio), audio
        outputs.append(audio.samples)
    assert phases.count("load") == 3
    assert all(np.array_equal(outputs[0], output) for output in outputs)
