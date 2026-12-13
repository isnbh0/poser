"""Tests for running a function in a child process.

On Windows, `sys.executable` may be a virtual environment's launcher, which starts the real
interpreter as its child. A test starts the processes it kills with `start_python`, and a process
the worker starts reports its own PID with `os.getpid()`.
"""

import _thread
import contextlib
import functools
import importlib
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import NoReturn, cast

import pytest
from interpreter import start_python

from poser.adapters import isolation
from poser.adapters.isolation import (
    SERVE_FLAG,
    PooledWorker,
    WorkerCrashedError,
    WorkerTimedOutError,
    _WorkerSet,
    check_platform,
    run_isolated,
)
from poser.core.jsonvalue import JsonValue
from poser.core.ports import UnsupportedPlatformError, WorkerReport
from poser.core.watching import TimedOut, Watch

WORKERS = """
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path


def echo(job, report):
    return {"done": True, "job": job}


def done(job, report):
    return {"done": True}


def fail(job, report):
    raise RuntimeError("the target broke")


def fail_in_text(job, report):
    raise RuntimeError("the target broke: caf\\u00e9 \\ud55c\\uae00")


def sleep(job, report):
    time.sleep(job["seconds"])
    return {"slept": job["seconds"]}


def mark(job, report):
    Path(job["path"]).write_text("ran")
    return {"done": True}


def where(job, report):
    return {"cwd": os.getcwd()}


def noisy(job, report):
    print("not json {")
    sys.stdout.flush()
    os.write(1, b"more noise\\n")
    return {"done": True}


def silent_exit(job, report):
    sys.exit(3)


GRANDCHILD = '''
import os
import sys
import time
from pathlib import Path

worker, pid_file = sys.argv[1:]
partial = Path(pid_file + ".partial")
partial.write_text(f"{worker} {os.getpid()}")
partial.rename(pid_file)
time.sleep(60)
'''


# Start a grandchild that writes the worker's PID and its own, and wait until it has.
def start_grandchild(job):
    pid_file = Path(job["pid_file"])
    subprocess.Popen([sys.executable, "-c", GRANDCHILD, str(os.getpid()), str(pid_file)])
    deadline = time.monotonic() + 30
    while not pid_file.exists():
        if time.monotonic() > deadline:
            raise RuntimeError("the grandchild wrote no PIDs")
        time.sleep(0.01)


def spawn_and_sleep(job, report):
    start_grandchild(job)
    time.sleep(job["seconds"])
    return {"slept": job["seconds"]}


def spawn_and_hold_the_gil(job, report):
    start_grandchild(job)
    # A PyDLL call keeps the GIL while it runs.
    if sys.platform == "win32":
        ctypes.PyDLL("kernel32").Sleep(job["seconds"] * 1000)
    else:
        ctypes.PyDLL(None).sleep(job["seconds"])
    return {"slept": job["seconds"]}


def spawn_and_return(job, report):
    start_grandchild(job)
    return {"done": True}


def spawn_and_fail(job, report):
    start_grandchild(job)
    raise RuntimeError("the target broke")


def spawn_and_exit_without_a_result(job, report):
    start_grandchild(job)
    os._exit(0)


def steps(job, report):
    for step in range(job["steps"]):
        time.sleep(job["seconds"])
        report("work", step + 1, job["steps"])
    return {"done": True}


def steps_then_sleep(job, report):
    report("load")
    for step in range(job["steps"]):
        report("work", step + 1, job["steps"])
    time.sleep(60)


def repeat_one_marker(job, report):
    while True:
        report("work", 1, 5)
        time.sleep(0.02)


def write_raw_progress(line):
    # The progress file is the argument after the result file.
    with open(sys.argv[5], "ab", buffering=0) as progress:
        progress.write(line)


def bad_marker(job, report):
    if job["kind"] == "undeclared":
        report("polish")
    elif job["kind"] == "earlier phase":
        report("work")
        report("load")
    elif job["kind"] == "smaller done":
        report("work", 2, 5)
        report("work", 1, 5)
    elif job["kind"] == "not json":
        write_raw_progress(b"not json {\\n")
    elif job["kind"] == "not a marker":
        write_raw_progress(b'{"phase": "work"}\\n')
    time.sleep(job["seconds"])
    return {"done": True}


def half_a_marker(job, report):
    report("work", 1, 5)
    write_raw_progress(b'{"phase": "wor')
    time.sleep(job["seconds"])
    write_raw_progress(b'k", "done": 2, "total": 5}\\n')
    return {"done": True}
"""

Target = Callable[[JsonValue, WorkerReport], JsonValue]

# A watch no test worker passes unless it hangs: the test then fails instead of waiting forever.
PATIENT = Watch(start_s=30, phases=(("load", 30), ("work", 30)), total_s=120)


def quiet(start_s: float = 30, work_s: float = 30, total_s: float = 120) -> Watch:
    return Watch(start_s=start_s, phases=(("load", 30), ("work", work_s)), total_s=total_s)


@pytest.fixture
def workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import a worker module from a folder on both the test's and the child's path."""
    folder = tmp_path / "workers"
    folder.mkdir()
    (folder / "isolation_workers.py").write_text(WORKERS, encoding="utf-8", newline="\n")
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.setenv("PYTHONPATH", str(folder))
    monkeypatch.delitem(sys.modules, "isolation_workers", raising=False)
    return importlib.import_module("isolation_workers")


def target(module: ModuleType, name: str) -> Target:
    return cast("Target", getattr(module, name))


def test_run_isolated_returns_the_result_of_the_job(workers: ModuleType) -> None:
    job: JsonValue = {"text": "é ✓", "numbers": [1, 2.5, None], "nested": {"ok": True}}
    assert run_isolated(target(workers, "done"), {}, PATIENT) == {"done": True}
    assert run_isolated(target(workers, "echo"), job, PATIENT) == {"done": True, "job": job}


def test_run_isolated_raises_the_target_s_exception_as_a_crash(workers: ModuleType) -> None:
    with pytest.raises(WorkerCrashedError, match=r"^exit code 1: .*the target broke$"):
        run_isolated(target(workers, "fail"), {}, PATIENT)


@pytest.mark.parametrize("encoding", [None, "latin-1", "utf-8"])
def test_a_crash_s_message_reads_as_the_worker_wrote_it(
    workers: ModuleType, monkeypatch: pytest.MonkeyPatch, encoding: str | None
) -> None:
    if encoding is None:
        monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    else:
        monkeypatch.setenv("PYTHONIOENCODING", encoding)
    with pytest.raises(WorkerCrashedError, match=r"the target broke: café 한글$"):
        run_isolated(target(workers, "fail_in_text"), {}, PATIENT)


def test_run_isolated_reports_an_exit_without_output(workers: ModuleType) -> None:
    with pytest.raises(WorkerCrashedError, match=r"^exit code 3: no error output$"):
        run_isolated(target(workers, "silent_exit"), {}, PATIENT)


def test_a_worker_that_reports_nothing_is_stopped_in_the_start_phase(workers: ModuleType) -> None:
    start = time.monotonic()
    with pytest.raises(
        WorkerTimedOutError, match=r"^worker timed out: quiet limit in phase start$"
    ) as raised:
        run_isolated(target(workers, "sleep"), {"seconds": 30}, quiet(start_s=0.5))
    assert raised.value.timed_out == TimedOut("quiet", "start", 0, None, 0.5)
    assert time.monotonic() - start < 20


def test_a_worker_that_keeps_reporting_outlives_its_quiet_allowance(workers: ModuleType) -> None:
    """Each step is much shorter than the quiet allowance, leaving room for a loaded runner, and
    the steps together are longer."""
    job: JsonValue = {"steps": 12, "seconds": 0.25}
    assert run_isolated(target(workers, "steps"), job, quiet(work_s=2.0)) == {"done": True}


def test_a_worker_that_stops_reporting_is_stopped_where_its_last_marker_left_it(
    workers: ModuleType,
) -> None:
    with pytest.raises(WorkerTimedOutError) as raised:
        run_isolated(target(workers, "steps_then_sleep"), {"steps": 3}, quiet(work_s=0.5))
    assert raised.value.timed_out == TimedOut("quiet", "work", 3, 3, 0.5)
    assert str(raised.value) == "worker timed out: quiet limit in phase work"


def test_a_worker_that_repeats_one_marker_is_stopped_by_the_quiet_limit(
    workers: ModuleType,
) -> None:
    with pytest.raises(WorkerTimedOutError) as raised:
        run_isolated(target(workers, "repeat_one_marker"), {}, quiet(work_s=0.5))
    assert raised.value.timed_out == TimedOut("quiet", "work", 1, 5, 0.5)


def test_a_worker_that_keeps_progressing_is_stopped_by_the_total_limit(
    workers: ModuleType,
) -> None:
    job: JsonValue = {"steps": 1000, "seconds": 0.05}
    with pytest.raises(
        WorkerTimedOutError, match=r"^worker timed out: total limit in phase work$"
    ) as raised:
        run_isolated(target(workers, "steps"), job, quiet(total_s=4.0))
    timed_out = raised.value.timed_out
    assert (timed_out.limit, timed_out.total, timed_out.allowed_s) == ("total", 1000, 4.0)
    assert 0 < timed_out.done < 1000


@pytest.mark.parametrize(
    ("kind", "problem"),
    [
        ("undeclared", "phase 'polish' is not declared"),
        ("earlier phase", "phase 'load' comes before the current phase"),
        ("smaller done", "done moved backwards in phase 'work': 2 to 1"),
        ("not json", "b'not json {'"),
        ("not a marker", """b'{"phase": "work"}'"""),
    ],
)
@pytest.mark.parametrize("seconds", [30, 0], ids=["while running", "after exiting"])
def test_a_malformed_marker_is_a_crash_whenever_it_is_read(
    workers: ModuleType, monkeypatch: pytest.MonkeyPatch, kind: str, problem: str, seconds: int
) -> None:
    """A worker that keeps running is killed for the marker. One that exits at once, with a
    result, is read to the end of its progress before its exit code or its result counts."""
    if seconds == 0:
        # One slice outlasts the worker, so only the read after its exit sees the marker.
        monkeypatch.setattr(isolation, "WAIT_SLICE_S", 30.0)
    start = time.monotonic()
    with pytest.raises(WorkerCrashedError) as raised:
        run_isolated(target(workers, "bad_marker"), {"kind": kind, "seconds": seconds}, PATIENT)
    assert str(raised.value) == f"worker reported malformed progress: {problem}"
    assert time.monotonic() - start < 20


def test_half_a_marker_waits_for_its_newline(workers: ModuleType) -> None:
    job: JsonValue = {"seconds": 0.5}
    assert run_isolated(target(workers, "half_a_marker"), job, PATIENT) == {"done": True}


def test_the_parent_opens_the_progress_file_once_for_the_whole_wait(
    workers: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An open per wait slice would give an interrupt, in every slice, a moment after the open
    and before anything owns the file, and an interrupt there leaves the file unclosed."""
    real = cast("Callable[..., object]", Path.open)
    opened: list[str] = []

    def counting(path: Path, mode: str = "r", *args: object, **kwargs: object) -> object:
        if path.name == "progress.jsonl" and "r" in mode:
            opened.append(mode)
        return real(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counting)
    job: JsonValue = {"steps": 5, "seconds": 0.1}
    assert run_isolated(target(workers, "steps"), job, PATIENT) == {"done": True}
    assert opened == ["rb"]


def test_run_isolated_without_a_watch_waits(workers: ModuleType) -> None:
    assert run_isolated(target(workers, "sleep"), {"seconds": 1.5}, None) == {"slept": 1.5}


def test_run_isolated_without_a_watch_reads_no_progress(workers: ModuleType) -> None:
    job: JsonValue = {"kind": "undeclared", "seconds": 0}
    assert run_isolated(target(workers, "bad_marker"), job, None) == {"done": True}


def test_run_isolated_ignores_what_the_target_prints(workers: ModuleType) -> None:
    assert run_isolated(target(workers, "noisy"), {}, PATIENT) == {"done": True}


def test_a_worker_runs_where_child_cwd_says(
    workers: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run_isolated` starts the worker in the directory `child_cwd` names. On Windows, a worker
    whose poser working directory is past CreateProcess's limit starts in the directory that
    holds its job; every other worker inherits poser's working directory."""
    monkeypatch.setattr("poser.adapters.isolation.child_cwd", lambda fallback: str(tmp_path))
    assert run_isolated(target(workers, "where"), {}, PATIENT) == {"cwd": str(tmp_path)}


class Holder:
    def method(self, job: JsonValue, report: WorkerReport) -> JsonValue:
        return job


def from_main(job: JsonValue, report: WorkerReport) -> JsonValue:
    return job


def refuse_processes(*args: object, **kwargs: object) -> NoReturn:
    raise AssertionError(f"a process started: {args} {kwargs}")


def test_run_isolated_refuses_targets_a_child_cannot_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def nested(job: JsonValue, report: WorkerReport) -> JsonValue:
        return job

    monkeypatch.setattr(subprocess, "Popen", refuse_processes)
    monkeypatch.setattr(from_main, "__module__", "__main__")
    for refused in (lambda job, report: job, nested, Holder().method, from_main):
        with pytest.raises(ValueError, match="a child process cannot import"):
            run_isolated(refused, {}, PATIENT)


def test_the_child_ignores_modules_in_the_working_directory(
    workers: ModuleType, tmp_path: Path
) -> None:
    (tmp_path / "json.py").write_text(
        "raise SystemExit('the planted json.py ran')\n", encoding="utf-8", newline="\n"
    )
    assert Path.cwd() == tmp_path
    assert run_isolated(target(workers, "done"), {}, PATIENT) == {"done": True}


def read_pids(pid_file: Path) -> tuple[int, int]:
    """Wait for the worker's grandchild to write the worker's PID and its own, and return them."""
    deadline = time.monotonic() + 30
    while not pid_file.exists():
        assert time.monotonic() < deadline, "the grandchild wrote no PIDs"
        time.sleep(0.05)
    worker, grandchild = pid_file.read_text(encoding="utf-8").split()
    return int(worker), int(grandchild)


def exists(pid: int) -> bool:
    """Whether `pid` is a running process. On Windows, `os.kill(pid, 0)` would send Ctrl+C to
    process group `pid` instead."""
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


def kill(pid: int) -> None:
    """Kill `pid` unless it is already gone. On Windows, any signal but the console events
    terminates the process."""
    with contextlib.suppress(OSError):
        os.kill(pid, signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL)


def ended(pid: int) -> bool:
    """Poll for up to 30 seconds until `pid` no longer exists, and return whether it ended. A
    killed orphan exists until init reaps it."""
    deadline = time.monotonic() + 30
    while exists(pid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def wait_until_gone(pid: int) -> None:
    assert ended(pid), f"process {pid} is still running"


@pytest.fixture
def temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make the folder where `run_isolated` puts its temporary files."""
    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


def assert_left_nothing(pid_file: Path, temp: Path) -> None:
    """Check that the worker and its grandchild have ended and that no temporary file remains.
    On Windows, a file a process still holds cannot be removed."""
    worker, grandchild = read_pids(pid_file)
    assert not exists(worker)
    wait_until_gone(grandchild)
    assert list(temp.iterdir()) == []


@pytest.mark.parametrize(
    ("name", "watch", "error"),
    [
        ("spawn_and_sleep", quiet(start_s=5), WorkerTimedOutError),
        ("spawn_and_fail", PATIENT, WorkerCrashedError),
        ("spawn_and_exit_without_a_result", PATIENT, WorkerCrashedError),
    ],
)
def test_a_worker_that_does_not_return_takes_its_processes_and_files_with_it(
    workers: ModuleType,
    tmp_path: Path,
    temp: Path,
    name: str,
    watch: Watch,
    error: type[Exception],
) -> None:
    pid_file = tmp_path / "pids"
    job: JsonValue = {"pid_file": str(pid_file), "seconds": 60}
    with pytest.raises(error):
        run_isolated(target(workers, name), job, watch)
    assert_left_nothing(pid_file, temp)


def test_an_interrupt_while_waiting_takes_the_worker_s_processes_and_files_with_it(
    workers: ModuleType, tmp_path: Path, temp: Path
) -> None:
    pid_file = tmp_path / "pids"
    interrupted: list[float] = []

    def interrupt_once_the_grandchild_runs() -> None:
        read_pids(pid_file)
        interrupted.append(time.monotonic())
        _thread.interrupt_main()

    interrupter = threading.Thread(target=interrupt_once_the_grandchild_runs)
    interrupter.start()
    try:
        job: JsonValue = {"pid_file": str(pid_file), "seconds": 60}
        with pytest.raises(KeyboardInterrupt):
            run_isolated(target(workers, "spawn_and_sleep"), job, PATIENT)
        (interrupted_at,) = interrupted
        assert time.monotonic() - interrupted_at < 10
    finally:
        interrupter.join()
    assert_left_nothing(pid_file, temp)


def test_a_normal_exit_leaves_the_processes_the_worker_started(
    workers: ModuleType, tmp_path: Path
) -> None:
    pid_file = tmp_path / "pids"
    job: JsonValue = {"pid_file": str(pid_file), "seconds": 0}
    assert run_isolated(target(workers, "spawn_and_return"), job, PATIENT) == {"done": True}
    _, grandchild = read_pids(pid_file)
    time.sleep(0.5)
    assert exists(grandchild)
    kill(grandchild)


@pytest.mark.parametrize("worker", ["spawn_and_sleep", "spawn_and_hold_the_gil"])
def test_the_worker_dies_with_the_process_that_started_it(
    workers: ModuleType, tmp_path: Path, worker: str
) -> None:
    pid_file = tmp_path / "pids"
    script = tmp_path / "parent.py"
    script.write_text(
        "import isolation_workers\n"
        "from poser.adapters.isolation import run_isolated\n"
        f"job = {{'pid_file': {str(pid_file)!r}, 'seconds': 60}}\n"
        f"run_isolated(isolation_workers.{worker}, job, None)\n",
        encoding="utf-8",
        newline="\n",
    )
    with start_python(str(script)) as parent:
        try:
            worker_pid, grandchild = read_pids(pid_file)
        finally:
            parent.kill()
    survivors = [pid for pid in (worker_pid, grandchild) if not ended(pid)]
    for pid in survivors:
        kill(pid)  # Still running, so its PID still names it.
    assert not survivors


def read_pid(pid_file: Path) -> int:
    """Wait for the file to name one PID, and return it."""
    deadline = time.monotonic() + 30
    while not pid_file.exists():
        assert time.monotonic() < deadline, f"{pid_file.name} was never written"
        time.sleep(0.05)
    return int(pid_file.read_text(encoding="utf-8"))


def group_exists(pgid: int) -> bool:
    """Whether any live process still belongs to the group `pgid` names. macOS refuses
    `killpg` with EPERM when every member is a zombie, which, like ESRCH, means nothing is
    left -- the same suppression `_end_worker` applies."""
    assert sys.platform != "win32"  # Narrows the platform for type checkers.
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # macOS: every member of the group is a zombie.
        return False
    return True


def group_ended(pgid: int) -> bool:
    """Poll for up to 30 seconds until no live process belongs to `pgid`, and return whether
    it ended -- bounded, never an unbounded join."""
    deadline = time.monotonic() + 30
    while group_exists(pgid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the lifeline is POSIX; a Windows serve worker is held by its Job Object, whose "
    "handle closing ends it -- covered by the job's own tests",
)
def test_a_sigkilled_poser_leaves_no_serve_worker_alive(
    workers: ModuleType, tmp_path: Path
) -> None:
    """SIGKILL gives poser no chance to close anything, so the serve child's lifeline must do
    the work: the child's watcher sees the pipe end and kills the child's whole process
    group, polled here under a bounded deadline."""
    script = tmp_path / "serve-parent.py"
    script.write_text(
        "\n".join(
            [
                "import tempfile, time",
                f"tempfile.tempdir = {str(tmp_path / 'serve-temp')!r}",
                "from pathlib import Path",
                "import isolation_workers",
                "from poser.adapters.isolation import PooledWorker",
                "worker = PooledWorker(isolation_workers.done)",
                f"Path({str(tmp_path / 'serve-pid')!r}).write_text(str(worker._process.pid))",
                "time.sleep(300)",
            ]
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (tmp_path / "serve-temp").mkdir()
    with start_python(str(script)) as parent:
        try:
            serve_pid = read_pid(tmp_path / "serve-pid")
        finally:
            parent.kill()  # SIGKILL: no handler, no cleanup, only the lifeline left.
    assert group_ended(serve_pid), f"the serve group {serve_pid} outlived a SIGKilled poser"


@pytest.fixture
def serve_spawns(monkeypatch: pytest.MonkeyPatch) -> list[threading.Thread]:
    """The threads that spawned serve workers, in spawn order, while the fixture is up."""
    real = functools.partial(subprocess.Popen)
    serve: list[threading.Thread] = []

    def counting(command: list[str], *args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        if SERVE_FLAG in command:
            serve.append(threading.current_thread())
        return cast("subprocess.Popen[bytes]", real(command, *args, **kwargs))

    monkeypatch.setattr(subprocess, "Popen", counting)
    return serve


def test_contending_acquires_never_overshoot_the_width(
    workers: ModuleType, serve_spawns: list[threading.Thread]
) -> None:
    """The capacity-reservation guard: four threads acquiring a fresh width-2 set at once
    start exactly one child more than the set established with. Without the reservation,
    made under the lock before a contender releases to spawn, they could all see the set
    under its width and overshoot it."""
    key = "probe"
    worker_set = _WorkerSet(target(workers, "done"), key, 2)
    acquired: list[PooledWorker] = []
    refused: list[Exception] = []
    barrier = threading.Barrier(4, timeout=30)

    def contend() -> None:
        try:
            barrier.wait()
            acquired.append(worker_set.acquire())
        except WorkerCrashedError as error:  # the close below is what wakes the waiters
            refused.append(error)

    threads = [threading.Thread(target=contend) for _ in range(4)]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 30
    while len(acquired) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(acquired) == 2  # the width is reached; the other two wait
    assert len(serve_spawns) == 2  # the establishing worker and one grown one -- never more
    assert len({worker._process.pid for worker in acquired}) == 2
    worker_set.close()
    for thread in threads:
        thread.join(30)
    assert all(not thread.is_alive() for thread in threads)
    assert len(refused) == 2  # the two waiters woke into the close and said so
    for worker in acquired:
        wait_until_gone(worker._process.pid)


@pytest.mark.skipif(sys.platform != "win32", reason="Job Objects are Windows")
def test_a_worker_the_job_cannot_hold_is_killed_before_it_runs(
    workers: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolation_windows = importlib.import_module("poser.adapters.isolation_windows")
    started: list[int] = []

    def refuse(job: object, pid: int) -> NoReturn:
        started.append(pid)
        time.sleep(5)  # A worker that was not suspended would write the marker meanwhile.
        raise OSError("the job refused the worker")

    monkeypatch.setattr(isolation_windows.WorkerJob, "start", refuse)
    marker = tmp_path / "ran"
    with pytest.raises(OSError, match="the job refused the worker"):
        run_isolated(target(workers, "mark"), {"path": str(marker)}, PATIENT)
    (pid,) = started
    wait_until_gone(pid)
    assert not marker.exists()


@pytest.mark.parametrize("platform", ["freebsd14", "cygwin"])
def test_check_platform_refuses_platforms_without_isolation(
    monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    with pytest.raises(UnsupportedPlatformError) as raised:
        check_platform()
    message = str(raised.value)
    for part in (f"({platform})", "worker isolation", "docs/setup.md#prerequisites"):
        assert part in message, part


@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_check_platform_accepts_macos_linux_and_windows(
    monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    check_platform()


def test_a_job_directory_that_cannot_be_removed_keeps_the_result(
    workers: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import shutil

    left: list[Path] = []

    def held(path: Path) -> NoReturn:
        left.append(Path(path))
        raise PermissionError(13, "held by a helper", str(path))

    monkeypatch.setattr(shutil, "rmtree", held)

    assert run_isolated(target(workers, "done"), {}, PATIENT) == {"done": True}
    assert len(left) == 1
    assert left[0].is_dir()
    assert str(left[0]) in capsys.readouterr().err
    monkeypatch.undo()
    shutil.rmtree(left[0])
