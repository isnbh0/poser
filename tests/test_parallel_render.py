"""Parallel rendering: units whose inputs are ready render concurrently, identical inputs render
once, and the store a run leaves is the same however many units ran at once, except each unit's
own render timing, which is wall time by design."""

import importlib
import json
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from time import perf_counter
from types import ModuleType
from typing import cast, override

import numpy as np
import pytest
from fakes import (
    FakeEffect,
    FakeInstrument,
    FakeRenderStore,
    FakeSound,
    NpyAudioFiles,
    TempScratch,
    write_constant,
)
from helpers import tracks_of

from poser.adapters.filestore import FileRenderStore, FileSongStore
from poser.adapters.filesystem import native
from poser.adapters.isolation import (
    WorkerCrashedError,
    WorkerPool,
    WorkerTimedOutError,
    run_isolated,
)
from poser.core.audio import measure_peak_dbfs, write_raw_audio
from poser.core.jsonvalue import JsonValue, json_object
from poser.core.loading import LoadedSong
from poser.core.names import Identifier, SongId, Suffix
from poser.core.performance import perform
from poser.core.planning import TrackUnit, plan, resolve_all
from poser.core.ports import (
    RenderFailure,
    RenderFailureStatus,
    RenderRequest,
    WorkerTarget,
)
from poser.core.rendering import NodeResult, Rendered, render_song
from poser.core.song import Note, Song, Track
from poser.core.statuses import StemStatus
from poser.core.watching import Watch

SONG_ID = SongId("songs/demo.yaml")
NOTE = (Note(at=0, pitch=60, length=1, velocity=100),)
SOUNDS = ("one", "two", "three", "four")
KEY = "d" * 64  # A unit key's shape: 64 lowercase hex digits.


def four_track_song() -> Song:
    """Four tracks of one instrument, each on its own sound, so the song plans four distinct
    units of about the same cost."""
    names = ("a", "b", "c", "d")
    return Song(
        bpm=120,
        tracks=tuple(
            Track(name, f"fake:{sound}", NOTE) for name, sound in zip(names, SOUNDS, strict=True)
        ),
    )


def delayed_instrument(delay_s: float) -> FakeInstrument:
    return FakeInstrument(
        "fake",
        {sound: FakeSound(f"sound {sound}", identity=sound, delay_s=delay_s) for sound in SOUNDS},
    )


STUB_WORKERS = """
import time


def job(job, report):
    time.sleep(job["delay_s"])
    return {"status": "ok"}
"""


@pytest.fixture
def stub_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """A worker-target module on the test's and a worker child's path, as test_worker_pool's
    fixture is: the child imports it by name, so a sound's delay runs where a plugin's cost
    runs -- inside the worker, holding it for the whole delay."""
    folder = tmp_path / "workers"
    folder.mkdir()
    (folder / "pool_stubs.py").write_text(STUB_WORKERS, encoding="utf-8", newline="\n")
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.setenv("PYTHONPATH", str(folder))
    monkeypatch.delitem(sys.modules, "pool_stubs", raising=False)
    return importlib.import_module("pool_stubs")


class PooledFakeInstrument(FakeInstrument):
    """A fake instrument whose renders serve through the pool the request carries, as the
    pedalboard instrument's do: every sound of this instrument is one plugin-set key, and
    the pool a run registers keeps `concurrency` warm workers per key -- the wiring the
    composition builds from the workspace's `[render] concurrency`.
    """

    def __init__(
        self,
        name: str,
        sounds: Mapping[str | None, FakeSound],
        *,
        target: WorkerTarget,
        concurrency: int,
        pool_key: str = "one plugin set",
    ) -> None:
        super().__init__(name, sounds)
        self._target = target
        self._concurrency = concurrency
        self._pool_key = pool_key

    @override
    def render(self, request: RenderRequest) -> RenderFailure | None:
        self.renders.append(request)
        data = json_object(request.sound.payload.value())
        assert data is not None
        name = data["sound"]
        assert name is None or isinstance(name, str)
        sound = self._sound(name)
        assert sound is not None
        if sound.render_failure is not None:
            return sound.render_failure
        job: dict[str, JsonValue] = {"delay_s": sound.delay_s}
        watch = Watch(start_s=30, phases=(("work", 30),), total_s=120)
        workers = request.workers
        try:
            # One key for every sound of the instrument, so every unit queues on one set.
            if workers is None:
                result = run_isolated(self._target, job, watch)
            else:
                result = workers.run(self._target, self._pool_key, job, watch)
        except WorkerTimedOutError as error:
            return RenderFailure(RenderFailureStatus.TIMED_OUT, str(error))
        except WorkerCrashedError as error:
            return RenderFailure(RenderFailureStatus.CRASHED, str(error))
        if result != {"status": "ok"}:
            return RenderFailure(RenderFailureStatus.CRASHED, f"the stub worker returned {result}")
        write_constant(request.audio_path, request.performance.samples, sound.amplitude)
        return None


def render(
    store: FakeRenderStore | FileRenderStore,
    song: Song,
    instrument: FakeInstrument,
    *,
    concurrency: int | None = None,
    force: bool = False,
    effect: FakeEffect | None = None,
    workers_factory: Callable[[], WorkerPool] | None = None,
) -> list[NodeResult]:
    """Render the song once on the store, the way a command would."""
    effects = {} if effect is None else {Identifier("drive"): effect}
    return render_song(
        LoadedSong(song),
        store,
        SONG_ID,
        {instrument.name: instrument},
        NpyAudioFiles(),
        effects=effects,
        scratch=TempScratch(),
        force=force,
        print_summary=False,
        concurrency=concurrency,
        workers_factory=workers_factory,
        decoders=(),
        song_dir=Path(),
    )


def all_rendered(results: list[NodeResult]) -> bool:
    return all(
        isinstance(result, Rendered) and result.status is StemStatus.RENDERED for result in results
    )


def constant(amplitude: float) -> np.ndarray:
    """Two channels of one constant value, as a fake instrument writes them."""
    return np.full((2, 48000), amplitude, dtype=np.float32)


def snapshot(directory: Path) -> dict[str, bytes]:
    """Every file under the song's directory, by path relative to it."""
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def without_unit_timing(files: dict[str, bytes]) -> dict[str, object]:
    """The snapshot a byte-compare judges: every file's bytes, except `meta.json`'s `timing`
    object, whose render `seconds` is wall time and so differs between any two runs by
    design (phase 1). Stems, statuses, and peaks must match exactly."""
    judged: dict[str, object] = {}
    for name, raw in files.items():
        if name.endswith("meta.json"):
            meta = json.loads(raw)
            meta.pop("timing", None)
            judged[name] = meta
        else:
            judged[name] = raw
    return judged


def test_four_units_of_one_plugin_key_take_about_one_unit_not_the_sum_of_four(
    tmp_path: Path, stub_workers: ModuleType
) -> None:
    """The wall-clock proof on the production pooled path: four units that share one plugin-set
    key render through the run's registered workers in well under the four units' serial time,
    so a regression to one warm worker per key -- which queued same-key units one at a time --
    fails the threshold. The pool comes from the factory the use case is given, as the
    composition hands one to a command."""
    # A unit long enough that starting four worker processes on a loaded runner stays well
    # inside the gap between one unit's time and four.
    delay = 1.0
    instrument = PooledFakeInstrument(
        "fake",
        {sound: FakeSound(f"sound {sound}", identity=sound, delay_s=delay) for sound in SOUNDS},
        target=cast("WorkerTarget", stub_workers.job),
        concurrency=4,
    )
    store = FakeRenderStore(tmp_path / "renders")
    began = perf_counter()
    results = render(
        store,
        four_track_song(),
        instrument,
        concurrency=4,
        workers_factory=lambda: WorkerPool(width=4),
    )
    wall = perf_counter() - began

    assert all_rendered(results)
    assert len(instrument.renders) == 4
    assert all(request.workers is not None for request in instrument.renders)
    # Serially -- one warm worker for the shared key -- these units take at least four delays;
    # four warm workers of the one key serve them side by side in one delay plus startup.
    assert wall < 2.5 * delay


def test_serial_and_parallel_runs_leave_identical_stores(tmp_path: Path) -> None:
    """The determinism proof: the same song at `concurrency = 1` and at 4 leaves stores whose
    every file matches, key set included, except each unit's own render `seconds`."""
    instrument = delayed_instrument(0.05)
    song = four_track_song()
    stores = {
        concurrency: FileRenderStore(tmp_path / f"renders-{concurrency}", Suffix(".npy"), native())
        for concurrency in (1, 4)
    }
    for concurrency, store in stores.items():
        assert all_rendered(render(store, song, instrument, concurrency=concurrency))

    snapshots = {
        concurrency: snapshot(tmp_path / f"renders-{concurrency}" / "songs" / "demo.yaml")
        for concurrency in (1, 4)
    }
    serial, parallel = snapshots[1], snapshots[4]
    assert set(serial) == set(parallel)
    assert without_unit_timing(serial) == without_unit_timing(parallel)


def test_concurrency_one_renders_in_plan_order(tmp_path: Path) -> None:
    """With `concurrency = 1` the units render exactly in the plan's order, as they did before
    units rendered concurrently."""
    instrument = delayed_instrument(0.0)
    song = four_track_song()
    graph = LoadedSong(song).graph
    planned = plan(
        graph, resolve_all(graph, {instrument.name: instrument}, decoders=(), song_dir=Path())
    )

    results = render(FakeRenderStore(tmp_path / "renders"), song, instrument, concurrency=1)

    assert all_rendered(results)
    expected = [
        unit.resolved.resolved.ref.name for unit in planned.units if isinstance(unit, TrackUnit)
    ]
    assert [request.sound.ref.name for request in instrument.renders] == expected


def test_an_effect_renders_after_the_stems_it_reads(tmp_path: Path) -> None:
    """A two-layer graph renders correctly under concurrency, repeatedly: the effect unit
    starts only once both stems it reads are published, so it never observes a missing
    upstream key -- whose failure mode is a loud `upstream unit ... is not in the store`."""
    instrument = FakeInstrument("fake", {None: FakeSound("a sound", identity="lead", delay_s=0.3)})
    effect = FakeEffect("drive")
    song = Song(
        120,
        (
            Track("lead", "fake", NOTE, effects=("drive",)),
            Track("bass", "fake", (Note(1, 64, 1, 100),)),
        ),
    )
    frames = perform_frames(song)

    for run in range(5):
        store = FakeRenderStore(tmp_path / f"renders-{run}")
        results = render(store, song, instrument, concurrency=4, effect=effect)

        assert all_rendered(results), run
        assert len(effect.renders) == run + 1, run
        # The consumer ran on published stems: its input is one upstream's audio, whole.
        assert effect.renders[-1].audio.frames == frames, run
        assert effect.renders[-1].control is None, run
        assert len(store.song(SONG_ID).state.units) == 3, run  # Both stems and the effect's unit.


def perform_frames(song: Song) -> int:
    """The frames every node of the song renders: the performance's samples, as the plan holds."""
    return perform(song.graph(), tracks_of(song)[0]).samples


def test_identical_units_render_once_under_concurrency(tmp_path: Path) -> None:
    """Two tracks with the same instrument, sound, and notes plan two units with one key: the
    key renders once, and both nodes consume the published key -- however the units race."""
    same_notes = Song(120, (Track("lead", "fake", NOTE), Track("bass", "fake", NOTE)))

    for force in (False, True):
        instrument = FakeInstrument(
            "fake", {None: FakeSound("a sound", identity="lead", delay_s=0.2)}
        )
        store = FakeRenderStore(tmp_path / f"renders-{force}")
        results = render(store, same_notes, instrument, concurrency=4, force=force)

        assert all_rendered(results), force
        assert len(instrument.renders) == 1, force  # Rendered once, not once per identical unit.
        assert len(store.song(SONG_ID).state.units) == 1, force
        names = sorted(str(result.node) for result in results)
        assert names == ["bass", "lead"], force


def test_two_threads_publishing_one_key_publish_identical_bytes_once(tmp_path: Path) -> None:
    """The duplicate-publish race: identical bytes under one key from two threads, one
    publishing while the other renames -- one publishes, the other is a no-op, and no partial
    directory survives."""
    store = FileRenderStore(tmp_path / "renders", Suffix(".npy"), native()).song(SONG_ID)
    failures: list[BaseException] = []
    threads = [threading.Thread(target=publish, args=(store, 0.5, failures)) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == []
    stored = store.find(KEY)
    assert stored is not None
    assert np.array_equal(np.load(stored.stem_path(0)), constant(0.5))
    objects = tmp_path / "renders" / "songs" / "demo.yaml" / "objects"
    assert [entry.name for entry in sorted(objects.iterdir())] == [KEY]
    assert sorted(path.name for path in (objects / KEY).iterdir()) == ["0.npy", "meta.json"]


def test_two_threads_publishing_one_key_differ_loudly(tmp_path: Path) -> None:
    """The law's other half: different bytes under one key are refused, so a run that races
    one key with two different renders fails loudly instead of keeping a mixture."""
    store = FileRenderStore(tmp_path / "renders", Suffix(".npy"), native()).song(SONG_ID)
    failures: list[BaseException] = []
    threads = [
        threading.Thread(target=publish, args=(store, amplitude, failures))
        for amplitude in (0.5, 0.75)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(failures) == 1  # One thread won; the other was refused, naming the disagreement.
    assert isinstance(failures[0], ValueError)
    assert "already published with different bytes" in str(failures[0])
    stored = store.find(KEY)
    assert stored is not None
    written = np.load(stored.stem_path(0))
    assert np.array_equal(written, constant(0.5)) or np.array_equal(written, constant(0.75))
    objects = tmp_path / "renders" / "songs" / "demo.yaml" / "objects"
    assert [entry.name for entry in sorted(objects.iterdir())] == [KEY]


def publish(store: FileSongStore, amplitude: float, failures: list[BaseException]) -> None:
    """Publish one unit of one constant stem under one key, collecting what the store refuses."""
    try:
        with store.write_unit(KEY) as draft:
            draft.time(1.0, 1.0)
            samples = constant(amplitude)
            write_raw_audio(draft.stem_path(0), samples)
            draft.describe(0, StemStatus.RENDERED, measure_peak_dbfs(samples))
    except ValueError as error:  # The store's law names the loser, or nothing fails.
        failures.append(error)
