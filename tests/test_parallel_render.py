"""Parallel rendering: units whose inputs are ready render concurrently, identical inputs render
once, and the store a run leaves is the same however many units ran at once."""

import json
import threading
from pathlib import Path
from time import perf_counter

import numpy as np
from fakes import (
    FakeEffect,
    FakeInstrument,
    FakeRenderStore,
    FakeSound,
    NpyAudioFiles,
    TempScratch,
)

from poser.adapters.filestore import FileRenderStore, FileSongStore
from poser.adapters.filesystem import native
from poser.core.audio import measure_peak_dbfs, write_raw_audio
from poser.core.loading import LoadedSong
from poser.core.names import Identifier, SongId, Suffix
from poser.core.performance import perform
from poser.core.planning import TrackUnit, plan, resolve_all
from poser.core.rendering import Rendered, TrackResult, render_song
from poser.core.song import Note, Song, Track
from poser.core.statuses import StemStatus

SONG_ID = SongId("songs/demo.yaml")
NOTE = (Note(beat=0, pitch=60, length=1, velocity=100),)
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


def render(
    store: FakeRenderStore | FileRenderStore,
    song: Song,
    instrument: FakeInstrument,
    *,
    concurrency: int | None = None,
    force: bool = False,
    effect: FakeEffect | None = None,
) -> list[TrackResult]:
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
    )


def all_rendered(results: list[TrackResult]) -> bool:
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


def test_four_units_take_about_one_unit_not_the_sum_of_four(tmp_path: Path) -> None:
    """The wall-clock proof: four units of 0.4 s render in well under two units' time on the
    default concurrency, so a silent regression to serial rendering fails the threshold."""
    instrument = delayed_instrument(0.4)
    store = FakeRenderStore(tmp_path / "renders")
    began = perf_counter()
    results = render(store, four_track_song(), instrument)
    wall = perf_counter() - began

    assert all_rendered(results)
    assert len(instrument.renders) == 4
    # Serially these units take at least 1.6 s; concurrent rendering, whatever the machine's
    # CPU count above one, takes clearly less.
    assert wall < 1.2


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
    planned = plan(graph, resolve_all(graph, {instrument.name: instrument}))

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
    return perform(song.graph(), song.tracks[0]).samples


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
        names = sorted(str(result.track) for result in results)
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
