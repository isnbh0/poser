"""Rendering a song's tracks into stems, on fakes."""

import dataclasses
import json
import math
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, override

import numpy as np
import pytest
from fakes import (
    BadOutput,
    FakeEffect,
    FakeInstrument,
    FakeMeasurer,
    FakeMixer,
    FakeRecordWriter,
    FakeRenderStore,
    FakeSongStore,
    FakeSound,
    FakeVisualizer,
    NpyAudioFiles,
    TempScratch,
)
from helpers import tracks_of
from lanes import Change, lanes

from poser.core import cache, planning, rendering
from poser.core.analysis import Analysis, AnalysisTools, _analyze, analyze_song
from poser.core.audio import NUM_CHANNELS, SAMPLE_RATE, Audio
from poser.core.automation import Lane, Point
from poser.core.cache import sound_key
from poser.core.graph import (
    BUFFER_SIZE,
    DelayNode,
    EffectNode,
    Graph,
    GraphNode,
    InstrumentNode,
    Wire,
)
from poser.core.jsonvalue import JsonValue
from poser.core.loading import LoadedSong
from poser.core.names import Identifier, NodeName, SongId, TrackName
from poser.core.performance import (
    Control,
    NoteOff,
    NoteOn,
    Performance,
    PitchSupport,
    perform,
)
from poser.core.planning import (
    Plan,
    ResolvedInstrument,
    TrackUnit,
    Unplanned,
    plan,
    resolve_all,
    resolve_node,
)
from poser.core.ports import (
    Effect,
    EffectRenderRequest,
    GroupRenderRequest,
    Instrument,
    RenderFailure,
    ResolvedEffect,
    SongBusyError,
    SoundFailure,
    StemMeta,
    _finite,
    _int,
)
from poser.core.ports import (
    WorkerPool as WorkerPoolPort,
)
from poser.core.regions import Region, Regions
from poser.core.rendering import (
    NodeResult,
    NotRendered,
    Removed,
    Rendered,
    SongResult,
    ignore_progress,
    render_in_session,
    render_song,
)
from poser.core.report import CompleteReport, NodeRecord, Report
from poser.core.revisions import Cause, Changed, New, NoBaseline, Unchanged
from poser.core.session import song_session
from poser.core.song import Note, Song, Track
from poser.core.statuses import (
    CORE_RENDER_FAILURES,
    RenderFailureStatus,
    SkipStatus,
    SoundFailureStatus,
    StemStatus,
    UnrenderedStatus,
)
from poser.core.timeline import Window

SONG_ID = SongId("songs/demo.yaml")


class NamedEffect(Effect, Protocol):
    """What every configured effect the tests pass Setup offers: its configured name."""

    @property
    def name(self) -> Identifier: ...


LEAD = TrackName("lead")
BASS = TrackName("bass")
NOTE = (Note(at=0, pitch=60, length=1, velocity=100),)
TIMELINE = Song(120, (Track("lead", "fake", NOTE),)).graph().timeline


def make_song(lead: str = "fake", bass: str = "fake:pad", *, gain: float = 0.0) -> Song:
    return Song(bpm=120, tracks=(Track("lead", lead, NOTE, gain=gain), Track("bass", bass, NOTE)))


def make_instrument(**sounds: FakeSound) -> FakeInstrument:
    return FakeInstrument(
        "fake", {None: FakeSound(), "pad": FakeSound("a pad", "pad", 0.2), **sounds}
    )


class Setup:
    """A fake instrument, store, and audio files, and a way to render a song on them."""

    def __init__(
        self,
        tmp_path: Path,
        instrument: FakeInstrument | None = None,
        effect: NamedEffect | None = None,
        effects: NamedEffect | Sequence[NamedEffect] | None = None,
    ) -> None:
        self.instrument = instrument or make_instrument()
        self.effect = effect
        if effects is None:
            self.extra: tuple[NamedEffect, ...] = ()
        elif isinstance(effects, Sequence):
            self.extra = tuple(effects)
        else:
            self.extra = (effects,)
        self.renders = FakeRenderStore(tmp_path / "renders")
        self.store: FakeSongStore = self.renders.song(SONG_ID)
        self.audio_files = NpyAudioFiles()
        self.progress: list[str] = []
        self.song: Song | Graph | None = None

    @property
    def instruments(self) -> Mapping[Identifier, Instrument]:
        return {self.instrument.name: self.instrument}

    @property
    def effects(self) -> Mapping[Identifier, Effect]:
        """The configured effects, with `effect` replacing its own entry, so a test can swap it."""
        configured = {each.name: each for each in self.extra}
        if self.effect is not None:
            configured[self.effect.name] = self.effect
        return configured

    def render(
        self,
        song: Song | Graph,
        *,
        force: bool = False,
        workers: WorkerPoolPort | None = None,
        workers_factory: Callable[[], WorkerPoolPort] | None = None,
    ) -> list[SongResult]:
        self.song = song
        return render_song(
            LoadedSong(song),
            self.renders,
            SONG_ID,
            self.instruments,
            self.audio_files,
            effects=self.effects,
            scratch=TempScratch(),
            force=force,
            notify=self.progress.append,
            workers=workers,
            workers_factory=workers_factory,
            decoders=(),
            song_dir=Path(),
        )

    def plan(self, song: Song | Graph) -> Plan:
        """The plan a render of the song on these fakes builds."""
        graph = LoadedSong(song).graph
        return plan(
            graph, resolve_all(graph, self.instruments, self.effects, decoders=(), song_dir=Path())
        )

    def key(self, song: Song | Graph, name: str) -> str:
        """The key of the named node's unit in the song's plan."""
        unit, _ = self.plan(song).place(name)
        assert not isinstance(unit, Unplanned)
        return unit.key

    def stored(self, name: str) -> Path | None:
        """The stem the store holds for the named node of the last rendered song, or None."""
        assert self.song is not None
        unit, index = self.plan(self.song).place(name)
        if isinstance(unit, Unplanned):
            return None
        found = self.store.find(unit.key)
        return None if found is None else found.stem_path(index)

    def stem(self, name: str) -> Path:
        """The stem the store holds for the named node of the last rendered song."""
        path = self.stored(name)
        assert path is not None, f"no stem for {name}"
        return path

    def has_stem(self, name: str) -> bool:
        return self.stored(name) is not None

    def meta(self, name: str) -> StemMeta:
        """The metadata the store holds for the named node's stem in the last rendered song."""
        assert self.song is not None
        unit, index = self.plan(self.song).place(name)
        assert not isinstance(unit, Unplanned)
        found = self.store.find(unit.key)
        assert found is not None, f"no unit for {name}"
        return found.stems()[index]

    def mix(self) -> Path:
        """The latest record's mix."""
        latest = self.store.latest()
        assert latest is not None, "no latest record"
        return latest / f"audio/mix{self.renders.stem_suffix}"

    def analyze(self, song: Song | Graph) -> Report:
        return self.analysis(song).report

    def analysis(self, song: Song | Graph) -> Analysis:
        tools = AnalysisTools(FakeMixer(), FakeMeasurer(), FakeVisualizer())
        return analyze_song(
            LoadedSong(song),
            "demo",
            self.renders,
            SONG_ID,
            self.instruments,
            self.audio_files,
            FakeRecordWriter(),
            tools,
            effects=self.effects,
            decoders=(),
            song_dir=Path(),
        )


def statuses(results: list[SongResult]) -> list[object]:
    """The results' statuses, which compare by identity, so a status of another family with the
    same value does not pass."""
    return [result.status for result in results]


def same(seen: list[object], expected: list[object]) -> bool:
    return len(seen) == len(expected) and all(a is b for a, b in zip(seen, expected, strict=True))


def by_name(results: list[SongResult]) -> dict[NodeName, NodeResult]:
    """One render's results keyed by the node's name, so tests need no render order. A removed
    node has no stem or status, so it is left out."""
    return {result.node: result for result in results if not isinstance(result, Removed)}


def ok(result: SongResult) -> Rendered:
    """The result, which must have a stem."""
    assert isinstance(result, Rendered), result
    return result


def failed(result: SongResult) -> NotRendered:
    """The result, which must have no stem."""
    assert isinstance(result, NotRendered), result
    return result


def test_node_of_an_unconfigured_instrument_is_unknown_sound() -> None:
    node = InstrumentNode("lead", sound="other", notes=NOTE)
    result = resolve_node(node, {Identifier("fake"): make_instrument()}, timeline=TIMELINE)
    assert result == SoundFailure(
        SoundFailureStatus.UNKNOWN_SOUND, "no instrument 'other' in poser.toml"
    )


def test_sound_failure_passes_through_resolve_node() -> None:
    failure = SoundFailure(SoundFailureStatus.LOAD_FAILED, "the preset is corrupt")
    instrument = make_instrument(broken=FakeSound(sound_failure=failure))
    node = InstrumentNode("lead", sound="fake:broken", notes=NOTE)
    result = resolve_node(node, {instrument.name: instrument}, timeline=TIMELINE)
    assert result is failure


def test_sound_key_changes_with_adapter_id_version_and_identity() -> None:
    node = InstrumentNode("lead", sound="fake", notes=NOTE)

    def key(adapter_id: str = "fake", version: str = "1", identity: str = "one") -> str:
        instrument = FakeInstrument(
            "fake", {None: FakeSound(identity=identity)}, version, adapter_id
        )
        resolved = resolve_node(node, {instrument.name: instrument}, timeline=TIMELINE)
        assert isinstance(resolved, ResolvedInstrument)
        assert resolved.sound_key == sound_key(adapter_id, version, identity)
        return resolved.sound_key

    keys = [key(), key(adapter_id="other"), key(version="2"), key(identity="two")]
    assert len(set(keys)) == len(keys)
    assert key() == keys[0]


def test_sound_identity_is_in_the_track_key(tmp_path: Path) -> None:
    """The audit's counterexample: a changed preset changes the key with no song input touched."""

    def key(identity: str) -> str:
        instrument = FakeInstrument("fake", {None: FakeSound(identity=identity)})
        return Setup(tmp_path, instrument).key(make_song(), "lead")

    assert key("one") != key("two")


def test_render_publishes_stems_and_reports_their_peaks(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    song = make_song()

    results = by_name(setup.render(song))
    lead, bass = results[LEAD], results[BASS]

    assert same(statuses([lead, bass]), [StemStatus.RENDERED] * 2)
    assert ok(lead).stem == setup.stem(LEAD)
    assert ok(lead).peak_dbfs == pytest.approx(20 * np.log10(0.5))
    assert not ok(lead).cached
    assert setup.store.find(setup.key(song, LEAD)) is not None
    assert setup.meta(LEAD).status is StemStatus.RENDERED
    assert setup.meta(LEAD).peak_dbfs == pytest.approx(ok(lead).peak_dbfs)
    audio = setup.audio_files.read(
        setup.stem(BASS), perform(song.graph(), tracks_of(song)[1]).samples
    )
    assert np.allclose(audio.samples, 0.2)


def test_second_render_of_an_unchanged_song_renders_nothing(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    first = setup.render(make_song())

    second = setup.render(make_song())

    assert len(setup.instrument.renders) == 2
    assert [ok(result).cached for result in second] == [True, True]
    assert [(r.status, ok(r).peak_dbfs, ok(r).stem) for r in second] == [
        (r.status, ok(r).peak_dbfs, ok(r).stem) for r in first
    ]
    assert same(statuses(second), statuses(first))


def test_cached_silent_track_stays_silent(tmp_path: Path) -> None:
    setup = Setup(tmp_path, make_instrument(quiet=FakeSound(identity="quiet", amplitude=0.0)))
    song = make_song(bass="fake:quiet")

    first = by_name(setup.render(song))
    second = by_name(setup.render(song))

    for results in (first, second):
        assert [results[LEAD].status, results[BASS].status] == [
            StemStatus.RENDERED,
            StemStatus.SILENT,
        ]
    assert ok(second[BASS]).cached


def test_force_renders_every_track(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.render(make_song())

    results = setup.render(make_song(), force=True)

    assert len(setup.instrument.renders) == 4
    assert [ok(result).cached for result in results] == [False, False]


def test_only_changed_tracks_render_again(tmp_path: Path) -> None:
    setup = Setup(tmp_path, make_instrument(deep=FakeSound("a deep pad", "deep", 0.3)))
    setup.render(make_song())
    changed = make_song(bass="fake:deep")

    results = by_name(setup.render(changed))

    assert [ok(results[LEAD]).cached, ok(results[BASS]).cached] == [True, False]
    # The two runs render exactly the pad, the default sound, and the deep sound once each,
    # whatever order the concurrent units start in.
    assert sorted(request.sound.ref.name or "" for request in setup.instrument.renders) == [
        "",
        "deep",
        "pad",
    ]


def test_a_track_with_the_same_input_as_a_stored_unit_reuses_it(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.render(make_song())

    results = by_name(setup.render(make_song(bass="fake")))

    assert [ok(results[LEAD]).cached, ok(results[BASS]).cached] == [True, True]
    assert ok(results[BASS]).stem == ok(results[LEAD]).stem
    assert len(setup.instrument.renders) == 2


def test_gain_edit_reuses_every_stem(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.render(make_song())

    results = setup.render(make_song(gain=-6.0))

    assert [ok(result).cached for result in results] == [True, True]
    assert len(setup.instrument.renders) == 2


def test_changed_sound_identity_renders_again(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.render(make_song())
    setup.instrument = make_instrument(pad=FakeSound("a pad", "pad, edited", 0.2))

    results = by_name(setup.render(make_song()))

    assert [ok(results[LEAD]).cached, ok(results[BASS]).cached] == [True, False]


def test_a_missing_object_renders_again_and_the_rest_stay_cached(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    song = make_song()
    setup.render(song)
    del setup.store.state.units[setup.key(song, LEAD)]

    results = by_name(setup.render(song))

    assert [ok(results[LEAD]).cached, ok(results[BASS]).cached] == [False, True]
    assert setup.has_stem(LEAD)
    assert len(setup.instrument.renders) == 3


def test_force_replaces_every_object(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    song = make_song()
    setup.render(song)

    results = setup.render(song, force=True)

    assert [ok(result).cached for result in results] == [False, False]
    assert setup.has_stem(LEAD)
    assert setup.has_stem(BASS)
    assert len(setup.instrument.renders) == 4


def test_a_failed_forced_render_leaves_no_object_and_the_next_render_renders_again(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path)
    song = make_song()
    setup.render(song)
    failure = RenderFailure(RenderFailureStatus.CRASHED, "the worker died")
    setup.instrument = make_instrument(pad=FakeSound("a pad", "pad", 0.2, render_failure=failure))

    forced = by_name(setup.render(song, force=True))

    assert failed(forced[BASS]).status is RenderFailureStatus.CRASHED
    assert not setup.has_stem(BASS), "the stale object outlived a failed forced render"
    setup.instrument = make_instrument()
    again = by_name(setup.render(song))
    assert [ok(again[LEAD]).cached, ok(again[BASS]).cached] == [True, False]


def test_a_failed_forced_render_keeps_the_stems_a_record_pins(tmp_path: Path) -> None:
    """The dangling-free law's forced-render edge: a keyed record pins its stems, so a forced
    render that fails on a pinned unit leaves the stems, and the next analysis still reads
    them -- while an unpinned unit's failure still deletes its stale object."""
    setup = Setup(tmp_path)
    song = make_song()
    setup.render(song)
    report = setup.analyze(song)
    assert isinstance(report, CompleteReport)
    record_key = report.record_key
    failure = RenderFailure(RenderFailureStatus.CRASHED, "the worker died")
    setup.instrument = make_instrument(pad=FakeSound("a pad", "pad", 0.2, render_failure=failure))

    forced = by_name(setup.render(song, force=True))

    assert failed(forced[BASS]).status is RenderFailureStatus.CRASHED
    assert setup.has_stem(BASS), "the forced render deleted a stem the record pins"
    assert setup.store.record_path(record_key).is_dir()

    setup.instrument = make_instrument()
    again = setup.analyze(song)

    assert isinstance(again, CompleteReport)
    assert again.record_key == record_key  # The pinned stems still answer the same analysis.


def test_a_forced_render_renders_identical_nodes_once(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    song = Song(bpm=120, tracks=(Track("a", "fake", NOTE), Track("b", "fake", NOTE)))
    assert setup.key(song, NodeName("a")) == setup.key(song, NodeName("b"))
    setup.render(song)
    before = len(setup.instrument.renders)

    results = setup.render(song, force=True)

    assert len(setup.instrument.renders) == before + 1
    assert [ok(result).cached for result in results] == [False, True]
    assert setup.has_stem(NodeName("a"))


@pytest.mark.parametrize("status", sorted(set(RenderFailureStatus) - CORE_RENDER_FAILURES))
def test_render_failure_passes_through_and_leaves_no_stem(
    tmp_path: Path, status: RenderFailureStatus
) -> None:
    failure = RenderFailure(status, "the worker failed")
    setup = Setup(tmp_path)
    setup.render(make_song())
    setup.instrument = make_instrument(
        pad=FakeSound("a pad", "pad, now failing", render_failure=failure)
    )

    results = by_name(setup.render(make_song()))
    lead, bass = results[LEAD], results[BASS]

    assert lead.status is StemStatus.RENDERED
    assert bass == NotRendered(BASS, status, "the worker failed", changes=NoBaseline())
    assert bass.status is status
    assert not setup.has_stem(BASS)


def test_unresolved_sound_drops_the_earlier_object(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.render(make_song())

    results = by_name(setup.render(make_song(bass="fake:gone")))
    lead, bass = results[LEAD], results[BASS]

    assert ok(lead).cached
    assert bass.status is SoundFailureStatus.UNKNOWN_SOUND
    assert bass.detail == "no sound named 'gone'"
    assert not setup.has_stem(BASS)
    assert not setup.has_stem(BASS)
    # The orphan is unplanned and no record names it: the next run that publishes collects it.
    orphan = setup.key(make_song(), BASS)
    assert orphan in setup.store.state.units
    setup.instrument = make_instrument(deep=FakeSound("a deep pad", "deep", 0.3))
    setup.render(make_song(bass="fake:deep"))
    assert orphan not in setup.store.state.units
    assert setup.has_stem(BASS)


@pytest.mark.parametrize("bad", ["wrong_length", "nan", "no_file"])
def test_unusable_output_is_crashed_and_leaves_no_stem(tmp_path: Path, bad: BadOutput) -> None:
    setup = Setup(tmp_path, make_instrument(pad=FakeSound("a pad", "pad", 0.2, bad_output=bad)))

    results = by_name(setup.render(make_song()))
    lead, bass = results[LEAD], results[BASS]

    assert lead.status is StemStatus.RENDERED
    assert bass.status is RenderFailureStatus.CRASHED
    assert bass.detail is not None
    assert bass.detail.startswith("instrument wrote unusable audio: ")
    assert not setup.has_stem(BASS)
    assert not setup.has_stem(BASS)


def test_silent_render_writes_the_stem_and_reports_silent(tmp_path: Path) -> None:
    setup = Setup(tmp_path, make_instrument(quiet=FakeSound(identity="quiet", amplitude=0.0)))

    (result,) = setup.render(Song(bpm=120, tracks=(Track("lead", "fake:quiet", NOTE),)))
    lead = ok(result)

    assert lead.status is StemStatus.SILENT
    assert lead.stem is not None
    assert lead.stem.is_file()
    assert setup.meta(LEAD).status is StemStatus.SILENT


def late_song() -> Song:
    return Song(bpm=120, tracks=(Track("lead", "fake:late", NOTE),))


def attempts(setup: Setup) -> list[int]:
    return [request.attempt for request in setup.instrument.renders]


def test_a_late_start_renders_again_and_keeps_the_first_on_time_attempt(tmp_path: Path) -> None:
    setup = Setup(tmp_path, make_instrument(late=FakeSound(identity="late", late_attempts=2)))

    (lead,) = setup.render(late_song())

    assert lead.status is StemStatus.RENDERED
    assert attempts(setup) == [1, 2, 3]
    assert setup.progress == [
        "lead: sound began 0.50 s after its first note; rendering again (attempt 2 of 3)",
        "lead: sound began 0.25 s after its first note; rendering again (attempt 3 of 3)",
    ]
    assert setup.has_stem(LEAD)
    song = late_song()
    stem = setup.audio_files.read(setup.stem(LEAD), lead_frames(song))
    assert np.all(stem.samples == np.float32(0.5))


def test_every_attempt_starting_late_is_late_start_and_leaves_no_stem(tmp_path: Path) -> None:
    setup = Setup(tmp_path, make_instrument(late=FakeSound(identity="late", late_attempts=3)))

    (result,) = setup.render(late_song())
    lead = failed(result)

    assert lead.status is RenderFailureStatus.LATE_START
    assert lead.detail == (
        "sound began late after its first note in all 3 renders, not all by the same amount; in "
        "the last, 0.17 s after it"
    )
    assert attempts(setup) == [1, 2, 3]
    assert len(setup.progress) == 2
    assert not setup.has_stem(LEAD)
    assert not setup.has_stem(LEAD)


def test_a_start_late_by_the_same_amount_every_time_is_the_sounds_own(tmp_path: Path) -> None:
    setup = Setup(
        tmp_path, make_instrument(late=FakeSound(identity="late", quiet_frames=SAMPLE_RATE // 4))
    )

    (lead,) = setup.render(late_song())

    assert lead.status is StemStatus.RENDERED
    assert attempts(setup) == [1, 2, 3]
    assert setup.progress == [
        "lead: sound began 0.25 s after its first note; rendering again (attempt 2 of 3)",
        "lead: sound began 0.25 s after its first note; rendering again (attempt 3 of 3)",
        (
            "lead: sound began 0.25 s after its first note in all 3 renders; keeping it as the "
            "sound's own start"
        ),
    ]
    assert setup.has_stem(LEAD)


def test_a_late_start_leaves_its_chain_upstream_failed(tmp_path: Path) -> None:
    setup = Setup(
        tmp_path,
        make_instrument(late=FakeSound(identity="late", late_attempts=3)),
        FakeEffect("drive"),
    )
    song = Song(120, (Track("lead", "fake:late", NOTE, effects=("drive",)),))

    results = by_name(setup.render(song))

    assert results[LEAD].status is RenderFailureStatus.LATE_START
    assert results[DRIVE].status is SkipStatus.UPSTREAM_FAILED
    assert not setup.has_stem(DRIVE)


def test_a_late_start_tries_again_on_the_next_render(tmp_path: Path) -> None:
    setup = Setup(tmp_path, make_instrument(late=FakeSound(identity="late", late_attempts=3)))
    setup.render(late_song())
    setup.instrument = make_instrument(late=FakeSound(identity="late"))

    (result,) = setup.render(late_song())
    lead = ok(result)

    assert lead.status is StemStatus.RENDERED
    assert not lead.cached


def test_a_silent_render_and_a_failed_render_are_not_retried(tmp_path: Path) -> None:
    failure = RenderFailure(RenderFailureStatus.CRASHED, "the worker died")
    setup = Setup(
        tmp_path,
        make_instrument(
            quiet=FakeSound(identity="quiet", amplitude=0.0),
            broken=FakeSound(identity="broken", render_failure=failure),
        ),
    )

    results = by_name(
        setup.render(
            Song(bpm=120, tracks=(Track("q", "fake:quiet", NOTE), Track("b", "fake:broken", NOTE)))
        )
    )

    assert results[NodeName("q")].status is StemStatus.SILENT
    assert results[NodeName("b")].status is RenderFailureStatus.CRASHED
    assert attempts(setup) == [1, 1]
    assert setup.progress == []


TOLERANCE = rendering.LATE_START_TOLERANCE_SAMPLES


def audio_loud(frames: int, *spans: tuple[int, int]) -> np.ndarray:
    """Audio of `frames` frames, silent except over each `(start, end)` span."""
    samples = np.zeros((NUM_CHANNELS, frames), dtype=np.float32)
    for start, end in spans:
        samples[:, start:end] = 0.5
    return samples


def one_note(start: int, length: int, frames: int = 48000) -> Performance:
    return Performance(frames, (NoteOn(start, 0, 60, 90), NoteOff(start + length, 0)))


def test_late_start_measures_the_first_sound_from_the_first_note() -> None:
    performance = one_note(1000, 4800)

    assert rendering.late_start_s(audio_loud(48000, (1000, 48000)), performance) is None
    # Within the tolerance, sound is on time, as for output latency or a soft attack.
    on_time = audio_loud(48000, (1000 + TOLERANCE, 48000))
    assert rendering.late_start_s(on_time, performance) is None
    late = audio_loud(48000, (1000 + TOLERANCE + 1, 48000))
    assert rendering.late_start_s(late, performance) == (TOLERANCE + 1) / SAMPLE_RATE


def test_late_start_sees_a_lost_first_note_under_later_notes() -> None:
    # The first note holds a second; the second note starts inside it and is the first heard.
    performance = Performance(
        96000,
        (
            NoteOn(0, 0, 48, 90),
            NoteOn(24000, 1, 60, 90),
            NoteOff(36000, 1),
            NoteOff(48000, 0),
        ),
    )

    late = rendering.late_start_s(audio_loud(96000, (24000, 36000)), performance)

    assert late == 0.5


def test_late_start_measures_from_the_note_not_from_earlier_sound() -> None:
    # Sound before the first note, then silence past it, is late by the time after the note.
    performance = one_note(24000, 4800)

    late = rendering.late_start_s(audio_loud(48000, (0, 12000), (36000, 48000)), performance)

    assert late == 0.25


def test_late_start_leaves_silence_and_noteless_performances_to_the_sound() -> None:
    assert rendering.late_start_s(audio_loud(48000), one_note(0, 4800)) is None
    # Sound only before the first note is silence from it on.
    assert rendering.late_start_s(audio_loud(48000, (0, 100)), one_note(1000, 4800)) is None
    noteless = Performance(48000, (Control(0, 1, 64),))
    assert rendering.late_start_s(audio_loud(48000, (TOLERANCE * 2, 48000)), noteless) is None


def test_requests_carry_the_performance_to_a_path_that_is_gone_afterwards(tmp_path: Path) -> None:
    failure = RenderFailure(RenderFailureStatus.CRASHED, "the worker died")
    setup = Setup(
        tmp_path,
        make_instrument(
            pad=FakeSound("a pad", "pad", 0.2, bad_output="wrong_length"),
            dead=FakeSound(identity="dead", render_failure=failure),
        ),
    )
    song = Song(
        bpm=120,
        tracks=(
            Track("lead", "fake", NOTE),
            Track("bass", "fake:pad", (*NOTE, Note(1, 62, 1, 90))),
            Track("drums", "fake:dead", NOTE),
        ),
    )

    statuses_seen = statuses(setup.render(song))

    crashed = RenderFailureStatus.CRASHED
    assert same(statuses_seen, [crashed, crashed, StemStatus.RENDERED])
    requests = setup.instrument.renders
    # Every unit renders, whatever order the concurrent units start in.
    assert sorted(request.sound.ref.name or "" for request in requests) == ["", "dead", "pad"]
    performances = {request.sound.ref.name: request.performance for request in requests}
    assert performances["pad"] == perform(song.graph(), tracks_of(song)[1])
    assert performances["dead"] == perform(song.graph(), tracks_of(song)[2])
    assert performances[None] == perform(song.graph(), tracks_of(song)[0])
    assert len({request.audio_path for request in requests}) == 3
    assert not [request.audio_path for request in requests if request.audio_path.exists()]
    assert not [
        request.audio_path.parent for request in requests if request.audio_path.parent.exists()
    ]


def test_planning_runs_before_the_old_stem_is_discarded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = Setup(tmp_path)
    setup.render(make_song())
    units = dict(setup.store.state.units)

    def refuse(
        graph: Graph, timed: object, pitches: PitchSupport, voices: object, expressions: object
    ) -> None:
        raise RuntimeError("perform failed")

    monkeypatch.setattr(planning, "perform_for", refuse)
    with pytest.raises(RuntimeError, match="perform failed"):
        setup.render(make_song(), force=True)

    assert setup.store.state.units == units


def test_render_clears_latest_and_keeps_the_records(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    key = "9" * 64
    with setup.store.write_record("song", setup.renders.stem_suffix, record_key=key, latest=True):
        pass
    assert setup.store.latest() == setup.store.record_path(key)

    setup.render(make_song())

    assert setup.store.latest() is None
    assert setup.store.record_path(key).is_dir()


def broken_pad() -> FakeInstrument:
    """An instrument whose pad sound fails every render."""
    return make_instrument(
        pad=FakeSound(
            "a pad",
            "pad",
            0.2,
            render_failure=RenderFailure(RenderFailureStatus.CRASHED, "it crashed"),
        )
    )


def edited_song() -> Song:
    """A changed song: its units' keys differ from `make_song()`'s, so a render of it changes
    the store, where a gain edit would reuse every stem."""
    other = (Note(at=0, pitch=61, length=1, velocity=100),)
    return Song(bpm=120, tracks=(Track("lead", "fake", other), Track("bass", "fake:pad", other)))


def begun_with(setup: Setup, song: Song | Graph) -> str:
    """Render and analyze `song`, and return the record key `latest` names."""
    setup.render(song)
    setup.analyze(song)
    key = setup.store.latest_key()
    assert key is not None, "a complete analysis left no latest record"
    return key


def test_a_failed_render_relinks_latest_to_the_record_the_run_began_with(tmp_path: Path) -> None:
    """A forced render that fails and publishes no record puts `latest` back: the record
    current when the run began is complete and was never superseded. A later successful run
    relinks as before."""
    setup = Setup(tmp_path)
    first = make_song()
    key = begun_with(setup, first)

    setup.instrument = broken_pad()
    edited = edited_song()
    results = setup.render(edited, force=True)
    assert any(isinstance(result, NotRendered) for result in results)
    assert setup.store.latest_key() == key

    setup.instrument = make_instrument()
    setup.render(edited)
    report = setup.analyze(edited)
    assert setup.store.latest_key() == report.record_key
    assert setup.store.latest_key() != key


def test_a_render_that_raises_relinks_latest(tmp_path: Path) -> None:
    """A run that raises mid-publish leaves the store as it began: the exception propagates
    after `latest` is relinked."""
    setup = Setup(
        tmp_path,
        instrument=make_instrument(pad=FakeSound("a pad", "pad", 0.2, drift=0.5)),
    )
    key = begun_with(setup, make_song())

    with pytest.raises(ValueError, match="different bytes"):
        setup.render(make_song(), force=True)

    assert setup.store.latest_key() == key


def test_a_failed_first_render_leaves_latest_absent(tmp_path: Path) -> None:
    """A failed run on a store that held no latest record reports no restore and no error."""
    setup = Setup(tmp_path)
    setup.instrument = broken_pad()

    results = setup.render(make_song(), force=True)

    assert any(isinstance(result, NotRendered) for result in results)
    assert setup.store.latest_key() is None
    assert not any("latest" in line for line in setup.progress)


def test_the_restore_says_so_when_the_captured_record_is_gone(tmp_path: Path) -> None:
    """The captured record is pruned or removed before the failed run: `latest` stays absent
    and the run reports it, instead of relinking a missing record."""
    setup = Setup(tmp_path)
    key = begun_with(setup, make_song())
    shutil.rmtree(setup.store.record_path(key))
    setup.instrument = broken_pad()

    results = setup.render(edited_song(), force=True)

    assert any(isinstance(result, NotRendered) for result in results)
    assert setup.store.latest_key() is None
    assert any("latest stays absent" in line for line in setup.progress)


def test_a_failed_analysis_after_a_store_changing_render_relinks_latest(tmp_path: Path) -> None:
    """Render and analysis in one session, as delivery's run is: the render clears `latest`
    and succeeds, the analysis fails, and the record the session opened with goes back under
    `latest` by the same captured-key restore."""
    setup = Setup(tmp_path)
    key = begun_with(setup, make_song())
    loaded = LoadedSong(edited_song())

    with song_session(setup.renders, SONG_ID) as store:
        results, _, _ = render_in_session(
            loaded,
            store,
            setup.instruments,
            setup.audio_files,
            setup.effects,
            scratch=TempScratch(),
            force=False,
            notify=ignore_progress,
            decoders=(),
            song_dir=Path(),
        )
        assert all(isinstance(result, Rendered) for result in results)
        assert store.latest_key() is None  # The store-changing render cleared it.
        failing = AnalysisTools(
            FakeMixer(), FakeMeasurer(), FakeVisualizer(raises=OSError("cannot draw"))
        )
        with pytest.raises(OSError, match="cannot draw"):
            _analyze(
                loaded,
                "demo",
                store,
                setup.instruments,
                setup.effects,
                setup.audio_files,
                FakeRecordWriter(),
                failing,
                decoders=(),
                song_dir=Path(),
            )

    assert setup.store.latest_key() == key


def test_an_incomplete_analysis_relinks_latest(tmp_path: Path) -> None:
    """An analysis that reports failed nodes and keeps no record also restores: it published
    nothing, so the record current when it began is still the newest complete one."""
    setup = Setup(tmp_path)
    key = begun_with(setup, make_song())
    edited = Song(bpm=120, tracks=(Track("lead", "fake", NOTE), Track("bass", "fake:nope", NOTE)))

    report = setup.analyze(edited)

    assert not isinstance(report, CompleteReport)
    assert setup.store.latest_key() == key


def test_render_refuses_to_start_while_the_song_is_locked(tmp_path: Path) -> None:
    setup = Setup(tmp_path)

    with setup.store.lock(), pytest.raises(SongBusyError):
        setup.render(make_song())

    assert setup.instrument.renders == []
    assert same(statuses(setup.render(make_song())), [StemStatus.RENDERED] * 2)


def test_mismatched_stem_suffix_raises_before_locking(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.renders = FakeRenderStore(tmp_path / "renders", ".wav")

    with setup.store.lock(), pytest.raises(ValueError, match="stem suffix"):
        setup.render(make_song())

    assert setup.instrument.renders == []


def test_the_port_helpers_check_positive_ints_and_finite_numbers() -> None:
    """The request fields' numeric rules live beside `_require` and `_text`: a bool is never a
    positive int, and a nan or an infinity is never a finite number."""
    _int("Request", "attempt", 1)
    _finite("Rendered", "peak_dbfs", -6.0)
    _finite("Rendered", "peak_dbfs", 0)
    with pytest.raises(ValueError, match="positive int"):
        _int("Request", "attempt", 0)
    with pytest.raises(ValueError, match="got True"):
        _int("Request", "attempt", True)
    with pytest.raises(ValueError, match="positive int"):
        _int("Request", "attempt", 1.0)
    with pytest.raises(ValueError, match="finite number"):
        _finite("Rendered", "peak_dbfs", math.nan)
    with pytest.raises(ValueError, match="finite number"):
        _finite("Rendered", "peak_dbfs", math.inf)
    with pytest.raises(ValueError, match="finite number"):
        _finite("Rendered", "peak_dbfs", "-6.0")


def test_track_results_keep_their_rules_through_replace() -> None:
    rendered = Rendered(LEAD, StemStatus.RENDERED, -6.0, Path("lead.npy"))
    with pytest.raises(ValueError, match="StemStatus"):
        dataclasses.replace(rendered, status=RenderFailureStatus.CRASHED)
    with pytest.raises(ValueError, match="finite"):
        dataclasses.replace(rendered, peak_dbfs=math.nan)
    not_rendered = NotRendered(LEAD, RenderFailureStatus.CRASHED, "no")
    with pytest.raises(ValueError, match="failure status"):
        dataclasses.replace(not_rendered, status=StemStatus.RENDERED)
    with pytest.raises(ValueError, match="non-empty"):
        dataclasses.replace(not_rendered, detail="")


def test_stems_are_byte_identical_across_the_render_format_bump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A format bump changes only cache keys: one re-render, then stems the machine cannot tell
    apart, and after that every unit is cached again."""
    setup = Setup(tmp_path)
    song = make_song()
    monkeypatch.setattr(cache, "RENDER_FORMAT", 2)
    setup.render(song)
    before = {name: setup.stem(name).read_bytes() for name in (LEAD, BASS)}

    monkeypatch.setattr(cache, "RENDER_FORMAT", 3)
    bumped = by_name(setup.render(song))

    assert [ok(result).cached for result in bumped.values()] == [False, False]
    assert {name: setup.stem(name).read_bytes() for name in (LEAD, BASS)} == before

    again = by_name(setup.render(song))

    assert [ok(result).cached for result in again.values()] == [True, True]


def test_topological_order_is_deterministic_and_ties_break_by_name() -> None:
    first = make_song().graph().topological()
    second = make_song().graph().topological()

    assert [node.name for node in first] == ["bass", "lead"]
    assert [node.name for node in first] == [node.name for node in second]


def test_render_order_is_topological_and_report_order_is_song_order(tmp_path: Path) -> None:
    """C4: the two orders are separate contracts, so they are asserted separately."""
    song = make_song()
    instrument = make_instrument()
    instruments = {instrument.name: instrument}
    renders = FakeRenderStore(tmp_path / "renders")
    store = renders.song(SONG_ID)
    audio_files = NpyAudioFiles()
    tools = AnalysisTools(FakeMixer(), FakeMeasurer(), FakeVisualizer())

    rendered = render_song(
        LoadedSong(song),
        renders,
        SONG_ID,
        instruments,
        audio_files,
        scratch=TempScratch(),
        force=False,
        decoders=(),
        song_dir=Path(),
    )
    report = analyze_song(
        LoadedSong(song),
        "demo",
        renders,
        SONG_ID,
        instruments,
        audio_files,
        FakeRecordWriter(),
        tools,
        decoders=(),
        song_dir=Path(),
    ).report

    graph = song.graph()
    assert [result.node for result in rendered] == [node.name for node in graph.topological()]
    assert [result.node for result in rendered] == ["bass", "lead"]
    assert [node.name for node in report.nodes] == [node.name for node in graph.nodes]
    assert [node.name for node in report.nodes] == ["lead", "bass"]
    graph = LoadedSong(song).graph
    unit, index = plan(
        graph, resolve_all(graph, instruments, {}, decoders=(), song_dir=Path())
    ).place(BASS)
    assert not isinstance(unit, Unplanned)
    stored = store.find(unit.key)
    assert stored is not None
    assert stored.stem_path(index).is_file()


# Effect chains (RC1, C6, C8, C9, C10, C18): wired rendering, exercised headlessly.


DRIVE = NodeName("lead.drive")


def chain_song(*, gain: float = 0.0, notes: tuple[Note, ...] = NOTE) -> Song:
    """A lead through one drive, and an untouched bass."""
    return Song(
        120,
        (
            Track("lead", "fake", notes, gain=gain, effects=("drive",)),
            Track("bass", "fake:pad", NOTE),
        ),
    )


def chain_setup(tmp_path: Path, **effect: object) -> Setup:
    return Setup(tmp_path, effect=FakeEffect("drive", **effect))  # ty: ignore[invalid-argument-type]


def lead_frames(song: Song) -> int:
    return perform(song.graph(), tracks_of(song)[0]).samples


def by_node(report: Report) -> dict[NodeName, NodeRecord]:
    return {NodeName(node.name): node for node in report.nodes}


def test_a_chain_renders_track_then_effect_and_the_mix_sums_the_leaf(tmp_path: Path) -> None:
    drive_effect = FakeEffect("drive", amount=2.0)
    setup = Setup(tmp_path, effect=drive_effect)
    song = chain_song(gain=-6.0)

    first = by_name(setup.render(song))
    lead, drive = first[LEAD], first[DRIVE]

    assert same(statuses([lead, drive]), [StemStatus.RENDERED] * 2)
    assert not ok(lead).cached
    assert not ok(drive).cached
    stem = setup.audio_files.read(setup.stem(DRIVE), lead_frames(song))
    # The effect's output is the track's stem, scaled by the recipe's amount.
    assert np.allclose(stem.samples, 1.0)
    again = by_name(setup.render(song))
    assert [ok(result).cached for result in again.values()] == [True, True, True]
    assert len(setup.instrument.renders) == 2  # The bass, and the lead once.
    assert len(drive_effect.renders) == 1

    report = setup.analyze(song)
    nodes = by_node(report)
    assert nodes[DRIVE].upstream == ("lead",)
    assert nodes[DRIVE].kind == "effect"
    assert nodes[DRIVE].gain == -6.0  # The fader compiled onto the chain's leaf.
    mix = setup.audio_files.read(setup.mix(), lead_frames(song))
    # The mix sums the leaf, at the leaf's gain, and never the track's dry stem.
    assert np.allclose(mix.samples, 0.5 * 2.0 * 10 ** (-6 / 20) + 0.2)


def test_a_gain_edit_renders_nothing_and_reaches_only_the_mix(tmp_path: Path) -> None:
    drive_effect = FakeEffect("drive")
    setup = Setup(tmp_path, effect=drive_effect)
    setup.render(chain_song())

    results = by_name(setup.render(chain_song(gain=-6.0)))

    assert [ok(result).cached for result in results.values()] == [True, True, True]
    assert len(drive_effect.renders) == 1
    report = setup.analyze(chain_song(gain=-6.0))
    assert isinstance(report, CompleteReport)
    mix = setup.audio_files.read(setup.mix(), lead_frames(chain_song()))
    assert np.allclose(mix.samples, 0.5 * 2.0 * 10 ** (-6 / 20) + 0.2)


def test_changing_the_effect_re_renders_exactly_the_effect_node(tmp_path: Path) -> None:
    setup = chain_setup(tmp_path)
    setup.render(chain_song())
    setup.effect = FakeEffect("drive", identity="drive, edited", amount=3.0)

    results = by_name(setup.render(chain_song()))

    assert [ok(results[LEAD]).cached, ok(results[DRIVE]).cached] == [True, False]
    assert len(setup.instrument.renders) == 2  # No new instrument render at all.
    stem = setup.audio_files.read(setup.stem(DRIVE), lead_frames(chain_song()))
    assert np.allclose(stem.samples, 1.5)


def test_changing_the_track_re_renders_its_chain(tmp_path: Path) -> None:
    """C9's closure: an edit upstream moves every node downstream of it."""
    setup = chain_setup(tmp_path)
    setup.render(chain_song())

    # A note inside the old horizon, so the song's length does not change every key.
    results = by_name(setup.render(chain_song(notes=(*NOTE, Note(0.5, 64, 0.5, 90)))))

    assert [ok(results[LEAD]).cached, ok(results[DRIVE]).cached, ok(results[BASS]).cached] == [
        False,
        False,
        True,
    ]


def test_a_changed_sound_identity_re_renders_the_chain(tmp_path: Path) -> None:
    """C2's forward contract on a chain: the recipe closure sees the sound change."""
    setup = chain_setup(tmp_path)
    setup.render(chain_song())
    setup.instrument = FakeInstrument(
        "fake",
        {None: FakeSound("the default, edited", "edited"), "pad": FakeSound("a pad", "pad", 0.2)},
    )

    results = by_name(setup.render(chain_song()))

    assert [ok(results[LEAD]).cached, ok(results[DRIVE]).cached, ok(results[BASS]).cached] == [
        False,
        False,
        True,
    ]


def test_an_effect_that_fails_leaves_its_downstream_upstream_failed(tmp_path: Path) -> None:
    crashed = RenderFailure(RenderFailureStatus.CRASHED, "the effect died")
    setup = Setup(
        tmp_path,
        effects=(
            FakeEffect("drive", render_failure=crashed),
            FakeEffect("crush", identity="crush"),
        ),
    )
    song = Song(
        120,
        (Track("lead", "fake", NOTE, effects=("drive", "crush")), Track("bass", "fake:pad", NOTE)),
    )
    crush = NodeName("lead.crush")

    results = by_name(setup.render(song))

    assert results[LEAD].status is StemStatus.RENDERED
    assert results[DRIVE].status is RenderFailureStatus.CRASHED
    assert results[crush].status is SkipStatus.UPSTREAM_FAILED
    detail = failed(results[crush]).detail
    assert detail is not None
    assert "lead.drive" in detail
    assert not setup.has_stem(crush)
    assert not setup.has_stem(crush)

    report = setup.analyze(song)
    nodes = by_node(report)
    # The failed node and the node it fed left no stems; the track itself is measured.
    assert nodes[LEAD].status == "measured"
    assert nodes[DRIVE].status is UnrenderedStatus.NOT_RENDERED
    assert nodes[crush].status is UnrenderedStatus.NOT_RENDERED


def test_a_failed_track_leaves_its_chain_upstream_failed(tmp_path: Path) -> None:
    failure = RenderFailure(RenderFailureStatus.CRASHED, "the worker failed")
    setup = Setup(
        tmp_path,
        make_instrument(pad=FakeSound("a pad", "pad", 0.2, render_failure=failure)),
        FakeEffect("drive"),
    )
    song = Song(120, (Track("lead", "fake:pad", NOTE, effects=("drive",)),))

    results = by_name(setup.render(song))

    assert results[LEAD].status is RenderFailureStatus.CRASHED
    assert results[DRIVE].status is SkipStatus.UPSTREAM_FAILED
    detail = failed(results[DRIVE]).detail
    assert detail is not None
    assert "lead" in detail

    report = setup.analyze(song)
    nodes = by_node(report)
    assert nodes[LEAD].status is UnrenderedStatus.NOT_RENDERED
    assert nodes[DRIVE].status is UnrenderedStatus.NOT_RENDERED
    assert not isinstance(report, CompleteReport)


def test_an_effect_refusing_an_instrument_reports_load_failed(tmp_path: Path) -> None:
    """C8's role-aware refusal, at the fake level; the real one lives in the worker."""
    setup = chain_setup(
        tmp_path,
        render_failure=RenderFailure(RenderFailureStatus.LOAD_FAILED, "'x.vst3' is not an effect"),
    )
    song = chain_song()

    results = by_name(setup.render(song))

    assert results[LEAD].status is StemStatus.RENDERED
    assert results[DRIVE].status is RenderFailureStatus.LOAD_FAILED
    detail = failed(results[DRIVE]).detail
    assert detail is not None
    assert "is not an effect" in detail


# Buses, sends, sidechain, and fan-out (RC2, RC3, RC4, C13): wired graphs with many inputs.

FRAMES = lead_frames(make_song())


def graph_of(nodes: tuple[GraphNode, ...], wires: tuple[Wire, ...]) -> Graph:
    """A direct-frontend graph at one tempo, as a script's `build()` returns one."""
    return Graph(120, nodes, wires)


def key_of(setup: Setup, name: str) -> str:
    assert setup.song is not None
    key = setup.key(setup.song, name)
    assert setup.store.find(key) is not None
    return key


def test_a_bus_is_a_leaf_whose_sends_scale_and_sum_into_the_mix(tmp_path: Path) -> None:
    """RC2: three drums into a sum bus; the bus is the only leaf, so the mix carries it alone."""
    setup = Setup(tmp_path, effects=(FakeEffect("sum", identity="sum", amount=1.0),))
    dry = 0.2  # The pad sound's amplitude.

    def bus_graph(hat_send_db: float, hat_gain: float = 0.0) -> Graph:
        nodes = (
            InstrumentNode("kick", sound="fake:pad", notes=NOTE),
            InstrumentNode("snare", sound="fake:pad", notes=NOTE),
            InstrumentNode("hat", sound="fake:pad", notes=NOTE, gain=hat_gain),
            EffectNode("drums", effect="sum", gain=-6.0),
        )
        wires = (
            Wire("kick", "drums", "audio"),
            Wire("snare", "drums", "audio"),
            Wire("hat", "drums", "audio", gain=hat_send_db),
        )
        return graph_of(nodes, wires)

    loud = by_name(setup.render(bus_graph(0.0)))
    report = setup.analyze(bus_graph(0.0))

    assert same(statuses(list(loud.values())), [StemStatus.RENDERED] * 4)
    bus_stem = setup.audio_files.read(setup.stem(NodeName("drums")), FRAMES)
    # The bus stem is the three sends at their wire gains; no bus node renders its own sound.
    assert np.allclose(bus_stem.samples, dry * (2 + 10 ** (0 / 20)))
    assert by_node(report)[NodeName("drums")].upstream == ("kick", "snare", "hat")
    assert isinstance(report, CompleteReport)
    mix = setup.audio_files.read(setup.mix(), FRAMES)
    # The mix sums the bus, the only leaf, at the bus's gain, and nothing dry.
    assert np.allclose(mix.samples, dry * 3 * 10 ** (-6 / 20))

    # A non-leaf node's mix fader neither scales its send nor invalidates downstream stems.
    faded = bus_graph(0.0, hat_gain=-12.0)
    assert all(ok(result).cached for result in setup.render(faded))
    assert isinstance(setup.analyze(faded), CompleteReport)
    faded_mix = setup.audio_files.read(setup.mix(), FRAMES)
    assert np.allclose(faded_mix.samples, mix.samples)

    # A send at -12 dB instead of 0 dB is in the downstream key: the bus re-renders, the rest not.
    quiet = by_name(setup.render(bus_graph(-12.0)))
    assert [ok(quiet[NodeName(name)]).cached for name in ("kick", "snare", "hat", "drums")] == [
        True,
        True,
        True,
        False,
    ]
    quiet_report = setup.analyze(bus_graph(-12.0))
    assert isinstance(quiet_report, CompleteReport)
    quiet_mix = setup.audio_files.read(setup.mix(), FRAMES)
    assert not np.allclose(quiet_mix.samples, mix.samples)
    assert np.allclose(quiet_mix.samples, dry * (2 + 10 ** (-12 / 20)) * 10 ** (-6 / 20))


def test_a_control_edge_keys_the_duck_on_both_sides(tmp_path: Path) -> None:
    """RC3, corrected: the duck's key digests the kick's key through the control wire and the
    pad's key through its audio wire; the kick's key digests only the kick."""
    duck_effect = FakeEffect("duck", identity="duck", amount=1.0, sidechain=True)
    setup = Setup(tmp_path, effect=duck_effect)

    def sidechain_graph(kick_notes: tuple[Note, ...], pad_notes: tuple[Note, ...]) -> Graph:
        nodes = (
            InstrumentNode("pad", sound="fake", notes=pad_notes),
            InstrumentNode("kick", sound="fake:pad", notes=kick_notes),
            EffectNode("duck", effect="duck"),
        )
        wires = (Wire("pad", "duck", "audio"), Wire("kick", "duck", "control"))
        return graph_of(nodes, wires)

    first = sidechain_graph(NOTE, NOTE)
    results = by_name(setup.render(first))

    assert same(statuses(list(results.values())), [StemStatus.RENDERED] * 3)
    # The control edge crossed to the effect, and the ducked output is quieter than the pad's dry
    # sound: the kick's 0.2 peak pulls the fake's output down to four fifths of it.
    (request,) = duck_effect.renders
    assert request.control is not None
    assert float(np.max(np.abs(request.control.samples))) == pytest.approx(0.2)
    stem = setup.audio_files.read(setup.stem(NodeName("duck")), FRAMES)
    assert np.allclose(stem.samples, 0.5 * (1 - 0.2))
    duck_key, pad_key, kick_key = (key_of(setup, name) for name in ("duck", "pad", "kick"))

    # A changed kick note is inside the old horizon, so the song's length stays put.
    setup.render(sidechain_graph((*NOTE, Note(0.5, 38, 0.5, 90)), NOTE))
    assert key_of(setup, "duck") != duck_key
    assert key_of(setup, "kick") != kick_key
    assert key_of(setup, "pad") == pad_key

    setup.render(sidechain_graph(NOTE, (*NOTE, Note(0.5, 64, 0.5, 90))))
    assert key_of(setup, "duck") != duck_key
    assert key_of(setup, "pad") != pad_key
    assert key_of(setup, "kick") == kick_key


def test_fan_out_splits_into_two_independently_cached_leaves(tmp_path: Path) -> None:
    """RC4: one node feeds two effects; each branch caches by its own closure alone (C12)."""
    left_effect = FakeEffect("left", identity="left", amount=2.0)
    right_effect = FakeEffect("right", identity="right", amount=1.0)
    setup = Setup(tmp_path, effects=(left_effect, right_effect))
    nodes = (
        InstrumentNode("lead", sound="fake", notes=NOTE),
        EffectNode("lead.left", effect="left"),
        EffectNode("lead.right", effect="right"),
    )
    wires = (Wire("lead", "lead.left", "audio"), Wire("lead", "lead.right", "audio"))

    setup.render(graph_of(nodes, wires))
    setup.analyze(graph_of(nodes, wires))
    mix = setup.audio_files.read(setup.mix(), FRAMES)
    # Both branches are leaves, so the mix sums them, each at its leaf's gain.
    assert np.allclose(mix.samples, 0.5 * 2.0 + 0.5)

    # Mutating one branch's parameters leaves the sibling cached.
    setup.extra = (FakeEffect("left", identity="left, edited", amount=3.0), right_effect)
    results = by_name(setup.render(graph_of(nodes, wires)))

    assert [ok(results[NodeName("lead")]).cached, ok(results[NodeName("lead.left")]).cached] == [
        True,
        False,
    ]
    assert ok(results[NodeName("lead.right")]).cached
    assert len(right_effect.renders) == 1  # The sibling never rendered again.
    stem = setup.audio_files.read(setup.stem(NodeName("lead.left")), FRAMES)
    assert np.allclose(stem.samples, 1.5)


def test_an_effect_that_takes_no_control_wire_reports_load_failed(tmp_path: Path) -> None:
    """C13's checked rule at the fake level: the refusal names the effect and the capability."""
    setup = Setup(tmp_path, effect=FakeEffect("drive"))
    nodes = (
        InstrumentNode("pad", sound="fake", notes=NOTE),
        InstrumentNode("kick", sound="fake:pad", notes=NOTE),
        EffectNode("wettened", effect="drive"),
    )
    wires = (Wire("pad", "wettened", "audio"), Wire("kick", "wettened", "control"))

    results = by_name(setup.render(graph_of(nodes, wires)))

    assert results[NodeName("pad")].status is StemStatus.RENDERED
    assert results[NodeName("kick")].status is StemStatus.RENDERED
    assert results[NodeName("wettened")].status is RenderFailureStatus.LOAD_FAILED
    detail = failed(results[NodeName("wettened")]).detail
    assert detail is not None
    assert "'drive'" in detail
    assert "sidechain" in detail
    assert not setup.has_stem(NodeName("wettened"))


# The feedback regime (RC5, C20, B3, C22, C-cycles): one block pass per cycle group, on fakes.


LOOP_SUM = NodeName("loop")
LOOP_DRIVE = NodeName("loop.drive")
LATE = NodeName("late")


def loop_graph(*, delay_samples: int = BUFFER_SIZE, notes: tuple[Note, ...] = NOTE) -> Graph:
    """RC5: a track feeds a sum, the sum runs through a delay and a drive back into itself, and
    the loop also feeds a leaf. A pad stands apart from the loop."""
    nodes = (
        InstrumentNode("track", sound="fake", notes=notes),
        InstrumentNode("bass", sound="fake:pad", notes=NOTE),
        EffectNode("loop", effect="sum"),
        DelayNode("late", delay_samples=delay_samples),
        EffectNode("loop.drive", effect="drive"),
        EffectNode("out", effect="sum"),
    )
    wires = (
        Wire("track", "loop", "audio"),
        Wire("loop", "late", "audio"),
        Wire("late", "loop.drive", "audio"),
        Wire("loop.drive", "loop", "audio", gain=-12),
        Wire("loop", "out", "audio"),
    )
    return Graph(120, nodes, wires, "feedback")


def loop_setup(tmp_path: Path) -> tuple[Setup, FakeEffect, FakeEffect]:
    """A setup with the loop's two recipes, handed back so tests can read their counters."""
    sum_effect = FakeEffect("sum", identity="sum", amount=1.0)
    drive_effect = FakeEffect("drive", identity="drive", amount=2.0)
    return Setup(tmp_path, effects=(sum_effect, drive_effect)), sum_effect, drive_effect


def stem_of(setup: Setup, name: NodeName, frames: int) -> Audio:
    return setup.audio_files.read(setup.stem(name), frames)


def reference_loop(
    frames: int, amplitude: float, amount: float, delay: int, return_gain: float
) -> dict[str, np.ndarray]:
    """The loop as a straightforward per-sample reference: the delay's output is its input read
    `delay` earlier, silence before the first fill, every stored signal rounded once to float32."""
    send = 10 ** (return_gain / 20)
    track = np.full(frames, amplitude, np.float32)
    summed = np.zeros(frames, np.float32)
    delayed = np.zeros(frames, np.float32)
    driven = np.zeros(frames, np.float32)
    for t in range(frames):
        held = summed[t - delay] if t >= delay else np.float32(0.0)
        delayed[t] = held
        driven[t] = np.float32(np.float64(held) * amount)
        summed[t] = np.float32(np.float64(track[t]) + np.float64(driven[t]) * send)
    return {"sum": summed, "delay": delayed, "drive": driven}


def test_the_loop_matches_a_per_sample_reference_and_holds_silence_before_fill(
    tmp_path: Path,
) -> None:
    """C21 and C22: the block pass is exactly the delay equation, silence before the line fills,
    and no dry term anywhere in the loop."""
    setup, _, _ = loop_setup(tmp_path)
    graph = loop_graph()

    results = by_name(setup.render(graph))

    assert all(result.status is StemStatus.RENDERED for result in results.values())
    expected = reference_loop(FRAMES, 0.5, 2.0, BUFFER_SIZE, return_gain=-12)
    for name, reference in (("loop", "sum"), ("late", "delay"), (LOOP_DRIVE, "drive")):
        stem = stem_of(setup, NodeName(name), FRAMES).samples[0]
        assert np.array_equal(stem, expected[reference]), name
    # Silence before first fill: the loop's sound enters half a block late.
    assert np.array_equal(
        stem_of(setup, LATE, FRAMES).samples[0][:BUFFER_SIZE], np.zeros(BUFFER_SIZE, np.float32)
    )
    assert not np.any(stem_of(setup, LATE, FRAMES).samples[0][:BUFFER_SIZE])


def test_a_feedback_render_is_deterministic(tmp_path: Path) -> None:
    setup, _, _ = loop_setup(tmp_path)
    setup.render(loop_graph())
    before = {
        node.name: setup.stem(NodeName(node.name)).read_bytes() for node in loop_graph().nodes
    }

    setup.render(loop_graph(), force=True)
    after = {node.name: setup.stem(NodeName(node.name)).read_bytes() for node in loop_graph().nodes}

    assert before == after


def test_mutating_the_track_rerenders_the_whole_cycle_group_and_downstream(tmp_path: Path) -> None:
    """C-cycles: one digest covers the group, so a change to any member's upstream re-renders
    every member and the group's downstream, and unrelated nodes stay cached."""
    setup, sum_effect, drive_effect = loop_setup(tmp_path)
    setup.render(loop_graph())
    renders_after_first = len(setup.instrument.renders)

    changed = loop_graph(notes=(*NOTE, Note(0.5, 64, 0.5, 90)))
    results = by_name(setup.render(changed))

    assert [
        ok(results[NodeName(name)]).cached
        for name in ("track", "bass", "loop", "late", LOOP_DRIVE, "out")
    ] == [
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert len(sum_effect.group_renders) == 2  # The group rendered once more, as one job.
    # The first effect member in name order runs every group job; the drive instance never does.
    assert len(drive_effect.group_renders) == 0
    assert len(setup.instrument.renders) == renders_after_first + 1  # Only the track played again.


def test_a_gain_only_edit_renders_nothing(tmp_path: Path) -> None:
    """The fader is mixdown-only, so the group's digest never sees it."""
    setup, sum_effect, _ = loop_setup(tmp_path)
    setup.render(loop_graph())
    renders = len(setup.instrument.renders)

    results = by_name(setup.render(loop_graph()))  # Same value, so also a pure cache check.
    quiet_nodes = loop_graph().nodes
    quiet = Graph(
        120,
        tuple(dataclasses.replace(node, gain=-6.0) for node in quiet_nodes),
        loop_graph().wires,
        "feedback",
    )
    results = by_name(setup.render(quiet))

    assert [
        ok(results[NodeName(name)]).cached
        for name in ("track", "bass", "loop", "late", LOOP_DRIVE, "out")
    ] == [True] * 6
    assert len(sum_effect.group_renders) == 1
    assert len(setup.instrument.renders) == renders


def test_termination_is_structural_in_the_delay_size(tmp_path: Path) -> None:
    """C22: one job per group whatever the delay declares, over exactly ceil(horizon / block)
    blocks."""
    setup, sum_effect, _ = loop_setup(tmp_path)
    setup.render(loop_graph())
    long_setup, long_sum, _ = loop_setup(tmp_path)
    long_setup.render(loop_graph(delay_samples=4 * BUFFER_SIZE))

    assert len(sum_effect.group_renders) == len(long_sum.group_renders) == 1
    assert sum_effect.group_blocks == [[512] * (FRAMES // BUFFER_SIZE) + [FRAMES % BUFFER_SIZE]]
    assert long_sum.group_blocks == sum_effect.group_blocks


def test_a_standalone_delay_is_a_sample_exact_shift(tmp_path: Path) -> None:
    """A delay off any cycle is a straight-line node: out[t] = in[t - delay_samples], silence
    before the third sample, and cached like any stem."""
    setup = Setup(tmp_path)
    nodes = (
        InstrumentNode("track", sound="fake", notes=NOTE),
        DelayNode("late", delay_samples=3),
    )
    graph = Graph(120, nodes, (Wire("track", "late", "audio"),))

    results = by_name(setup.render(graph))
    track = stem_of(setup, NodeName("track"), FRAMES).samples
    late = stem_of(setup, NodeName("late"), FRAMES).samples

    assert results[NodeName("late")].status is StemStatus.RENDERED
    assert np.array_equal(late[:, :3], np.zeros((2, 3), np.float32))
    assert np.array_equal(late[:, 3:], track[:, :-3])
    again = by_name(setup.render(graph))
    assert ok(again[NodeName("late")]).cached


def test_a_group_whose_external_upstream_fails_fails_whole(tmp_path: Path) -> None:
    failure = RenderFailure(RenderFailureStatus.CRASHED, "the worker failed")
    setup = Setup(
        tmp_path,
        instrument=make_instrument(dead=FakeSound(identity="dead", render_failure=failure)),
        effects=FakeEffect("sum", identity="sum", amount=1.0),
    )
    nodes = (
        InstrumentNode("track", sound="fake:dead", notes=NOTE),
        EffectNode("loop", effect="sum"),
        DelayNode("late", delay_samples=BUFFER_SIZE),
    )
    graph = Graph(
        120,
        nodes,
        (
            Wire("track", "loop", "audio"),
            Wire("loop", "late", "audio"),
            Wire("late", "loop", "audio"),
        ),
        "feedback",
    )

    results = by_name(setup.render(graph))

    assert results[NodeName("track")].status is RenderFailureStatus.CRASHED
    assert results[LOOP_SUM].status is SkipStatus.UPSTREAM_FAILED
    assert failed(results[LOOP_SUM]).detail == "upstream 'track' did not render"
    assert failed(results[LATE]).detail == "upstream 'loop' did not render"
    assert not setup.has_stem(LATE)


class RefusingEffect(FakeEffect):
    """A fake effect whose recipe never resolves, as a broken configuration would not."""

    @override
    def resolve(self, recipe: str) -> ResolvedEffect | SoundFailure:
        return SoundFailure(SoundFailureStatus.UNKNOWN_SOUND, "the recipe is broken")


def test_a_group_member_that_cannot_resolve_fails_the_group_naming_it(tmp_path: Path) -> None:
    setup = Setup(
        tmp_path, effects=(RefusingEffect("sum", identity="sum", amount=1.0), FakeEffect("drive"))
    )

    results = by_name(setup.render(loop_graph()))

    assert results[LOOP_SUM].status is SoundFailureStatus.UNKNOWN_SOUND
    assert failed(results[LOOP_SUM]).detail == "the recipe is broken"
    assert results[LATE].status is SkipStatus.UPSTREAM_FAILED
    assert failed(results[LATE]).detail == "upstream 'loop' did not render"
    assert failed(results[LOOP_DRIVE]).detail == "upstream 'loop' did not render"


class OtherAdapterEffect(FakeEffect):
    """A fake effect of another adapter, so a loop spanning two adapters can be built."""

    @override
    @property
    def adapter_id(self) -> Identifier:
        return Identifier("other")


def test_a_loop_spanning_two_adapters_is_refused_naming_them(tmp_path: Path) -> None:
    setup = Setup(
        tmp_path,
        effects=(
            FakeEffect("sum", identity="sum", amount=1.0),
            OtherAdapterEffect("drive", identity="drive", amount=1.0),
        ),
    )

    results = by_name(setup.render(loop_graph()))

    failure = results[LOOP_SUM]
    assert failure.status is RenderFailureStatus.LOAD_FAILED
    assert failure.detail is not None
    assert "different adapters" in failure.detail
    assert "fake" in failure.detail
    assert "other" in failure.detail


class NoGroupPassEffect:
    """A fake effect adapter that never learned the block pass, seen only as an Effect."""

    def __init__(self, inner: FakeEffect) -> None:
        self._inner = inner
        self.name = inner.name

    @property
    def adapter_id(self) -> Identifier:
        return self._inner.adapter_id

    @property
    def adapter_version(self) -> str:
        return self._inner.adapter_version

    def resolve(self, recipe: str) -> ResolvedEffect | SoundFailure:
        return self._inner.resolve(recipe)

    def render(self, request: EffectRenderRequest) -> RenderFailure | None:
        return self._inner.render(request)


def test_an_adapter_without_a_block_pass_refuses_the_group(tmp_path: Path) -> None:
    setup = Setup(
        tmp_path,
        effects=(
            NoGroupPassEffect(FakeEffect("sum", identity="sum", amount=1.0)),
            FakeEffect("drive"),
        ),
    )

    results = by_name(setup.render(loop_graph()))

    failure = results[LOOP_SUM]
    assert failure.status is RenderFailureStatus.LOAD_FAILED
    assert failure.detail is not None
    assert "no block pass" in failure.detail


# Pitch: whole pitches keep their keys, and a whole-pitch instrument never sees a fraction.


def pinned_song() -> Song:
    """A fixed integer-pitch song: a chord with one controller change, and a line, at bpm 100."""
    chord = tuple(Note(at=0, pitch=p, length=2, velocity=90) for p in (60, 64, 67))
    line = tuple(
        Note(at=b, pitch=p, length=0.5, velocity=100)
        for b, p in ((0, 72), (0.5, 74), (1, 76), (1.5, 79))
    )
    return Song(
        bpm=100,
        tracks=(
            Track("chord", "fake", chord, automation=lanes(Change(beat=1, control=74, value=64))),
            Track("line", "fake", line),
        ),
    )


def pitch_key(tmp_path: Path, pitch: float, *, pitched: bool = True) -> str:
    note = (Note(at=0, pitch=pitch, length=1, velocity=100),)
    song = Song(120, (Track("lead", "fake", note, pitched=pitched),))
    instrument = FakeInstrument("fake", {None: FakeSound()}, pitches=PitchSupport.CONTINUOUS)
    return Setup(tmp_path, instrument).key(song, LEAD)


def test_track_key_is_one_for_a_whole_pitch_and_distinct_for_a_fraction(tmp_path: Path) -> None:
    assert pitch_key(tmp_path, 60) == pitch_key(tmp_path, 60.0)
    assert pitch_key(tmp_path, 60.5) != pitch_key(tmp_path, 60)
    assert pitch_key(tmp_path, 60, pitched=True) == pitch_key(tmp_path, 60, pitched=False)


QUARTER = (Note(at=0, pitch=60, length=1, velocity=100), Note(4, 60.5, 1, 100))


def pitch_setup(tmp_path: Path, pitches: PitchSupport) -> Setup:
    instrument = FakeInstrument("fake", {None: FakeSound()}, pitches=pitches)
    return Setup(tmp_path, instrument, FakeEffect("drive"))


def test_a_fractional_pitch_on_a_semitone_instrument_is_unsupported_pitch(tmp_path: Path) -> None:
    setup = pitch_setup(tmp_path, PitchSupport.SEMITONES)
    song = Song(120, (Track("lead", "fake", QUARTER, effects=("drive",)),))

    results = by_name(setup.render(song))

    assert results[LEAD].status is SkipStatus.UNSUPPORTED_PITCH
    assert failed(results[LEAD]).detail == (
        "instrument 'fake' plays only whole MIDI pitches; 1 note is fractional, first at beat 4 "
        "with pitch 60.5"
    )
    assert setup.instrument.renders == []
    assert results[DRIVE].status is SkipStatus.UPSTREAM_FAILED
    assert not setup.has_stem(LEAD)


def test_a_fractional_pitch_on_a_continuous_instrument_renders(tmp_path: Path) -> None:
    setup = pitch_setup(tmp_path, PitchSupport.CONTINUOUS)
    song = Song(120, (Track("lead", "fake", QUARTER),))

    results = by_name(setup.render(song))

    assert results[LEAD].status is StemStatus.RENDERED
    (request,) = setup.instrument.renders
    assert request.performance == perform(song.graph(), tracks_of(song)[0])
    pitches = [event.pitch for event in request.performance.events if isinstance(event, NoteOn)]
    assert pitches == [60, 60.5]


def test_a_whole_pitch_song_on_a_semitone_instrument_renders_as_before(tmp_path: Path) -> None:
    setup = pitch_setup(tmp_path, PitchSupport.SEMITONES)
    song = pinned_song()

    results = by_name(setup.render(song))

    assert same(statuses(list(results.values())), [StemStatus.RENDERED] * 2)
    seen = [request.performance for request in setup.instrument.renders]
    expected = [perform(song.graph(), track) for track in tracks_of(song)]
    # Both performances reach the instrument, whatever order the concurrent units start in.
    assert sorted(seen, key=repr) == sorted(expected, key=repr)


# Regions: the author's regions reach neither render key.

KEY_MARKS = Regions(
    {
        "parts": [Region(0, 1, "intro"), Region(1, 100, "coda — fin")],
        "chords": [Region(0, 2, "C"), Region(2, 64, "Gsus4/D")],
    }
)


def plan_keys(setup: Setup, graph: Graph) -> list[tuple[str, str | None]]:
    """Each node's unit key in the graph's plan, in node order."""
    planned = setup.plan(graph)
    keys: list[tuple[str, str | None]] = []
    for node in graph.nodes:
        unit, _ = planned.place(node.name)
        keys.append((node.name, None if isinstance(unit, Unplanned) else unit.key))
    return keys


def test_regions_cannot_change_a_track_key(tmp_path: Path) -> None:
    """Fails if a change routes regions into a track's render input."""
    graph = pinned_song().graph()
    marked = dataclasses.replace(graph, regions=KEY_MARKS)
    setup = Setup(tmp_path)

    assert marked.regions == KEY_MARKS
    assert plan_keys(setup, marked) == plan_keys(setup, graph)


def test_regions_cannot_change_a_cycle_key(tmp_path: Path) -> None:
    """Fails if a change routes regions into a cycle group's render input."""
    marked = dataclasses.replace(loop_graph(), regions=KEY_MARKS)
    setup, _, _ = loop_setup(tmp_path)

    keys = plan_keys(setup, marked)
    assert all(key is not None for _, key in keys)
    assert keys == plan_keys(setup, loop_graph())


# The plan is the render's source of truth.


def plan_songs() -> list[Song | Graph]:
    return [make_song(), chain_song(), loop_graph()]


@pytest.mark.parametrize("song", plan_songs(), ids=["song", "chain", "loop"])
def test_a_render_keeps_exactly_the_objects_of_its_plan(tmp_path: Path, song: Song | Graph) -> None:
    setup, _, _ = loop_setup(tmp_path)
    results = setup.render(song)

    assert all(result.status is StemStatus.RENDERED for result in results)
    keys = {key for _, key in plan_keys(setup, LoadedSong(song).graph)}
    assert None not in keys
    assert set(setup.store.state.units) == keys


def test_an_instrument_receives_the_performance_its_unit_holds(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    song = make_song()
    planned = setup.plan(song)

    setup.render(song)

    # The lead plays the default sound and the bass the pad.
    performances = {
        request.sound.ref.name: request.performance for request in setup.instrument.renders
    }
    assert len(setup.instrument.renders) == len(performances) == 2
    for sound, name in ((None, LEAD), ("pad", BASS)):
        unit, _ = planned.place(name)
        assert isinstance(unit, TrackUnit)
        assert performances[sound] == unit.input.performance


@pytest.mark.parametrize("song", plan_songs(), ids=["song", "chain", "loop"])
def test_analysis_after_a_render_finds_every_stem_fresh(tmp_path: Path, song: Song | Graph) -> None:
    setup, _, _ = loop_setup(tmp_path)
    setup.render(song)

    report = setup.analyze(song)

    assert isinstance(report, CompleteReport)
    assert [node.node_key for node in report.nodes] == [
        key for _, key in plan_keys(setup, LoadedSong(song).graph)
    ]


def test_a_cycle_of_delays_alone_fails_load_failed(tmp_path: Path) -> None:
    graph = Graph(
        120,
        (
            InstrumentNode("track", sound="fake", notes=NOTE),
            DelayNode("one", delay_samples=BUFFER_SIZE),
            DelayNode("two", delay_samples=BUFFER_SIZE),
        ),
        (
            Wire("track", "one", "audio"),
            Wire("one", "two", "audio"),
            Wire("two", "one", "audio", gain=-6),
        ),
        "feedback",
    )
    setup = Setup(tmp_path)

    found = by_name(setup.render(graph))

    assert found[NodeName("track")].status is StemStatus.RENDERED
    for name in ("one", "two"):
        assert found[NodeName(name)].status is RenderFailureStatus.LOAD_FAILED
        assert "only delay nodes" in (failed(found[NodeName(name)]).detail or "")


# The content-addressed store: objects by key.


def test_renaming_a_node_renders_nothing_and_reports_under_the_new_name(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    first = by_name(setup.render(make_song()))
    renamed = Song(bpm=120, tracks=(Track("lead", "fake", NOTE), Track("low", "fake:pad", NOTE)))

    results = by_name(setup.render(renamed))

    low = results[TrackName("low")]
    assert BASS not in results
    assert ok(low).cached
    assert ok(low).stem == ok(first[BASS]).stem
    assert len(setup.instrument.renders) == 2


class FailingGroupEffect(FakeEffect):
    """A fake effect whose block pass writes every output and then reports a crash."""

    @override
    def render_group(self, request: GroupRenderRequest) -> RenderFailure | None:
        super().render_group(request)
        return RenderFailure(RenderFailureStatus.CRASHED, "the group crashed")


def test_a_failure_inside_a_cycle_group_publishes_no_object(tmp_path: Path) -> None:
    sum_effect = FailingGroupEffect("sum", identity="sum", amount=1.0)
    setup = Setup(tmp_path, effects=(sum_effect, FakeEffect("drive", identity="drive")))
    graph = loop_graph()

    results = by_name(setup.render(graph))

    assert sum_effect.group_renders
    for name in (LOOP_SUM, LATE, LOOP_DRIVE):
        assert results[name].status is RenderFailureStatus.CRASHED
        assert not setup.has_stem(name)
    assert setup.key(graph, LOOP_SUM) not in setup.store.state.units
    assert not list((setup.store.directory / "drafts").glob("*"))


def test_a_mid_song_failure_keeps_the_earlier_units_for_the_next_render(tmp_path: Path) -> None:
    failure = RenderFailure(RenderFailureStatus.CRASHED, "the worker failed")
    song = Song(
        bpm=120,
        tracks=(
            Track("a", "fake", NOTE),
            Track("b", "fake:pad", NOTE),
            Track("c", "fake:deep", NOTE),
        ),
    )
    deep = FakeSound("a deep pad", "deep", 0.3)
    setup = Setup(
        tmp_path,
        make_instrument(pad=FakeSound("a pad", "pad", 0.2, render_failure=failure), deep=deep),
    )
    first = by_name(setup.render(song))
    assert [first[TrackName(name)].status for name in "abc"] == [
        StemStatus.RENDERED,
        RenderFailureStatus.CRASHED,
        StemStatus.RENDERED,
    ]
    setup.instrument = make_instrument(deep=deep)

    second = by_name(setup.render(song))

    assert [ok(second[TrackName(name)]).cached for name in "abc"] == [True, False, True]
    assert [request.sound.ref.name for request in setup.instrument.renders] == ["pad"]


def test_a_render_removes_the_objects_outside_its_plan(tmp_path: Path) -> None:
    setup = Setup(tmp_path, make_instrument(deep=FakeSound("a deep pad", "deep", 0.3)))
    setup.render(make_song())
    old = setup.stem(BASS)
    old_key = setup.key(make_song(), BASS)

    setup.render(make_song(bass="fake:deep"))

    assert old_key not in setup.store.state.units
    assert not old.exists()
    assert set(setup.store.state.units) == {
        setup.key(make_song(bass="fake:deep"), name) for name in (LEAD, BASS)
    }


class RecordingPool:
    """A WorkerPool port double: it remembers whether its owner closed it."""

    def __init__(self) -> None:
        self.closed = False

    def run(self, target: object, key: str, job: object, watch: object) -> JsonValue:
        result: JsonValue = {"stub": True}
        return result

    def close(self) -> None:
        self.closed = True


def test_a_factory_registers_one_pool_and_every_request_serves_through_it(tmp_path: Path) -> None:
    """A run given a workers factory registers the factory's product once, inside the song
    session; every request of the run carries that pool, and the session closes it."""
    setup = Setup(tmp_path)
    pools: list[RecordingPool] = []

    def factory() -> RecordingPool:
        pool = RecordingPool()
        pools.append(pool)
        return pool

    results = setup.render(make_song(), workers_factory=factory)

    assert same(statuses(results), [StemStatus.RENDERED, StemStatus.RENDERED])
    assert len(pools) == 1  # registered once per run, not once per request
    assert pools[0].closed  # the session closed what it registered
    assert {request.workers for request in setup.instrument.renders} == {pools[0]}


def test_an_explicit_workers_override_wins_over_the_factory(tmp_path: Path) -> None:
    """A caller's own pool is the run's pool as given: the factory is never asked, and the
    session does not close what it does not own."""
    setup = Setup(tmp_path)
    override, from_factory = RecordingPool(), RecordingPool()

    results = setup.render(make_song(), workers=override, workers_factory=lambda: from_factory)

    assert same(statuses(results), [StemStatus.RENDERED, StemStatus.RENDERED])
    assert from_factory.closed is False  # never built
    assert override.closed is False  # the caller's pool is the caller's to close
    assert {request.workers for request in setup.instrument.renders} == {override}


def test_a_run_without_a_factory_or_a_pool_renders_fresh(tmp_path: Path) -> None:
    """No factory and no pool means every request carries None, the fresh one-shot path: what
    `check-instruments` and a `[render] pool = false` composition get."""
    setup = Setup(tmp_path)

    results = setup.render(make_song())

    assert same(statuses(results), [StemStatus.RENDERED, StemStatus.RENDERED])
    assert all(request.workers is None for request in setup.instrument.renders)


# Gain lanes on wires and faders

DROP = Lane((Point(0, 0.0), Point(1, -6.0)))  # Beat 1 is sample 24000 at 120 bpm.
STEP_ENVELOPE = np.where(np.arange(FRAMES) < 24000, 1.0, 10 ** (-6 / 20))


def test_a_wire_lane_scales_the_effects_input_and_keys_only_downstream(tmp_path: Path) -> None:
    setup = Setup(tmp_path, effects=(FakeEffect("sum", identity="sum", amount=1.0),))
    nodes = (
        InstrumentNode("kick", sound="fake:pad", notes=NOTE),
        InstrumentNode("snare", sound="fake:pad", notes=NOTE),
        EffectNode("drums", effect="sum"),
    )

    def graph(send: Lane | float) -> Graph:
        wires = (Wire("kick", "drums", "audio", gain=send), Wire("snare", "drums", "audio"))
        return graph_of(nodes, wires)

    setup.render(graph(DROP))

    bus = setup.audio_files.read(setup.stem(NodeName("drums")), FRAMES)
    assert np.allclose(bus.samples, 0.2 * (STEP_ENVELOPE + 1.0), atol=1e-6)

    again = by_name(setup.render(graph(Lane((Point(0, 0.0), Point(1, -12.0))))))
    assert [ok(again[NodeName(name)]).cached for name in ("kick", "snare", "drums")] == [
        True,
        True,
        False,
    ]
    assert all(
        ok(result).cached for result in setup.render(graph(Lane((Point(0, 0.0), Point(1, -12.0)))))
    )
    assert not all(ok(result).cached for result in setup.render(graph(0.0)))


def test_a_fader_lane_scales_the_mix_and_renders_nothing(tmp_path: Path) -> None:
    setup = Setup(tmp_path)

    def song(gain: Lane | float) -> Song:
        return Song(120, (Track("lead", "fake", NOTE, gain=gain), Track("bass", "fake:pad", NOTE)))

    setup.render(song(0.0))
    renders = len(setup.instrument.renders)

    results = setup.render(song(DROP))

    assert all(ok(result).cached for result in results)
    assert len(setup.instrument.renders) == renders
    report = setup.analyze(song(DROP))
    assert isinstance(report, CompleteReport)
    mix = setup.audio_files.read(setup.mix(), FRAMES)
    assert np.allclose(mix.samples, 0.5 * STEP_ENVELOPE + 0.2, atol=1e-6)
    assert len(setup.instrument.renders) == renders


def test_a_wire_lane_into_a_cycle_group_scales_its_feed_and_keys_the_group(tmp_path: Path) -> None:
    setup, _, _ = loop_setup(tmp_path)

    def graph(send: Lane | float) -> Graph:
        plain = loop_graph()
        wires = (Wire("track", "loop", "audio", gain=send), *plain.wires[1:])
        return Graph(120, plain.nodes, wires, "feedback")

    setup.render(graph(0.0))
    results = by_name(setup.render(graph(Lane((Point(0, -6.0),)))))

    assert [
        ok(results[NodeName(name)]).cached
        for name in ("track", "bass", "loop", "late", LOOP_DRIVE, "out")
    ] == [True, True, False, False, False, False]
    expected = reference_loop(FRAMES, 0.5 * 10 ** (-6 / 20), 2.0, BUFFER_SIZE, return_gain=-12)
    stem = stem_of(setup, LOOP_SUM, FRAMES).samples[0]
    assert np.allclose(stem, expected["sum"], atol=1e-6)


# Revision accounting: what changed in each node since the latest record.

SEND = NodeName("send")
FEED = NodeName("feed")
OTHER = NodeName("other")
BUS = NodeName("bus")
LATER_NOTE = (Note(at=0, pitch=62, length=1, velocity=100),)


def revision_graph(
    *,
    notes: tuple[Note, ...] = NOTE,
    bus_gain: float = 0.0,
    wire_gain: float = 0.0,
    window: Window | None = None,
) -> Graph:
    """FEED and OTHER, two instrument tracks, with FEED sent into the bus."""
    nodes = (
        InstrumentNode("feed", sound="fake", notes=notes),
        InstrumentNode("other", sound="fake:pad", notes=NOTE),
        EffectNode("bus", effect="sum", gain=bus_gain),
    )
    return Graph(120, nodes, (Wire("feed", "bus", "audio", gain=wire_gain),), window=window)


def settle(setup: Setup, graph: Graph) -> Report:
    """Render the graph and analyze it, so the latest record holds it."""
    setup.render(graph)
    return setup.analyze(graph)


def revision_setup(tmp_path: Path) -> Setup:
    return Setup(tmp_path, effects=(FakeEffect("sum", identity="sum", amount=1.0),))


def changes_of(results: list[SongResult]) -> dict[str, object]:
    return {
        str(result.node): result.changes for result in results if not isinstance(result, Removed)
    }


def causes(*names: Cause) -> Changed:
    return Changed(frozenset(names))


def test_a_render_with_no_record_has_no_baseline(tmp_path: Path) -> None:
    setup = revision_setup(tmp_path)

    results = setup.render(revision_graph())

    assert set(changes_of(results).values()) == {NoBaseline()}


def test_a_note_edit_names_performance_and_leaves_the_rest_upstream_or_unchanged(
    tmp_path: Path,
) -> None:
    setup = revision_setup(tmp_path)
    assert isinstance(settle(setup, revision_graph()), CompleteReport)

    results = setup.render(revision_graph(notes=LATER_NOTE))

    assert changes_of(results) == {
        "feed": causes(Cause.PERFORMANCE),
        "other": Unchanged(),
        "bus": causes(Cause.UPSTREAM),
    }


def test_a_fader_edit_changes_no_node_and_the_mix_names_the_fader(tmp_path: Path) -> None:
    setup = revision_setup(tmp_path)
    setup.render(revision_graph())
    before = setup.analysis(revision_graph())

    results = setup.render(revision_graph(bus_gain=-6.0))
    after = setup.analysis(revision_graph(bus_gain=-6.0))

    assert set(changes_of(results).values()) == {Unchanged()}
    assert after.mix_changes == causes(Cause.FADER)
    assert set(after.changes.values()) == {Unchanged()}
    assert before.mix_changes == NoBaseline()


def test_a_wire_gain_edit_names_wire_gain_on_the_bus(tmp_path: Path) -> None:
    setup = revision_setup(tmp_path)
    settle(setup, revision_graph())

    results = setup.render(revision_graph(wire_gain=-6.0))

    assert changes_of(results) == {
        "feed": Unchanged(),
        "other": Unchanged(),
        "bus": causes(Cause.WIRE_GAIN),
    }


def test_extending_the_window_names_span_on_every_node_it_reaches(tmp_path: Path) -> None:
    setup = revision_setup(tmp_path)
    settle(setup, revision_graph(window=Window(0, 2)))

    results = setup.render(revision_graph(window=Window(0, 3)))

    assert changes_of(results) == {
        "feed": causes(Cause.SPAN),
        "other": causes(Cause.SPAN),
        "bus": causes(Cause.SPAN, Cause.UPSTREAM),
    }


def test_an_unchanged_song_reports_unchanged_against_its_record(tmp_path: Path) -> None:
    setup = revision_setup(tmp_path)
    settle(setup, revision_graph())

    results = setup.render(revision_graph())

    assert set(changes_of(results).values()) == {Unchanged()}


def test_analyze_edit_analyze_shows_the_cause_and_analyze_again_shows_none(
    tmp_path: Path,
) -> None:
    setup = revision_setup(tmp_path)
    setup.render(revision_graph())
    setup.analysis(revision_graph())

    setup.render(revision_graph(notes=LATER_NOTE))
    edited = setup.analysis(revision_graph(notes=LATER_NOTE))
    again = setup.analysis(revision_graph(notes=LATER_NOTE))

    assert edited.changes == {
        "feed": causes(Cause.PERFORMANCE),
        "other": Unchanged(),
        "bus": causes(Cause.UPSTREAM),
    }
    assert edited.mix_changes == causes(Cause.STEMS)
    assert isinstance(again.report, CompleteReport)
    assert again.report.reused
    assert set(again.changes.values()) == {Unchanged()}
    assert again.mix_changes == Unchanged()


def test_a_reused_record_holds_inputs_and_no_changes(tmp_path: Path) -> None:
    setup = revision_setup(tmp_path)
    first = settle(setup, revision_graph())
    again = settle(setup, revision_graph())

    assert isinstance(first, CompleteReport)
    assert isinstance(again, CompleteReport)
    assert again.reused
    assert again == dataclasses.replace(first, reused=True)
    stored = json.loads(
        (setup.store.record_path(first.record_key) / "report.json").read_text(encoding="utf-8")
    )
    assert "changes" not in stored["mix"]
    assert "inputs" in stored["mix"]
    assert all("changes" not in node and "inputs" in node for node in stored["nodes"])


def test_the_baseline_survives_a_render(tmp_path: Path) -> None:
    """A render clears `latest`, so the analysis after it still compares with the record the
    analysis before the edit wrote."""
    setup = revision_setup(tmp_path)
    settle(setup, revision_graph())

    setup.render(revision_graph(notes=LATER_NOTE))
    after = setup.analysis(revision_graph(notes=LATER_NOTE))

    assert after.mix_changes == causes(Cause.STEMS)
    assert after.changes["feed"] == causes(Cause.PERFORMANCE)


def test_two_renders_after_one_analysis_compare_with_that_analysis(tmp_path: Path) -> None:
    setup = revision_setup(tmp_path)
    settle(setup, revision_graph())

    first = setup.render(revision_graph(notes=LATER_NOTE))
    second = setup.render(revision_graph(notes=LATER_NOTE))

    assert changes_of(first) == changes_of(second)
    assert changes_of(second)["feed"] == causes(Cause.PERFORMANCE)


def record_key_of(report: Report) -> str:
    assert isinstance(report, CompleteReport)
    return report.record_key


WIRE_GAIN_ON_BUS = {
    "feed": Unchanged(),
    "other": Unchanged(),
    "bus": causes(Cause.WIRE_GAIN),
}


def test_reusing_a_record_makes_it_the_baseline_of_every_later_render(tmp_path: Path) -> None:
    setup = revision_setup(tmp_path)
    first = record_key_of(settle(setup, revision_graph()))
    second = record_key_of(settle(setup, revision_graph(notes=LATER_NOTE)))
    assert first != second
    for age, key in enumerate((first, second)):
        os.utime(setup.store.record_path(key), (1_000_000_000 + age, 1_000_000_000 + age))

    assert record_key_of(settle(setup, revision_graph())) == first
    assert setup.store.latest_key() == first
    one = setup.render(revision_graph(wire_gain=-6.0))
    two = setup.render(revision_graph(wire_gain=-6.0))

    assert changes_of(one) == WIRE_GAIN_ON_BUS
    assert changes_of(two) == WIRE_GAIN_ON_BUS
    assert setup.store.newest_record_key() == first
    assert setup.store.prune_records(1) == [second]
    assert setup.store.record_keys() == (first,)


def test_a_latest_naming_a_missing_record_falls_back_to_the_newest_existing_one(
    tmp_path: Path,
) -> None:
    setup = revision_setup(tmp_path)
    first = record_key_of(settle(setup, revision_graph()))
    second = record_key_of(settle(setup, revision_graph(notes=LATER_NOTE)))
    os.utime(setup.store.record_path(first), (1_000_000_000, 1_000_000_000))
    shutil.rmtree(setup.store.record_path(second))
    assert setup.store.latest_key() == second

    results = setup.render(revision_graph(wire_gain=-6.0))

    assert changes_of(results) == WIRE_GAIN_ON_BUS


def test_a_window_change_after_a_render_names_span_and_stems_on_the_mix(tmp_path: Path) -> None:
    setup = revision_setup(tmp_path)
    settle(setup, revision_graph(window=Window(0, 2)))

    setup.render(revision_graph(window=Window(0, 3)))
    after = setup.analysis(revision_graph(window=Window(0, 3)))

    assert after.mix_changes == causes(Cause.SPAN, Cause.STEMS)


def test_a_wire_gain_edit_gives_the_mix_stems(tmp_path: Path) -> None:
    setup = revision_setup(tmp_path)
    settle(setup, revision_graph())

    setup.render(revision_graph(wire_gain=-6.0))
    after = setup.analysis(revision_graph(wire_gain=-6.0))

    assert after.mix_changes == causes(Cause.STEMS)
    assert after.changes["bus"] == causes(Cause.WIRE_GAIN)


def test_an_added_node_is_new_and_a_dropped_node_is_removed(tmp_path: Path) -> None:
    setup = revision_setup(tmp_path)
    settle(setup, revision_graph())
    smaller = Graph(120, revision_graph().nodes[:2], ())

    results = setup.render(smaller)

    assert {str(r.node) for r in results if isinstance(r, Removed)} == {"bus"}
    bigger = revision_graph()
    settle(setup, smaller)
    assert changes_of(setup.render(bigger))["bus"] == New()


def test_an_unplanned_node_has_no_changes(tmp_path: Path) -> None:
    setup = revision_setup(tmp_path)
    settle(setup, revision_graph())
    nodes = (*revision_graph().nodes[:1], InstrumentNode("bus", sound="fake:nope", notes=NOTE))
    graph = Graph(120, nodes, ())

    results = changes_of(setup.render(graph))

    assert results["bus"] is None
    assert results["feed"] == Unchanged()


def test_a_baseline_report_of_another_schema_gives_no_baseline(tmp_path: Path) -> None:
    setup = revision_setup(tmp_path)
    settle(setup, revision_graph())
    latest = setup.store.latest()
    assert latest is not None
    (latest / "report.json").write_text('{"status": "complete"}', encoding="utf-8", newline="\n")

    results = setup.render(revision_graph())

    assert set(changes_of(results).values()) == {NoBaseline()}
