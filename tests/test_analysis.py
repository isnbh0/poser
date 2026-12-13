"""Analyzing a song's stems, on fakes."""

import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast, override

import numpy as np
import pytest
from fakes import (
    FAKE_LEVELS,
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
from helpers import mix_key_of

from poser.adapters.measuring import StandardMeasurer
from poser.core.analysis import (
    Analysis,
    AnalysisTools,
    analysis_definition,
    analyze_song,
    measure,
    report_json,
    windowed,
)
from poser.core.audio import (
    SAMPLE_RATE,
    Audio,
    measure_peak_dbfs,
    write_raw_audio,
)
from poser.core.automation import Lane, Point
from poser.core.graph import DelayNode, EffectNode, Graph, InstrumentNode, Wire
from poser.core.loading import LoadedSong
from poser.core.meter import Meter, MeterSpan
from poser.core.regions import Region, Regions
from poser.core.timeline import Beats, Markers, Seconds, Window

if TYPE_CHECKING:
    from poser.core.jsonvalue import JsonValue
from poser.core.names import Identifier, NodeName, SongId, TrackName
from poser.core.planning import Unplanned, plan, resolve_all
from poser.core.ports import (
    Effect,
    Instrument,
    Mixer,
    MixInput,
    SoundFailure,
)
from poser.core.rendering import Rendered, render_song
from poser.core.report import (
    BANDS,
    LEVEL_FLOOR_DBFS,
    AnalyzedNode,
    CompleteReport,
    Defect,
    GainLane,
    IncompleteReport,
    Levels,
    LevelSpan,
    MeasuredNode,
    Report,
    UnplannedNode,
    UnrenderedNode,
    gain_record,
    level_spans,
    report_failed,
    report_from_data,
    report_to_data,
    span_dbfs,
)
from poser.core.song import Note, Song, Track
from poser.core.statuses import (
    SkipStatus,
    SoundFailureStatus,
    StemStatus,
    UnrenderedStatus,
)

SONG_ID = SongId("songs/demo.yaml")
LEAD = TrackName("lead")
BASS = TrackName("bass")
BAR = (Note(at=0, pitch=60, length=4, velocity=100),)


def make_song(
    lead: str = "fake", bass: str = "fake:pad", *, gain: float = 0.0, pitch: int = 60
) -> Song:
    bass_note = (Note(at=0, pitch=pitch, length=4, velocity=100),)
    return Song(
        bpm=120,
        tracks=(Track("lead", lead, BAR, gain=gain), Track("bass", bass, bass_note)),
    )


def make_instrument(
    pad_identity: str = "pad", *, lead: float = 0.5, pad: float = 0.2
) -> FakeInstrument:
    """The instrument of make_song: the lead plays the default sound, the bass the pad."""
    return FakeInstrument(
        "fake", {None: FakeSound(amplitude=lead), "pad": FakeSound("a pad", pad_identity, pad)}
    )


class Setup:
    """Fakes for every port the analysis uses, with the song's stems rendered."""

    def __init__(
        self,
        tmp_path: Path,
        mixer: Mixer | None = None,
        visualizer: FakeVisualizer | None = None,
        song: Song | Graph | None = None,
        instrument: FakeInstrument | None = None,
        effects: Sequence[FakeEffect] = (),
    ) -> None:
        self.instrument = instrument or make_instrument()
        self.effects: Mapping[Identifier, Effect] = {each.name: each for each in effects}
        self.renders = FakeRenderStore(tmp_path / "renders")
        self.store: FakeSongStore = self.renders.song(SONG_ID)
        self.audio_files = NpyAudioFiles()
        self.visualizer = visualizer or FakeVisualizer()
        self.tools = AnalysisTools(mixer or FakeMixer(), FakeMeasurer(), self.visualizer)
        results = render_song(
            LoadedSong(song or make_song()),
            self.renders,
            SONG_ID,
            self.instruments,
            self.audio_files,
            effects=self.effects,
            scratch=TempScratch(),
            force=False,
            decoders=(),
            song_dir=Path(),
        )
        assert all(isinstance(result, Rendered) for result in results)

    @property
    def instruments(self) -> dict[Identifier, Instrument]:
        return {self.instrument.name: self.instrument}

    def analyze(self, song: Song | Graph | None = None) -> Report:
        return self.analysis(song).report

    def analysis(self, song: Song | Graph | None = None) -> Analysis:
        return analyze_song(
            LoadedSong(song or make_song()),
            "demo",
            self.renders,
            SONG_ID,
            self.instruments,
            self.audio_files,
            FakeRecordWriter(),
            self.tools,
            effects=self.effects,
            decoders=(),
            song_dir=Path(),
        )

    def analyze_complete(self, song: Song | Graph | None = None) -> CompleteReport:
        report = self.analyze(song)
        assert isinstance(report, CompleteReport), report
        return report

    def record(self, key: str) -> Path:
        return self.store.record_path(key)

    def records(self) -> Path:
        """The song's records directory."""
        return self.store.records()

    def mix_path(self) -> Path:
        """The latest record's mix."""
        latest = self.store.latest()
        assert latest is not None, "no latest record"
        return latest / f"audio/mix{self.audio_files.suffix}"

    def stored_stem(self, song: Song, index: int) -> Path:
        """The stored stem of the song's index'th node."""
        key = node_key_of(song, index, self)
        assert key is not None
        stored = self.store.find(key)
        assert stored is not None
        return stored.stem_path(0)

    def forget(self, song: Song, index: int) -> None:
        """Drop the object holding the song's index'th node, as if it was never rendered."""
        key = node_key_of(song, index, self)
        assert key is not None
        del self.store.state.units[key]


class DefinedMeasurer(FakeMeasurer):
    """The setup's fixed levels, under an analysis definition a test names."""

    def __init__(self, definition: "JsonValue") -> None:
        super().__init__()
        self._definition = definition

    @property
    @override
    def definition(self) -> "JsonValue":
        return self._definition


def tree(directory: Path) -> list[str]:
    return sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*"))


def node_key_of(song: Song | Graph, index: int, setup: Setup) -> str | None:
    """The key the report records for the song's index'th node: its unit's key in the render
    plan, even when the stem itself is missing, or None when the unit cannot be planned."""
    graph = song if isinstance(song, Graph) else song.graph()
    unit, _ = plan(
        graph, resolve_all(graph, setup.instruments, setup.effects, decoders=(), song_dir=Path())
    ).place(graph.nodes[index].name)
    return None if isinstance(unit, Unplanned) else unit.key


# Measuring


def test_measure_takes_peak_clipping_and_spans_from_the_audio_and_levels_from_the_measurer() -> (
    None
):
    song = Song(bpm=120, tracks=(Track("lead", "fake", (Note(0, 60, 8, 100),)),))
    samples = np.zeros((2, song.graph().timeline.frames), dtype=np.float32)
    samples[:, :96000] = 0.5
    samples[:, 96000:192000] = 0.25
    samples[0, 10] = 1.5
    samples[1, 20] = -1.25
    levels = Levels(-9.0, dict.fromkeys(BANDS, -3.0), -2.0)

    graph = song.graph()
    measurements = measure(Audio(samples), graph, FakeMeasurer(levels), level_spans(graph))

    assert measurements.peak_dbfs == measure_peak_dbfs(samples)
    assert measurements.true_peak_dbtp == measure_peak_dbfs(samples)  # The fake's true peak.
    assert measurements.clipped_samples == 2
    bounds = [(0, 96000), (96000, 192000), (192000, 288000)]
    assert measurements.span_dbfs == tuple(span_dbfs(samples, bounds))
    assert measurements.span_dbfs == (-6.02, -12.04, LEVEL_FLOOR_DBFS)
    assert measurements.integrated_lufs == -9.0
    assert measurements.bands_db == levels.bands_db


def test_the_last_level_runs_to_the_window_end_and_includes_the_tail() -> None:
    graph = Song(bpm=120, tracks=(Track("lead", "fake", (Note(0, 60, 10, 100),)),)).graph()
    samples = np.zeros((2, graph.timeline.frames), dtype=np.float32)
    samples[:, graph.timeline.sample(Beats(12)) :] = 0.5

    spans = level_spans(graph)
    measurements = measure(Audio(samples), graph, FakeMeasurer(), spans)

    assert [(span.beat, span.end) for span in spans] == [(0, 4), (4, 8), (8, 12), (12, 14)]
    assert measurements.span_dbfs == (*(LEVEL_FLOOR_DBFS,) * 3, -6.02)


def test_a_metered_song_has_one_level_per_declared_bar(tmp_path: Path) -> None:
    song = Song(
        bpm=120,
        tracks=(Track("lead", "fake", (Note(3, 60, 3, 100),)),),
        meter=Meter((MeterSpan(0, 3),)),
        window=Window(0, 6),
    )
    late = FakeInstrument("fake", {None: FakeSound(quiet_frames=SAMPLE_RATE * 3 // 2)})
    setup = Setup(tmp_path, song=song, instrument=late)

    report = setup.analyze_complete(song)

    assert report.spans == (LevelSpan(0, 3, 1), LevelSpan(3, 6, 2))
    for levels in (report.nodes[0].measurements.span_dbfs, report.mix.measurements.span_dbfs):
        assert levels[0] == LEVEL_FLOOR_DBFS
        assert levels[1] > -40
    data = json.loads(
        setup.record(report.record_key).joinpath("report.json").read_text(encoding="utf-8")
    )
    assert data["spans"] == [{"beat": 0, "end": 3, "number": 1}, {"beat": 3, "end": 6, "number": 2}]


def test_an_incomplete_report_keeps_the_spans(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.forget(make_song(), 0)

    report = setup.analyze()

    assert isinstance(report, IncompleteReport)
    assert report.spans == level_spans(make_song().graph())


def test_analysis_refuses_a_store_whose_stems_the_audio_files_cannot_read(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path)
    wav = FakeRenderStore(tmp_path / "renders", ".wav")

    with setup.store.lock(), pytest.raises(ValueError, match=r"stem suffix \.wav differs"):
        analyze_song(
            LoadedSong(make_song()),
            "demo",
            wav,
            SONG_ID,
            setup.instruments,
            setup.audio_files,
            FakeRecordWriter(),
            setup.tools,
            decoders=(),
            song_dir=Path(),
        )


def test_full_analysis_writes_latest_results_and_a_record(tmp_path: Path) -> None:
    setup = Setup(tmp_path)

    report = setup.analyze_complete()

    assert not report.reused
    assert report.song == "demo"
    assert len(report.nodes) == 2
    assert all(isinstance(node, AnalyzedNode) for node in report.nodes)
    assert not report_failed(report)
    record = setup.record(report.record_key)
    assert setup.store.latest() == record
    assert report.mix.path == "audio/mix.npy"
    images = [node.spectrogram for node in report.nodes] + [report.mix.spectrogram]
    assert images == ["images/node-0.png", "images/node-1.png", "images/mix.png"]
    for relative in (report.mix.path, *images):
        assert not Path(relative).is_absolute()
        assert (record / relative).is_file()
    assert tree(record) == [
        "audio",
        "audio/mix.npy",
        "images",
        "images/mix.png",
        "images/node-0.png",
        "images/node-1.png",
        "report.json",
        "song.json",
    ]
    kept = json.loads((record / "report.json").read_text(encoding="utf-8"))
    assert kept == report_to_data(report)
    assert kept["record_key"] == report.record_key
    assert kept["mix_key"] == report.mix_key
    assert "run" not in kept


def test_mix_is_the_gain_weighted_sum_of_the_stems(tmp_path: Path) -> None:
    setup = Setup(tmp_path)

    report = setup.analyze_complete(make_song(gain=-6.0))

    mix = setup.audio_files.read(setup.mix_path(), make_song().graph().timeline.frames)
    assert np.allclose(mix.samples, 0.5 * 10 ** (-6 / 20) + 0.2)
    lead, bass = report.nodes
    assert lead.gain == -6.0
    assert lead.measurements.peak_dbfs == pytest.approx(20 * np.log10(0.5))
    assert bass.gain == 0.0


def test_stray_stem_does_not_enter_the_mix(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    with setup.store.write_unit("f" * 64) as draft:
        frames = make_song().graph().timeline.frames
        write_raw_audio(draft.stem_path(0), np.full((2, frames), 0.25, dtype=np.float32))
        draft.describe(0, StemStatus.RENDERED, -12.0)

    setup.analyze()

    mix = setup.audio_files.read(setup.mix_path(), make_song().graph().timeline.frames)
    assert np.allclose(mix.samples, 0.7)


def test_report_keys_are_the_keys_of_the_stored_objects(tmp_path: Path) -> None:
    setup = Setup(tmp_path)

    lead, bass = setup.analyze_complete().nodes

    for index, report_node in enumerate((lead, bass)):
        assert report_node.node_key == node_key_of(make_song(), index, setup)
        assert setup.store.find(report_node.node_key) is not None
        assert report_node.sound_key is not None


def spoil(setup: Setup, case: str) -> Song:
    """Spoil the bass stem one way and return the song to analyze."""
    stem = setup.stored_stem(make_song(), 1)
    frames = make_song().graph().timeline.frames
    match case:
        case "missing" | "missing_and_unresolved":
            setup.forget(make_song(), 1)
        case "sound_changed" | "song_and_sound_changed":
            setup.instrument = make_instrument(pad_identity="pad, edited")
        case "wrong_length":
            write_raw_audio(stem, np.full((2, frames - 1), 0.2, dtype=np.float32))
        case "not_finite":
            samples = np.full((2, frames), 0.2, dtype=np.float32)
            samples[:, 1000] = np.nan
            write_raw_audio(stem, samples)
    if case in {"song_changed", "song_and_sound_changed"}:
        return make_song(pitch=62)
    if case == "unknown_instrument":
        return make_song(bass="other")
    if case in {"unresolved", "missing_and_unresolved"}:
        return make_song(bass="fake:gone")
    return make_song()


FRAMES = make_song().graph().timeline.frames


NOT_RENDERED = "render-song has not rendered this node's current inputs"


@pytest.mark.parametrize(
    ("case", "status", "detail"),
    [
        ("missing", UnrenderedStatus.NOT_RENDERED, NOT_RENDERED),
        # A changed input changes the key, so no object holds the node's stem.
        ("song_changed", UnrenderedStatus.NOT_RENDERED, NOT_RENDERED),
        ("song_and_sound_changed", UnrenderedStatus.NOT_RENDERED, NOT_RENDERED),
        ("sound_changed", UnrenderedStatus.NOT_RENDERED, NOT_RENDERED),
        (
            "wrong_length",
            UnrenderedStatus.UNREADABLE_STEM,
            f"{FRAMES - 1} samples, expected {FRAMES}",
        ),
        ("not_finite", UnrenderedStatus.UNREADABLE_STEM, "audio contains NaN or infinity"),
    ],
)
def test_an_unusable_stem_fails_the_run_into_a_swept_draft(
    tmp_path: Path, case: str, status: UnrenderedStatus, detail: str
) -> None:
    setup = Setup(tmp_path)
    song = spoil(setup, case)

    report = setup.analyze(song)

    assert isinstance(report, IncompleteReport)
    lead, bass = report.nodes
    assert isinstance(lead, MeasuredNode)
    assert lead.measurements.peak_dbfs == pytest.approx(20 * np.log10(0.5))
    assert isinstance(bass, UnrenderedNode)
    assert (bass.status, bass.detail) == (status, detail)
    assert bass.node_key == node_key_of(song, 1, setup)
    assert bass.sound_key is not None
    assert (bass.gain, bass.kind, bass.upstream) == (0.0, "instrument_track", ())
    assert report_failed(report)
    assert setup.store.latest() is None
    # Keys address complete artifacts only: the partial report is a draft, swept by the next
    # analysis, named for the record it would have completed, and no key address exists.
    assert not setup.record(report.record_key).exists()
    draft = setup.records() / f".tmp-records-{report.record_key}"
    assert tree(draft) == ["report.json", "song.json"]
    kept = json.loads((draft / "report.json").read_text(encoding="utf-8"))
    assert kept["status"] == "incomplete"
    assert kept["record_key"] == report.record_key
    assert "mix" not in kept
    assert "spectrogram" not in kept["nodes"][0]


def test_a_record_hit_trusts_the_stems_it_was_built_from(tmp_path: Path) -> None:
    """A key hit is validity by construction: the store is trusted, as everywhere else, so stems
    corrupted after their record was written do not reopen the analysis."""
    setup = Setup(tmp_path)
    first = setup.analyze_complete()
    stem = setup.stored_stem(make_song(), 0)
    write_raw_audio(stem, np.full((2, FRAMES - 1), 0.5, dtype=np.float32))

    again = setup.analyze_complete()

    assert again.record_key == first.record_key
    assert again.reused


def test_a_missing_stem_fails_fresh_and_leaves_the_record_it_mismatched(
    tmp_path: Path,
) -> None:
    """A unit gone from the store misses its record's key set, so the run is fresh and
    incomplete; the complete record the key still addresses is untouched and goes back under
    `latest`, since the run published nothing to supersede it."""
    setup = Setup(tmp_path)
    complete = setup.analyze_complete()
    setup.forget(make_song(), 1)

    report = setup.analyze()

    assert isinstance(report, IncompleteReport)
    assert report.record_key == complete.record_key
    assert tree(setup.record(complete.record_key)) == [
        "audio",
        "audio/mix.npy",
        "images",
        "images/mix.png",
        "images/node-0.png",
        "images/node-1.png",
        "report.json",
        "song.json",
    ]
    assert setup.store.latest() == setup.store.record_path(complete.record_key)
    draft = setup.records() / f".tmp-records-{report.record_key}"
    assert (draft / "report.json").is_file()


@pytest.mark.parametrize(
    ("case", "status", "detail"),
    [
        # A node that cannot be planned has no key to look up, so the plan's reason comes first.
        ("missing_and_unresolved", SoundFailureStatus.UNKNOWN_SOUND, "no sound named 'gone'"),
        ("unresolved", SoundFailureStatus.UNKNOWN_SOUND, "no sound named 'gone'"),
        (
            "unknown_instrument",
            SoundFailureStatus.UNKNOWN_SOUND,
            "no instrument 'other' in poser.toml",
        ),
    ],
)
def test_an_unplannable_node_reports_render_songs_status(
    tmp_path: Path, case: str, status: SoundFailureStatus, detail: str
) -> None:
    setup = Setup(tmp_path)
    song = spoil(setup, case)

    report = setup.analyze(song)

    assert isinstance(report, IncompleteReport)
    _, bass = report.nodes
    assert bass == UnplannedNode("bass", "instrument_track", (), 0.0, None, status, detail)
    assert setup.store.latest() is None


def test_a_failed_sound_reports_load_failed_and_its_downstream_upstream_failed(
    tmp_path: Path,
) -> None:
    setup = graph_setup(tmp_path)
    failure = SoundFailure(SoundFailureStatus.LOAD_FAILED, "the preset is corrupt")
    setup.instrument = FakeInstrument(
        "fake",
        {
            None: FakeSound(amplitude=0.5),
            "pad": FakeSound("a pad", "pad", 0.2),
            "broken": FakeSound(sound_failure=failure),
        },
    )

    report = setup.analyze(graph_song(lead="fake:broken"))

    assert isinstance(report, IncompleteReport)
    lead, driven, bass = report.nodes
    assert isinstance(lead, UnplannedNode)
    assert (lead.status, lead.detail) == (SoundFailureStatus.LOAD_FAILED, "the preset is corrupt")
    assert isinstance(driven, UnplannedNode)
    assert (driven.status, driven.detail) == (
        SkipStatus.UPSTREAM_FAILED,
        "upstream 'lead' did not render",
    )
    assert isinstance(bass, MeasuredNode)


def test_a_fractional_pitch_on_a_whole_pitch_instrument_reports_unsupported_pitch(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path)
    song = make_song()
    fractional = (Note(at=0, pitch=60.5, length=4, velocity=100),)
    song = dataclasses.replace(
        song, tracks=(dataclasses.replace(song.tracks[0], notes=fractional), song.tracks[1])
    )

    report = setup.analyze(song)

    assert isinstance(report, IncompleteReport)
    lead, _ = report.nodes
    assert isinstance(lead, UnplannedNode)
    assert lead.status is SkipStatus.UNSUPPORTED_PITCH


def test_records_address_the_song_and_hold_its_text_and_digest(tmp_path: Path) -> None:
    setup = Setup(tmp_path)

    first = setup.analyze()
    changed = setup.analyze(make_song(gain=-3.0))
    setup.forget(make_song(), 1)
    failed = setup.analyze()

    # Each song version addresses its own record, and a failed run addresses one too, but only
    # complete analyses take their key address.
    assert first.record_key != changed.record_key != failed.record_key
    for report in (first, changed, failed):
        song_file = (
            setup.records()
            / (
                report.record_key
                if isinstance(report, CompleteReport)
                else f".tmp-records-{report.record_key}"
            )
            / "song.json"
        )
        assert song_file.is_file()
    assert (
        failed.song_sha256
        == hashlib.sha256(
            (setup.records() / f".tmp-records-{failed.record_key}" / "song.json").read_bytes()
        ).hexdigest()
    )
    assert (
        json.loads((setup.record(changed.record_key) / "song.json").read_text(encoding="utf-8"))[
            "tracks"
        ][0]["gain"]
        == -3
    )


def test_report_nodes_stay_aligned_with_the_graph(tmp_path: Path) -> None:
    setup = Setup(tmp_path)

    report = setup.analyze_complete()

    for report_node, node in zip(report.nodes, make_song().graph().nodes, strict=True):
        assert report_node.name == node.name
        assert report_node.kind == node.kind


# Defects


def test_silent_stem_reports_null_loudness_and_a_silent_defect(tmp_path: Path) -> None:
    song = Song(bpm=120, tracks=(Track("quiet", "fake", BAR),))
    setup = Setup(tmp_path, song=song, instrument=make_instrument(lead=0.0))

    report = setup.analyze_complete(song)

    (node,) = report.nodes
    assert node.measurements.integrated_lufs is None
    assert node.defects == (Defect.SILENT,)
    assert report.mix.defects == (Defect.SILENT,)
    assert report_failed(report)


def test_silent_track_in_an_audible_mix_fails(tmp_path: Path) -> None:
    setup = Setup(tmp_path, instrument=make_instrument(lead=0.25, pad=0.0))

    report = setup.analyze_complete()

    assert [node.defects for node in report.nodes] == [(), (Defect.SILENT,)]
    assert report.mix.defects == ()
    assert report_failed(report)


def test_mix_over_full_scale_is_a_clipping_defect(tmp_path: Path) -> None:
    setup = Setup(tmp_path, instrument=make_instrument(lead=0.6, pad=0.6))

    report = setup.analyze_complete()

    assert [node.defects for node in report.nodes] == [(), ()]
    assert report.mix.defects == (Defect.CLIPPING, Defect.HEADROOM)
    assert report.mix.measurements.clipped_samples == 2 * FRAMES
    assert report_failed(report)


def test_stem_over_full_scale_is_not_a_defect(tmp_path: Path) -> None:
    setup = Setup(tmp_path, instrument=make_instrument(lead=1.2, pad=-0.6))

    report = setup.analyze_complete()

    lead, bass = report.nodes
    assert lead.measurements.clipped_samples == 2 * FRAMES
    assert lead.defects == bass.defects == ()
    assert report.mix.measurements.clipped_samples == 0
    assert report.mix.defects == ()
    assert not report_failed(report)


def test_gain_turns_a_clipping_mix_clean(tmp_path: Path) -> None:
    setup = Setup(tmp_path, instrument=make_instrument(lead=0.6, pad=0.6))
    song = make_song()
    quiet = dataclasses.replace(
        song, tracks=tuple(dataclasses.replace(track, gain=-6.0) for track in song.tracks)
    )

    report = setup.analyze_complete(quiet)

    assert report.mix.defects == ()
    mix = setup.audio_files.read(setup.mix_path(), FRAMES)
    assert np.allclose(mix.samples, 0.6 * 10 ** (-6 / 20) * 2, rtol=1e-6)
    assert not report_failed(report)


# Adapter failures


class ShortMixer(FakeMixer):
    @override
    def mix(self, stems: Sequence[MixInput], frames: int) -> Audio:
        return Audio(super().mix(stems, frames).samples[:, :-1])


def test_mixer_returning_the_wrong_length_raises(tmp_path: Path) -> None:
    setup = Setup(tmp_path, mixer=ShortMixer())

    with pytest.raises(ValueError, match=f"the mixer returned {FRAMES - 1} frames"):
        setup.analyze()

    with setup.store.lock():
        pass


def test_visualizer_error_propagates_and_publishes_no_record(tmp_path: Path) -> None:
    setup = Setup(tmp_path, visualizer=FakeVisualizer(OSError("disk full")))

    with pytest.raises(OSError, match="disk full"):
        setup.analyze()

    with setup.store.lock():
        pass
    assert setup.store.latest() is None
    assert not list((setup.store.directory / "drafts").glob("*"))
    records = setup.records()
    assert not any(records.iterdir()) if records.is_dir() else True
    setup.visualizer.raises = None
    published = setup.analyze_complete()
    assert not published.reused
    assert setup.record(published.record_key).is_dir()
    assert setup.store.latest() == setup.record(published.record_key)


# Graph songs (C17): the record holds the wiring and mode, and digests it as the song text.


def graph_song(*, rewired: bool = False, lead: str = "fake") -> Graph:
    """A lead through one drive, wired by hand, and an untouched bass."""
    lead_node = InstrumentNode("lead", sound=lead, notes=BAR)
    drive = EffectNode("lead.drive", effect="drive", gain=-6.0)
    bass = InstrumentNode("bass", sound="fake:pad", notes=BAR)
    send = Wire("lead", "lead.drive", "audio", gain=-12.0 if rewired else 0.0)
    return Graph(120, (lead_node, drive, bass), (send,))


def graph_setup(tmp_path: Path) -> Setup:
    drive = FakeEffect("drive", identity="drive", amount=1.0)
    return Setup(tmp_path, song=graph_song(), effects=(drive,))


def test_a_graph_song_is_analyzed_and_its_record_holds_the_wiring(tmp_path: Path) -> None:
    setup = graph_setup(tmp_path)

    report = setup.analyze_complete(graph_song())

    assert [node.name for node in report.nodes] == ["lead", "lead.drive", "bass"]
    driven = report.nodes[1]
    assert driven.kind == "effect"
    assert driven.upstream == ("lead",)
    mix = setup.audio_files.read(setup.mix_path(), FRAMES)
    # The mix sums the leaves: the driven lead and the dry bass, each at its own gain.
    assert np.allclose(mix.samples, 0.5 * 10 ** (-6 / 20) + 0.2)

    record = json.loads((setup.record(report.record_key) / "song.json").read_text(encoding="utf-8"))
    assert record["mode"] == "acyclic"
    assert record["wires"] == [
        {"from_name": "lead", "to_name": "lead.drive", "kind": "audio", "gain": 0}
    ]
    assert (
        report.song_sha256
        == hashlib.sha256((setup.record(report.record_key) / "song.json").read_bytes()).hexdigest()
    )


def test_rewiring_changes_the_record_digest_and_reanalysis_keeps_it(tmp_path: Path) -> None:
    setup = graph_setup(tmp_path)
    first = setup.analyze(graph_song())

    rewired = setup.analyze(graph_song(rewired=True))

    assert rewired.song_sha256 != first.song_sha256
    assert rewired.record_key != first.record_key
    assert isinstance(rewired, IncompleteReport)
    draft = setup.records() / f".tmp-records-{rewired.record_key}"
    assert json.loads((draft / "song.json").read_text(encoding="utf-8"))["wires"][0]["gain"] == -12

    again = setup.analyze(graph_song(rewired=True))

    assert again.song_sha256 == rewired.song_sha256
    assert again.record_key == rewired.record_key
    # The next analysis swept the first draft and left its own, under the same name.
    assert (draft / "song.json").is_file()
    assert [
        entry.name for entry in setup.records().iterdir() if entry.name.startswith(".tmp-")
    ] == [f".tmp-records-{rewired.record_key}"]


# Reproduction: analysis is a fold — recompute iff the record key is absent.


def test_an_unchanged_song_reuses_its_record_and_relinks_latest(tmp_path: Path) -> None:
    setup = Setup(tmp_path)

    first = setup.analyze_complete()
    before = tree(setup.records())

    again = setup.analyze_complete()

    assert again.record_key == first.record_key
    assert again.reused
    assert tree(setup.records()) == before, "a reused analysis wrote a record"
    assert setup.store.latest() == setup.record(first.record_key)


def test_a_reused_report_is_byte_identical_to_the_stored_and_fresh_one(
    tmp_path: Path,
) -> None:
    """The stored report is what a fresh analysis wrote, and the reused run hands back exactly
    those bytes."""
    setup = Setup(tmp_path)
    fresh = setup.analyze_complete()
    stored = (setup.record(fresh.record_key) / "report.json").read_text(encoding="utf-8")
    assert stored == report_json(fresh)

    reused = setup.analyze_complete()

    assert report_json(reused) == stored


def test_a_changed_analysis_definition_takes_a_new_record(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    first = setup.analyze_complete()

    definition = dict(cast("dict[str, JsonValue]", setup.tools.measurer.definition), changed=True)
    setup.tools = dataclasses.replace(setup.tools, measurer=DefinedMeasurer(definition))
    changed = setup.analyze_complete()

    assert changed.record_key != first.record_key
    assert changed.mix_key == first.mix_key
    assert not changed.reused


def test_a_damaged_report_heals_and_the_record_is_rewritten(tmp_path: Path) -> None:
    """A stored record whose report cannot be parsed is not a record: the next analysis
    measures again and swaps the damage out, instead of refusing the key forever."""
    setup = Setup(tmp_path)
    first = setup.analyze_complete()
    record = setup.record(first.record_key)
    (record / "report.json").write_text("{ truncated", encoding="utf-8", newline="\n")

    healed = setup.analyze_complete()

    assert healed.record_key == first.record_key
    assert not healed.reused
    assert (record / "report.json").read_text(encoding="utf-8") == report_json(healed)


@pytest.mark.parametrize("field", ["record_key", "song_sha256"])
def test_a_report_that_lied_about_its_identity_heals(tmp_path: Path, field: str) -> None:
    """A stored report whose own bytes name another key, or another song, than the address it
    sits at is damaged, not a different analysis: the next analysis re-measures and replaces
    it."""
    setup = Setup(tmp_path)
    first = setup.analyze_complete()
    record = setup.record(first.record_key)
    damaged = json.loads((record / "report.json").read_text(encoding="utf-8"))
    damaged[field] = "d" * 64
    (record / "report.json").write_text(json.dumps(damaged), encoding="utf-8", newline="\n")

    healed = setup.analyze_complete()

    assert healed.record_key == first.record_key
    assert not healed.reused
    assert (record / "report.json").read_text(encoding="utf-8") == report_json(healed)


def test_a_unit_whose_meta_lists_fewer_stems_reports_its_node_unrendered(
    tmp_path: Path,
) -> None:
    """A stored unit whose meta lists fewer stems than its plan's nodes is stale, as the render
    path treats it: its node reports unrendered instead of indexing past the meta."""
    graph = loop_graph()
    setup = Setup(
        tmp_path,
        song=graph,
        effects=[
            FakeEffect("sum", identity="sum", amount=1.0),
            FakeEffect("drive", identity="drive", amount=1.0),
        ],
    )
    key = node_key_of(graph, [node.name for node in graph.nodes].index("loop"), setup)
    assert key is not None
    stored = setup.store.state.units[key]
    assert len(stored) == 3, "the cycle group rendered one unit of three stems"
    setup.store.state.units[key] = stored[:2]

    report = setup.analyze(graph)

    assert isinstance(report, IncompleteReport)
    assert [(node.name, str(node.status)) for node in report.nodes] == [
        ("track", "measured"),
        ("bass", "measured"),
        ("loop", "not_rendered"),
        ("late", "not_rendered"),
        ("loop.drive", "not_rendered"),
        ("out", "measured"),
    ]


def test_a_legacy_numbered_record_is_untouched_and_a_new_one_is_keyed(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    history = setup.store.directory / "history" / "1"
    history.mkdir(parents=True)
    (history / "report.json").write_text("{}", encoding="utf-8", newline="\n")
    (history / "song.json").write_text("{}", encoding="utf-8", newline="\n")

    report = setup.analyze_complete()

    assert tree(history) == ["report.json", "song.json"], "a legacy record changed"
    assert not (setup.store.directory / "history" / "2").exists()
    assert setup.record(report.record_key).is_dir()
    assert setup.store.latest() == setup.record(report.record_key)


# The feedback regime: cycle members' keys come from the group digest, so analysis finds the same
# object rendering published.


def loop_graph() -> Graph:
    """RC5: a track into a sum, through a delay and a drive back into the sum, and a leaf."""
    nodes = (
        InstrumentNode("track", sound="fake", notes=BAR),
        InstrumentNode("bass", sound="fake:pad", notes=BAR),
        EffectNode("loop", effect="sum"),
        DelayNode("late", delay_samples=512),
        EffectNode("loop.drive", effect="drive"),
        EffectNode("out", effect="sum"),
    )
    wires = (
        Wire("track", "loop", "audio"),
        Wire("loop", "late", "audio"),
        Wire("late", "loop.drive", "audio"),
        Wire("loop.drive", "loop", "audio"),
        Wire("loop", "out", "audio"),
    )
    return Graph(120, nodes, wires, "feedback")


def test_a_feedback_graph_analyzes_through_its_group_keys(tmp_path: Path) -> None:
    """The analysis computes each member's key from the group digest, exactly what rendering
    published, so a rendered feedback graph reads as current and the report stays in song order."""
    graph = loop_graph()
    setup = Setup(
        tmp_path,
        song=graph,
        effects=[
            FakeEffect("sum", identity="sum", amount=1.0),
            FakeEffect("drive", identity="drive", amount=1.0),
        ],
    )

    report = setup.analyze_complete(graph)

    nodes = {node.name: node for node in report.nodes}
    assert [node.name for node in report.nodes] == [node.name for node in graph.nodes]
    assert all(isinstance(node, AnalyzedNode) for node in report.nodes)
    assert nodes["late"].kind == "delay"
    assert nodes["late"].upstream == ("loop",)
    assert nodes["loop"].upstream == ("track", "loop.drive")
    # The members render as one unit, so they share its key.
    keys = [nodes[name].node_key for name in ("loop", "late", "loop.drive")]
    assert len(set(keys)) == 1
    assert keys[0] is not None

    render_song(
        LoadedSong(graph),
        setup.renders,
        SONG_ID,
        setup.instruments,
        setup.audio_files,
        effects=setup.effects,
        scratch=TempScratch(),
        force=False,
        decoders=(),
        song_dir=Path(),
    )
    again = setup.analyze_complete(graph)

    assert all(isinstance(node, AnalyzedNode) for node in again.nodes)


# Windows


def windowed_song(window: Window | None, *, at: float = 0) -> Song:
    notes = (Note(at=at, pitch=60, length=2, velocity=100),)
    return Song(bpm=120, tracks=(Track("lead", "fake", notes),), window=window)


def test_the_mix_holds_only_the_window(tmp_path: Path) -> None:
    song = windowed_song(Window(1, 3), at=-1)
    line = song.graph().timeline
    assert (line.window_offset, line.window_frames, line.frames) == (48000, 48000, 96000)
    setup = Setup(tmp_path, song=song)

    report = setup.analyze_complete(song)

    mix = setup.audio_files.read(setup.mix_path(), line.window_frames)
    assert mix.frames == 48000
    assert report.nodes[0].measurements.peak_dbfs == pytest.approx(20 * np.log10(0.5))


def test_the_window_enters_the_mix_key() -> None:
    keys = {NodeName("lead"): "a" * 64}
    wide = mix_key_of(windowed_song(None).graph(), keys)
    cut = mix_key_of(windowed_song(Window(0, 1)).graph(), keys)
    shifted = mix_key_of(windowed_song(Window(1, 2)).graph(), keys)
    assert len({wide, cut, shifted}) == 3


def test_the_mix_opens_on_the_leaf_stem_at_the_window_offset(tmp_path: Path) -> None:
    song = Song(
        bpm=120,
        tracks=(Track("lead", "fake", (Note(at="0.5s", pitch=60, length=2, velocity=100),)),),
        window=Window("1s", "2s"),
        preroll=Seconds(0.75),
    )
    line = song.graph().timeline
    setup = Setup(tmp_path, song=song)

    setup.analyze_complete(song)

    stem = setup.audio_files.read(setup.stored_stem(song, 0), line.frames).samples
    mix = setup.audio_files.read(setup.mix_path(), line.window_frames).samples
    assert (line.window_offset, mix.shape[1]) == (round(0.75 * 48000), line.window_frames)
    assert np.array_equal(
        mix, stem[:, line.window_offset : line.window_offset + line.window_frames]
    )


def test_a_note_cut_at_the_window_end_renders_the_whole_render_span(tmp_path: Path) -> None:
    song = Song(
        bpm=120,
        tracks=(Track("lead", "fake", (Note(at=0, pitch=60, length=4, velocity=100),)),),
        window=Window(0, "1s"),
    )
    line = song.graph().timeline
    setup = Setup(tmp_path, song=song)

    assert setup.audio_files.read(setup.stored_stem(song, 0), line.frames).frames == line.frames


def gated_instrument() -> FakeInstrument:
    """An instrument that sounds only while a note is held."""
    return FakeInstrument("fake", {None: FakeSound(amplitude=0.5, gated=True)})


def test_windowed_takes_the_window_out_of_a_render_span_ramp() -> None:
    song = Song(
        bpm=120,
        tracks=(Track("lead", "fake", (Note(at="0.5s", pitch=60, length=2, velocity=100),)),),
        window=Window("1s", "2s"),
        preroll=Seconds(0.75),
    )
    line = song.graph().timeline
    ramp = np.tile(np.arange(line.frames, dtype=np.float32), (2, 1))

    cut = windowed(Audio(ramp), line)

    assert cut.frames == line.window_frames
    assert np.array_equal(cut.samples, ramp[:, 36000 : 36000 + 48000])
    assert cut.samples[0, 0] == line.window_offset


def test_a_track_sounding_only_in_the_preroll_measures_at_the_floor(tmp_path: Path) -> None:
    song = Song(
        bpm=120,
        tracks=(
            Track("early", "fake", (Note(at=-1, pitch=60, length=1, velocity=100),)),
            Track("late", "fake", (Note(at=0, pitch=60, length=2, velocity=100),)),
        ),
    )
    line = song.graph().timeline
    setup = Setup(tmp_path, song=song, instrument=gated_instrument())
    assert line.window_offset == SAMPLE_RATE // 2

    report = setup.analyze_complete(song)

    early = setup.audio_files.read(setup.stored_stem(song, 0), line.frames).samples
    late = setup.audio_files.read(setup.stored_stem(song, 1), line.frames).samples
    assert np.any(early[:, : line.window_offset] != 0)
    assert not np.any(early[:, line.window_offset :])
    assert set(report.nodes[0].measurements.span_dbfs) == {LEVEL_FLOOR_DBFS}
    assert report.nodes[0].defects == (Defect.SILENT,)
    mix = setup.audio_files.read(setup.mix_path(), line.window_frames).samples
    assert np.array_equal(mix, late[:, line.window_offset :])


def test_a_note_cut_at_the_window_end_sounds_to_the_last_frame_and_one_before_it_stops(
    tmp_path: Path,
) -> None:
    song = Song(
        bpm=120,
        tracks=(
            Track("cut", "fake", (Note(at=0, pitch=60, length=4, velocity=100),)),
            Track("short", "fake", (Note(at=0, pitch=60, length=1, velocity=100),)),
        ),
        window=Window(0, "1s"),
    )
    line = song.graph().timeline
    setup = Setup(tmp_path, song=song, instrument=gated_instrument())

    cut = setup.audio_files.read(setup.stored_stem(song, 0), line.frames).samples
    short = setup.audio_files.read(setup.stored_stem(song, 1), line.frames).samples

    assert line.frames == SAMPLE_RATE
    assert np.all(cut == 0.5)
    assert np.all(short[:, : SAMPLE_RATE // 2] == 0.5)
    assert not np.any(short[:, SAMPLE_RATE // 2 :])


def test_a_window_of_a_tenth_of_a_second_analyzes_without_loudness(tmp_path: Path) -> None:
    song = Song(
        bpm=120,
        tracks=(Track("lead", "fake", (Note(at=0, pitch=60, length="50ms", velocity=100),)),),
        window=Window(0, "0.1s"),
    )
    setup = Setup(tmp_path, song=song)
    setup.tools = dataclasses.replace(setup.tools, measurer=StandardMeasurer())

    report = setup.analyze_complete(song)

    assert report.mix.measurements.integrated_lufs is None
    assert report.nodes[0].measurements.integrated_lufs is None


# Gain lanes on faders

FADE = Lane((Point(0, 0.0, "linear"), Point(2, -9.0)))


def faded_song(gain: Lane | float) -> Song:
    return Song(
        bpm=120,
        tracks=(Track("lead", "fake", BAR, gain=gain), Track("bass", "fake:pad", BAR)),
    )


def test_a_fader_only_edit_changes_the_mix_key_and_no_unit_key(tmp_path: Path) -> None:
    setup = Setup(tmp_path, song=faded_song(0.0))
    keys = {NodeName("lead"): "a" * 64, NodeName("bass"): "b" * 64}

    static = faded_song(0.0)
    lane = faded_song(FADE)
    other = faded_song(Lane((Point(0, 0.0, "linear"), Point(2, -6.0))))

    assert [node_key_of(lane, index, setup) for index in (0, 1)] == [
        node_key_of(static, index, setup) for index in (0, 1)
    ]
    mix_keys = {mix_key_of(song.graph(), keys) for song in (static, lane, other)}
    assert len(mix_keys) == 3


def test_a_report_keeps_a_fader_lane_and_reads_it_back(tmp_path: Path) -> None:
    song = faded_song(Lane((Point(0, 0.0, "linear"), Point("1s", "off"))))
    setup = Setup(tmp_path, song=song)

    report = setup.analyze_complete(song)

    (lead, _bass) = report.nodes
    assert lead.gain == gain_record(song.tracks[0].gain)
    assert isinstance(lead.gain, GainLane)
    data = json.loads(report_json(report))
    assert data["nodes"][0]["gain"] == {
        "lane": [
            {"at": 0, "value": 0.0, "shape": "linear"},
            {"at": "1.0s", "value": "off", "shape": "step"},
        ]
    }
    assert report_to_data(report_from_data(data)) == data


def test_a_fader_lane_scales_the_mix_over_the_window(tmp_path: Path) -> None:
    song = Song(
        bpm=120,
        tracks=(Track("lead", "fake", BAR, gain=Lane((Point(1, 0.0), Point(2, -6.0)))),),
        window=Window(1, 3),
    )
    line = song.graph().timeline
    setup = Setup(tmp_path, song=song)

    setup.analyze_complete(song)

    mix = setup.audio_files.read(setup.mix_path(), line.window_frames).samples
    # The window starts at beat 1 and the lane drops at beat 2, half a window in.
    half = line.window_frames // 2
    assert np.allclose(mix[:, :half], 0.5, atol=1e-6)
    assert np.allclose(mix[:, half:], 0.5 * 10 ** (-6 / 20), atol=1e-6)


def levels_song(
    regions: Regions | None = None, markers: Markers | None = None, *, notes: tuple[Note, ...] = ()
) -> Song:
    held = notes or (Note(at=0, pitch=60, length=4, velocity=100),)
    return Song(
        bpm=120,
        tracks=(Track("lead", "fake", held),),
        window=Window(0, "1s"),
        regions=regions or Regions(),
        markers=markers or Markers(),
    )


def test_a_region_past_the_window_end_is_measured_over_its_part_inside(tmp_path: Path) -> None:
    regions = Regions(
        {
            "parts": [Region("0s", "0.25s", "intro"), Region("0.5s", "3s", "outro")],
            "later": [Region("3s", "4s", "after")],
        }
    )
    song = levels_song(regions)
    setup = Setup(tmp_path, song=song)

    report = setup.analyze_complete(song)

    mix = setup.audio_files.read(setup.mix_path(), 48000).samples
    intro, outro, after = report.mix.region_levels
    assert (outro.layer, outro.start, outro.end, outro.text) == ("parts", "0.5s", "3.0s", "outro")
    assert outro.rms_dbfs == span_dbfs(mix, [(24000, 48000)])[0]
    assert outro.true_peak_dbtp == -6.02
    assert outro.integrated_lufs == FAKE_LEVELS.integrated_lufs
    assert (intro.rms_dbfs, intro.integrated_lufs) == (-6.02, None)  # 250 ms is under 400 ms.
    assert (after.layer, after.rms_dbfs, after.true_peak_dbtp, after.integrated_lufs) == (
        "later",
        None,
        None,
        None,
    )


class RecordingMeasurer(FakeMeasurer):
    """The setup's fixed levels, remembering the spans of each request."""

    def __init__(self) -> None:
        super().__init__()
        self.requested: list[list[tuple[int, int]]] = []

    @override
    def measure(
        self, samples: np.ndarray, sample_rate: int, spans: Sequence[tuple[int, int]]
    ) -> Levels:
        self.requested.append(list(spans))
        return super().measure(samples, sample_rate, spans)


def test_the_measurer_gets_only_the_regions_part_inside_the_window(tmp_path: Path) -> None:
    regions = Regions(
        {
            "parts": [Region("0s", "0.25s", "intro"), Region("0.5s", "3s", "outro")],
            "later": [Region("3s", "4s", "after")],
        }
    )
    song = levels_song(regions)
    setup = Setup(tmp_path, song=song)
    measurer = RecordingMeasurer()
    setup.tools = dataclasses.replace(setup.tools, measurer=measurer)

    report = setup.analyze_complete(song)

    # The mix is measured last. The region past the window end is cut there, and the region
    # wholly outside is not asked for, so it reports null levels.
    assert measurer.requested[-1] == [(0, 12000), (24000, 48000)]
    assert report.mix.region_levels[2].rms_dbfs is None


def test_a_marker_near_the_window_edge_is_measured_to_the_edge(tmp_path: Path) -> None:
    song = levels_song(markers=Markers({"edge": "0.9s", "gone": "5s", "start": "0s"}))
    setup = Setup(tmp_path, song=song)

    report = setup.analyze_complete(song)

    mix = setup.audio_files.read(setup.mix_path(), 48000).samples
    assert [(level.name, level.rms_dbfs) for level in report.mix.marker_levels] == [
        ("edge", span_dbfs(mix, [(31200, 48000)])[0]),
        ("gone", None),
        ("start", span_dbfs(mix, [(0, 12000)])[0]),
    ]


def test_the_mix_reports_region_marker_and_dropout_levels(tmp_path: Path) -> None:
    notes = (
        Note(at="0s", pitch=60, length="0.5s", velocity=100),
        Note(at="0.6s", pitch=60, length="0.4s", velocity=100),
    )
    plain = levels_song(notes=notes)
    gap = Regions({"parts": [Region("0.45s", "0.65s", "rest", deliberate=True)]})
    setup = Setup(tmp_path, song=plain, instrument=gated_instrument())

    candidates = setup.analyze_complete(plain).mix.dropout_candidates
    covered = levels_song(gap, Markers({"hit": "0.6s"}), notes=notes)
    setup = Setup(tmp_path / "again", song=covered, instrument=gated_instrument())
    report = setup.analyze_complete(covered)

    assert [(c.channel, c.start_s, c.end_s, c.start_beat, c.end_beat) for c in candidates] == [
        (0, 0.5, 0.6, 1.0, 1.2),
        (1, 0.5, 0.6, 1.0, 1.2),
    ]
    assert report.mix.dropout_candidates == ()
    assert [level.layer for level in report.mix.region_levels] == ["parts"]
    assert [level.name for level in report.mix.marker_levels] == ["hit"]
    data = json.loads(
        setup.record(report.record_key).joinpath("report.json").read_text(encoding="utf-8")
    )
    assert {"region_levels", "marker_levels", "dropout_candidates"} <= set(data["mix"])
    assert report_from_data(data) == report


def test_the_dropout_and_marker_policies_enter_the_analysis_definition(tmp_path: Path) -> None:
    definition = analysis_definition(Setup(tmp_path).tools)
    assert isinstance(definition, dict)
    assert definition["dropouts"] == {
        "window_s": 0.01,
        "hop_s": 0.001,
        "min_s": 0.05,
        "silence_dbfs": -60.0,
    }
    assert definition["markers"] == {"span_s": 0.25}
