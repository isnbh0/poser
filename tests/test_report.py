"""Tests of the report schema, its JSON form, and the built-in analysis policy."""

import json
from dataclasses import replace

import numpy as np
import pytest

from poser.core.audio import SAMPLE_RATE, SILENCE_DBFS
from poser.core.jsonvalue import JsonValue
from poser.core.meter import Meter, MeterSpan
from poser.core.regions import Region
from poser.core.report import (
    ANALYSIS_STATUSES,
    BANDS,
    LEVEL_FLOOR_DBFS,
    AnalyzedNode,
    CompleteReport,
    Defect,
    DeliberateSpan,
    Dropout,
    IncompleteReport,
    LevelSpan,
    MarkerLevel,
    MeasuredNode,
    Measurements,
    MixReport,
    PlacedRegion,
    QuietRegion,
    RecordReport,
    RegionLevel,
    Report,
    SpanLevels,
    TruncationFinding,
    UnplannedNode,
    UnrenderedNode,
    dropout_candidates,
    level_spans,
    mix_defects,
    quiet_region_from_data,
    quiet_region_to_data,
    record_report,
    region_levels,
    report_failed,
    report_from_data,
    report_to_data,
    silent_defects,
    span_dbfs,
    truncation_text,
)
from poser.core.revisions import Cause
from poser.core.song import Note, Song, Track
from poser.core.statuses import SkipStatus, SoundFailureStatus, UnrenderedStatus
from poser.core.timeline import Window

KEY = "0" * 64
SOUND = "1" * 64
MIX = "2" * 64
RECORD = "3" * 64
SPANS = (LevelSpan(0, 4), LevelSpan(4, 8))
BANDS_DB = dict.fromkeys(BANDS, -30.0)


def measurements(
    peak_dbfs: float = -6.0, clipped_samples: int = 0, true_peak_dbtp: float | None = None
) -> Measurements:
    return Measurements(
        peak_dbfs=peak_dbfs,
        true_peak_dbtp=peak_dbfs if true_peak_dbtp is None else true_peak_dbtp,
        integrated_lufs=-14.0,
        clipped_samples=clipped_samples,
        bands_db=BANDS_DB,
        span_dbfs=(-12.0, -13.0),
    )


MEASUREMENTS_DATA = {
    "peak_dbfs": -6.0,
    "true_peak_dbtp": -6.0,
    "integrated_lufs": -14.0,
    "clipped_samples": 0,
    "bands_db": BANDS_DB,
    "span_dbfs": [-12.0, -13.0],
}


INPUTS = {Cause.SOUND: KEY, Cause.PERFORMANCE: SOUND}
MIX_INPUTS = {Cause.FADER: KEY}
INPUTS_DATA = {"sound": KEY, "performance": SOUND}


def analyzed(**changes: object) -> AnalyzedNode:
    clean = AnalyzedNode(
        "lead",
        "instrument_track",
        (),
        -3.0,
        KEY,
        SOUND,
        measurements(),
        (),
        "images/node-0.png",
        inputs=INPUTS,
    )
    return replace(clean, **changes)


def measured(**changes: object) -> MeasuredNode:
    return replace(
        MeasuredNode(
            "lead",
            "instrument_track",
            (),
            -3.0,
            KEY,
            SOUND,
            measurements(),
            (),
            inputs=INPUTS,
        ),
        **changes,
    )


def unrendered(**changes: object) -> UnrenderedNode:
    clean = UnrenderedNode(
        "pad",
        "instrument_track",
        (),
        0.0,
        KEY,
        SOUND,
        UnrenderedStatus.NOT_RENDERED,
        "not rendered",
        inputs=INPUTS,
    )
    return replace(clean, **changes)


def unplanned(**changes: object) -> UnplannedNode:
    clean = UnplannedNode(
        "echo", "effect", ("lead",), 0.0, None, SoundFailureStatus.UNKNOWN_SOUND, "no recipe"
    )
    return replace(clean, **changes)


def mix(**changes: object) -> MixReport:
    clean = MixReport(
        "audio/mix.wav",
        measurements(),
        "images/mix.png",
        (),
        (),
        (),
        (),
        inputs=MIX_INPUTS,
    )
    return replace(clean, **changes)


def complete(
    nodes: tuple[AnalyzedNode, ...] = (), mix_report: MixReport | None = None
) -> CompleteReport:
    return CompleteReport(
        "song", RECORD, MIX, KEY, SPANS, nodes or (analyzed(),), mix_report or mix()
    )


def incomplete(
    nodes: tuple[MeasuredNode | UnrenderedNode | UnplannedNode, ...] = (),
) -> IncompleteReport:
    return IncompleteReport("song", RECORD, KEY, SPANS, nodes or (measured(), unrendered()))


@pytest.mark.parametrize(
    ("value", "failed"),
    [
        (complete(), False),
        (incomplete(), True),
        (incomplete((unplanned(),)), True),
        (complete((analyzed(defects=(Defect.SILENT,)),)), True),
        (complete(mix_report=mix(defects=(Defect.HEADROOM,))), True),
    ],
    ids=["clean", "incomplete", "unplanned", "node_defect", "mix_defect"],
)
def test_report_failed(value: Report, failed: bool) -> None:
    assert report_failed(value) is failed


def test_a_complete_report_is_json_in_the_documented_shape() -> None:
    value = complete(
        (analyzed(defects=(Defect.SILENT,)),),
        mix(
            defects=(Defect.CLIPPING,),
            region_levels=(RegionLevel("parts", 0, "2.5s", "intro", -20.0, -3.0, None),),
            marker_levels=(MarkerLevel("slam", None),),
            dropout_candidates=(Dropout(1, 1.0, 1.08, 2.0, 2.16),),
        ),
    )

    data = report_to_data(value)

    assert data == {
        "status": "complete",
        "song": "song",
        "record_key": RECORD,
        "mix_key": MIX,
        "song_sha256": KEY,
        "spans": [{"beat": 0, "end": 4}, {"beat": 4, "end": 8}],
        "nodes": [
            {
                "name": "lead",
                "kind": "instrument_track",
                "upstream": [],
                "gain": -3.0,
                "status": "analyzed",
                "node_key": KEY,
                "sound_key": SOUND,
                "measurements": MEASUREMENTS_DATA,
                "defects": ["silent"],
                "spectrogram": "images/node-0.png",
                "inputs": INPUTS_DATA,
            }
        ],
        "mix": {
            "path": "audio/mix.wav",
            "measurements": MEASUREMENTS_DATA,
            "spectrogram": "images/mix.png",
            "defects": ["clipping"],
            "inputs": {"fader": KEY},
            "region_levels": [
                {
                    "layer": "parts",
                    "start": 0,
                    "end": "2.5s",
                    "text": "intro",
                    "rms_dbfs": -20.0,
                    "true_peak_dbtp": -3.0,
                    "integrated_lufs": None,
                }
            ],
            "marker_levels": [{"name": "slam", "rms_dbfs": None}],
            "dropout_candidates": [
                {
                    "channel": 1,
                    "start_s": 1.0,
                    "end_s": 1.08,
                    "start_beat": 2.0,
                    "end_beat": 2.16,
                }
            ],
        },
        "truncations": [],
    }
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    assert report_from_data(data) == value


def test_an_incomplete_report_is_json_with_each_node_type_and_no_mix() -> None:
    value = incomplete(
        (
            measured(),
            unrendered(status=UnrenderedStatus.UNREADABLE_STEM, detail="cannot read"),
            unplanned(),
            unplanned(
                name="tail",
                upstream=("echo",),
                sound_key=SOUND,
                status=SkipStatus.UPSTREAM_FAILED,
                detail="upstream 'echo' did not render",
            ),
        )
    )

    data = report_to_data(value)

    assert data == {
        "status": "incomplete",
        "song": "song",
        "record_key": RECORD,
        "song_sha256": KEY,
        "spans": [{"beat": 0, "end": 4}, {"beat": 4, "end": 8}],
        "nodes": [
            {
                "name": "lead",
                "kind": "instrument_track",
                "upstream": [],
                "gain": -3.0,
                "status": "measured",
                "node_key": KEY,
                "sound_key": SOUND,
                "measurements": MEASUREMENTS_DATA,
                "defects": [],
                "inputs": INPUTS_DATA,
            },
            {
                "name": "pad",
                "kind": "instrument_track",
                "upstream": [],
                "gain": 0.0,
                "status": "unreadable_stem",
                "node_key": KEY,
                "sound_key": SOUND,
                "detail": "cannot read",
                "inputs": INPUTS_DATA,
            },
            {
                "name": "echo",
                "kind": "effect",
                "upstream": ["lead"],
                "gain": 0.0,
                "status": "unknown_sound",
                "sound_key": None,
                "detail": "no recipe",
            },
            {
                "name": "tail",
                "kind": "effect",
                "upstream": ["echo"],
                "gain": 0.0,
                "status": "upstream_failed",
                "sound_key": SOUND,
                "detail": "upstream 'echo' did not render",
            },
        ],
        "truncations": [],
    }


def test_truncation_findings_are_json_and_read_back() -> None:
    finding = TruncationFinding("lead", 57, "43.074s", "44.240s", 22560, 0)
    value = replace(complete(), truncations=(finding,))

    data = report_to_data(value)

    assert isinstance(data, dict)
    assert data["truncations"] == [
        {
            "node": "lead",
            "pitch": 57,
            "at": "43.074s",
            "cut_at": "44.240s",
            "samples_removed": 22560,
            "expressions_removed": 0,
        }
    ]
    assert report_from_data(data) == value
    assert truncation_text(finding) == (
        "lead: shortened the note at pitch 57 at '43.074s' to end at '44.240s', where a later "
        "note of its pitch starts; removed 22560 samples (0.470 s) and 0 expression events"
    )


def test_a_dropped_note_finding_reads_as_dropped() -> None:
    finding = TruncationFinding("lead", 57, 0, 0, 28800, 0)

    assert truncation_text(finding) == (
        "lead: dropped the note at pitch 57 at beat 0, which a later note of its pitch starts "
        "with; removed 28800 samples (0.600 s) and 0 expression events"
    )
    shortened = TruncationFinding("lead", 57, 0, 2, 28800, 0)
    assert truncation_text(shortened).startswith(
        "lead: shortened the note at pitch 57 at beat 0 to end at beat 2, where a later note"
    )


def test_an_incomplete_report_needs_a_node_that_is_not_measured() -> None:
    with pytest.raises(ValueError, match="not measured"):
        IncompleteReport("song", RECORD, KEY, SPANS, (measured(), measured(name="pad")))


def test_an_incomplete_report_refuses_analyzed_nodes() -> None:
    with pytest.raises(ValueError, match="IncompleteReport"):
        IncompleteReport("song", RECORD, KEY, SPANS, (analyzed(), unrendered()))  # ty: ignore[invalid-argument-type]


def test_a_complete_report_refuses_other_nodes() -> None:
    with pytest.raises(ValueError, match=r"CompleteReport\.nodes"):
        CompleteReport("song", RECORD, MIX, KEY, SPANS, (measured(),), mix())  # ty: ignore[invalid-argument-type]


def test_every_node_status_is_listed() -> None:
    assert ANALYSIS_STATUSES == (
        "analyzed",
        "measured",
        "not_rendered",
        "unreadable_stem",
        "unknown_sound",
        "load_failed",
        "unusable_clip",
        "unsupported_pitch",
        "unsupported_expression",
        "upstream_failed",
    )


def test_the_store_reader_names_a_records_keys_and_identity() -> None:
    """The reader the store reads records through: a record report yields the record key it
    names, the song digest it holds, and exactly the unit keys its nodes carry."""
    read = record_report(json.dumps(report_to_data(complete())))
    assert read is not None
    assert read.record_key == RECORD
    assert read.song_sha256 == KEY
    assert read.unit_keys == frozenset({KEY})
    two = complete((analyzed(), analyzed(name="pad", node_key="9" * 64)))
    read = record_report(json.dumps(report_to_data(two)))
    assert read is not None
    assert read.unit_keys == frozenset({KEY, "9" * 64})


def test_the_store_reader_takes_what_a_partial_report_still_names() -> None:
    """A report the schema would refuse can still carry what the store reads: a readable
    record key or song digest survives, nodes that are not a report's yield no keys, and a
    node without a key contributes none -- the store's identity check and GC liveness each
    take what they can read."""
    read = record_report(json.dumps({"record_key": RECORD, "song_sha256": KEY}))
    assert read == RecordReport(RECORD, KEY, None)
    read = record_report(json.dumps({"record_key": RECORD, "nodes": [{"node_key": KEY}]}))
    assert read == RecordReport(RECORD, None, frozenset({KEY}))
    read = record_report(json.dumps({"record_key": RECORD, "nodes": [{"node_key": 5}]}))
    assert read == RecordReport(RECORD, None, frozenset())
    read = record_report(json.dumps({"record_key": RECORD, "nodes": ["junk"]}))
    assert read == RecordReport(RECORD, None, None)


@pytest.mark.parametrize("text", ["", "not json", "123", "[1]", "null", '{"nodes": "junk"}'])
def test_an_unreadable_report_reads_as_damage(text: str) -> None:
    """The damage signal the store treats as pin-everything: the reader answers None for text
    that cannot be a report's JSON object, and no unit keys for nodes that cannot be a
    report's."""
    read = record_report(text)
    assert read is None or read.unit_keys is None


def test_changing_report_data_leaves_the_report_unchanged() -> None:
    value = complete()
    expected = report_to_data(value)
    data = report_to_data(value)
    assert isinstance(data, dict)
    nodes = data["nodes"]
    assert isinstance(nodes, list)
    node_data = nodes[0]
    assert isinstance(node_data, dict)
    values = node_data["measurements"]
    assert isinstance(values, dict)

    part = values["bands_db"]
    assert isinstance(part, dict)
    part.clear()
    part = values["span_dbfs"]
    assert isinstance(part, list)
    part.append(0.0)
    part = node_data["defects"]
    assert isinstance(part, list)
    part.append("silent")
    nodes.clear()

    assert report_to_data(value) == expected
    assert value.nodes[0].measurements.bands_db == BANDS_DB
    assert value.nodes[0].measurements.span_dbfs == (-12.0, -13.0)


def sine(frequency: float, seconds: float, amplitude: float = 1.0) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    tone = (amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    return np.stack([tone, tone])


def test_span_levels_are_the_rms_of_each_span() -> None:
    audio = np.zeros((2, 6 * SAMPLE_RATE), dtype=np.float32)
    audio[:, : 2 * SAMPLE_RATE] = sine(1000.0, 2.0)

    levels = span_dbfs(audio, [(0, 96000), (96000, 192000)])

    assert len(levels) == 2
    assert levels[0] == pytest.approx(-3.01, abs=0.02)
    assert levels[1] == LEVEL_FLOOR_DBFS
    assert all(round(level, 2) == level for level in levels)


def test_span_levels_past_the_audio_are_at_the_floor() -> None:
    audio = np.full((2, SAMPLE_RATE), 0.5, dtype=np.float32)

    levels = span_dbfs(audio, [(0, 48000), (48000, 96000), (96000, 144000)])

    assert levels == [pytest.approx(-6.02, abs=0.01), LEVEL_FLOOR_DBFS, LEVEL_FLOOR_DBFS]


@pytest.mark.parametrize(
    ("peak_dbfs", "defects"), [(-90.0, [Defect.SILENT]), (-60.0, []), (0.5, [])]
)
def test_track_is_silent_below_the_silence_threshold(
    peak_dbfs: float, defects: list[Defect]
) -> None:
    assert silent_defects(measurements(peak_dbfs)) == defects


@pytest.mark.parametrize(
    ("peak_dbfs", "clipped_samples", "defects"),
    [
        (-1.5, 0, []),
        (-0.5, 0, [Defect.HEADROOM]),
        (1.0, 96000, [Defect.CLIPPING, Defect.HEADROOM]),
        (-90.0, 0, [Defect.SILENT]),
    ],
)
def test_mix_defects_follow_the_ceiling_and_full_scale(
    peak_dbfs: float, clipped_samples: int, defects: list[Defect]
) -> None:
    assert mix_defects(measurements(peak_dbfs, clipped_samples)) == defects


@pytest.mark.parametrize(
    ("true_peak_dbtp", "defects"), [(-1.0, []), (-0.9, [Defect.HEADROOM]), (-1.5, [])]
)
def test_headroom_follows_true_peak_not_sample_peak(
    true_peak_dbtp: float, defects: list[Defect]
) -> None:
    # The sample peak sits well below the ceiling in every case.
    assert mix_defects(measurements(-6.0, 0, true_peak_dbtp)) == defects


@pytest.mark.parametrize(
    "changes",
    [{"song": 1}, {"record_key": ""}, {"mix_key": True}, {"song_sha256": None}, {"reused": "yes"}],
)
def test_a_complete_report_refuses_bad_scalars(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="CompleteReport"):
        replace(complete(), **changes)
    incomplete_changes = {k: v for k, v in changes.items() if k not in {"mix_key", "reused"}}
    if incomplete_changes:
        with pytest.raises(ValueError, match="IncompleteReport"):
            replace(incomplete(), **incomplete_changes)


def ending_at(last_beat: float, *spans: MeterSpan) -> Song:
    """Return a song whose one note ends at `last_beat`, with the given meter."""
    track = Track("lead", "fake", (Note(0, 60, last_beat, 100),))
    return Song(bpm=120, tracks=(track,), meter=Meter(spans), window=Window(0, last_beat))


def bounds(spans: tuple[LevelSpan, ...]) -> list[tuple[float, float, int | None]]:
    return [(span.beat, span.end, span.number) for span in spans]


def test_a_song_without_a_meter_has_unnumbered_spans_of_four_beats() -> None:
    assert bounds(level_spans(ending_at(10).graph())) == [
        (0, 4, None),
        (4, 8, None),
        (8, 10, None),
    ]


def test_a_metered_song_has_one_numbered_span_per_bar() -> None:
    assert bounds(level_spans(ending_at(21, MeterSpan(0, 7)).graph())) == [
        (0, 7, 1),
        (7, 14, 2),
        (14, 21, 3),
    ]


def test_an_unmetered_intro_is_cut_where_the_meter_starts() -> None:
    assert bounds(level_spans(ending_at(15, MeterSpan(6, 3)).graph())) == [
        (0, 4, None),
        (4, 6, None),
        (6, 9, 1),
        (9, 12, 2),
        (12, 15, 3),
    ]


def test_bar_numbers_continue_across_a_meter_change() -> None:
    song = ending_at(14, MeterSpan(0, 4, 8), MeterSpan(8, 3))
    assert bounds(level_spans(song.graph())) == [(0, 4, 1), (4, 8, 2), (8, 11, 3), (11, 14, 4)]


def test_unmetered_spans_count_from_their_own_stretch() -> None:
    song = ending_at(17, MeterSpan(0, 3, 6))
    assert bounds(level_spans(song.graph())) == [
        (0, 3, 1),
        (3, 6, 2),
        (6, 10, None),
        (10, 14, None),
        (14, 17, None),
    ]


@pytest.mark.parametrize("meter", [(), (MeterSpan(0, 4),)])
def test_a_last_beat_on_a_boundary_adds_no_empty_span(meter: tuple[MeterSpan, ...]) -> None:
    spans = level_spans(ending_at(8, *meter).graph())
    assert [(span.beat, span.end) for span in spans] == [(0, 4), (4, 8)]


def test_a_sliver_past_the_last_span_joins_it() -> None:
    assert bounds(level_spans(ending_at(16.0036).graph())) == [
        (0, 4, None),
        (4, 8, None),
        (8, 12, None),
        (12, 16.0036, None),
    ]
    metered = level_spans(ending_at(176.0036, MeterSpan(0, 4)).graph())
    assert len(metered) == 44
    assert bounds(metered)[-1] == (172, 176.0036, 44)


@pytest.mark.parametrize(
    ("beat", "end", "number"),
    [(4, 4, None), (-1, 4, None), (0, float("inf"), None), (0, 4, 0), (0, 4, 1.0), (0, 4, True)],
)
def test_a_level_span_refuses_bad_values(beat: float, end: float, number: object) -> None:
    with pytest.raises(ValueError, match="LevelSpan"):
        LevelSpan(beat, end, number)  # ty: ignore[invalid-argument-type]


def test_a_report_refuses_levels_that_do_not_match_its_spans() -> None:
    short = replace(measurements(), span_dbfs=(-12.0,))
    with pytest.raises(ValueError, match="span_dbfs"):
        complete(nodes=(analyzed(measurements=short),))
    with pytest.raises(ValueError, match="span_dbfs"):
        complete(mix_report=mix(measurements=short))
    with pytest.raises(ValueError, match="span_dbfs"):
        incomplete(nodes=(measured(measurements=short), unrendered()))
    with pytest.raises(ValueError, match="span_dbfs"):
        replace(complete(), spans=(*SPANS, LevelSpan(8, 12)))
    with pytest.raises(ValueError, match=r"CompleteReport\.spans"):
        replace(complete(), spans=((0, 4), (4, 8)))


def test_report_data_gives_spans_with_numbers_only_on_bars() -> None:
    spans = (LevelSpan(0, 4), LevelSpan(4, 7.5, 1))
    data = report_to_data(replace(complete(), spans=spans))
    assert isinstance(data, dict)
    assert list(data)[:5] == ["status", "song", "record_key", "mix_key", "song_sha256"]
    assert data["spans"] == [{"beat": 0, "end": 4}, {"beat": 4, "end": 7.5, "number": 1}]
    text = json.dumps(data)
    assert '"span_dbfs": [-12.0, -13.0]' in text
    assert "bar_dbfs" not in text
    assert "bar_dbfs" not in json.dumps(report_to_data(incomplete()))


def test_a_report_round_trips_through_its_data() -> None:
    """`report_from_data` is the inverse of `report_to_data`: a record's report reads back as
    the report that was written, with `reused` left to the run that reads it."""
    value = complete(
        (analyzed(defects=(Defect.SILENT,)),),
        mix(defects=(Defect.CLIPPING,)),
    )
    assert report_from_data(report_to_data(value)) == value
    spans = (LevelSpan(0, 4), LevelSpan(4, 7.5, 1))
    assert report_from_data(report_to_data(replace(value, spans=spans))) == replace(
        value, spans=spans
    )
    unfinished = incomplete(
        (
            measured(),
            unrendered(status=UnrenderedStatus.UNREADABLE_STEM, detail="cannot read"),
            unplanned(),
            unplanned(
                name="tail",
                upstream=("echo",),
                sound_key=SOUND,
                status=SkipStatus.UPSTREAM_FAILED,
                detail="upstream 'echo' did not render",
            ),
        )
    )
    assert report_from_data(report_to_data(unfinished)) == unfinished
    parsed = report_from_data(report_to_data(value))
    assert isinstance(parsed, CompleteReport)
    assert not parsed.reused


DAMAGES: list[dict[str, JsonValue]] = [
    {"status": "partial"},
    {"song": None},
    {"song_sha256": None},
    {"spans": []},
    {"mix": None},
    {"extra": 1},
]


@pytest.mark.parametrize("damage", DAMAGES, ids=str)
def test_report_from_data_refuses_data_a_report_cannot_hold(damage: dict[str, JsonValue]) -> None:
    data = report_to_data(complete())
    assert isinstance(data, dict)
    data.update(damage)
    with pytest.raises(ValueError, match=r"must|span_dbfs|nodes"):
        report_from_data(data)
    data = report_to_data(incomplete())
    assert isinstance(data, dict)
    rest: dict[str, JsonValue] = {k: v for k, v in damage.items() if k != "mix"}
    data.update(rest)
    if set(damage) != {"mix"}:
        with pytest.raises(ValueError, match=r"must|span_dbfs|nodes"):
            report_from_data(data)


def test_a_report_serializes_reused_out_of_its_bytes() -> None:
    """`reused` describes the run, not the analysis, so it is not part of a record's bytes."""
    value = replace(complete(), reused=True)
    assert report_to_data(value) == report_to_data(complete())
    assert report_from_data(report_to_data(value)) == complete()


def test_level_spans_cover_the_window_and_the_last_is_cut_at_its_end() -> None:
    track = Track("lead", "fake", (Note(0, 60, 10, 100),))
    # The window ends two seconds (four beats at 120 bpm) after the last note.
    assert bounds(level_spans(Song(bpm=120, tracks=(track,)).graph())) == [
        (0, 4, None),
        (4, 8, None),
        (8, 12, None),
        (12, 14, None),
    ]


def test_level_spans_start_at_a_window_that_begins_inside_a_bar() -> None:
    track = Track("lead", "fake", (Note(0, 60, 10, 100),))
    song = Song(bpm=120, tracks=(track,), window=Window(2, 9))
    assert bounds(level_spans(song.graph())) == [(2, 4, None), (4, 8, None), (8, 9, None)]


def ms(milliseconds: int) -> int:
    return milliseconds * SAMPLE_RATE // 1000


def tone(*silences: tuple[int, int], channels: int = 1) -> np.ndarray:
    """Return a second of audio at half scale, silent over each `(start, end)` in milliseconds."""
    samples = np.full((channels, SAMPLE_RATE), 0.5, dtype=np.float32)
    for start, end in silences:
        samples[:, ms(start) : ms(end)] = 0.0
    return samples


def test_silence_outside_every_deliberate_region_is_a_candidate_and_inside_is_not() -> None:
    deliberate = [DeliberateSpan(ms(100), ms(300), "parts", "rest")]
    found = dropout_candidates(tone((100, 300), (500, 580)), SAMPLE_RATE, deliberate)
    assert [(run.channel, run.start, run.end) for run in found.candidates] == [
        (0, ms(500), ms(580))
    ]
    assert [(run.start, run.end, run.layer, run.text) for run in found.deliberate_quiet] == [
        (ms(100), ms(300), "parts", "rest")
    ]


def test_silence_shorter_than_fifty_milliseconds_is_no_candidate() -> None:
    assert dropout_candidates(tone((500, 530)), SAMPLE_RATE, []).candidates == ()


def test_silence_touching_the_start_or_end_is_no_candidate() -> None:
    found = dropout_candidates(tone((0, 100), (900, 1000)), SAMPLE_RATE, [])
    assert found.candidates == ()
    assert found.deliberate_quiet == ()


def test_half_covered_silence_leaves_the_uncovered_half_as_a_candidate() -> None:
    deliberate = [DeliberateSpan(ms(200), ms(260), "parts", "rest")]
    found = dropout_candidates(tone((200, 320)), SAMPLE_RATE, deliberate)
    assert [(run.start, run.end) for run in found.candidates] == [(ms(260), ms(320))]
    assert [(run.start, run.end) for run in found.deliberate_quiet] == [(ms(200), ms(260))]


def test_silence_in_only_the_left_channel_is_a_candidate_on_channel_zero() -> None:
    samples = tone(channels=2)
    samples[0, ms(500) : ms(580)] = 0.0
    found = dropout_candidates(samples, SAMPLE_RATE, [])
    assert [(run.channel, run.start, run.end) for run in found.candidates] == [
        (0, ms(500), ms(580))
    ]


def test_deliberate_regions_of_two_layers_split_a_run_once() -> None:
    deliberate = [
        DeliberateSpan(ms(200), ms(260), "a", "first"),
        DeliberateSpan(ms(240), ms(400), "b", "second"),
    ]
    found = dropout_candidates(tone((200, 500)), SAMPLE_RATE, deliberate)
    assert [(run.start, run.end, run.text) for run in found.deliberate_quiet] == [
        (ms(200), ms(260), "first"),
        (ms(260), ms(400), "second"),
    ]
    assert [(run.start, run.end) for run in found.candidates] == [(ms(400), ms(500))]


def test_dropouts_are_computed_at_the_audio_rate() -> None:
    rate = 44100
    samples = np.full((1, rate), 0.5, dtype=np.float32)
    samples[:, 22050 : 22050 + 3528] = 0.0  # 80 ms
    found = dropout_candidates(samples, rate, [])
    (run,) = found.candidates
    # The 10 ms windows start every 1 ms (44 samples at 44.1 kHz).
    assert 22050 <= run.start < 22050 + 44
    assert 22050 + 3528 - 44 < run.end <= 22050 + 3528


def test_a_deliberate_quiet_piece_round_trips_through_its_data() -> None:
    piece = QuietRegion(0, 1.0, 1.2, 2.0, 2.4, "parts", "rest")
    data = quiet_region_to_data(piece)
    assert data["layer"] == "parts"
    assert quiet_region_from_data(data) == piece


def test_a_quiet_region_is_no_dropout_and_a_finding_must_not_run_backwards() -> None:
    piece = QuietRegion(0, 1.0, 1.2, 2.0, 2.4, "parts", "rest")
    with pytest.raises(ValueError, match="dropout_candidates must hold only Dropout"):
        mix(dropout_candidates=(piece,))
    with pytest.raises(ValueError, match="start_s must not exceed end_s"):
        Dropout(0, 2.0, 1.0, None, None)
    with pytest.raises(ValueError, match="start_beat must not exceed end_beat"):
        QuietRegion(0, 1.0, 2.0, 4.0, 2.0, "parts", "rest")


def test_region_levels_refuse_a_measurer_that_returns_the_wrong_number_of_spans() -> None:
    samples = np.full((2, 1000), 0.5, dtype=np.float32)
    placed = (PlacedRegion("parts", Region(0, 1, "a"), 0, 100),)
    one = SpanLevels(-6.0, None)
    assert len(region_levels(samples, placed, [one])) == 1
    for measured in ([], [one, one]):
        with pytest.raises(ValueError, match="span levels for 1 regions"):
            region_levels(samples, placed, measured)


def test_a_window_just_under_the_silence_threshold_is_silent_and_just_over_is_not() -> None:
    edge = 10 ** (SILENCE_DBFS / 20)  # The RMS of a constant signal is its amplitude.
    under = tone()
    under[:, ms(500) : ms(580)] = edge * 0.99
    assert [
        (run.start, run.end) for run in dropout_candidates(under, SAMPLE_RATE, []).candidates
    ] == [(ms(500), ms(580))]
    over = tone()
    over[:, ms(500) : ms(580)] = edge * 1.01
    assert dropout_candidates(over, SAMPLE_RATE, []).candidates == ()


def test_a_deliberate_region_past_a_run_and_past_the_audio_cuts_the_run_at_its_edges() -> None:
    audio = tone((500, 600))
    after = [DeliberateSpan(ms(560), ms(5000), "parts", "rest")]
    found = dropout_candidates(audio, SAMPLE_RATE, after)
    assert [(run.start, run.end) for run in found.candidates] == [(ms(500), ms(560))]
    assert [(run.start, run.end) for run in found.deliberate_quiet] == [(ms(560), ms(600))]
    around = [DeliberateSpan(ms(100), ms(5000), "parts", "rest")]
    found = dropout_candidates(audio, SAMPLE_RATE, around)
    assert found.candidates == ()
    assert [(run.start, run.end) for run in found.deliberate_quiet] == [(ms(500), ms(600))]


def test_two_runs_separated_by_one_loud_window_are_two_candidates() -> None:
    found = dropout_candidates(tone((300, 380), (390, 470)), SAMPLE_RATE, [])
    assert [(run.start, run.end) for run in found.candidates] == [
        (ms(300), ms(380)),
        (ms(390), ms(470)),
    ]


def split_by_scanning(
    runs: list[tuple[int, int]], spans: list[DeliberateSpan], shortest: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int, str]]]:
    """Subtract every span from every run by testing each span against each run."""
    ordered = sorted(spans, key=lambda span: (span.start, span.end))
    candidates: list[tuple[int, int]] = []
    quiet: list[tuple[int, int, str]] = []
    for run_start, run_end in runs:
        cursor = run_start
        for span in ordered:
            low, high = max(span.start, cursor), min(span.end, run_end)
            if low >= high:
                continue
            if low - cursor >= shortest:
                candidates.append((cursor, low))
            quiet.append((low, high, span.text))
            cursor = high
        if run_end - cursor >= shortest:
            candidates.append((cursor, run_end))
    return candidates, quiet


@pytest.mark.parametrize("seed", range(6))
def test_subtracting_overlapping_and_nested_spans_matches_scanning_every_span(seed: int) -> None:
    rng = np.random.default_rng(seed)
    silences = [
        (100 + 170 * index, 100 + 170 * index + int(rng.integers(60, 150))) for index in range(5)
    ]
    audio = tone(*silences)
    starts = rng.integers(50, 950, size=14)
    lengths = rng.integers(1, 400, size=14)
    spans = [
        DeliberateSpan(ms(int(start)), ms(int(start + length)), "parts", f"s{index}")
        for index, (start, length) in enumerate(zip(starts, lengths, strict=True))
    ]
    spans.append(DeliberateSpan(ms(300), ms(700), "parts", "nested"))
    spans.append(DeliberateSpan(ms(400), ms(450), "parts", "inside"))
    unsplit = dropout_candidates(audio, SAMPLE_RATE, [])
    runs = [(run.start, run.end) for run in unsplit.candidates]
    want_candidates, want_quiet = split_by_scanning(runs, spans, round(0.05 * SAMPLE_RATE))
    found = dropout_candidates(audio, SAMPLE_RATE, spans)
    assert [(run.start, run.end) for run in found.candidates] == want_candidates
    assert [(run.start, run.end, run.text) for run in found.deliberate_quiet] == want_quiet
