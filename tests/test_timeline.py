"""The timeline: the one place a song position becomes seconds or a sample."""

import math
import random

import pytest
from lanes import Change, lanes

from poser.core import audio, timeline
from poser.core.cache import TrackInput, unit_key
from poser.core.errors import SongError
from poser.core.graph import Graph, GraphError, InstrumentNode
from poser.core.jsonvalue import JsonValue
from poser.core.performance import perform, performance_to_data
from poser.core.song import Note, Song, Track
from poser.core.timeline import (
    MAX_SONG_S,
    NO_MARKERS,
    TAIL_S,
    Beats,
    Extent,
    FromMarker,
    Markers,
    Position,
    Seconds,
    Timeline,
    Window,
    abs_sample,
    compare_positions,
    parse_duration,
    parse_position,
    position_to_data,
    seconds_at,
    shift,
    timeline_problems,
)

SAMPLE_RATE = timeline.SAMPLE_RATE


ONE_BEAT = Beats(1)


def note_extent(at: Position, length: Beats | Seconds = ONE_BEAT) -> Extent:
    return Extent("note", at, length)


def test_the_sample_rate_matches_the_audio_modules() -> None:
    assert timeline.SAMPLE_RATE == audio.SAMPLE_RATE


# Parsing positions


@pytest.mark.parametrize(
    ("value", "position"),
    [
        (0, Beats(0)),
        (2.5, Beats(2.5)),
        (-1.5, Beats(-1.5)),
        ("250ms", Seconds(0.25)),
        ("1.5s", Seconds(1.5)),
        ("-170ms", Seconds(-0.17)),
        ("-2s", Seconds(-2)),
        ("slam", FromMarker("slam")),
        ("a1-b_2", FromMarker("a1-b_2")),
        ("slam + 2", FromMarker("slam", Beats(2))),
        ("slam - 0.5", FromMarker("slam", Beats(-0.5))),
        ("slam + 250ms", FromMarker("slam", Seconds(0.25))),
        ("slam - 69ms", FromMarker("slam", Seconds(-0.069))),
        ("slam + 1.5s", FromMarker("slam", Seconds(1.5))),
        (Beats(3), Beats(3)),
        (Seconds(1), Seconds(1)),
        (FromMarker("slam", Beats(1)), FromMarker("slam", Beats(1))),
    ],
)
def test_positions_parse(value: object, position: Position) -> None:
    assert parse_position(value, "at") == position


@pytest.mark.parametrize(
    "value",
    [
        "slam -",
        "slam -2",
        "slam- 2",
        "slam  + 2",
        "slam + -2",
        "slam + ",
        "1.5 sec",
        "1.5sec",
        "250 ms",
        "2",
        "-2",
        "",
        " ",
        "10ms ",
        "Slam",
        "1slam",
        "slam + 2 + 3",
        "slam + other",
        None,
        True,
        math.nan,
        math.inf,
        [1],
        b"1",
    ],
)
def test_malformed_positions_are_refused(value: object) -> None:
    with pytest.raises(SongError, match=r"^at: "):
        parse_position(value, "at")


def test_a_marker_cannot_be_named_like_a_duration() -> None:
    assert parse_position("10ms", "at") == Seconds(0.01)
    with pytest.raises(SongError):
        Markers({"10ms": 1})


@pytest.mark.parametrize("value", ["slam", "other + 1", "other", True, None, "1.5 sec"])
def test_a_marker_holds_an_absolute_position(value: object) -> None:
    with pytest.raises(SongError):
        Markers({"slam": value})


def test_markers_hold_beats_or_seconds_in_order() -> None:
    markers = Markers({"b": 4, "a": "1.5s"})
    assert list(markers) == ["b", "a"]
    assert markers["b"] == Beats(4)
    assert markers["a"] == Seconds(1.5)
    assert Markers({}) == NO_MARKERS


@pytest.mark.parametrize(
    ("value", "duration"),
    [(1, Beats(1)), (0.5, Beats(0.5)), ("250ms", Seconds(0.25)), ("2s", Seconds(2))],
)
def test_durations_parse(value: object, duration: Beats | Seconds) -> None:
    assert parse_duration(value, "length") == duration


@pytest.mark.parametrize("value", ["-1s", "-250ms", "slam", "slam + 1", "", "1.5 sec", None])
def test_a_duration_is_unsigned_beats_or_seconds(value: object) -> None:
    with pytest.raises(SongError):
        parse_duration(value, "length")


@pytest.mark.parametrize(
    "position",
    [
        Beats(1.5),
        Beats(-3),
        Seconds(0.25),
        Seconds(-0.17),
        FromMarker("slam"),
        FromMarker("slam", Beats(2)),
        FromMarker("slam", Seconds(-0.069)),
    ],
)
def test_positions_write_and_read_back(position: Position) -> None:
    assert parse_position(position_to_data(position), "at") == position


# Shifting


def test_shift_keeps_the_unit() -> None:
    assert shift(Beats(1), Beats(0.5)) == Beats(1.5)
    assert shift(Seconds(1), Seconds(0.25)) == Seconds(1.25)
    assert shift(FromMarker("slam", Beats(1)), Beats(1)) == FromMarker("slam", Beats(2))
    assert shift(FromMarker("slam", Seconds(1)), Seconds(1)) == FromMarker("slam", Seconds(2))


@pytest.mark.parametrize(
    ("position", "amount", "units"),
    [
        (Beats(1), Seconds(1), ("beats", "seconds")),
        (Seconds(1), Beats(1), ("seconds", "beats")),
        (FromMarker("slam"), Seconds(1), ("beats", "seconds")),
        (FromMarker("slam", Seconds(1)), Beats(1), ("seconds", "beats")),
    ],
)
def test_shift_across_units_names_both(
    position: Position, amount: Beats | Seconds, units: tuple[str, str]
) -> None:
    with pytest.raises(ValueError, match=rf"{units[0]}.*{units[1]}"):
        shift(position, amount)


# The timeline's grid


def test_without_a_window_the_render_runs_from_zero_to_the_last_end_and_the_tail() -> None:
    line = Timeline(120, extents=(note_extent(Beats(0), Beats(8)),))
    assert TAIL_S == 2.0
    assert (line.render_start, line.window_start, line.window_end) == (0, 0, 288000)
    assert line.frames == 288000
    assert (line.window_offset, line.window_frames) == (0, 288000)
    assert line.end_beat == 8


def test_an_empty_timeline_is_the_tail_alone() -> None:
    line = Timeline(120)
    assert (line.frames, line.end_beat) == (2 * SAMPLE_RATE, 0)


def test_a_position_rounds_to_the_nearest_sample() -> None:
    line = Timeline(100, extents=(note_extent(Beats(0)),))
    assert 0.1 + 0.2 != 0.3
    assert line.sample(Beats(0.1 + 0.2)) == line.sample(Beats(0.3))
    assert line.sample(Seconds(1 / 3)) == 16000
    assert line.sample(Seconds(2.5 / SAMPLE_RATE)) == 2


def test_a_sample_never_decreases_with_the_position() -> None:
    rng = random.Random(20261213)
    for _ in range(1000):
        line = Timeline(rng.uniform(1, 400), extents=(note_extent(Beats(0)),))
        first = rng.uniform(0, 1000)
        second = first + rng.uniform(0, 1e-3) * rng.choice([0, 1, 100])
        assert line.sample(Beats(first)) <= line.sample(Beats(second))


def test_seconds_use_the_tempo() -> None:
    line = Timeline(90, extents=(note_extent(Beats(0), Beats(3)),))
    assert seconds_at(90, 3) == pytest.approx(2.0)
    assert line.seconds(Beats(3)) == pytest.approx(2.0)
    assert line.beats(Seconds(2.0)) == pytest.approx(3.0)
    assert line.seconds(Seconds(1.25)) == 1.25


def test_a_marker_resolves_in_either_unit() -> None:
    line = Timeline(120, Markers({"slam": 4, "tick": "250ms"}), extents=(note_extent(Beats(0)),))
    assert line.sample(FromMarker("slam")) == 2 * SAMPLE_RATE
    assert line.sample(FromMarker("slam", Beats(2))) == 3 * SAMPLE_RATE
    assert line.sample(FromMarker("slam", Seconds(-0.5))) == int(1.5 * SAMPLE_RATE)
    assert line.sample(FromMarker("tick", Beats(1))) == 12000 + 24000
    assert line.instant(FromMarker("slam", Beats(1))) == Beats(5)
    assert line.instant(FromMarker("slam", Seconds(1))) == Seconds(3)
    assert line.beats(FromMarker("tick")) == 0.5


def test_a_note_in_seconds_ends_in_seconds() -> None:
    line = Timeline(120, extents=(note_extent(Seconds(1), Seconds(0.5)),))
    assert line.end(Seconds(1), Seconds(0.5)) == Seconds(1.5)
    assert line.end(Beats(1), Beats(2)) == Beats(3)
    assert line.end(Beats(1), Seconds(0.5)) == Seconds(1.0)


def test_the_window_sets_the_delivered_span() -> None:
    line = Timeline(120, window=Window(2, 6), extents=(note_extent(Beats(2), Beats(1)),))
    assert (line.render_start, line.window_start, line.window_end) == (48000, 48000, 144000)
    assert line.frames == 96000
    assert (line.window_offset, line.window_frames) == (0, 96000)
    assert line.sample(Beats(2)) == 0


def test_an_earlier_note_moves_the_render_start_before_the_window() -> None:
    line = Timeline(120, window=Window(2, 6), extents=(note_extent(Beats(0), Beats(1)),))
    assert line.render_start == 0
    assert line.window_offset == 48000
    assert line.window_frames == 96000
    assert line.frames == 144000
    assert line.sample(Beats(2)) == 48000
    assert line.window_bounds(Beats(0), Beats(1)) == (0, 0)
    assert line.window_bounds(Beats(1), Beats(3)) == (0, 24000)
    assert line.window_bounds(Beats(5), Beats(9)) == (72000, 96000)


def test_a_preroll_starts_the_render_before_the_window() -> None:
    line = Timeline(120, window=Window(0, 4), preroll=Seconds(0.5), extents=())
    assert line.render_start == -24000
    assert line.window_offset == 24000
    assert line.frames == 24000 + 4 * 24000
    assert line.sample(Beats(0)) == 24000
    assert line.sample(Seconds(-0.5)) == 0
    beats_preroll = Timeline(120, window=Window(0, 4), preroll=Beats(1))
    assert beats_preroll.render_start == -24000


def test_a_preroll_replaces_the_earliest_event() -> None:
    line = Timeline(
        120,
        window=Window(0, 4),
        preroll=Beats(1),
        extents=(note_extent(Beats(-4), Beats(1)),),
    )
    assert line.render_start == -24000
    assert line.sample(Beats(-4)) < 0


def test_the_window_end_defaults_to_the_tail_after_the_last_end() -> None:
    line = Timeline(120, window=Window(0, 4), extents=())
    assert line.window_end == 4 * 24000
    late = Timeline(120, window=None, extents=(note_extent(Beats(0), Beats(1)),))
    assert late.window_end == 24000 + 2 * SAMPLE_RATE


def test_a_negative_note_start_extends_the_render_before_zero() -> None:
    line = Timeline(120, extents=(note_extent(Beats(-2), Beats(1)),))
    assert line.render_start == -48000
    assert line.window_offset == 48000
    assert line.sample(Beats(-2)) == 0


def test_the_window_is_measured_by_differences_on_one_grid() -> None:
    line = Timeline(
        97, window=Window(Seconds(0.3333333), Seconds(5.1111111)), extents=(note_extent(Beats(0)),)
    )
    assert line.window_offset == line.window_start - line.render_start
    assert line.window_frames == line.window_end - line.window_start
    assert line.frames == line.window_offset + line.window_frames
    assert line.window_start == abs_sample(0.3333333)


def test_end_beat_is_capped_at_the_window_end() -> None:
    line = Timeline(120, window=Window(0, 2), extents=(note_extent(Beats(1), Beats(8)),))
    assert line.end_beat == 2
    long = Timeline(120, window=Window(0, 20), extents=(note_extent(Beats(1), Beats(2)),))
    assert long.end_beat == 3


# The timing laws


def problems_of(
    *,
    bpm: float = 120,
    markers: Markers = NO_MARKERS,
    window: Window | None = None,
    preroll: Beats | Seconds | None = None,
    extents: tuple[Extent, ...] = (),
) -> list[str]:
    return timeline_problems(bpm, markers, window, preroll, extents, "Song")


def test_an_unknown_marker_is_refused_wherever_it_stands() -> None:
    assert any("nope" in p for p in problems_of(extents=(note_extent(FromMarker("nope")),)))
    assert any("nope" in p for p in problems_of(window=Window(0, "nope")))
    assert any("nope" in p for p in problems_of(window=Window("nope", 4)))
    assert not problems_of(markers=Markers({"nope": 1}), window=Window("nope", "nope + 1"))


def test_a_window_must_end_after_it_starts() -> None:
    assert any("window.end" in p for p in problems_of(window=Window(4, 4)))
    assert any("window.end" in p for p in problems_of(window=Window(4, 2)))
    assert any("window.end" in p for p in problems_of(window=Window("2s", "1s")))
    assert not problems_of(window=Window(0, 4))


def test_a_window_needs_at_least_one_sample() -> None:
    assert problems_of(window=Window("0s", f"{0.4 / SAMPLE_RATE:.9f}s"))
    assert not problems_of(window=Window("0s", f"{1.0 / SAMPLE_RATE:.9f}s"))


def test_the_render_span_is_at_most_the_longest_song() -> None:
    assert problems_of(window=Window(0, "3600s")) == []
    long = problems_of(window=Window(0, "3600.5s"))
    assert len(long) == 1
    assert "render span is 3600.500 seconds" in long[0]
    assert "declare a window" in long[0]
    assert problems_of(window=Window(0, "3600s"), preroll=Seconds(1))
    assert MAX_SONG_S == 3600
    assert problems_of(extents=(note_extent(Beats(0), Beats(MAX_SONG_S * 2)),))


def test_a_timeline_builds_only_when_valid() -> None:
    with pytest.raises(ValueError, match=r"window\.end"):
        Timeline(120, window=Window(4, 2))
    with pytest.raises(ValueError, match="bpm"):
        Timeline(0)
    with pytest.raises(ValueError, match="bpm"):
        Timeline(math.nan)


def test_compare_positions_is_none_across_units() -> None:
    assert compare_positions(Beats(1), Beats(2)) == -1
    assert compare_positions(Seconds(2), Seconds(1)) == 1
    assert compare_positions(FromMarker("a", Beats(1)), FromMarker("a", Beats(1))) == 0
    assert compare_positions(Beats(1), Seconds(1)) is None
    assert compare_positions(FromMarker("a"), FromMarker("b")) is None


def song_with(*notes: Note, **fields: object) -> Song:
    return Song(120, (Track("lead", "fake", notes),), **fields)  # ty: ignore[invalid-argument-type]


def test_a_note_before_the_render_start_is_refused() -> None:
    with pytest.raises(SongError, match=r"notes\[0\]\.at: starts before the render start"):
        song_with(
            Note(at=-3, pitch=60, length=1, velocity=90),
            window=Window(0, 4),
            preroll=Beats(1),
        )


def test_a_note_at_or_after_the_window_end_is_refused() -> None:
    with pytest.raises(SongError, match=r"notes\[0\]\.at: starts at or after the window's end"):
        song_with(Note(at=4, pitch=60, length=1, velocity=90), window=Window(0, 4))
    song_with(Note(at=3.99, pitch=60, length=1, velocity=90), window=Window(0, 4))


def test_a_note_may_start_before_the_window_and_extend_the_render() -> None:
    song = song_with(Note(at=-1, pitch=60, length=1, velocity=90), window=Window(0, 4))
    assert song.timeline.render_start == -24000


def test_regions_may_not_overlap_and_must_end_after_they_start() -> None:
    from poser.core.regions import Region, Regions

    note = Note(at=0, pitch=60, length=8, velocity=90)
    with pytest.raises(SongError, match="end: must be after start"):
        Region("1s", "1s", "a")
    with pytest.raises(SongError, match="previous region's end"):
        song_with(note, regions=Regions({"parts": [Region(0, 4, "a"), Region(3, 5, "b")]}))
    with pytest.raises(SongError, match="previous region's end"):
        song_with(
            note,
            regions=Regions({"parts": [Region("2s", "3s", "a"), Region("1s", "1.5s", "b")]}),
        )


def test_regions_may_use_markers_and_negative_starts() -> None:
    from poser.core.regions import Region, Regions

    note = Note(at=0, pitch=60, length=8, velocity=90)
    song = song_with(
        note,
        markers=Markers({"slam": 4}),
        regions=Regions({"parts": [Region(-2, "slam", "a"), Region("slam", "slam + 2", "b")]}),
    )
    assert song.timeline.beats(song.regions.layers["parts"][1].end) == 6


# A song's and graph's timeline


def test_a_graph_builds_the_songs_timeline() -> None:
    song = song_with(Note(at=0, pitch=60, length=3, velocity=100))
    graph_line = song.graph().timeline
    assert (graph_line.render_start, graph_line.window_start, graph_line.window_end) == (
        song.timeline.render_start,
        song.timeline.window_start,
        song.timeline.window_end,
    )
    assert song.timeline.end_beat == 3
    assert song.timeline.frames == 3 * 24000 + 2 * SAMPLE_RATE


def test_a_controller_change_counts_as_an_event() -> None:
    song = Song(
        120,
        (
            Track(
                "lead",
                "fake",
                (Note(at=0, pitch=60, length=1, velocity=90),),
                automation=lanes(Change(beat=4, control=1, value=5)),
            ),
        ),
    )
    assert song.timeline.end_beat == 4
    assert song.timeline.frames == 4 * 24000 + 2 * SAMPLE_RATE


GOLDEN_UNIT_KEY = "78eeb6d2f27f22533edbe5ef50b5a37f764b76a6a20ceed92f27be59bce2ba1f"
GOLDEN_PERFORMANCE: JsonValue = {
    "samples": 211200,
    "events": [
        ["cc", 0, 1, 0],
        ["cc", 0, 7, 64],
        ["cc", 3600, 1, 1],
        ["on", 8640, 0, 60, 100],
        ["cc", 10800, 1, 2],
        ["cc", 18000, 1, 3],
        ["cc", 25200, 1, 4],
        ["cc", 32400, 1, 5],
        ["cc", 39600, 1, 6],
        ["on", 43200, 1, 64, 90],
        ["off", 44640, 0],
        ["cc", 46800, 1, 7],
        ["cc", 54000, 1, 8],
        ["off", 57600, 1],
        ["cc", 61200, 1, 9],
        ["cc", 68400, 1, 10],
        ["on", 86400, 2, 67, 80],
        ["off", 115200, 2],
    ],
}


def test_the_timeline_keeps_the_pinned_performance_and_key() -> None:
    """The golden values were computed before positions existed: a fractional-beat note, a linear
    controller ramp, and a note ending exactly on the last beat."""
    song = Song(
        bpm=100,
        tracks=(
            Track(
                "lead",
                "fake",
                (
                    Note(at=0.1 + 0.2, pitch=60, length=1.25, velocity=100),
                    Note(at=1.5, pitch=64, length=0.5, velocity=90),
                    Note(at=3, pitch=67, length=1, velocity=80),
                ),
                automation=lanes(
                    Change(beat=0, control=1, value=0, shape="linear"),
                    Change(beat=2.5, control=1, value=10),
                    Change(beat=4, control=7, value=64),
                ),
            ),
            Track("bass", "fake", (Note(at=0, pitch=40, length=4, velocity=100),)),
        ),
    )
    graph = song.graph()
    performance = perform(graph, graph.instrument_nodes[0])

    assert performance_to_data(performance) == GOLDEN_PERFORMANCE
    assert unit_key(TrackInput("a" * 64, performance)) == GOLDEN_UNIT_KEY


# Worked cases: a window's frame count and offset by hand


@pytest.mark.parametrize(("preroll", "offset"), [(None, 0), (Seconds(0.17), 8160)])
def test_an_88_second_window_is_4_224_000_frames_whatever_the_preroll(
    preroll: Seconds | None, offset: int
) -> None:
    line = Timeline(
        120, window=Window("0s", "88s"), preroll=preroll, extents=(note_extent(Beats(0)),)
    )
    assert line.window_frames == 4_224_000
    assert line.window_offset == offset


def test_a_note_170_ms_early_starts_the_render_there_and_sounds_at_sample_0() -> None:
    song = song_with(Note(at="-170ms", pitch=60, length=1, velocity=90))
    assert song.timeline.render_start == -8160
    graph = song.graph()
    (on, *_) = perform(graph, graph.instrument_nodes[0]).events
    assert on.sample == 0


def test_a_shorter_preroll_leaves_that_note_before_the_render_start() -> None:
    with pytest.raises(SongError, match=r"notes\[0\]\.at: starts before the render start"):
        song_with(
            Note(at="-170ms", pitch=60, length=1, velocity=90),
            window=Window(0, 4),
            preroll=Seconds(0.1),
        )


def test_moving_a_seconds_marker_by_one_second_moves_what_is_tied_to_it_by_48_000() -> None:
    def sample(marker: float) -> int:
        line = Timeline(
            120, Markers({"hit": Seconds(marker)}), extents=(note_extent(FromMarker("hit")),)
        )
        return abs_sample(line.seconds(FromMarker("hit", Seconds(0.069))))

    assert abs(sample(3) - sample(2) - 48_000) <= 1


@pytest.mark.parametrize("bpm", [60, 97, 120.5])
def test_an_all_beats_song_places_every_note_at_its_rounded_sample(bpm: float) -> None:
    beats = [0, 0.25, 1 / 3, 2.5, 7.125]
    notes = tuple(Note(at=beat, pitch=60, length=0.5, velocity=90) for beat in beats)
    song = Song(bpm, (Track("lead", "fake", notes),))
    assert song.timeline.render_start == 0
    for beat in beats:
        assert song.timeline.sample(Beats(beat)) == round(beat * 60 / bpm * SAMPLE_RATE)


def test_samples_is_the_difference_of_absolute_indices_not_a_rounded_length() -> None:
    line = Timeline(120, extents=())
    assert line.samples(Seconds(0.0), Seconds(0.01)) == 480
    # Both ends round to the grid, so adjacent durations tile without drift.
    pieces = [line.samples(Beats(index / 3), Beats(1 / 3)) for index in range(3)]
    assert sum(pieces) == line.samples(Beats(0), Beats(1)) == SAMPLE_RATE // 2


def test_a_clip_extent_may_start_before_the_render_start_but_not_end_before_it() -> None:
    line = Timeline(120, window=Window(0, 4), preroll=Seconds(0.0), extents=())
    straddling = Extent("clip", Seconds(-0.01), Seconds(0.02), clip=True)
    before = Extent("clip", Seconds(-0.02), Seconds(0.01), clip=True)
    after = Extent("clip", Beats(4), ONE_BEAT, clip=True)
    assert timeline.placement_problems(line, [straddling]) == []
    assert len(timeline.placement_problems(line, [before])) == 1
    assert len(timeline.placement_problems(line, [after])) == 1
    note = note_extent(Seconds(-0.01))
    assert len(timeline.placement_problems(line, [note])) == 1


def graph_with(**fields: object) -> Graph:
    node = InstrumentNode("lead", sound="fake", notes=(Note(2, 60, 1, 90),))
    return Graph(120, (node,), **fields)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("preroll", [Seconds(-0.5), Beats(-1)])
def test_a_negative_preroll_is_refused_naming_the_field(preroll: Beats | Seconds) -> None:
    with pytest.raises(SongError, match=r"Song\.preroll: must not be negative"):
        song_with(Note(2, 60, 1, 90), window=Window(2, 4), preroll=preroll)
    with pytest.raises(GraphError, match=r"Graph\.preroll: must not be negative"):
        graph_with(window=Window(2, 4), preroll=preroll)


def test_python_preroll_reads_text_and_numbers_like_a_note_length() -> None:
    song = song_with(Note(2, 60, 1, 90), window=Window(2, 4), preroll="250ms")
    assert song.preroll == Seconds(0.25)
    assert graph_with(window=Window(2, 4), preroll="250ms").preroll == Seconds(0.25)
    assert song_with(Note(2, 60, 1, 90), window=Window(2, 4), preroll=1).preroll == Beats(1)


@pytest.mark.parametrize("preroll", ["-250ms", "soon", True])
def test_python_preroll_text_that_is_not_a_duration_is_refused(preroll: object) -> None:
    with pytest.raises(SongError, match=r"Song\.preroll"):
        song_with(Note(2, 60, 1, 90), window=Window(2, 4), preroll=preroll)
    with pytest.raises(GraphError, match=r"Graph\.preroll"):
        graph_with(window=Window(2, 4), preroll=preroll)
