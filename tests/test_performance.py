"""Tests of performances: the events a track's instrument plays, in samples."""

import json
from collections.abc import Callable

import pytest
from lanes import Change, lanes

from poser.core.audio import SAMPLE_RATE
from poser.core.performance import (
    Control,
    Event,
    Expression,
    ExpressionKind,
    ExpressionProblem,
    NoteOff,
    NoteOn,
    Performance,
    Performed,
    PitchProblem,
    PitchSupport,
    Truncation,
    Voices,
    perform,
    perform_for,
    performance_from_data,
    performance_to_data,
)
from poser.core.rules import ExpressionPoint
from poser.core.song import Note, Song, SongError, Track
from poser.core.timeline import TAIL_S, Beats, Markers, Seconds, Window


def make_song(*tracks: Track, bpm: float = 120) -> Song:
    return Song(bpm=bpm, tracks=tracks)


def make_track(name: str = "lead", *notes: Note) -> Track:
    return Track(name, "Serum", notes or (Note(0, 60, 1, 100),))


def cc_track(*changes: Change, notes: tuple[Note, ...] = (Note(0, 60, 1, 100),)) -> Track:
    return Track("lead", "Serum", notes, automation=lanes(*changes))


def performed(track: Track, song: Song | None = None) -> Performance:
    return perform((song or make_song(track)).graph(), track)


def events_of(performance: Performance) -> list[tuple[str, float, int]]:
    """Return each event's kind, its pitch (a note-off's is its voice's) or controller, and its
    sample. Expressions are left out."""
    pitches: dict[int, float] = {}
    fields: list[tuple[str, float, int]] = []
    for event in performance.events:
        match event:
            case NoteOff(sample=sample, voice=voice):
                fields.append(("note_off", pitches[voice], sample))
            case Control(sample=sample, control=control):
                fields.append(("control_change", control, sample))
            case NoteOn(sample=sample, voice=voice, pitch=pitch):
                pitches[voice] = pitch
                fields.append(("note_on", pitch, sample))
            case Expression():
                pass
    return fields


def note_events(track: Track) -> list[tuple[str, float, int]]:
    """Return each note event's kind, pitch, and sample."""
    return [field for field in event_fields(track) if field[0] != "control_change"]


def event_fields(track: Track) -> list[tuple[str, float, int]]:
    """Return each event's kind, its pitch or controller, and its sample."""
    return events_of(performed(track))


def events_for(*changes: Change) -> list[tuple[int, int, int]]:
    """Return a track's controller events as (sample, control, value)."""
    return [
        (event.sample, event.control, event.value)
        for event in performed(cc_track(*changes)).events
        if isinstance(event, Control)
    ]


# Notes


def test_beats_convert_to_samples_at_bpm() -> None:
    assert note_events(make_track("lead", Note(2, 60, 1, 100))) == [
        ("note_on", 60, 48000),
        ("note_off", 60, 72000),
    ]


def test_scaled_beats_and_tempo_preserve_sample_timed_performance() -> None:
    slow = Track(
        "lead",
        "Serum",
        (Note(1, 60, 2, 100),),
        automation=lanes(Change(0, 1, 0), Change(2, 1, 64)),
    )
    fast = Track(
        "lead",
        "Serum",
        (Note(2, 60, 4, 100),),
        automation=lanes(Change(0, 1, 0), Change(4, 1, 64)),
    )

    performance = perform(make_song(slow, bpm=60).graph(), slow)
    assert Control(96000, 1, 64) in performance.events
    assert performance == perform(make_song(fast, bpm=120).graph(), fast)


def test_fixed_beats_follow_song_tempo() -> None:
    track = make_track("lead", Note(1, 60, 2, 100))

    slow = perform(make_song(track, bpm=60).graph(), track)
    fast = perform(make_song(track, bpm=120).graph(), track)

    assert slow.events == (NoteOn(48000, 0, 60, 100), NoteOff(144000, 0))
    assert fast.events == (NoteOn(24000, 0, 60, 100), NoteOff(72000, 0))
    assert slow.samples == int(5 * SAMPLE_RATE)
    assert fast.samples == int(3.5 * SAMPLE_RATE)


def test_note_velocity_reaches_the_event() -> None:
    (on, _) = performed(make_track("lead", Note(0, 60, 1, 37))).events
    assert on == NoteOn(0, 0, 60, 37)


def test_every_track_performs_over_the_song_length_plus_tail() -> None:
    short = make_track("short", Note(0, 60, 1, 100))
    long = make_track("long", Note(6, 40, 2, 100), Note(0, 40, 1, 100))
    song = make_song(short, long)
    expected = int((4.0 + TAIL_S) * SAMPLE_RATE)
    assert perform(song.graph(), short).samples == expected
    assert perform(song.graph(), long).samples == expected


def test_repeated_pitch_ends_before_it_retriggers() -> None:
    track = make_track("lead", Note(1, 60, 1, 100), Note(0, 60, 1, 100))
    assert note_events(track) == [
        ("note_on", 60, 0),
        ("note_off", 60, 24000),
        ("note_on", 60, 24000),
        ("note_off", 60, 48000),
    ]


def test_repeated_pitch_retriggers_despite_float_error_in_beats() -> None:
    assert 0.1 + 0.2 != 0.3
    track = make_track("lead", Note(0.1, 60, 0.2, 100), Note(0.3, 60, 0.1, 100))

    types = [event[0] for event in note_events(track)]

    assert types == ["note_on", "note_off", "note_on", "note_off"]


def test_note_shorter_than_a_sample_still_ends_after_it_starts() -> None:
    on, off = note_events(make_track("lead", Note(0, 60, 1e-9, 100)))

    assert on[0] == "note_on"
    assert off[0] == "note_off"
    assert off[2] > on[2]


def test_perform_ends_a_song_whose_last_event_lands_on_its_last_beat() -> None:
    track = cc_track(Change(0, 1, 0), Change(4, 1, 9))  # The note ends at beat 1.
    song = make_song(track)

    performance = perform(song.graph(), track)

    assert performance.events[-1] == Control(96000, 1, 9)
    assert performance.samples == int((2.0 + TAIL_S) * SAMPLE_RATE)


# Controller changes


def test_linear_change_sends_one_event_per_value_where_the_line_rounds_to_it() -> None:
    rising = events_for(Change(0, 1, 0, "linear"), Change(1, 1, 4))
    falling = events_for(Change(0, 1, 4, "linear"), Change(1, 1, 0))

    assert rising == [(0, 1, 0), (3000, 1, 1), (9000, 1, 2), (15000, 1, 3), (21000, 1, 4)]
    assert falling == [(0, 1, 4), (3000, 1, 3), (9000, 1, 2), (15000, 1, 1), (21000, 1, 0)]


def test_full_ramp_sends_128_events_however_long_it_is() -> None:
    short = events_for(Change(0, 1, 0, "linear"), Change(1, 1, 127))
    long = events_for(Change(0, 1, 0, "linear"), Change(32, 1, 127))

    assert [value for _, _, value in short] == list(range(128))
    assert [value for _, _, value in long] == list(range(128))


def test_linear_change_ramps_to_the_next_change_of_its_own_controller() -> None:
    events = events_for(Change(0, 1, 0, "linear"), Change(0.5, 74, 9), Change(1, 1, 2))

    assert events == [(0, 1, 0), (0, 74, 9), (6000, 1, 1), (18000, 1, 2)]


def test_linear_change_can_ramp_into_another_linear_change() -> None:
    events = events_for(Change(0, 1, 0, "linear"), Change(1, 1, 2, "linear"), Change(2, 1, 0))

    assert events == [(0, 1, 0), (6000, 1, 1), (18000, 1, 2), (30000, 1, 1), (42000, 1, 0)]


def test_linear_first_change_holds_its_start_value_until_its_beat() -> None:
    events = events_for(Change(2, 1, 0, "linear"), Change(3, 1, 2))

    assert events == [(0, 1, 0), (54000, 1, 1), (66000, 1, 2)]


def test_first_change_holds_from_the_start_of_the_song() -> None:
    assert events_for(Change(2, 1, 64)) == [(0, 1, 64)]
    assert events_for(Change(2, 1, 64), Change(3, 1, 0)) == [
        (0, 1, 64),
        (72000, 1, 0),
    ]


def test_last_change_at_a_sample_wins_and_other_controllers_run_in_control_order() -> None:
    assert events_for(Change(0, 1, 10), Change(1e-9, 1, 20)) == [(0, 1, 20)]
    assert events_for(Change(1, 74, 5), Change(1, 1, 6)) == [
        (0, 1, 6),
        (0, 74, 5),
    ]


def test_a_ramp_shorter_than_a_sample_sends_one_event() -> None:
    events = events_for(Change(0, 1, 0, "linear"), Change(1e-9, 1, 127))

    assert events == [(0, 1, 127)]


def test_controller_change_sorts_between_note_off_and_note_on_at_one_sample() -> None:
    notes = (Note(0, 60, 1, 100), Note(1, 62, 1, 100))
    track = cc_track(Change(0, 1, 0), Change(1, 1, 90), notes=notes)

    assert event_fields(track) == [
        ("control_change", 1, 0),
        ("note_on", 60, 0),
        ("note_off", 60, 24000),
        ("control_change", 1, 24000),
        ("note_on", 62, 24000),
        ("note_off", 62, 48000),
    ]


def test_controller_value_reaches_the_event() -> None:
    (change, *_) = performed(cc_track(Change(0, 74, 33))).events
    assert change == Control(0, 74, 33)


def test_performance_uses_a_controller_change_after_the_last_note() -> None:
    late = cc_track(Change(6, 1, 0))
    early = cc_track(Change(0.5, 1, 0))
    assert performed(late).samples == int((3.0 + TAIL_S) * SAMPLE_RATE)
    assert performed(early).samples == int((0.5 + TAIL_S) * SAMPLE_RATE)


# Constructors


@pytest.mark.parametrize(
    "build",
    [
        lambda: NoteOff(-1, 0),
        lambda: NoteOff(0, -1),
        lambda: NoteOff(True, 0),
        lambda: NoteOff(0.0, 0),  # ty: ignore[invalid-argument-type]
        lambda: NoteOn(0, 0, -1, 100),
        lambda: NoteOn(0, 0, 60, 0),
        lambda: NoteOn(0, 0, 60, 128),
        lambda: NoteOn(0, 0, 60, True),
        lambda: NoteOn(0, -1, 60, 100),
        lambda: NoteOn(-1, 0, 60, 100),
        lambda: Expression(-1, 0, ExpressionKind.BEND, 0.0),
        lambda: Expression(0, -1, ExpressionKind.BEND, 0.0),
        lambda: Expression(0, 0, ExpressionKind.PRESSURE, 1.5),
        lambda: Expression(0, 0, ExpressionKind.BEND, 49.0),
        lambda: Expression(0, 0, ExpressionKind.TIMBRE, True),
        lambda: Control(0, 120, 0),
        lambda: Control(0, -1, 0),
        lambda: Control(0, 1, 128),
        lambda: Control(0, 1, -1),
        lambda: Control(-1, 1, 0),
        lambda: Control(0, False, 0),
    ],
)
def test_event_constructor_refuses_values_out_of_range(build: Callable[[], object]) -> None:
    with pytest.raises(ValueError, match=r"must be an integer|must be a number"):
        build()


def test_events_accept_their_bounds() -> None:
    assert NoteOff(0, 127).voice == 127
    assert NoteOn(10**9, 0, 0, 127).velocity == 127
    assert NoteOn(0, 0, 0, 1).velocity == 1
    assert Control(0, 119, 127).control == 119
    assert Expression(0, 0, ExpressionKind.BEND, -48).value == -48.0
    assert Expression(0, 0, ExpressionKind.TIMBRE, 1).value == 1.0


@pytest.mark.parametrize(
    "events",
    [
        (NoteOn(10, 0, 60, 100), NoteOff(5, 0)),
        (NoteOn(0, 0, 60, 100), Control(0, 1, 0)),
        (Control(0, 1, 0), NoteOff(0, 0)),
        (NoteOn(0, 0, 60, 100), Expression(0, 0, ExpressionKind.BEND, 1.0), Control(0, 1, 0)),
        (NoteOn(0, 0, 60, 100), Expression(5, 0, ExpressionKind.BEND, 1.0), NoteOff(5, 0)),
    ],
    ids=[
        "later sample first",
        "note-on before control",
        "control before note-off",
        "expression before control",
        "expression before note-off",
    ],
)
def test_performance_refuses_misordered_events(events: tuple[Event, ...]) -> None:
    with pytest.raises(ValueError, match="out of order"):
        Performance(100, events)


def test_performance_accepts_events_ordered_by_sample_then_kind() -> None:
    events = (
        NoteOn(0, 0, 60, 100),
        NoteOff(1, 0),
        Control(1, 1, 0),
        NoteOn(1, 1, 60, 100),
        Expression(1, 1, ExpressionKind.PRESSURE, 0.5),
        NoteOff(99, 1),
    )
    assert Performance(100, events).events == events
    assert Performance(1, ()).events == ()


def test_performance_accepts_a_voice_without_a_note_off() -> None:
    events = (NoteOn(0, 0, 60, 100), Expression(50, 0, ExpressionKind.TIMBRE, 0.25))
    assert Performance(100, events).events == events


@pytest.mark.parametrize(
    ("events", "message"),
    [
        ((NoteOff(5, 0),), "ends voice 0, which has no note-on"),
        ((NoteOn(0, 0, 60, 100), NoteOff(5, 1)), "ends voice 1, which has no note-on"),
        (
            (NoteOn(0, 0, 60, 100), NoteOff(5, 0), NoteOff(6, 0)),
            "ends voice 0, which already has a note-off",
        ),
        ((NoteOn(0, 0, 60, 100), NoteOn(0, 2, 62, 100)), "starts voice 2, but the next voice is 1"),
        ((NoteOn(0, 1, 60, 100),), "starts voice 1, but the next voice is 0"),
        (
            (Expression(5, 0, ExpressionKind.BEND, 0.0),),
            "names voice 0, which has no note-on",
        ),
        (
            (NoteOn(0, 0, 60, 100), NoteOff(5, 0), Expression(6, 0, ExpressionKind.BEND, 0.0)),
            "names voice 0, which is not sounding",
        ),
        (
            (NoteOn(0, 0, 60, 100), NoteOff(5, 0), Expression(5, 0, ExpressionKind.BEND, 0.0)),
            "names voice 0, which is not sounding",
        ),
    ],
)
def test_performance_refuses_broken_voice_laws(events: tuple[Event, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Performance(100, events)


@pytest.mark.parametrize(
    ("samples", "events", "message"),
    [
        (0, (), "must be an integer"),
        (True, (), "must be an integer"),
        (10.0, (), "must be an integer"),
        (100, [NoteOn(0, 0, 60, 100)], "must be a tuple"),
        (100, ((0, 60),), "must be an event"),
        (100, (NoteOn(100, 0, 60, 100),), "past the 100 samples"),
    ],
)
def test_performance_refuses_broken_rules(samples: int, events: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Performance(samples, events)  # ty: ignore[invalid-argument-type]


# Data


def test_performance_round_trips_through_data_and_json() -> None:
    performance = Performance(
        240000,
        (
            Control(0, 1, 0),
            NoteOn(0, 0, 60, 100),
            NoteOn(100, 1, 64, 90),
            Expression(100, 1, ExpressionKind.BEND, -1.5),
            Expression(200, 0, ExpressionKind.PRESSURE, 0.5),
            Expression(300, 1, ExpressionKind.TIMBRE, 1.0),
            NoteOff(24000, 0),
        ),
    )

    data = performance_to_data(performance)

    assert data == {
        "samples": 240000,
        "events": [
            ["cc", 0, 1, 0],
            ["on", 0, 0, 60, 100],
            ["on", 100, 1, 64, 90],
            ["ex", 100, 1, "bend", -1.5],
            ["ex", 200, 0, "pressure", 0.5],
            ["ex", 300, 1, "timbre", 1.0],
            ["off", 24000, 0],
        ],
    }
    assert performance_from_data(data) == performance
    assert performance_from_data(json.loads(json.dumps(data))) == performance


def test_performed_song_round_trips_through_data() -> None:
    track = cc_track(
        Change(0, 1, 0, "linear"),
        Change(2, 1, 127),
        notes=(Note(0, 60, 1, 100), Note(1.5, 62, 0.5, 90)),
    )
    performance = performed(track)
    assert performance_from_data(performance_to_data(performance)) == performance


@pytest.mark.parametrize(
    "data",
    [
        {"samples": 100, "events": [["up", 0, 0]]},
        {"samples": 100, "events": [["off", 0]]},
        {"samples": 100, "events": [["on", 0, 0, 60]]},
        {"samples": 100, "events": [["cc", 0, 1, 0, 9]]},
        {"samples": 100, "events": [[]]},
        {"samples": 100, "events": ["off"]},
        {"samples": 100, "events": [["on", 0.0, 0, 60, 100]]},
        {"samples": 100, "events": [["on", 0, 0, 60, True]]},
        {"samples": 100, "events": [["on", 0, 0, 60, 100], ["off", 5, True]]},
        {"samples": 100, "events": [], "extra": 1},
        {"samples": 100},
        {"samples": "100", "events": []},
        {"samples": 100, "events": {}},
        {"samples": 100, "events": [["on", 0, 0, 60, 100], ["off", 50, 0], ["off", 10, 0]]},
        {"samples": 100, "events": [["on", 100, 0, 60, 100]]},
        {"samples": 100, "events": [["off", 5, 0]]},
        {"samples": 100, "events": [["on", 0, 0, 60, 100], ["ex", 5, 0, "vibrato", 0.5]]},
        {"samples": 100, "events": [["on", 0, 0, 60, 100], ["ex", 5, 0, "bend"]]},
        {"samples": 100, "events": [["on", 0, 0, 60, 100], ["ex", 5, 0, "pressure", 2.0]]},
        {"samples": 100, "events": [["on", 0, 0, 60, 100], ["ex", 5, 1, "bend", 0.0]]},
        [],
        None,
    ],
    ids=[
        "unknown tag",
        "too short",
        "note-on too short",
        "too long",
        "empty event",
        "event not a list",
        "float field",
        "bool field",
        "bool voice",
        "extra key",
        "missing key",
        "samples not an int",
        "events not a list",
        "misordered",
        "past the end",
        "note-off of an unknown voice",
        "unknown expression kind",
        "expression too short",
        "expression out of range",
        "expression of an unknown voice",
        "not an object",
        "null",
    ],
)
def test_malformed_performance_data_raises_value_error(data: object) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 -- each case has its own message.
        performance_from_data(data)


# Pitch is a number from 0 to 127; whole pitches serialize exactly as before.


def test_note_events_take_a_fractional_pitch_and_store_a_whole_one_as_an_int() -> None:
    assert NoteOn(0, 0, 60.5, 100).pitch == 60.5
    whole = NoteOn(0, 0, 60.0, 100)
    assert type(whole.pitch) is int
    assert whole == NoteOn(0, 0, 60, 100)


@pytest.mark.parametrize("pitch", [-1, 128, float("nan"), True])
def test_note_on_rejects_a_pitch_outside_the_numbers_from_0_to_127(pitch: object) -> None:
    with pytest.raises(ValueError, match="pitch must be a number from 0 to 127"):
        NoteOn(0, 0, pitch, 100)  # ty: ignore[invalid-argument-type]


def test_a_performance_with_fractional_pitches_round_trips() -> None:
    track = make_track("lead", Note(0, 60.5, 1, 100), Note(1, 61.25, 0.5, 90))
    performance = performed(track)

    assert performance_from_data(performance_to_data(performance)) == performance
    assert [pitch for _, pitch, _ in events_of(performance)] == [60.5, 60.5, 61.25, 61.25]


def test_an_integer_performance_serializes_to_the_pinned_literal() -> None:
    """The literal pins how a whole-pitch performance serializes."""
    track = Track(
        "lead",
        "Serum",
        (Note(0, 60, 0.5, 100), Note(0.5, 62, 0.25, 90)),
        automation=lanes(Change(0.25, 1, 10)),
    )

    data = performance_to_data(performed(track))

    assert json.dumps(data) == (
        '{"samples": 114000, "events": [["cc", 0, 1, 10], ["on", 0, 0, 60, 100], '
        '["off", 12000, 0], ["on", 12000, 1, 62, 90], ["off", 18000, 1]]}'
    )


PER_PITCH = Voices.PER_PITCH
PER_NOTE = Voices.PER_NOTE
ALL_KINDS = frozenset(ExpressionKind)
NO_KINDS = frozenset[ExpressionKind]()


def performed_on(track: Track, voices: Voices, song: Song | None = None) -> Performed:
    song = song or make_song(track)
    result = perform_for(song.graph(), track, PitchSupport.CONTINUOUS, voices, ALL_KINDS)
    assert isinstance(result, Performed), result
    return result


def test_perform_for_refuses_a_fraction_unless_support_is_exactly_continuous() -> None:
    quarter = make_track("lead", Note(0, 60.5, 1, 100))
    song = make_song(quarter)
    # A third-party instrument might declare the plain string; only the enum member plays fractions.
    assert isinstance(perform_for(song, quarter, "semitones", PER_NOTE, NO_KINDS), PitchProblem)  # ty: ignore[invalid-argument-type]
    assert isinstance(perform_for(song, quarter, "continuous", PER_NOTE, NO_KINDS), PitchProblem)  # ty: ignore[invalid-argument-type]


def test_perform_for_refuses_a_fraction_only_on_a_semitone_instrument() -> None:
    whole = make_track("lead", Note(0, 60, 1, 100))
    quarter = make_track("lead", Note(2, 64.5, 1, 100), Note(0, 60, 1, 100), Note(1, 60.5, 1, 90))

    problem = perform_for(
        make_song(quarter).graph(), quarter, PitchSupport.SEMITONES, PER_NOTE, NO_KINDS
    )

    assert problem == PitchProblem(
        "plays only whole MIDI pitches; 2 notes are fractional, first at beat 1 with pitch 60.5"
    )
    for track, pitches in [
        (whole, PitchSupport.SEMITONES),
        (whole, PitchSupport.CONTINUOUS),
        (quarter, PitchSupport.CONTINUOUS),
    ]:
        song = make_song(track)
        assert perform_for(song.graph(), track, pitches, PER_NOTE, NO_KINDS) == Performed(
            perform(song.graph(), track), ()
        )


# Voices and same-pitch overlaps

# Pitch 57 at 43.074 s to 44.710 s and 44.240 s to 44.802 s, at 120 bpm.
OVERLAP = make_track(
    "lead",
    Note(at="43.074s", pitch=57, length="1.636s", velocity=100),
    Note(at="44.240s", pitch=57, length="562ms", velocity=100),
)


def test_per_note_gives_each_overlapping_note_its_own_voice_and_end() -> None:
    performed = performed_on(OVERLAP, PER_NOTE)

    assert performed.truncations == ()
    assert performed.performance.events == (
        NoteOn(round(43.074 * SAMPLE_RATE), 0, 57, 100),
        NoteOn(round(44.240 * SAMPLE_RATE), 1, 57, 100),
        NoteOff(round(44.710 * SAMPLE_RATE), 0),
        NoteOff(round(44.802 * SAMPLE_RATE), 1),
    )


def test_per_pitch_ends_the_earlier_note_where_the_later_one_starts() -> None:
    performed = performed_on(OVERLAP, PER_PITCH)

    first_on, second_on = round(43.074 * SAMPLE_RATE), round(44.240 * SAMPLE_RATE)
    first_off, second_off = round(44.710 * SAMPLE_RATE), round(44.802 * SAMPLE_RATE)
    assert performed.performance.events == (
        NoteOn(first_on, 0, 57, 100),
        NoteOff(second_on, 0),
        NoteOn(second_on, 1, 57, 100),
        NoteOff(second_off, 1),
    )
    assert performed.truncations == (
        Truncation(
            pitch=57,
            at=Seconds(43.074),
            cut_at=Seconds(44.240),
            samples_removed=first_off - second_on,
            expressions_removed=0,
        ),
    )


def test_per_pitch_drops_an_earlier_note_that_starts_with_a_later_one() -> None:
    track = make_track("lead", Note(0, 60, 2, 100), Note(0, 60, 1, 90), Note(0, 64, 1, 80))

    performed = performed_on(track, PER_PITCH)

    # The longer note, authored first, has no sound left; the shorter one plays.
    assert performed.performance.events == (
        NoteOn(0, 0, 60, 90),
        NoteOn(0, 1, 64, 80),
        NoteOff(24000, 0),
        NoteOff(24000, 1),
    )
    assert performed.truncations == (
        Truncation(
            pitch=60, at=Beats(0), cut_at=Beats(0), samples_removed=48000, expressions_removed=0
        ),
    )


def test_per_pitch_truncates_a_note_that_sounds_to_the_render_end() -> None:
    track = make_track("lead", Note(0, 60, 99, 100), Note(1, 60, 99, 100))
    song = Song(120, (track,), window=Window(0, 4))

    performed = performed_on(track, PER_PITCH, song)

    assert performed.performance.events == (
        NoteOn(0, 0, 60, 100),
        NoteOff(24000, 0),
        NoteOn(24000, 1, 60, 100),
    )
    assert performed.truncations == (
        Truncation(
            pitch=60,
            at=Beats(0),
            cut_at=Beats(1),
            samples_removed=performed.performance.samples - 24000,
            expressions_removed=0,
        ),
    )


def test_per_pitch_leaves_notes_that_only_touch_and_other_pitches_alone() -> None:
    track = make_track("lead", Note(0, 60, 1, 100), Note(1, 60, 1, 100), Note(0.5, 62, 1, 100))

    performed = performed_on(track, PER_PITCH)

    assert performed.truncations == ()
    assert performed.performance == performed_on(track, PER_NOTE).performance


def test_voices_number_notes_by_start_then_pitch_then_authored_order() -> None:
    track = make_track(
        "lead", Note(1, 60, 1, 100), Note(0, 64, 1, 100), Note(0, 62, 1, 100), Note(0, 62, 2, 99)
    )

    performance = performed_on(track, PER_NOTE).performance

    assert [
        (e.voice, e.pitch, e.velocity) for e in performance.events if isinstance(e, NoteOn)
    ] == [
        (0, 62, 100),
        (1, 62, 99),
        (2, 64, 100),
        (3, 60, 100),
    ]


# Positions: events fall relative to the render start


def test_a_note_in_seconds_plays_at_its_sample() -> None:
    track = make_track("lead", Note(at="250ms", pitch=60, length="500ms", velocity=100))
    assert note_events(track) == [("note_on", 60, 12000), ("note_off", 60, 36000)]


def test_a_note_at_a_marker_plays_at_the_marker() -> None:
    track = make_track("lead", Note(at="slam + 250ms", pitch=60, length=1, velocity=100))
    song = Song(120, (track,), markers=Markers({"slam": 2}))
    performance = performed(track, song)
    assert events_of(performance) == [
        ("note_on", 60, 48000 + 12000),
        ("note_off", 60, 48000 + 12000 + 24000),
    ]


def test_events_are_relative_to_the_render_start() -> None:
    track = make_track("lead", Note(at=-1, pitch=60, length=2, velocity=100))
    song = Song(120, (track,), window=Window(0, 4))
    performance = performed(track, song)
    assert events_of(performance) == [("note_on", 60, 0), ("note_off", 60, 48000)]
    assert performance.samples == 24000 + 4 * 24000


def test_a_preroll_shifts_every_event_later() -> None:
    track = make_track("lead", Note(at=0, pitch=60, length=1, velocity=100))
    song = Song(120, (track,), preroll=Beats(2))
    performance = performed(track, song)
    assert events_of(performance) == [("note_on", 60, 48000), ("note_off", 60, 72000)]


def test_a_note_still_sounding_at_the_render_end_gets_no_note_off() -> None:
    track = make_track("lead", Note(at=1, pitch=60, length=8, velocity=100))
    song = Song(120, (track,), window=Window(0, 2))
    performance = performed(track, song)
    assert performance.samples == 48000
    assert [type(e) for e in performance.events] == [NoteOn]
    assert performance.events[0].sample == 24000


def test_a_note_ending_exactly_at_the_render_end_gets_no_note_off() -> None:
    track = make_track("lead", Note(at=1, pitch=60, length=1, velocity=100))
    song = Song(120, (track,), window=Window(0, 2))
    assert [type(e) for e in performed(track, song).events] == [NoteOn]
    shorter = make_track("lead", Note(at=1, pitch=60, length=0.999, velocity=100))
    assert [type(e) for e in performed(shorter, song).events] == [NoteOn, NoteOff]


def test_controller_events_outside_the_render_are_dropped() -> None:
    track = cc_track(
        Change(beat=0, control=1, value=1),
        Change(beat=1, control=1, value=2),
        Change(beat=5, control=1, value=3),
    )
    song = Song(120, (track,), window=Window(0, 2))
    controls = [
        (e.sample, e.value) for e in performed(track, song).events if isinstance(e, Control)
    ]
    assert controls == [(0, 1), (24000, 2)]


# Note expressions

BEND, PRESSURE, TIMBRE = ExpressionKind.BEND, ExpressionKind.PRESSURE, ExpressionKind.TIMBRE


def expressions_of(performance: Performance, kind: ExpressionKind) -> list[tuple[int, float]]:
    return [
        (event.sample, event.value)
        for event in performance.events
        if isinstance(event, Expression) and event.kind is kind
    ]


def test_a_linear_bend_ramps_in_sixty_fourths_of_a_semitone_at_midpoint_samples() -> None:
    track = make_track(
        "lead",
        Note(
            0,
            60,
            2,
            100,
            expressions={"bend": [ExpressionPoint(0, 0, "linear"), ExpressionPoint(1, 2)]},
        ),
    )

    bends = expressions_of(performed(track), BEND)

    # The first value at the note-on, then 128 steps of 1/64 semitone; the point at beat 1 repeats
    # the last step's value and drops.
    assert len(bends) == 129
    assert bends[0] == (0, 0.0)
    for step in range(1, 129):
        assert bends[step] == (round(24000 * (step - 0.5) / 128), step * 2 / 128)
    assert bends[-1][1] == 2.0


def test_pressure_steps_in_one_hundred_twenty_eighths() -> None:
    track = make_track(
        "lead",
        Note(
            0,
            60,
            2,
            100,
            expressions={"pressure": [ExpressionPoint(0, 0, "linear"), ExpressionPoint(1, 0.5)]},
        ),
    )

    pressures = expressions_of(performed(track), PRESSURE)

    assert len(pressures) == 1 + 64
    assert pressures[-1][1] == 0.5


def test_a_ramp_between_close_values_takes_one_step_at_its_midpoint() -> None:
    track = make_track(
        "lead",
        Note(
            0,
            60,
            2,
            100,
            expressions={"timbre": [ExpressionPoint(0, 0, "linear"), ExpressionPoint(1, 0.001)]},
        ),
    )

    assert expressions_of(performed(track), TIMBRE) == [(0, 0.0), (12000, 0.001)]


def test_the_first_point_holds_from_the_note_on_and_repeats_are_dropped() -> None:
    track = make_track(
        "lead",
        Note(
            1,
            60,
            2,
            100,
            expressions={
                "bend": [ExpressionPoint(0.5, 1), ExpressionPoint(1, 1), ExpressionPoint(1.5, 0)]
            },
        ),
    )

    assert expressions_of(performed(track), BEND) == [(24000, 1.0), (60000, 0.0)]


def test_an_expression_event_follows_its_note_on_and_precedes_nothing_after_the_note_off() -> None:
    track = make_track(
        "lead",
        Note(0, 60, 1, 100, expressions={"bend": [ExpressionPoint(0, 1), ExpressionPoint(0.5, 2)]}),
    )

    events = performed(track).events

    assert events == (
        NoteOn(0, 0, 60, 100),
        Expression(0, 0, BEND, 1.0),
        Expression(12000, 0, BEND, 2.0),
        NoteOff(24000, 0),
    )


def test_an_expression_past_the_performance_end_is_dropped() -> None:
    track = make_track(
        "lead",
        Note(0, 60, 99, 100, expressions={"bend": [ExpressionPoint(0, 1), ExpressionPoint(4, 2)]}),
    )
    song = Song(120, (track,), window=Window(0, 2))

    assert expressions_of(performed(track, song), BEND) == [(0, 1.0)]


def test_a_truncated_notes_later_expression_events_drop_and_count() -> None:
    bends = {"bend": [ExpressionPoint(0, 0), ExpressionPoint(1, 1), ExpressionPoint(3, 2)]}
    track = make_track("lead", Note(0, 60, 4, 100, expressions=bends), Note(2, 60, 1, 100))

    result = performed_on(track, PER_PITCH)

    assert expressions_of(result.performance, BEND) == [(0, 0.0), (24000, 1.0)]
    assert [t.expressions_removed for t in result.truncations] == [1]
    full = performed_on(track, PER_NOTE)
    assert expressions_of(full.performance, BEND) == [(0, 0.0), (24000, 1.0), (72000, 2.0)]


def test_an_expression_event_on_the_cut_sample_drops_and_counts() -> None:
    bends = {"bend": [ExpressionPoint(p, p) for p in range(4)]}
    track = make_track("lead", Note(0, 60, 4, 100, expressions=bends), Note(2, 60, 1, 100))

    result = performed_on(track, PER_PITCH)

    # The point at beat 2 resolves to the later note's start sample, 48000, where the earlier
    # note ends; it and the point at beat 3 are cut.
    assert expressions_of(result.performance, BEND) == [(0, 0.0), (24000, 1.0)]
    assert [t.expressions_removed for t in result.truncations] == [2]


def test_a_linear_expression_interpolates_in_seconds_when_a_position_is_in_seconds() -> None:
    # A ramp of 0.5 semitone is 32 steps of 1/64; the segment is 500 ms, 24000 samples.
    ramp = ExpressionPoint(0, 0, "linear")
    cases = [
        (Note("250ms", 60, 2, 100, expressions={"bend": [ramp, ExpressionPoint(1, 0.5)]}), 12000),
        (Note(0, 60, 2, 100, expressions={"bend": [ramp, ExpressionPoint("500ms", 0.5)]}), 0),
    ]
    for note, start in cases:
        track = make_track("lead", note)

        bends = expressions_of(performed(track), BEND)

        assert len(bends) == 33
        assert bends[0] == (start, 0.0)
        for step in range(1, 33):
            assert bends[step] == (start + 750 * step - 375, step / 64)


def test_a_note_at_a_marker_carries_expressions_from_the_marker() -> None:
    bends = {"bend": [ExpressionPoint(0, 1), ExpressionPoint(0.5, 2)]}
    track = make_track("lead", Note("slam + 250ms", 60, 1, 100, expressions=bends))
    song = Song(120, (track,), markers=Markers({"slam": 2}))

    assert expressions_of(performed(track, song), BEND) == [(60000, 1.0), (72000, 2.0)]


def test_a_ramp_span_that_is_not_exact_in_floats_takes_no_extra_step() -> None:
    # 1.1 - 0.6 is 0.5000000000000001, so 64 * span would round up to 33 steps without rounding.
    bends = {"bend": [ExpressionPoint(0, 0.6, "linear"), ExpressionPoint(1, 1.1)]}
    track = make_track("lead", Note(0, 60, 2, 100, expressions=bends))

    result = expressions_of(performed(track), BEND)

    assert len(result) == 1 + 32
    assert result[-1][1] == 1.1


def test_a_dropped_notes_expression_events_are_counted_not_played() -> None:
    bends = {"bend": [ExpressionPoint(0, 1), ExpressionPoint(1, 2)]}
    track = make_track("lead", Note(0, 60, 2, 100, expressions=bends), Note(0, 60, 1, 90))

    result = performed_on(track, PER_PITCH)

    assert expressions_of(result.performance, BEND) == []
    assert [t.expressions_removed for t in result.truncations] == [2]


def test_an_expression_point_at_the_notes_end_is_a_load_error_naming_the_note() -> None:
    note = Note(1, 60, 1, 100, expressions={"bend": [ExpressionPoint(1, 1)]})

    with pytest.raises(SongError, match=r"notes\[0\]\.expressions\.bend\[0\]\.at.*note at beat 1"):
        make_song(make_track("lead", note))


def test_perform_for_refuses_an_undeclared_expression_kind() -> None:
    note = Note(
        0,
        60,
        1,
        100,
        expressions={"bend": [ExpressionPoint(0, 1)], "timbre": [ExpressionPoint(0, 0.5)]},
    )
    track = make_track("lead", note)
    graph = make_song(track).graph()

    problem = perform_for(
        graph, track, PitchSupport.CONTINUOUS, PER_NOTE, frozenset({ExpressionKind.BEND})
    )

    assert problem == ExpressionProblem(
        "does not honor the note expression timbre; 1 note uses it, first at beat 0 with pitch 60; "
        "remove the expression or use a sound that honors it (see the instrument's guide)"
    )
    played = perform_for(graph, track, PitchSupport.CONTINUOUS, PER_NOTE, ALL_KINDS)
    assert isinstance(played, Performed)
    assert expressions_of(played.performance, TIMBRE) == [(0, 0.5)]


def test_a_performance_from_a_song_with_expressions_round_trips() -> None:
    notes = (
        Note(
            0,
            60,
            2,
            100,
            expressions={
                "bend": [ExpressionPoint(0, 0, "linear"), ExpressionPoint("250ms", 1.5)],
                "pressure": [ExpressionPoint(0.25, 0.5)],
            },
        ),
        Note(2, 62, 1, 90, expressions={"timbre": [ExpressionPoint(0, 0.75)]}),
    )
    performance = performed(make_track("lead", *notes))

    assert any(isinstance(event, Expression) for event in performance.events)
    assert performance_from_data(performance_to_data(performance)) == performance
    assert performance_from_data(json.loads(json.dumps(performance_to_data(performance)))) == (
        performance
    )
