"""Tests for the song model. No plugins, files, or rendering."""

import math
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from typing import cast

import pytest
from helpers import tracks_of

from poser.core.automation import NO_AUTOMATION, Lane, Point, Target
from poser.core.graph import EffectNode, Graph, InstrumentNode, Wire
from poser.core.loading import check_effect_recipes
from poser.core.meter import NO_METER, Meter, MeterSpan
from poser.core.music import chord, notes, pitch, scale, swing
from poser.core.names import Identifier, TrackName
from poser.core.regions import NO_REGIONS, Region, Regions
from poser.core.rules import ExpressionKind, ExpressionPoint
from poser.core.song import (
    Note,
    NoteData,
    Song,
    SongData,
    SongError,
    Track,
    TrackData,
    parse_song,
    song_to_data,
)
from poser.core.sounds import SoundRef
from poser.core.timeline import Beats, Seconds


def track_data(data: SongData, index: int) -> TrackData:
    """Return the song data's instrument track at `index`."""
    return cast("TrackData", data["tracks"][index])


def valid_note() -> dict[str, object]:
    return {"at": 0, "pitch": 60, "length": 1, "velocity": 100}


def valid_track(name: str = "lead") -> dict[str, object]:
    return {"name": name, "sound": "serum", "notes": [valid_note()]}


def valid_song() -> dict[str, object]:
    return {"bpm": 120, "tracks": [valid_track()]}


def test_graph_timeline_uses_bpm() -> None:
    graph = parse_song({**valid_song(), "bpm": 90}).graph()
    assert graph.timeline.seconds(Beats(3)) == pytest.approx(2.0)


def first_item(container: dict[str, object], key: str) -> dict[str, object]:
    """Return the first mapping in a list held by song data under construction."""
    items = container[key]
    assert isinstance(items, list)
    first = items[0]
    assert isinstance(first, dict)
    return first


def first_track(song: dict[str, object]) -> dict[str, object]:
    return first_item(song, "tracks")


def first_note(song: dict[str, object]) -> dict[str, object]:
    return first_item(first_track(song), "notes")


def set_bpm(song: dict[str, object], value: object) -> None:
    song["bpm"] = value


def set_track(song: dict[str, object], key: str, value: object) -> None:
    first_track(song)[key] = value


def set_note(song: dict[str, object], key: str, value: object) -> None:
    first_note(song)[key] = value


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda s: set_bpm(s, 0), "bpm"),
        (lambda s: set_bpm(s, -120), "bpm"),
        (lambda s: set_bpm(s, "fast"), "bpm"),
        (lambda s: set_bpm(s, True), "bpm"),
        (lambda s: set_bpm(s, float("inf")), "bpm"),
        (lambda s: s.update(tracks=[]), "at least one track"),
        (lambda s: s.update(tracks="lead"), "at least one track"),
        (lambda s: set_track(s, "notes", []), "at least one note"),
        (lambda s: s.update(tracks=[valid_track(), valid_track()]), "duplicate track name 'lead'"),
        (lambda s: s.update(tracks=[valid_track(), valid_track("LEAD")]), "duplicate track name"),
        (lambda s: set_track(s, "name", "has space"), "tracks[0].name"),
        (lambda s: set_track(s, "name", "../escape"), "tracks[0].name"),
        (lambda s: set_track(s, "name", "line\n"), "tracks[0].name"),
        (lambda s: set_track(s, "name", 7), "tracks[0].name"),
        (lambda s: set_track(s, "engine", "pedalboard"), "tracks[0]: unknown key 'engine'"),
        (lambda s: set_track(s, "sound", "bad name"), "tracks[0].sound: must be <instrument>"),
        (lambda s: set_track(s, "sound", "serum:"), "tracks[0].sound"),
        (lambda s: set_track(s, "sound", ":preset"), "tracks[0].sound"),
        (lambda s: set_track(s, "sound", ""), "tracks[0].sound"),
        (lambda s: set_note(s, "pitch", -1), "notes[0].pitch"),
        (lambda s: set_note(s, "pitch", 128), "notes[0].pitch"),
        (lambda s: set_note(s, "pitch", 127.5), "notes[0].pitch"),
        (lambda s: set_note(s, "velocity", 0), "notes[0].velocity"),
        (lambda s: set_note(s, "velocity", 128), "notes[0].velocity"),
        (lambda s: set_note(s, "at", float("nan")), "notes[0].at"),
        (lambda s: set_note(s, "at", "1.5 sec"), "notes[0].at"),
        (lambda s: set_note(s, "length", 0), "notes[0].length"),
        (lambda s: set_note(s, "length", -0.5), "notes[0].length"),
        (lambda s: s.update(tempo=120), "unknown key 'tempo'"),
        (lambda s: set_track(s, "pan", 1), "tracks[0]: unknown key 'pan'"),
        (lambda s: set_note(s, "vel", 1), "notes[0]: unknown key 'vel'"),
        (lambda s: s.pop("bpm"), "missing key 'bpm'"),
        (lambda s: first_track(s).pop("sound"), "tracks[0]: missing key 'sound'"),
        (lambda s: first_note(s).pop("pitch"), "notes[0]: missing key 'pitch'"),
    ],
)
def test_invalid_song_names_the_problem(
    change: Callable[[dict[str, object]], object], expected: str
) -> None:
    song = valid_song()
    change(song)

    with pytest.raises(SongError) as raised:
        parse_song(song)

    assert expected in str(raised.value)


@pytest.mark.parametrize("data", [None, [], "song", 3])
def test_song_that_is_not_a_mapping_is_rejected(data: object) -> None:
    with pytest.raises(SongError, match="must be a mapping"):
        parse_song(data)


def test_each_problem_gets_its_own_message() -> None:
    song = valid_song()
    set_bpm(song, 0)
    set_note(song, "pitch", 200)
    set_note(song, "velocity", 0)

    with pytest.raises(SongError) as raised:
        parse_song(song)

    assert len(raised.value.problems) == 3


def helper_song() -> Song:
    progression = chord(pitch("A3"), "min") + chord(pitch("F3"), "maj", 1)
    lead = swing(notes(scale(pitch("A4"), "minor"), 0, 0.5, 90, step=0.5), 2 / 3)
    return Song(
        bpm=96.5,
        tracks=(
            Track("lead", "serum:presets/Leads/LD A Bit of Luck [SD]", lead),
            Track("pad", "serum", notes(progression, 0, 4, 70)),
        ),
    )


def test_song_to_data_round_trips_through_parse_song() -> None:
    song = helper_song()
    assert parse_song(song_to_data(song)) == song


def test_track_without_gain_has_gain_zero() -> None:
    assert parse_song(valid_song()).tracks[0].gain == 0.0


@pytest.mark.parametrize("gain", [-60, 12, -6.5, 3])
def test_gain_in_range_parses(gain: float) -> None:
    song = valid_song()
    set_track(song, "gain", gain)
    assert parse_song(song).tracks[0].gain == gain


@pytest.mark.parametrize("gain", [-60.5, 12.5, True, "loud", float("nan"), float("inf")])
def test_bad_gain_is_reported_with_other_problems(gain: object) -> None:
    song = valid_song()
    set_track(song, "gain", gain)
    set_bpm(song, 0)

    with pytest.raises(SongError) as caught:
        parse_song(song)

    assert any(problem.startswith("tracks[0].gain: ") for problem in caught.value.problems)
    assert any(problem.startswith("bpm: ") for problem in caught.value.problems)


def test_bad_gain_message_names_the_range_and_value() -> None:
    song = valid_song()
    set_track(song, "gain", "loud")
    with pytest.raises(SongError) as caught:
        parse_song(song)
    assert caught.value.problems == [
        "tracks[0].gain: must be a number of decibels from -60 to 12, got 'loud'"
    ]


def test_integer_too_large_for_a_float_is_a_song_error() -> None:
    song = valid_song()
    set_track(song, "gain", 10**400)
    set_bpm(song, 10**400)
    with pytest.raises(SongError) as caught:
        parse_song(song)
    assert [problem.split(":")[0] for problem in caught.value.problems] == ["bpm", "tracks[0].gain"]


def test_integer_gain_is_stored_as_a_float() -> None:
    song = valid_song()
    set_track(song, "gain", -6)
    gain = parse_song(song).tracks[0].gain
    assert gain == -6.0
    assert type(gain) is float


def gain_song() -> Song:
    note = (Note(at=0, pitch=60, length=1, velocity=100),)
    return Song(
        bpm=120,
        tracks=(
            Track("lead", "serum", note, gain=-6),
            Track("bass", "serum", note),
        ),
    )


def test_song_to_data_writes_gain_between_sound_and_notes_only_when_set() -> None:
    lead, bass = song_to_data(gain_song())["tracks"]
    assert list(lead) == ["name", "sound", "gain", "notes"]
    assert lead["gain"] == -6
    assert list(bass) == ["name", "sound", "notes"]


def test_song_to_data_is_the_song_format() -> None:
    note: NoteData = {"at": 0, "pitch": 60, "length": 1, "velocity": 100}
    expected: SongData = {
        "bpm": 120,
        "tracks": [
            {
                "name": "lead",
                "sound": "serum",
                "gain": -6.0,
                "notes": [note],
            },
            {"name": "bass", "sound": "serum", "notes": [note]},
        ],
    }

    data = song_to_data(gain_song())

    assert data == expected
    assert list(data) == ["bpm", "tracks"]
    assert [list(track) for track in data["tracks"]] == [
        ["name", "sound", "gain", "notes"],
        ["name", "sound", "notes"],
    ]
    assert [list(note) for index in (0, 1) for note in track_data(data, index)["notes"]] == [
        ["at", "pitch", "length", "velocity"]
    ] * 2


# Automation


def automation_song(automation: object) -> dict[str, object]:
    song = valid_song()
    first_track(song)["automation"] = automation
    return song


def automation_problems(automation: object) -> list[str]:
    song = automation_song(automation)
    set_bpm(song, -1)  # Another problem, so automation problems are reported alongside it.
    with pytest.raises(SongError) as error:
        parse_song(song)
    assert "bpm: must be a positive number, got -1" in error.value.problems
    return [p for p in error.value.problems if not p.startswith("bpm")]


NOT_A_TARGET = "must be a target, cc:<n> with n from 0 to 119, got"


def good_point(**changes: object) -> dict[str, object]:
    return {"at": 0, "value": 0, **changes}


def test_automation_parses_lanes_in_listed_order_with_step_by_default() -> None:
    song = parse_song(
        automation_song(
            {
                "cc:1": [good_point(shape="linear"), good_point(at=2, value=127)],
                "cc:74": [good_point(at=2, value=90)],
            }
        )
    )

    assert list(tracks_of(song)[0].automation) == [Target(1), Target(74)]
    assert tracks_of(song)[0].automation[Target(1)] == Lane(
        [Point(0, 0, "linear"), Point(2, 127, "step")]
    )
    assert tracks_of(song)[0].automation[Target(74)] == Lane([Point(2, 90)])


def test_empty_automation_equals_no_automation() -> None:
    assert tracks_of(parse_song(automation_song({})))[0].automation == NO_AUTOMATION
    assert parse_song(automation_song({})) == parse_song(valid_song())


@pytest.mark.parametrize(
    ("automation", "message"),
    [
        ({"cc:1": ["x"]}, "tracks[0].automation.cc:1[0]: must be a mapping, got 'x'"),
        ({"cc:1": [good_point(depth=1)]}, "tracks[0].automation.cc:1[0]: unknown key 'depth'"),
        ({"cc:1": [{"at": 0}]}, "tracks[0].automation.cc:1[0]: missing key 'value'"),
        ({"cc:1": []}, "tracks[0].automation.cc:1: must list at least one point, got []"),
        ({"cc:1": "x"}, "tracks[0].automation.cc:1: must list at least one point, got 'x'"),
        (
            {"cc:1": [good_point(value=-1)]},
            "tracks[0].automation.cc:1[0].value: must be an integer from 0 to 127, got -1",
        ),
        (
            {"cc:1": [good_point(value=128)]},
            "tracks[0].automation.cc:1[0].value: must be an integer from 0 to 127, got 128",
        ),
        (
            {"cc:1": [good_point(value=1.0)]},
            "tracks[0].automation.cc:1[0].value: must be an integer from 0 to 127, got 1.0",
        ),
        (
            {"cc:1": [good_point(shape="curve")]},
            "tracks[0].automation.cc:1[0].shape: must be step or linear, got 'curve'",
        ),
        (
            {"cc:120": [good_point()]},
            f"tracks[0].automation.cc:120: {NOT_A_TARGET} 'cc:120'",
        ),
        (
            {"pan": [good_point()]},
            f"tracks[0].automation.pan: {NOT_A_TARGET} 'pan'",
        ),
    ],
)
def test_bad_automation_is_reported_with_other_problems(
    automation: dict[str, object], message: str
) -> None:
    assert automation_problems(automation) == [message]


@pytest.mark.parametrize(
    ("points", "message"),
    [
        (
            [good_point(at=4), good_point(at=2)],
            "tracks[0].automation.cc:1[1].at: must be after the previous point at 4, got 2",
        ),
        (
            [good_point(at=1), good_point(at=1, value=5)],
            "tracks[0].automation.cc:1[1].at: must be after the previous point at 1, got 1",
        ),
        (
            [good_point(shape="linear")],
            "tracks[0].automation.cc:1[0].shape: linear needs a later point to ramp to",
        ),
    ],
)
def test_a_lane_must_run_forward_and_end_on_a_step(points: list[object], message: str) -> None:
    with pytest.raises(SongError) as error:
        parse_song(automation_song({"cc:1": points}))

    assert error.value.problems == [message]


def test_automation_that_is_not_a_mapping_is_reported_with_other_problems() -> None:
    song = automation_song("x")
    set_bpm(song, -1)
    with pytest.raises(SongError) as error:
        parse_song(song)
    assert error.value.problems == [
        "bpm: must be a positive number, got -1",
        "tracks[0].automation: must be a mapping of targets to lists of points, got 'x'",
    ]


def automation_track_song() -> Song:
    note = Note(0, 60, 1, 100)
    lanes = {"cc:1": [Point(0, 0, "linear"), Point(2, 127)]}
    return Song(
        120,
        (
            Track("lead", "serum", (note,), gain=-6.0, automation=lanes),
            Track("bass", "serum", (note,)),
        ),
    )


def test_song_to_data_writes_automation_after_notes_and_shape_only_for_linear() -> None:
    data = song_to_data(automation_track_song())

    lead, bass = data["tracks"]
    assert list(lead) == ["name", "sound", "gain", "notes", "automation"]
    assert list(bass) == ["name", "sound", "notes"]
    assert lead.get("automation") == {
        "cc:1": [{"at": 0, "value": 0, "shape": "linear"}, {"at": 2, "value": 127}],
    }


def construct[T](cls: type[T], **values: object) -> T:
    """Call a song class with values of any type, as a script without a type checker may."""
    return cast("Callable[..., T]", cls)(**values)


def make_track(**changes: object) -> Track:
    values: dict[str, object] = {
        "name": "lead",
        "sound": "serum",
        "notes": (Note(0, 60, 1, 100),),
    }
    return construct(Track, **(values | changes))


NOTE: dict[str, object] = {"at": 0, "pitch": 60, "length": 1, "velocity": 100}
POINT: dict[str, object] = {"at": 0, "value": 0}


def make_note(**changes: object) -> Note:
    return construct(Note, **(NOTE | changes))


def make_point(**changes: object) -> Point:
    return construct(Point, **(POINT | changes))


def make_song(bpm: object, tracks: object) -> Song:
    return construct(Song, bpm=bpm, tracks=tracks)


@pytest.mark.parametrize(
    ("build", "location"),
    [
        (lambda: make_note(at=float("nan")), "Note.at:"),
        (lambda: make_note(at="0"), "Note.at:"),
        (lambda: make_note(pitch=128), "Note.pitch:"),
        (lambda: make_note(pitch=-0.5), "Note.pitch:"),
        (lambda: make_note(length=0), "Note.length:"),
        (lambda: make_note(velocity=0), "Note.velocity:"),
        (lambda: make_note(velocity=True), "Note.velocity:"),
        (lambda: make_point(at=float("nan")), "Point.at:"),
        (lambda: make_point(value="1"), "Point.value:"),
        (lambda: make_point(shape="curve"), "Point.shape:"),
        (lambda: make_track(name="../victim"), "Track.name:"),
        (lambda: make_track(name=""), "Track.name:"),
        (lambda: make_track(sound="bad name"), "Track.sound:"),
        (lambda: make_track(sound=""), "Track.sound:"),
        (lambda: make_track(gain=13), "Track.gain:"),
        (lambda: make_track(gain="0"), "Track.gain:"),
        (lambda: make_track(notes=()), "Track.notes:"),
        (lambda: make_track(notes=None), "Track.notes:"),
        (lambda: make_track(notes=((0, 60, 1, 100),)), "Track.notes[0]:"),
        (lambda: make_track(automation=None), "Track.automation:"),
        (lambda: make_track(automation={"cc:1": ({"at": 0},)}), "Track.automation.cc:1[0]:"),
        (lambda: make_track(automation={"cc:1": ()}), "Track.automation.cc:1:"),
        (lambda: make_track(automation={"cc:120": (Point(0, 1),)}), "Track.automation.cc:120:"),
        (
            lambda: make_track(automation={"cc:1": (Point(0, 128),)}),
            "Track.automation.cc:1[0].value:",
        ),
        (lambda: make_song(0, (make_track(),)), "Song.bpm:"),
        (lambda: make_song(120, ()), "Song.tracks:"),
        (lambda: make_song(120, None), "Song.tracks:"),
        (lambda: make_song(120, ("lead",)), "Song.tracks[0]:"),
        (lambda: make_song(120, (make_track(), make_track())), "Song.tracks:"),
    ],
)
def test_invalid_object_raises_with_its_class_location(
    build: Callable[[], object], location: str
) -> None:
    with pytest.raises(SongError) as error:
        build()

    assert len(error.value.problems) == 1, error.value.problems
    assert error.value.problems[0].startswith(location), error.value.problems


def test_note_reports_every_problem_at_once() -> None:
    with pytest.raises(SongError) as error:
        Note(at=math.nan, pitch=200, length=0, velocity=0)

    assert [p.split(":")[0] for p in error.value.problems] == [
        "Note.at",
        "Note.pitch",
        "Note.length",
        "Note.velocity",
    ]


def test_track_name_cannot_leave_the_render_directory() -> None:
    with pytest.raises(SongError) as error:
        Track(name="../victim", sound="x", notes=(Note(0, 60, 1, 100),))

    assert error.value.problems == [
        "Track.name: must contain only letters, digits, '_', and '-', got '../victim'"
    ]


def test_sound_that_is_not_a_reference_is_a_song_error() -> None:
    expected = (
        "must be <instrument> or <instrument>:<name>; the instrument name must start with a "
        "letter or digit and contain only letters, digits, '_', and '-', got 'bad name'"
    )
    data = valid_song()
    set_track(data, "sound", "bad name")
    with pytest.raises(SongError) as parsed:
        parse_song(data)
    with pytest.raises(SongError) as built:
        make_track(sound="bad name")

    assert parsed.value.problems == [f"tracks[0].sound: {expected}"]
    assert built.value.problems == [f"Track.sound: {expected}"]


@pytest.mark.parametrize(
    ("field", "value", "problem"),
    [
        ("name", "aux", "tracks[0].name: must not be 'aux': Windows reserves it as a device name"),
        ("name", "Con", "tracks[0].name: must not be 'Con': Windows reserves it as a device name"),
        (
            "sound",
            "nul:pad",
            (
                "tracks[0].sound: must be <instrument> or <instrument>:<name>; the instrument "
                "name must not be 'nul': Windows reserves it as a device name"
            ),
        ),
        (
            "sound",
            "synth:",
            (
                "tracks[0].sound: must be <instrument> or <instrument>:<name>; a sound reference "
                "must name a sound after ':', got 'synth:'"
            ),
        ),
    ],
)
def test_name_and_sound_problems_say_which_rule_they_break(
    field: str, value: str, problem: str
) -> None:
    """A track's name names its stem files, and an instrument's its folders, on every platform
    the song may render on."""
    data = valid_song()
    set_track(data, field, value)
    with pytest.raises(SongError) as parsed:
        parse_song(data)
    assert parsed.value.problems == [problem]


@pytest.mark.parametrize(
    ("sound", "ref"),
    [
        ("serum", SoundRef(Identifier("serum"))),
        (
            "serum:presets/Leads/LD A Bit of Luck [SD]",
            SoundRef(Identifier("serum"), "presets/Leads/LD A Bit of Luck [SD]"),
        ),
        ("serum-2:a:b", SoundRef(Identifier("serum-2"), "a:b")),
    ],
)
def test_track_sound_ref_and_track_name_are_the_parsed_values(sound: str, ref: SoundRef) -> None:
    track = make_track(name="lead_1", sound=sound)

    assert track.sound_ref == ref
    assert track.track_name == TrackName("lead_1")
    assert isinstance(track.track_name, TrackName)


def test_track_has_no_engine() -> None:
    with pytest.raises(TypeError):
        make_track(engine="pedalboard")


def test_song_without_tracks_is_a_song_error() -> None:
    with pytest.raises(SongError) as error:
        Song(bpm=120, tracks=())

    assert error.value.problems == ["Song.tracks: must list at least one track"]


def test_track_names_differing_in_case_are_duplicates() -> None:
    with pytest.raises(SongError) as error:
        Song(120, (make_track(name="lead"), make_track(name="Lead")))

    assert error.value.problems == ["Song.tracks: duplicate track name 'Lead'"]


def test_ordering_laws_apply_to_a_song_not_a_track() -> None:
    track = make_track(automation={"cc:1": (Point(0, 1, "linear"),)})

    with pytest.raises(SongError) as error:
        Song(120, (track,))

    assert error.value.problems == [
        "Song.tracks[0].automation.cc:1[0].shape: linear needs a later point to ramp to"
    ]


def test_lists_are_stored_as_tuples_and_gain_as_a_float() -> None:
    note = Note(0, 60, 1, 100)
    from_lists = make_track(notes=[note], automation={"cc:1": [Point(0, 1)]})
    from_tuples = make_track(notes=(note,), automation={"cc:1": (Point(0, 1),)})

    assert from_lists == from_tuples
    assert isinstance(from_lists.notes, tuple)
    assert isinstance(from_lists.automation[Target(1)].points, tuple)
    gain = make_track(gain=-3).gain
    assert gain == -3.0
    assert isinstance(gain, float)
    assert isinstance(make_song(120, [from_lists]).tracks, tuple)


def test_generator_of_notes_is_a_song_error() -> None:
    with pytest.raises(SongError) as error:
        make_track(notes=(n for n in (Note(0, 60, 1, 100),)))

    assert [p.split(":")[0] for p in error.value.problems] == ["Track.notes"]


def test_song_graph_compiles_and_is_frozen() -> None:
    song = helper_song()
    graph = song.graph()

    assert [node.name for node in graph.nodes] == ["lead", "pad"]
    assert graph.bpm == song.bpm
    assert graph.wires == ()
    node = graph.instrument_nodes[0]
    assert node.gain == song.tracks[0].gain
    assert node.notes == tracks_of(song)[0].notes
    # No mutable state is aliased: the graph holds tuples, and the node refuses assignment.
    assert isinstance(graph.nodes, tuple)
    assert isinstance(node.notes, tuple)
    with pytest.raises(FrozenInstanceError):
        node.gain = 3.0  # ty: ignore[invalid-assignment]
    with pytest.raises(FrozenInstanceError):
        graph.nodes = ()  # ty: ignore[invalid-assignment]


# Effect chains (C6, C7, C10): a track's `effects` compiles to named chain nodes.


def chain_song(*effects: str, name: str = "bass", gain: float = -6.0) -> Song:
    return Song(120, (make_track(name=name, gain=gain, effects=effects),))


def test_effects_round_trip_through_song_to_data_and_parse() -> None:
    song = chain_song("drive", "crush")

    data = song_to_data(song)
    parsed = parse_song(data)

    assert parsed == song
    assert data["tracks"][0]["effects"] == ["drive", "crush"]
    assert list(data["tracks"][0]) == ["name", "sound", "effects", "gain", "notes"]


def test_empty_or_absent_effects_mean_the_same_song() -> None:
    assert make_track().effects == ()
    data = valid_song()
    first_track(data)["effects"] = []
    parsed = parse_song(data)
    assert parsed.tracks[0].effects == ()
    assert parsed == parse_song(valid_song())
    assert "effects" not in song_to_data(parsed)["tracks"][0]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t.update(effects="drive"), "effects: must be a list of effect recipe names"),
        (lambda t: t.update(effects=[1]), "effects[0]: must be non-empty text, got 1"),
        (lambda t: t.update(effects=[""]), "effects[0]: must be non-empty text, got ''"),
    ],
    ids=["not-a-list", "number", "blank"],
)
def test_bad_effects_are_reported_with_other_problems(
    change: Callable[[dict[str, object]], object], message: str
) -> None:
    song = valid_song()
    change(first_track(song))
    set_bpm(song, -1)

    with pytest.raises(SongError) as raised:
        parse_song(song)

    assert any(message in p for p in raised.value.problems)
    assert any(p.startswith("bpm") for p in raised.value.problems)


def test_an_unknown_recipe_name_is_a_problem_naming_its_track() -> None:
    with pytest.raises(SongError) as raised:
        check_effect_recipes(chain_song("drive"), ("crush",))

    assert raised.value.problems == ["tracks[0]: no effect recipe 'drive' in poser.toml"]
    # Without the configured names, every recipe is unknown.
    with pytest.raises(SongError):
        check_effect_recipes(chain_song("drive"), ())
    check_effect_recipes(chain_song("drive"), ("drive",))


def test_compiling_checks_no_recipe_names() -> None:
    assert [
        node.effect for node in chain_song("drive").graph().nodes if isinstance(node, EffectNode)
    ] == ["drive"]


def test_a_chain_compiles_in_series_with_the_fader_on_its_leaf() -> None:
    graph = chain_song("drive", "crush").graph()

    assert [node.name for node in graph.nodes] == ["bass", "bass.drive", "bass.crush"]
    assert [node.kind for node in graph.nodes] == ["instrument_track", "effect", "effect"]
    assert [node.gain for node in graph.nodes] == [0.0, 0.0, -6.0]
    assert [(w.from_name, w.to_name, w.kind, w.gain) for w in graph.wires] == [
        ("bass", "bass.drive", "audio", 0.0),
        ("bass.drive", "bass.crush", "audio", 0.0),
    ]
    assert graph.nodes[1:] == (
        EffectNode("bass.drive", effect="drive"),
        EffectNode("bass.crush", effect="crush", gain=-6.0),
    )
    assert graph.instrument_nodes[0].sound == "serum"


def test_a_track_without_effects_compiles_as_before() -> None:
    song = chain_song()
    graph = song.graph()

    assert [node.name for node in graph.nodes] == ["bass"]
    assert graph.wires == ()
    assert graph.nodes[0].gain == -6.0


def test_repeated_recipe_instances_take_ordinals() -> None:
    graph = chain_song("drive", "crush", "drive").graph()

    assert [node.name for node in graph.nodes] == [
        "bass",
        "bass.drive",
        "bass.crush",
        "bass.drive.2",
    ]
    assert [(w.from_name, w.to_name) for w in graph.wires] == [
        ("bass", "bass.drive"),
        ("bass.drive", "bass.crush"),
        ("bass.crush", "bass.drive.2"),
    ]


def test_two_tracks_chains_stay_distinct_and_the_compile_is_deterministic() -> None:
    song = Song(
        120,
        (make_track(name="a", effects=("drive",)), make_track(name="b", effects=("drive",))),
    )

    graph = song.graph()
    again = song.graph()

    assert [node.name for node in graph.nodes] == ["a", "a.drive", "b", "b.drive"]
    assert graph == again


def graph_song() -> Graph:
    """A direct-frontend graph: a lead into one drive, as its author named every node."""
    lead = InstrumentNode("lead", sound="serum", notes=(Note(0, 60, 1, 100),))
    drive = EffectNode("lead.drive", effect="drive")
    return Graph(120, (lead, drive), (Wire("lead", "lead.drive", "audio"),))


def test_an_unknown_graph_recipe_is_a_problem_naming_its_node() -> None:
    """C14: a Graph's recipes are checked against `effects` exactly as a song's are."""
    graph = graph_song()
    check_effect_recipes(graph, ("drive",))

    with pytest.raises(SongError) as raised:
        check_effect_recipes(graph, ())

    assert raised.value.problems == ["nodes[1]: no effect recipe 'drive' in poser.toml"]


# Pitch is a number on the MIDI scale, and a track can be unpitched.


@pytest.mark.parametrize("value", [0, 127, 60.5, 60.25])
def test_a_pitch_is_any_number_from_0_to_127(value: float) -> None:
    song = valid_song()
    set_note(song, "pitch", value)

    assert tracks_of(parse_song(song))[0].notes[0].pitch == value


@pytest.mark.parametrize("value", [-0.5, 127.5, float("nan"), float("inf"), True, "60"])
def test_a_pitch_outside_the_numbers_from_0_to_127_is_rejected(value: object) -> None:
    song = valid_song()
    set_note(song, "pitch", value)

    with pytest.raises(SongError) as error:
        parse_song(song)

    assert any(
        ".pitch" in problem and "a number from 0 to 127" in problem
        for problem in error.value.problems
    )


def test_a_yaml_shaped_fractional_note_reaches_the_song() -> None:
    data = {
        "bpm": 120,
        "tracks": [
            {
                "name": "lead",
                "sound": "serum",
                "notes": [{"at": 0, "pitch": 60.5, "length": 1, "velocity": 100}],
            }
        ],
    }

    assert tracks_of(parse_song(data))[0].notes == (Note(at=0, pitch=60.5, length=1, velocity=100),)


def test_an_integral_pitch_is_stored_as_an_int() -> None:
    note = Note(at=0, pitch=60.0, length=1, velocity=100)

    assert type(note.pitch) is int
    assert note.pitch == 60
    assert note == Note(at=0, pitch=60, length=1, velocity=100)
    assert type(Note(at=0, pitch=60.5, length=1, velocity=100).pitch) is float


def test_the_record_keeps_a_fractional_pitch_and_writes_an_integral_one_as_an_int() -> None:
    notes = (
        Note(at=0, pitch=60.5, length=1, velocity=100),
        Note(at=1, pitch=60.0, length=1, velocity=100),
    )
    song = Song(bpm=120, tracks=(Track("lead", "serum", notes),))

    data = song_to_data(song)
    pitches = [note["pitch"] for note in track_data(data, 0)["notes"]]

    assert pitches == [60.5, 60]
    assert [type(value) for value in pitches] == [float, int]
    assert parse_song(data) == song


@pytest.mark.parametrize("value", [True, False])
def test_pitched_parses_as_a_bool(value: bool) -> None:
    song = valid_song()
    set_track(song, "pitched", value)

    assert tracks_of(parse_song(song))[0].pitched is value


@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_pitched_rejects_a_non_bool(value: object) -> None:
    song = valid_song()
    set_track(song, "pitched", value)

    with pytest.raises(SongError, match=r"tracks\[0\]\.pitched: must be true or false"):
        parse_song(song)


def test_an_unpitched_track_rejects_a_fractional_pitch_naming_the_note() -> None:
    song = valid_song()
    set_track(song, "pitched", False)
    track = first_track(song)
    track["notes"] = [valid_note(), {**valid_note(), "pitch": 60.5}]

    with pytest.raises(SongError) as error:
        parse_song(song)

    assert error.value.problems == [
        (
            "tracks[0].notes[1].pitch: an unpitched track's pitches are key numbers and must be "
            "whole, got 60.5"
        )
    ]
    with pytest.raises(SongError, match=r"Track\.notes\[0\]\.pitch: an unpitched track"):
        Track("kit", "drums", (Note(0, 60.5, 1, 100),), pitched=False)


def test_the_record_writes_pitched_only_when_false() -> None:
    note = (Note(0, 36, 1, 100),)
    pitched = Song(bpm=120, tracks=(Track("lead", "serum", note),))
    unpitched = Song(bpm=120, tracks=(Track("kit", "drums", note, pitched=False),))

    assert "pitched" not in song_to_data(pitched)["tracks"][0]
    assert song_to_data(unpitched)["tracks"][0].get("pitched") is False
    assert parse_song(song_to_data(unpitched)) == unpitched


def test_a_compiled_graph_carries_pitched_on_the_track_node() -> None:
    note = (Note(0, 36, 1, 100),)
    song = Song(
        bpm=120,
        tracks=(Track("lead", "serum", note), Track("kit", "drums", note, pitched=False)),
    )

    graph = song.graph()

    assert [(node.name, node.pitched) for node in graph.instrument_nodes] == [
        ("lead", True),
        ("kit", False),
    ]
    assert graph.to_data()["nodes"][1].get("pitched") is False
    assert "pitched" not in graph.to_data()["nodes"][0]


# Regions: no law ties them to the notes, compiled graphs drop them, and YAML carries them.


def one_track_song(regions: Regions = NO_REGIONS) -> Song:
    """A song whose last beat is 4."""
    return Song(100, (Track("lead", "serum", (Note(0, 60, 4, 90),)),), regions=regions)


@pytest.mark.parametrize("beat", [0, 3.5, 100])
def test_regions_may_start_anywhere_after_the_song_starts(beat: float) -> None:
    song = one_track_song(Regions({"parts": [Region(beat, beat + 8, "x")]}))
    assert song.regions.layers["parts"][0].start == Beats(beat)


def test_a_song_rejects_regions_that_are_not_regions() -> None:
    with pytest.raises(SongError, match=r"Song\.regions: must be Regions"):
        Song(100, one_track_song().tracks, regions={"parts": []})  # ty: ignore[invalid-argument-type]


def test_compiled_graphs_carry_the_songs_regions() -> None:
    regions = Regions({"parts": [Region(0, 4, "intro")]})
    song = one_track_song(regions)
    assert song.graph().regions == regions
    assert song.graph() != one_track_song().graph()


def two_layer_song() -> Song:
    return Song(
        helper_song().bpm,
        helper_song().tracks,
        regions=Regions(
            {
                "chords": [Region(0, 4, "Am"), Region(4, 8.5, "F/C")],
                "parts": [Region(0, 2, "intro"), Region(6, 100, "verse")],
            }
        ),
    )


def test_songs_with_regions_round_trip_through_parse_song() -> None:
    song = two_layer_song()
    data = song_to_data(song)
    assert list(data) == ["bpm", "tracks", "regions"]
    assert data["regions"]["chords"][1] == {"start": 4, "end": 8.5, "text": "F/C"}
    assert parse_song(data) == song


def test_songs_without_regions_write_no_regions_key() -> None:
    data = song_to_data(helper_song())
    assert "regions" not in data
    assert data == {k: v for k, v in song_to_data(two_layer_song()).items() if k != "regions"}


def test_a_deliberate_region_round_trips_through_parse_song() -> None:
    regions = Regions({"chords": [Region(0, 4, "Am"), Region(4, 8, "C", deliberate=True)]})
    song = Song(helper_song().bpm, helper_song().tracks, regions=regions)

    data = song_to_data(song)

    assert data["regions"]["chords"] == [
        {"start": 0, "end": 4, "text": "Am"},
        {"start": 4, "end": 8, "text": "C", "deliberate": True},
    ]
    assert parse_song(data) == song
    assert song.graph().regions == regions


def test_a_false_deliberate_flag_reads_as_an_unset_one() -> None:
    data = with_regions({"chords": [{**MARK, "deliberate": False}]})

    assert parse_song(data).regions == Regions({"chords": [Region(0, 4, "Am")]})


def test_a_song_without_the_flag_writes_the_data_it_always_did() -> None:
    assert song_to_data(two_layer_song())["regions"] == {
        "chords": [
            {"start": 0, "end": 4, "text": "Am"},
            {"start": 4, "end": 8.5, "text": "F/C"},
        ],
        "parts": [
            {"start": 0, "end": 2, "text": "intro"},
            {"start": 6, "end": 100, "text": "verse"},
        ],
    }


def with_regions(regions: object) -> dict[str, object]:
    return {**valid_song(), "regions": regions}


MARK = {"start": 0, "end": 4, "text": "Am"}


@pytest.mark.parametrize(
    ("regions", "problem"),
    [
        ([MARK], "regions: must be a mapping of layer names to regions"),
        ({"chords": MARK}, "regions.chords: must be a list of regions"),
        ({"chords": []}, "regions.chords: must list at least one region"),
        ({"chords": ["Am"]}, "regions.chords[0]: must be a mapping"),
        ({"chords": [{"start": 0, "text": "Am"}]}, "regions.chords[0]: missing key 'end'"),
        ({"chords": [{**MARK, "bass": 1}]}, "regions.chords[0]: unknown key 'bass'"),
        ({"chords": [{**MARK, "text": 7}]}, "regions.chords[0].text: must be text; quote numbers"),
        ({"chords": [{**MARK, "text": True}]}, "regions.chords[0].text: must be text"),
        ({"chords": [{**MARK, "end": 0}]}, "regions.chords[0].end: must be after start"),
        (
            {"chords": [{**MARK, "deliberate": "yes"}]},
            "regions.chords[0].deliberate: must be true or false, got 'yes'",
        ),
        ({"chords": [{**MARK, "deliberate": 1}]}, "regions.chords[0].deliberate: must be true"),
        (
            {"chords": [MARK, {**MARK, "start": 3, "end": 5}]},
            "regions.chords[1]: must start at or after the previous region's end, 4, got 3",
        ),
        ({"Chords": [MARK]}, "regions.Chords: layer names are lowercase letters"),
        ({1: [MARK]}, "regions.1: layer names are lowercase letters"),
        ({"": [MARK]}, "regions.'': layer names are lowercase letters"),
        ({"a b": [MARK]}, "regions.'a b': layer names are lowercase letters"),
    ],
)
def test_yaml_regions_problems_name_their_path(regions: object, problem: str) -> None:
    with pytest.raises(SongError) as error:
        parse_song(with_regions(regions))
    assert any(p.startswith(problem) for p in error.value.problems), error.value.problems


def test_every_broken_region_is_reported_at_once() -> None:
    regions = {
        "chords": [{"start": 0, "end": 4}, {**MARK, "text": " Am"}],
        "Parts": [MARK],
        "key": [MARK, {**MARK, "start": 1}],
    }
    with pytest.raises(SongError) as error:
        parse_song({**with_regions(regions), "bpm": 0})
    paths = [problem.split(":")[0] for problem in error.value.problems]
    assert paths == [
        "bpm",
        "regions.chords[0]",
        "regions.chords[1].text",
        "regions.Parts",
        "regions.key[1]",
    ]


# Meter: a song carries its declared bars, its graph keeps them, and YAML states them.


def metered_song() -> Song:
    meter = Meter([MeterSpan(0, 7, 84), MeterSpan(84, 3.5)])
    return Song(helper_song().bpm, helper_song().tracks, meter=meter)


def test_a_song_has_no_meter_by_default_and_rejects_anything_else() -> None:
    assert one_track_song().meter == NO_METER
    assert parse_song(valid_song()).meter == NO_METER
    with pytest.raises(SongError, match=r"Song\.meter: must be a Meter"):
        Song(100, one_track_song().tracks, meter=[MeterSpan(0, 4)])  # ty: ignore[invalid-argument-type]


def test_a_compiled_graph_carries_the_songs_meter() -> None:
    song = metered_song()
    assert song.graph().meter == song.meter
    assert song.graph() != helper_song().graph()
    assert helper_song().graph().meter == NO_METER


def test_a_song_with_a_meter_round_trips_through_parse_song() -> None:
    song = metered_song()
    data = song_to_data(song)
    assert list(data) == ["bpm", "tracks", "meter"]
    assert data["meter"] == [{"beat": 0, "end": 84, "bar": 7}, {"beat": 84, "bar": 3.5}]
    assert parse_song(data) == song
    both = Song(song.bpm, song.tracks, regions=two_layer_song().regions, meter=song.meter)
    assert list(song_to_data(both)) == ["bpm", "tracks", "regions", "meter"]
    assert parse_song(song_to_data(both)) == both


def test_a_song_without_a_meter_writes_the_data_it_always_did() -> None:
    data = song_to_data(helper_song())
    assert "meter" not in data
    assert data == {k: v for k, v in song_to_data(metered_song()).items() if k != "meter"}
    assert data == song_to_data(Song(helper_song().bpm, helper_song().tracks, meter=Meter()))
    assert parse_song({**valid_song(), "meter": []}) == parse_song(valid_song())


def test_meter_problems_are_reported_at_their_paths_with_other_problems() -> None:
    data = valid_song()
    set_bpm(data, 0)
    data["meter"] = [
        {"beat": 0, "bar": 0.5, "end": 8},
        {"beat": -1, "bar": 4},
        {"beat": 8, "end": 8, "bar": 4},
        {"beat": 16, "bars": 4},
        "4/4",
        {"beat": 20, "bar": 4, "end": 24},
        {"beat": 22, "bar": 3},
    ]
    with pytest.raises(SongError) as error:
        parse_song(data)
    problems = error.value.problems
    assert problems[0].startswith("bpm: ")
    assert [problem.split(": ")[0] for problem in problems[1:]] == [
        "meter[0].bar",
        "meter[1].beat",
        "meter[2].end",
        "meter[3]",
        "meter[3]",
        "meter[4]",
        "meter[6]",
    ]
    assert "meter[3]: unknown key 'bars'" in problems
    assert "meter[3]: missing key 'bar'" in problems
    assert problems[-1] == (
        "meter[6]: must start at or after the previous span's end, beat 24, got beat 22"
    )


@pytest.mark.parametrize("value", [{"beat": 0, "bar": 4}, "4/4", 4, None])
def test_a_meter_that_is_not_a_list_is_a_song_error(value: object) -> None:
    with pytest.raises(SongError) as error:
        parse_song({**valid_song(), "meter": value})
    assert error.value.problems == [f"meter: must be a list of meter spans, got {value!r}"]


# Note expressions


def expressive_song(expressions: object) -> dict[str, object]:
    track = valid_track()
    track["notes"] = [{**valid_note(), "expressions": expressions}]
    return {"bpm": 120, "tracks": [track]}


def test_a_note_reads_expressions_with_beat_and_duration_offsets() -> None:
    song = parse_song(
        expressive_song(
            {
                "pressure": [{"at": 0, "value": 0.25}, {"at": "250ms", "value": 1}],
                "bend": [{"at": 0.5, "value": -2.5, "shape": "linear"}, {"at": 0.75, "value": 0}],
            }
        )
    )

    note = tracks_of(song)[0].notes[0]
    assert note.expressions[ExpressionKind.BEND] == (
        ExpressionPoint(0.5, -2.5, "linear"),
        ExpressionPoint(0.75, 0),
    )
    assert note.expressions[ExpressionKind.PRESSURE][1].at == Seconds(0.25)
    assert note == Note(
        0,
        60,
        1,
        100,
        expressions={
            "bend": [ExpressionPoint(0.5, -2.5, "linear"), ExpressionPoint(0.75, 0)],
            "pressure": [ExpressionPoint(0, 0.25), ExpressionPoint("250ms", 1)],
        },
    )
    assert parse_song(song_to_data(song)) == song


@pytest.mark.parametrize(
    ("expressions", "problem"),
    [
        ({"bend": [{"at": 0, "value": 49}]}, "expressions.bend[0].value: must be a number from"),
        ({"bend": [{"at": 0, "value": -48.5}]}, "expressions.bend[0].value: must be a number"),
        ({"pressure": [{"at": 0, "value": 1.5}]}, "expressions.pressure[0].value: must be"),
        ({"timbre": [{"at": 0, "value": -0.1}]}, "expressions.timbre[0].value: must be"),
        ({"vibrato": [{"at": 0, "value": 0}]}, "vibrato"),
        ({"bend": []}, "expressions.bend"),
        ({"bend": [{"at": 0, "value": 0, "shape": "curve"}]}, "shape: must be step or linear"),
        ({"bend": [{"at": "slam", "value": 0}]}, "expressions.bend[0].at"),
        ({"bend": [{"at": 0.5, "value": 0}, {"at": 0.5, "value": 1}]}, "must be after"),
        ({"bend": [{"at": 0, "value": 0, "shape": "linear"}]}, "linear needs a later point"),
        ({"bend": [{"at": 1, "value": 0}]}, "must fall before the end of the note at beat 0"),
        ({"bend": [{"at": "250ms", "value": 0}, {"at": "1s", "value": 1}]}, "must fall before"),
        ({"bend": [{"at": "500ms", "value": 0}]}, "must fall before"),
        ("bend", "expressions"),
    ],
)
def test_an_invalid_note_expression_is_a_song_error(expressions: object, problem: str) -> None:
    with pytest.raises(SongError) as error:
        parse_song(expressive_song(expressions))
    assert any(problem in line for line in error.value.problems), error.value.problems


def test_a_python_note_rejects_an_expression_out_of_its_kinds_range() -> None:
    with pytest.raises(SongError, match=r"expressions\.pressure\[0\]\.value"):
        Note(0, 60, 1, 100, expressions={"pressure": [ExpressionPoint(0, 1.5)]})
    with pytest.raises(SongError, match="value"):
        ExpressionPoint(0, float("nan"))


def test_an_expression_point_that_rounds_onto_the_note_end_says_so() -> None:
    note = {
        **valid_note(),
        "length": "500ms",
        "expressions": {"bend": [{"at": "499.999ms", "value": 0}]},
    }
    track = {**valid_track(), "notes": [note]}
    with pytest.raises(SongError, match=r"rounds onto the note's end sample"):
        parse_song({"bpm": 120, "tracks": [track]})
