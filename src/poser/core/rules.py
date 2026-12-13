"""The rules every song and graph is checked against, the timed values they govern, and the
plain-data form those timed values share, so song and graph records write them alike."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypedDict, TypeGuard, cast

from poser.core.errors import SongError
from poser.core.names import Identifier, TrackName
from poser.core.sounds import parse_sound_ref
from poser.core.timeline import (
    Duration,
    DurationLike,
    Position,
    PositionLike,
    Timeline,
    duration_problem,
    duration_to_data,
    parse_duration,
    parse_position,
    position_problem,
    position_to_data,
)

# A track's level in decibels, applied at mixdown.
GAIN_MIN_DB, GAIN_MAX_DB = -60, 12


# Every song object is valid: its constructor raises `SongError` listing every problem.


@dataclass(frozen=True, init=False)
class Note:
    """A note: where it starts, its pitch, how long it lasts, and its velocity.

    `at` is a position and `length` a duration, each a number of beats, text such as `"250ms"`, or
    a `Beats`, `Seconds`, or `FromMarker`; the constructor reads either into the model type.
    """

    at: Position
    # A number on the MIDI scale: 69 is A4 at 440 Hz, and 1 is a twelve-tone equal-tempered
    # semitone. An integral pitch is stored as an int, any other as a float.
    pitch: float
    length: Duration
    velocity: int

    def __init__(self, at: PositionLike, pitch: float, length: DurationLike, velocity: int) -> None:
        values = {"at": at, "pitch": pitch, "length": length, "velocity": velocity}
        if problems := note_problems(values, "Note"):
            raise SongError(problems)
        object.__setattr__(self, "at", parse_position(at, "Note.at"))
        object.__setattr__(self, "pitch", normal_pitch(pitch))
        object.__setattr__(self, "length", parse_duration(length, "Note.length"))
        object.__setattr__(self, "velocity", velocity)


@dataclass(frozen=True)
class BeatNote:
    """A note resolved to beats on the timeline: what readings and the piano roll speak."""

    start: float
    end: float
    pitch: float
    velocity: int


def beat_note(timeline: Timeline, note: Note) -> BeatNote:
    """Return the note with its start and end in beats on the timeline."""
    return BeatNote(
        timeline.beats(note.at),
        timeline.beats(timeline.end(note.at, note.length)),
        note.pitch,
        note.velocity,
    )


class Named(Protocol):
    """A member whose name is checked once per container, so same-case names cannot both exist."""

    @property
    def name(self) -> str: ...


def is_int(value: object) -> TypeGuard[int]:
    """Return whether the value is an int, excluding bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value: object) -> TypeGuard[int | float]:
    """Return whether the value is a finite int or float that fits in a float, excluding bool."""
    if not isinstance(value, int | float) or isinstance(value, bool):
        return False
    # Rendering converts numbers to floats, so an int too large for a float is not a number.
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def is_pitch(value: object) -> TypeGuard[int | float]:
    """Return whether the value is a pitch: a number from 0 to 127, excluding bool."""
    return is_number(value) and 0 <= value <= 127


def normal_pitch(pitch: float) -> float:
    """Return a pitch in its one representation: an integral pitch as an int, any other as a
    float, so `60.0` and `60` are one value and `isinstance(pitch, int)` means a whole pitch.
    """
    return int(pitch) if float(pitch).is_integer() else float(pitch)


def _is_int_in_range(value: object, low: int, high: int) -> bool:
    return is_int(value) and low <= value <= high


def field_path(where: str, field: str) -> str:
    """Return the location of a field below `where`, or the field alone at the top level."""
    return f"{where}.{field}" if where else field


# Each class's rules live in one function, used by its constructor (locations such as
# `Note.pitch`) and by `parse_song` (locations such as `tracks[0].notes[2].pitch`). A function
# checks only the fields present in `values`, so the parser can leave out missing keys. Songs and
# graphs share them, so a value never passes one rule as a track and another as a node.


def note_problems(values: Mapping[str, object], where: str) -> list[str]:
    pitch, velocity = values.get("pitch"), values.get("velocity")
    problems: list[str] = []
    if "at" in values and (problem := position_problem(values["at"], f"{where}.at")):
        problems.append(problem)
    if "pitch" in values and not is_pitch(pitch):
        problems.append(f"{where}.pitch: must be a number from 0 to 127, got {pitch!r}")
    if "length" in values:
        length = values["length"]
        if problem := duration_problem(length, f"{where}.length"):
            problems.append(problem)
        elif parse_duration(length, f"{where}.length").value <= 0:
            problems.append(f"{where}.length: must be a positive duration, got {length!r}")
    if "velocity" in values and not _is_int_in_range(velocity, 1, 127):
        problems.append(f"{where}.velocity: must be an integer from 1 to 127, got {velocity!r}")
    return problems


def _bound_problems(value: object, where: str) -> list[str]:
    """Check one bound of a span: a finite number."""
    if is_number(value):
        return []
    return [f"{where}: must be a finite number, got {value!r}"]


def span_problems(start: object, end: object, where: str, start_field: str) -> list[str]:
    """Check a span of beats: finite bounds with `0 <= start < end`.

    Every span type checks its bounds here; `start_field` names its start, such as `beat`.
    """
    problems = _bound_problems(start, field_path(where, start_field)) + _bound_problems(
        end, field_path(where, "end")
    )
    if problems or not (is_number(start) and is_number(end)):
        return problems
    if start < 0:
        problems.append(f"{field_path(where, start_field)}: must not be negative, got {start!r}")
    # Compared as stored: two ints can round to one float.
    if float(end) <= float(start):
        problems.append(
            f"{field_path(where, 'end')}: must be after {start_field} {start!r}, got {end!r}"
        )
    return problems


def line_problems(text: object, where: str) -> list[str]:
    """Check a label: one non-empty line of text without leading or trailing spaces."""
    if not isinstance(text, str):
        return [
            f"{where}: must be text; quote numbers and words like yes or no in YAML, got {text!r}"
        ]
    if not text or "\r" in text or "\n" in text or text != text.strip():
        return [
            f"{where}: must be one non-empty line without leading or trailing spaces, got {text!r}"
        ]
    return []


def gain_db_problems(gain: object, where: str) -> list[str]:
    """Check a level in decibels, such as a clip's gain: a finite number within the gain range."""
    if is_number(gain) and GAIN_MIN_DB <= gain <= GAIN_MAX_DB:
        return []
    return [
        f"{where}: must be a number of decibels from {GAIN_MIN_DB} to {GAIN_MAX_DB}, got {gain!r}"
    ]


def track_field_problems(values: Mapping[str, object], where: str) -> list[str]:
    """Check a track's name, sound, and `pitched`. `track_problems` checks the rest. A track's
    `gain` is a number or a lane, which `automation.gain_problems` checks."""
    name, sound = values.get("name"), values.get("sound")
    pitched = values.get("pitched")
    problems: list[str] = []
    if "name" in values and (problem := TrackName.problem(name)) is not None:
        problems.append(f"{where}.name: {problem}")
    if "sound" in values and (problem := _sound_ref_problem(sound)) is not None:
        problems.append(f"{where}.sound: must be <instrument> or <instrument>:<name>; {problem}")
    if "pitched" in values and not isinstance(pitched, bool):
        problems.append(f"{where}.pitched: must be true or false, got {pitched!r}")
    return problems


def unpitched_problems(notes: Sequence[tuple[int, Note]], where: str) -> list[str]:
    """Check an unpitched track's notes, given with their indexes: each pitch selects a key of
    the track's sound, such as a drum in a kit, and a key number has no fraction.
    """
    return [
        (
            f"{where}.notes[{index}].pitch: an unpitched track's pitches are key numbers and "
            f"must be whole, got {note.pitch!r}"
        )
        for index, note in notes
        if not isinstance(note.pitch, int)
    ]


def _sound_ref_problem(value: object) -> str | None:
    if not isinstance(value, str):
        return f"got {value!r}"
    if (problem := Identifier.problem(value.partition(":")[0])) is not None:
        return f"the instrument name {problem}"
    try:
        parse_sound_ref(value)
    except ValueError as error:
        return str(error)
    return None


def notes_problems(notes: object, where: str) -> list[str]:
    """Check that a track's notes are a non-empty list, not the notes themselves."""
    if not isinstance(notes, list | tuple) or not notes:
        return [f"{where}.notes: must list at least one note"]
    return []


def track_problems(values: Mapping[str, object], where: str) -> list[str]:
    """Check every field of a track built in code, whose notes are objects. Automation is checked
    where it is built, by `automation_problems`."""
    problems = track_field_problems(values, where)
    notes = values["notes"]
    problems += notes_problems(notes, where)
    if isinstance(notes, list | tuple):
        items = cast("Sequence[object]", notes)
        problems += [
            f"{where}.notes[{index}]: must be a Note, got {note!r}"
            for index, note in enumerate(items)
            if not isinstance(note, Note)
        ]
        if values.get("pitched") is False:
            valid = [(i, note) for i, note in enumerate(items) if isinstance(note, Note)]
            problems += unpitched_problems(valid, where)
    if "effects" in values:
        problems += effects_problems(values["effects"], where)
    return problems


def effects_problems(effects: object, where: str) -> list[str]:
    """Check that a track's effects are a list of recipe names."""
    if not isinstance(effects, list | tuple):
        return [f"{where}.effects: must be a list of effect recipe names, got {effects!r}"]
    return [
        f"{where}.effects[{index}]: must be non-empty text, got {entry!r}"
        for index, entry in enumerate(effects)
        if not (isinstance(entry, str) and entry)
    ]


def song_field_problems(
    values: Mapping[str, object], where: str, *, group: str = "tracks", noun: str = "track"
) -> list[str]:
    """Check a song's bpm and that its members are a non-empty list, not the members themselves."""
    bpm, items = values.get("bpm"), values.get(group)
    problems: list[str] = []
    if "bpm" in values and not (is_number(bpm) and bpm > 0):
        problems.append(f"{field_path(where, 'bpm')}: must be a positive number, got {bpm!r}")
    if group in values and (not isinstance(items, list | tuple) or not items):
        problems.append(f"{field_path(where, group)}: must list at least one {noun}")
    return problems


def duplicate_name_problems(
    values: Sequence[Named], where: str, *, group: str = "tracks", noun: str = "track"
) -> list[str]:
    # Names become filenames, and macOS treats names differing only in case as the same file.
    problems: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value.name.casefold() in seen:
            problems.append(f"{field_path(where, group)}: duplicate {noun} name {value.name!r}")
        seen.add(value.name.casefold())
    return problems


# The plain-data form of the timed values, shared by the song and graph records so both write a
# note in one shape and one spelling of its numbers.


class NoteData(TypedDict):
    """A note's plain-data form, the song format's own shape for it."""

    at: float | str
    pitch: float
    length: float | str
    velocity: int


def plain_number(value: float) -> float:
    """Return a number in one spelling, so equal values write equal text: an integral number as an
    int, any other as a float.
    """
    return int(value) if float(value).is_integer() else float(value)


def note_to_data(note: Note) -> NoteData:
    return {
        "at": position_to_data(note.at),
        "pitch": note.pitch,
        "length": duration_to_data(note.length),
        "velocity": note.velocity,
    }
