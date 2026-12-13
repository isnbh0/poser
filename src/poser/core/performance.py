"""Performances: what an instrument plays for one track, as events in samples."""

import math
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import pairwise
from typing import cast

from poser.core.automation import CONTROL_MAX, Point, Target, Timed, breakpoints
from poser.core.graph import Graph
from poser.core.jsonvalue import JsonValue, json_object
from poser.core.rules import (
    EXPRESSION_RANGES,
    ExpressionKind,
    Note,
    is_int,
    is_number,
    is_pitch,
    normal_pitch,
)
from poser.core.timeline import Position, Timeline, position_text


class PitchSupport(StrEnum):
    """Which pitches an instrument plays, and so which performances it can receive."""

    SEMITONES = "semitones"  # Only whole pitches 0 to 127, as MIDI note numbers.
    CONTINUOUS = "continuous"  # Any pitch from 0 to 127.


class Voices(StrEnum):
    """How a sound plays notes that overlap at one pitch."""

    PER_PITCH = "per_pitch"  # One voice per pitch: a later note of a pitch cuts the earlier one.
    PER_NOTE = "per_note"  # Every note has its own voice, so overlapping notes both sound.


def _check_int(owner: str, field: str, value: object, low: int, high: int | None) -> None:
    if not (is_int(value) and value >= low and (high is None or value <= high)):
        bounds = f"from {low} to {high}" if high is not None else f"of at least {low}"
        raise ValueError(f"{owner}.{field} must be an integer {bounds}, got {value!r}")


def _check_pitch(owner: str, value: object) -> None:
    if not is_pitch(value):
        raise ValueError(f"{owner}.pitch must be a number from 0 to 127, got {value!r}")


@dataclass(frozen=True)
class NoteOff:
    sample: int
    voice: int  # The voice of the note-on it ends.

    def __post_init__(self) -> None:
        _check_int("NoteOff", "sample", self.sample, 0, None)
        _check_int("NoteOff", "voice", self.voice, 0, None)


@dataclass(frozen=True)
class Control:
    sample: int
    control: int  # 0 to CONTROL_MAX (119)
    value: int  # 0 to 127

    def __post_init__(self) -> None:
        _check_int("Control", "sample", self.sample, 0, None)
        _check_int("Control", "control", self.control, 0, CONTROL_MAX)
        _check_int("Control", "value", self.value, 0, 127)


@dataclass(frozen=True)
class NoteOn:
    sample: int
    voice: int  # Each note-on starts a new voice, numbered from 0 in note-on order.
    pitch: float  # 0 to 127; an integral pitch is stored as an int, any other as a float.
    velocity: int  # 1 to 127

    def __post_init__(self) -> None:
        _check_int("NoteOn", "sample", self.sample, 0, None)
        _check_int("NoteOn", "voice", self.voice, 0, None)
        _check_pitch("NoteOn", self.pitch)
        _check_int("NoteOn", "velocity", self.velocity, 1, 127)
        object.__setattr__(self, "pitch", normal_pitch(self.pitch))


@dataclass(frozen=True)
class Expression:
    """A note expression: `kind` moves to `value` on the sounding `voice` at `sample`. Bend is in
    semitones from -48 to 48; pressure and timbre run from 0 to 1."""

    sample: int
    voice: int
    kind: ExpressionKind
    value: float

    def __post_init__(self) -> None:
        _check_int("Expression", "sample", self.sample, 0, None)
        _check_int("Expression", "voice", self.voice, 0, None)
        if not isinstance(self.kind, ExpressionKind):
            raise ValueError(f"Expression.kind must be an ExpressionKind, got {self.kind!r}")
        low, high = EXPRESSION_RANGES[self.kind]
        if not (is_number(self.value) and low <= self.value <= high):
            raise ValueError(
                f"Expression.value of {self.kind} must be a number from {low:g} to {high:g}, "
                f"got {self.value!r}"
            )
        object.__setattr__(self, "value", float(self.value))


type Event = NoteOff | Control | NoteOn | Expression


def _rank(event: Event) -> int:
    """Return an event's place among events at one sample: note-offs first, then controller
    changes, then note-ons, then expressions, so a repeated pitch retriggers and an expression at
    a note's start applies to that note."""
    match event:
        case NoteOff():
            return 0
        case Control():
            return 1
        case NoteOn():
            return 2
        case Expression():
            return 3


@dataclass(frozen=True)
class Performance:
    """What an instrument plays: events in order of sample, then note-offs, controller changes,
    note-ons, and expressions.

    Voice laws: each `NoteOn` introduces a new voice, numbered from 0 in note-on order. A voice
    has at most one `NoteOff`, at a later sample than its `NoteOn`; a voice without one sounds to
    the end of the performance. An `Expression` names a voice sounding at its sample: at or after
    its note-on, and before its note-off if it has one.
    """

    samples: int  # The render length; every event's sample is below it.
    events: tuple[Event, ...]

    def __post_init__(self) -> None:
        _check_int("Performance", "samples", self.samples, 1, None)
        if not isinstance(self.events, tuple):
            raise ValueError(f"Performance.events must be a tuple, got {self.events!r}")
        previous: tuple[int, int] | None = None
        started: dict[int, int] = {}  # Each voice's note-on sample.
        ended: set[int] = set()
        for index, event in enumerate(cast("tuple[object, ...]", self.events)):
            if not isinstance(event, NoteOff | Control | NoteOn | Expression):
                raise ValueError(f"Performance.events[{index}] must be an event, got {event!r}")
            if event.sample >= self.samples:
                raise ValueError(
                    f"Performance.events[{index}] is at sample {event.sample}, "
                    f"past the {self.samples} samples"
                )
            order = (event.sample, _rank(event))
            if previous is not None and order < previous:
                raise ValueError(
                    f"Performance.events[{index}] is out of order: events are ordered by "
                    "sample, then note-offs, controller changes, note-ons, and expressions"
                )
            previous = order
            if problem := _voice_problem(event, started, ended):
                raise ValueError(f"Performance.events[{index}] {problem}")


def _voice_problem(event: Event, started: dict[int, int], ended: set[int]) -> str | None:
    """Apply a note event to the voices so far, and return how it breaks the voice laws, if it
    does."""
    match event:
        case NoteOn():
            if event.voice != len(started):
                return f"starts voice {event.voice}, but the next voice is {len(started)}"
            started[event.voice] = event.sample
        case NoteOff():
            if event.voice not in started:
                return f"ends voice {event.voice}, which has no note-on before it"
            if event.voice in ended:
                return f"ends voice {event.voice}, which already has a note-off"
            if event.sample <= started[event.voice]:
                return f"ends voice {event.voice} at or before its note-on"
            ended.add(event.voice)
        case Expression():
            if event.voice not in started:
                return f"names voice {event.voice}, which has no note-on before it"
            if event.voice in ended:
                return f"names voice {event.voice}, which is not sounding at its sample"
        case Control():
            pass
    return None


def _control_sample(timeline: Timeline, position: Position) -> int:
    """Return the sample of a controller event, held at the render's first sample when it falls
    before it. An event past the render's end is dropped by `_control_events`."""
    return _clamp_sample(timeline.sample(position))


def _clamp_sample(sample: int) -> int:
    return max(sample, 0)


def _ramp_events(timeline: Timeline, target: Target, start: Point, end: Point) -> list[Control]:
    """Return one event per value along a linear segment, at the point where the line rounds to it.

    The segment's start value is the start point's own event, so values run from one past it.
    """
    first, last = int(cast("float", start.value)), int(cast("float", end.value))
    span = abs(last - first)
    direction = 1 if last > first else -1
    return [
        Control(
            _control_sample(timeline, timeline.interpolate(start.at, end.at, (step - 0.5) / span)),
            target.number,
            first + direction * step,
        )
        for step in range(1, int(span) + 1)
    ]


def _control_events(timeline: Timeline, timed: Timed) -> list[Control]:
    """Return a member's automation as controller events in time order.

    Each lane holds its first value from the render start, as automation does in a DAW, so a
    change at a note's start is already in place when the note begins. A point before the render
    start, and a ramp's values before it, land on its first sample, where the last per controller
    wins, so a lane starts at its value there. Linear segments expand to one event per value. Per
    controller, only the last event at a sample is kept, and an event that repeats the
    controller's current value is dropped. Events at one sample run in controller order.
    """
    events: list[Control] = []
    for target, lane in timed.automation.pairs:
        points = lane.points
        samples = breakpoints(lane, timeline)
        for index, point in enumerate(points):
            value = int(cast("float", point.value))  # A controller lane holds integers.
            events.append(Control(_clamp_sample(samples[index]), target.number, value))
            if index == 0:
                events.append(Control(0, target.number, value))
            if point.shape == "linear":
                # The timing laws guarantee a later point.
                events.extend(_ramp_events(timeline, target, point, points[index + 1]))
    events = [event for event in events if event.sample < timeline.frames]
    events.sort(key=lambda event: (event.sample, event.control))

    last_at_sample = {
        (event.sample, event.control): position for position, event in enumerate(events)
    }
    kept: list[Control] = []
    current: dict[int, int] = {}
    for position, event in enumerate(events):
        if (
            last_at_sample[(event.sample, event.control)] != position
            or current.get(event.control) == event.value
        ):
            continue
        current[event.control] = event.value
        kept.append(event)
    return kept


@dataclass
class _Played:
    """A note as the performance plays it: its samples, and where truncation leaves its end."""

    index: int  # Authored order.
    start: int
    end: int | None  # None while the note sounds to the render's end.
    note: Note
    dropped: bool = False


@dataclass(frozen=True)
class Truncation:
    """A note a `per_pitch` sound cut short, or dropped, because a later note of its pitch
    started while it sounded."""

    pitch: float
    at: Position  # Where the earlier note starts, as the song places it.
    cut_at: Position  # Where the later note starts; `at` itself when the earlier note is dropped.
    samples_removed: int  # From the note's end, or from the render's end if it had none.
    expressions_removed: int  # Expression events after the note's new end.


@dataclass(frozen=True)
class Performed:
    """A member's performance, with the truncations that shaped it."""

    performance: Performance
    truncations: tuple[Truncation, ...]


def _played_notes(graph: Graph, timed: Timed) -> list[_Played]:
    """Return the member's notes in voice order: start sample, then pitch, then authored order."""
    timeline = graph.timeline
    played: list[_Played] = []
    for index, note in enumerate(timed.notes):
        start = timeline.sample(note.at)
        end = max(timeline.sample(timeline.end(note.at, note.length)), start + 1)
        played.append(_Played(index, start, end if end < timeline.frames else None, note))
    played.sort(key=lambda item: (item.start, item.note.pitch, item.index))
    return played


# The value step of a linear expression segment, as a fraction of its kind's range: 1/128 of the
# 0 to 1 range for pressure and timbre, and 1/64 of a semitone for bend.
EXPRESSION_STEPS: dict[ExpressionKind, float] = {
    ExpressionKind.BEND: 1 / 64,
    ExpressionKind.PRESSURE: 1 / 128,
    ExpressionKind.TIMBRE: 1 / 128,
}


def _expression_events(
    timeline: Timeline, played: _Played, kind: ExpressionKind, voice: int
) -> list[Expression]:
    """Return one note's events of one expression kind, in sample order, with each sample's last
    value kept and a value that repeats the current one dropped. Events past the render's end are
    dropped; events at or after the note's own end are kept, for the caller to cut."""
    note = played.note
    points = note.expressions[kind]
    step = EXPRESSION_STEPS[kind]
    places = [timeline.end(note.at, point.at) for point in points]
    raw: list[tuple[int, float]] = [(played.start, points[0].value)]
    for index, point in enumerate(points):
        raw.append((timeline.sample(places[index]), point.value))
        if point.shape == "linear":
            # The timing laws guarantee a later point.
            first, last = point.value, points[index + 1].value
            # Rounding first keeps a span such as 0.3 semitone from landing one step high.
            count = max(1, math.ceil(round(abs(last - first) / step, 9)))
            for number in range(1, count + 1):
                fraction = (number - 0.5) / count
                place = timeline.interpolate(places[index], places[index + 1], fraction)
                value = last if number == count else first + number * (last - first) / count
                raw.append((timeline.sample(place), value))
    raw = [(sample, value) for sample, value in raw if sample < timeline.frames]
    raw.sort(key=lambda event: event[0])  # Stable: later events of one sample stay later.
    last_at_sample = {sample: position for position, (sample, _) in enumerate(raw)}
    kept: list[Expression] = []
    current: float | None = None
    for position, (sample, value) in enumerate(raw):
        if last_at_sample[sample] != position or value == current:
            continue
        current = value
        kept.append(Expression(sample, voice, kind, value))
    return kept


def _truncate(played: list[_Played], frames: int) -> list[tuple[_Played, Truncation]]:
    """Cut each note that a later note of its pitch starts over, at that note's start, as a
    DAW's overlap removal does. A note that starts with the later one has no length left, so it
    is dropped. Return the cut notes with their truncations in voice order."""
    by_pitch: dict[float, list[_Played]] = {}
    for item in played:
        by_pitch.setdefault(item.note.pitch, []).append(item)
    cut: list[tuple[_Played, Truncation]] = []
    for notes in by_pitch.values():
        for earlier, later in pairwise(notes):
            limit = frames if earlier.end is None else earlier.end
            if later.start >= limit:
                continue
            dropped = earlier.start == later.start
            cut_at = earlier.note.at if dropped else later.note.at
            removed = Truncation(
                earlier.note.pitch, earlier.note.at, cut_at, limit - later.start, 0
            )
            earlier.end = later.start
            earlier.dropped = dropped
            cut.append((earlier, removed))
    cut.sort(key=lambda pair: (pair[0].start, pair[0].note.pitch, pair[0].index))
    return cut


def _perform(graph: Graph, timed: Timed, voices: Voices) -> Performed:
    timeline = graph.timeline
    played = _played_notes(graph, timed)
    cut = _truncate(played, timeline.frames) if voices is Voices.PER_PITCH else []
    removed: dict[int, int] = {}  # Expression events cut from each truncated note, by index.
    events: list[Event] = []
    voice = 0
    for item in played:
        voice_events = [
            event
            for kind in ExpressionKind
            if kind in item.note.expressions
            for event in _expression_events(timeline, item, kind, voice)
        ]
        if item.end is not None:
            cut_off = sum(event.sample >= item.end for event in voice_events)
            voice_events = [event for event in voice_events if event.sample < item.end]
            removed[item.index] = cut_off
        if item.dropped:
            continue
        events.append(NoteOn(item.start, voice, item.note.pitch, item.note.velocity))
        if item.end is not None:
            events.append(NoteOff(item.end, voice))
        events.extend(voice_events)
        voice += 1
    events.extend(_control_events(timeline, timed))
    events.sort(key=lambda event: (event.sample, _rank(event)))
    truncations = tuple(
        replace(truncation, expressions_removed=removed[note.index]) for note, truncation in cut
    )
    return Performed(Performance(timeline.frames, events=tuple(events)), truncations)


def perform(graph: Graph, timed: Timed) -> Performance:
    """Return what the member's instrument plays, over the graph's stem length, with every note
    its own voice.

    Times snap to whole samples, so float error, as in beats 0.1 + 0.2 against 0.3, cannot place
    a note-off just after the note-on it should precede. A note ends at least one sample after it
    starts, and a note still sounding at the render's end gets no note-off. Samples count from the
    render start. Voices number the notes in the order of start sample, then pitch, then authored
    order, so equal songs give equal performances.

    A note's expressions become `Expression` events on its voice. Each kind holds its first
    point's value from the note-on, which gets an event at the note's start sample, and each point
    emits its own value at its sample. A `linear` point ramps to the next with the midpoint rule:
    a segment from `v0` to `v1` splits into `n = max(1, ceil(|v1 - v0| / step))` equal steps (the
    quotient rounded to 9 decimals first, so float error cannot add a step), and
    step `k` from 1 to `n` carries `v0 + k * (v1 - v0) / n` (the last carries `v1`) at the
    position where the line is halfway into that step, `(k - 0.5) / n` of the way along the
    segment, interpolated in beats when both ends are beats and in seconds otherwise. The step is
    1/128 for pressure and timbre, whose values run from 0 to 1, and 1/64 semitone for bend. Per
    voice and kind, only the last event at a sample is kept, and an event that repeats the kind's
    current value is dropped. An event at or past the performance's end is dropped.
    """
    return _perform(graph, timed, Voices.PER_NOTE).performance


@dataclass(frozen=True)
class PitchProblem:
    """Why an instrument cannot play a member's notes."""

    detail: str  # Names the first offending note's beat and pitch, and how many notes are affected.


@dataclass(frozen=True)
class ExpressionProblem:
    """Why a sound cannot play a member's notes: they use expressions it does not declare."""

    detail: str  # Names the undeclared kinds, the first offending note's position, and the count.


def perform_for(
    graph: Graph,
    timed: Timed,
    pitches: PitchSupport,
    voices: Voices,
    expressions: frozenset[ExpressionKind],
) -> Performed | PitchProblem | ExpressionProblem:
    """Return what the member's instrument plays on a sound with these voices and expressions, or
    the problem when it cannot play the pitches or a note's expressions.

    The render path builds every track's performance here, so an instrument declaring anything
    but `CONTINUOUS` receives only whole pitches, and a sound receives `Expression` events only
    of the kinds it declares. `Performance` is public, so code outside the render path can still
    build a fractional pitch or an undeclared expression; the instrument's own conversion is the
    backstop.

    On a `per_pitch` sound, a note that a later note of its pitch starts over ends at that note's
    start, and the truncations come back with the performance; its expression events after the
    new end are dropped and counted. A `per_note` sound receives overlaps unchanged.
    """
    if pitches is not PitchSupport.CONTINUOUS:
        fractional = [note for note in timed.notes if not isinstance(note.pitch, int)]
        if fractional:
            first = min(fractional, key=lambda note: graph.timeline.seconds(note.at))
            count = len(fractional)
            notes = "1 note is" if count == 1 else f"{count} notes are"
            return PitchProblem(
                f"plays only whole MIDI pitches; {notes} fractional, first at "
                f"{position_text(first.at)} with pitch {first.pitch}"
            )
    undeclared = [
        note for note in timed.notes if any(kind not in expressions for kind in note.expressions)
    ]
    if undeclared:
        first = min(undeclared, key=lambda note: graph.timeline.seconds(note.at))
        kinds = sorted(
            {
                str(kind)
                for note in undeclared
                for kind in note.expressions
                if kind not in expressions
            }
        )
        count = len(undeclared)
        notes = "1 note uses" if count == 1 else f"{count} notes use"
        label, pronoun = ("expression", "it") if len(kinds) == 1 else ("expressions", "them")
        return ExpressionProblem(
            f"does not honor the note {label} {', '.join(kinds)}; {notes} {pronoun}, first at "
            f"{position_text(first.at)} with pitch {first.pitch}; remove the expression or use a "
            "sound that honors it (see the instrument's guide)"
        )
    return _perform(graph, timed, voices)


def _event_to_data(event: Event) -> JsonValue:
    match event:
        case NoteOff(sample=sample, voice=voice):
            return ["off", sample, voice]
        case Control(sample=sample, control=control, value=value):
            return ["cc", sample, control, value]
        case NoteOn(sample=sample, voice=voice, pitch=pitch, velocity=velocity):
            return ["on", sample, voice, pitch, velocity]
        case Expression(sample=sample, voice=voice, kind=kind, value=value):
            return ["ex", sample, voice, str(kind), value]


def performance_to_data(performance: Performance) -> JsonValue:
    """Return a performance as JSON data, the inverse of `performance_from_data`."""
    return {
        "samples": performance.samples,
        "events": [_event_to_data(event) for event in performance.events],
    }


def _event_from_data(value: object) -> Event:
    if not isinstance(value, list) or not value:
        raise ValueError(f"an event must be a non-empty list, got {value!r}")
    tag, *fields = cast("list[object]", value)
    # Per tag, each field is an integer ("i"), a number ("n"), or an expression kind ("k").
    shapes = {"off": "ii", "cc": "iii", "on": "iini", "ex": "iikn"}
    shape = shapes.get(tag) if isinstance(tag, str) else None
    if shape is None:
        raise ValueError(f"unknown event {value!r}")
    kinds = {str(kind) for kind in ExpressionKind}
    checks = {
        "i": is_int,
        "n": is_number,
        "k": lambda field: isinstance(field, str) and field in kinds,
    }
    if len(fields) != len(shape) or not all(
        checks[code](field) for code, field in zip(shape, fields, strict=True)
    ):
        raise ValueError(
            f"an event's pitch and expression value must be numbers, its kind an expression "
            f"kind, and its other fields integers, got {value!r}"
        )
    match tag, fields:
        case "off", [sample, voice]:
            return NoteOff(cast("int", sample), cast("int", voice))
        case "cc", [sample, control, level]:
            return Control(cast("int", sample), cast("int", control), cast("int", level))
        case "on", [sample, voice, pitch, velocity]:
            return NoteOn(
                cast("int", sample), cast("int", voice), cast("float", pitch), cast("int", velocity)
            )
        case _:
            sample, voice, kind, level = fields
            return Expression(
                cast("int", sample),
                cast("int", voice),
                ExpressionKind(cast("str", kind)),
                cast("float", level),
            )


def performance_from_data(value: object) -> Performance:
    """Return the performance that `performance_to_data` gave as `value`, or raise ValueError."""
    fields = json_object(value)
    if fields is None or set(fields) != {"samples", "events"}:
        raise ValueError(f"a performance must be an object with samples and events, got {value!r}")
    samples, events = fields["samples"], fields["events"]
    if not is_int(samples) or not isinstance(events, list):
        raise ValueError(f"malformed performance: {value!r}")
    return Performance(samples, tuple(_event_from_data(event) for event in events))
