"""Performances: what an instrument plays for one track, as events in samples."""

from dataclasses import dataclass
from enum import StrEnum
from typing import cast

from poser.core.automation import CONTROL_MAX, Point, Target, Timed, breakpoints
from poser.core.graph import Graph
from poser.core.jsonvalue import JsonValue, json_object
from poser.core.rules import is_int, is_number, is_pitch, normal_pitch
from poser.core.timeline import Position, Timeline, position_text


class PitchSupport(StrEnum):
    """Which pitches an instrument plays, and so which performances it can receive."""

    SEMITONES = "semitones"  # Only whole pitches 0 to 127, as MIDI note numbers.
    CONTINUOUS = "continuous"  # Any pitch from 0 to 127.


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
    pitch: float  # 0 to 127; an integral pitch is stored as an int, any other as a float.

    def __post_init__(self) -> None:
        _check_int("NoteOff", "sample", self.sample, 0, None)
        _check_pitch("NoteOff", self.pitch)
        object.__setattr__(self, "pitch", normal_pitch(self.pitch))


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
    pitch: float  # 0 to 127; an integral pitch is stored as an int, any other as a float.
    velocity: int  # 1 to 127

    def __post_init__(self) -> None:
        _check_int("NoteOn", "sample", self.sample, 0, None)
        _check_pitch("NoteOn", self.pitch)
        _check_int("NoteOn", "velocity", self.velocity, 1, 127)
        object.__setattr__(self, "pitch", normal_pitch(self.pitch))


type Event = NoteOff | Control | NoteOn


def _rank(event: Event) -> int:
    """Return an event's place among events at one sample: note-offs first, then controller
    changes, then note-ons, so a repeated pitch retriggers."""
    match event:
        case NoteOff():
            return 0
        case Control():
            return 1
        case NoteOn():
            return 2


@dataclass(frozen=True)
class Performance:
    samples: int  # The render length; every event's sample is below it.
    events: tuple[Event, ...]

    def __post_init__(self) -> None:
        _check_int("Performance", "samples", self.samples, 1, None)
        if not isinstance(self.events, tuple):
            raise ValueError(f"Performance.events must be a tuple, got {self.events!r}")
        previous: tuple[int, int] | None = None
        for index, event in enumerate(cast("tuple[object, ...]", self.events)):
            if not isinstance(event, NoteOff | Control | NoteOn):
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
                    "sample, then note-offs, controller changes, and note-ons"
                )
            previous = order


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


def perform(graph: Graph, timed: Timed) -> Performance:
    """Return what the member's instrument plays, over the graph's stem length.

    Times snap to whole samples, so float error, as in beats 0.1 + 0.2 against 0.3, cannot place
    a note-off just after the note-on it should precede. A note ends at least one sample after it
    starts, and a note still sounding at the render's end gets no note-off. Samples count from the
    render start.
    """
    timeline = graph.timeline
    events: list[Event] = []
    for note in timed.notes:
        start = timeline.sample(note.at)
        end = max(timeline.sample(timeline.end(note.at, note.length)), start + 1)
        events.append(NoteOn(start, note.pitch, note.velocity))
        if end < timeline.frames:
            events.append(NoteOff(end, note.pitch))
    events.extend(_control_events(timeline, timed))
    events.sort(key=lambda event: (event.sample, _rank(event)))
    return Performance(timeline.frames, tuple(events))


@dataclass(frozen=True)
class PitchProblem:
    """Why an instrument cannot play a member's notes."""

    detail: str  # Names the first offending note's beat and pitch, and how many notes are affected.


def perform_for(graph: Graph, timed: Timed, pitches: PitchSupport) -> Performance | PitchProblem:
    """Return what the member's instrument plays, or the problem when it cannot play the pitches.

    The render path builds every track's performance here, so an instrument declaring anything
    but `CONTINUOUS` receives only whole pitches. `Performance` is public, so code outside the
    render path can still build a fractional one; the instrument's own conversion is the backstop.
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
    return perform(graph, timed)


def _event_to_data(event: Event) -> JsonValue:
    match event:
        case NoteOff(sample, pitch):
            return ["off", sample, pitch]
        case Control(sample, control, value):
            return ["cc", sample, control, value]
        case NoteOn(sample, pitch, velocity):
            return ["on", sample, pitch, velocity]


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
    # A pitch is any number; every other field is an integer.
    pitch_at = 1 if tag in ("off", "on") else None
    if not all(
        is_number(field) if index == pitch_at else is_int(field)
        for index, field in enumerate(fields)
    ):
        raise ValueError(
            f"an event's pitch must be a number and its other fields integers, got {value!r}"
        )
    numbers = cast("list[int]", fields)
    match tag, numbers:
        case "off", [sample, pitch]:
            return NoteOff(sample, pitch)
        case "cc", [sample, control, level]:
            return Control(sample, control, level)
        case "on", [sample, pitch, velocity]:
            return NoteOn(sample, pitch, velocity)
        case _:
            raise ValueError(f"unknown event {value!r}")


def performance_from_data(value: object) -> Performance:
    """Return the performance that `performance_to_data` gave as `value`, or raise ValueError."""
    fields = json_object(value)
    if fields is None or set(fields) != {"samples", "events"}:
        raise ValueError(f"a performance must be an object with samples and events, got {value!r}")
    samples, events = fields["samples"], fields["events"]
    if not is_int(samples) or not isinstance(events, list):
        raise ValueError(f"malformed performance: {value!r}")
    return Performance(samples, tuple(_event_from_data(event) for event in events))
