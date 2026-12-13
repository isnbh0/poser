"""Automation lanes: values that change over time on a node's controllers, and on gains.

A `Point` is a value at a position, and a `Lane` is a list of points. A `step` point holds its
value until the next point, and a `linear` point ramps to the next point. Before its first point a
lane holds that point's value. `Automation` maps each target to its lane, so a repeated target
cannot be written. A lane may have points anywhere on the timeline, including before the render
start or after the window's end: the lane's value at the render start is what plays first, and
changes past the end are dropped. The timeline's laws (strictly increasing points, no trailing
`linear` point) are checked with the other timing laws, because ordering points that sit at markers
needs the timeline.

The automation targets are `cc:<n>`, a MIDI controller from 0 to 119, whose values are integers
from 0 to 127. Pan, effect parameters, and named instrument parameters are the next targets. Each
needs its port (Mixer, Effect, Instrument) to accept a lane.

A gain is a number of decibels or a gain lane, whose point values are decibels or `"off"`, silence.
It is written in a `gain` field, never in `automation`. `breakpoints` resolves a lane's points to
integer samples for controllers and gains alike, and `envelope` turns a gain lane into the linear
amplitude of every frame of the render span. Nothing else evaluates a gain lane.
"""

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict, cast, override

from poser.core.errors import SongError
from poser.core.jsonvalue import JsonValue
from poser.core.rules import (
    GAIN_MAX_DB,
    GAIN_MIN_DB,
    Note,
    Shape,
    gain_db_problems,
    is_int,
    is_number,
    is_shape,
    plain_number,
)
from poser.core.timeline import (
    Extent,
    Position,
    PositionLike,
    Step,
    Timeline,
    duration_to_data,
    parse_position,
    placement_problems,
    position_problem,
    position_text,
    position_to_data,
)

if TYPE_CHECKING:
    import numpy as np

# MIDI controllers 120 to 127 are channel mode messages, such as All Notes Off, not controls.
CONTROL_MAX = 119
CONTROL_VALUE_MAX = 127
# A gain point's value is a number of decibels, or silence.
type PointValue = float | Literal["off"]
OFF: Literal["off"] = "off"

_TARGET = re.compile(r"cc:(0|[1-9][0-9]*)")


@dataclass(frozen=True)
class Target:
    """What a lane controls: controller `number` of an instrument track. Written `cc:74`."""

    number: int

    def __post_init__(self) -> None:
        if not (is_int(self.number) and 0 <= self.number <= CONTROL_MAX):
            raise ValueError(
                f"Target.number must be an integer from 0 to {CONTROL_MAX}, got {self.number!r}"
            )

    @property
    def text(self) -> str:
        return f"cc:{self.number}"


def target_problem(value: object, where: str) -> str | None:
    """Return why `value` is not a target, or None when it is one."""
    if isinstance(value, Target):
        return None
    if value == "gain":
        return f"{where}: gain is not an automation target; give a number or points in `gain`"
    found = _TARGET.fullmatch(value) if isinstance(value, str) else None
    if found is None or int(found.group(1)) > CONTROL_MAX:
        return f"{where}: must be a target, cc:<n> with n from 0 to {CONTROL_MAX}, got {value!r}"
    return None


def parse_target(value: object, where: str) -> Target:
    """Return the target `value` stands for: a `Target` or text such as `"cc:74"`. Raises SongError
    naming `where` for anything else."""
    if (problem := target_problem(value, where)) is not None:
        raise SongError([problem])
    if isinstance(value, Target):
        return value
    return Target(int(cast("str", value)[3:]))


class PointData(TypedDict):
    """A point's plain-data form; `shape` is present only when it is not `step`."""

    at: float | str
    value: PointValue
    shape: NotRequired[Shape]


@dataclass(frozen=True, init=False)
class Point:
    """A value at a position. The constructor reads `at` as a position: a number of beats, text
    such as `"250ms"`, or a `Beats`, `Seconds`, or `FromMarker`. A controller lane's values are
    integers; a gain lane's are decibels or `"off"`."""

    at: Position
    value: PointValue
    shape: Shape = "step"

    def __init__(self, at: PositionLike, value: PointValue, shape: Shape = "step") -> None:
        if problems := point_problems({"at": at, "value": value, "shape": shape}, "Point"):
            raise SongError(problems)
        object.__setattr__(self, "at", parse_position(at, "Point.at"))
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "shape", shape)


def point_problems(values: Mapping[str, object], where: str) -> list[str]:
    """Check the fields of a point present in `values`. A value's range depends on its target, so
    `automation_problems` checks it."""
    problems: list[str] = []
    if "at" in values and (problem := position_problem(values["at"], f"{where}.at")):
        problems.append(problem)
    if "value" in values and not (is_number(values["value"]) or values["value"] == OFF):
        hint = (
            f'; YAML reads a bare off as false; write "{OFF}"' if values["value"] is False else ""
        )
        problems.append(
            f"{where}.value: must be a number or {OFF!r}, got {values['value']!r}{hint}"
        )
    if "shape" in values and not is_shape(values["shape"]):
        problems.append(f"{where}.shape: must be step or linear, got {values['shape']!r}")
    return problems


@dataclass(frozen=True, init=False)
class Lane:
    """One target's points, in the order the timeline laws then check."""

    points: tuple[Point, ...]

    def __init__(self, points: Sequence[Point]) -> None:
        items = tuple(points) if isinstance(points, list | tuple) else None
        if items is None or not items:
            raise SongError([f"Lane.points: must list at least one point, got {points!r}"])
        if bad := [
            f"Lane.points[{index}]: must be a Point, got {point!r}"
            for index, point in enumerate(items)
            if not isinstance(point, Point)
        ]:
            raise SongError(bad)
        object.__setattr__(self, "points", items)


type Gain = float | Lane
type AutomationLike = Mapping[str, Sequence[Point] | Lane] | Mapping[Target, Sequence[Point] | Lane]


def lane_value_problems(lane: Lane, where: str) -> list[str]:
    """Check that every value of a lane suits its target, which is `cc:<n>` for now: an integer
    from 0 to 127. A later target takes the target as a parameter."""
    return [
        f"{where}[{index}].value: must be an integer from 0 to {CONTROL_VALUE_MAX}, "
        f"got {point.value!r}"
        for index, point in enumerate(lane.points)
        if not (is_int(point.value) and 0 <= point.value <= CONTROL_VALUE_MAX)
    ]


def automation_problems(value: object, where: str) -> list[str]:
    """Check a track's automation as built in code: a mapping of targets to lanes or point lists.

    Rejects a bad target, a repeated target, a lane that is not points, and a value out of range.
    """
    if isinstance(value, Automation):
        return []
    if not isinstance(value, Mapping):
        return [f"{where}: must be a mapping of targets to points, got {value!r}"]
    problems: list[str] = []
    seen: set[Target] = set()
    for key, raw in cast("Mapping[object, object]", value).items():
        location = f"{where}.{key.text if isinstance(key, Target) else key}"
        if (problem := target_problem(key, location)) is not None:
            problems.append(problem)
            continue
        target = parse_target(key, location)
        if target in seen:
            problems.append(f"{location}: target given twice")
        seen.add(target)
        if isinstance(raw, Lane):
            lane: Lane | None = raw
        else:
            try:
                lane = Lane(cast("Sequence[Point]", raw))
            except SongError as error:
                problems += [problem.replace("Lane.points", location) for problem in error.problems]
                lane = None
        if lane is not None:
            problems += lane_value_problems(lane, location)
    return problems


@dataclass(frozen=True, init=False)
class Automation(Mapping[Target, Lane]):
    """A track's lanes, in authored order, each target at most once."""

    pairs: tuple[tuple[Target, Lane], ...]

    def __init__(self, lanes: AutomationLike | None = None) -> None:
        if isinstance(lanes, Automation):
            object.__setattr__(self, "pairs", lanes.pairs)
            return
        items: Mapping[object, object] = (
            {} if lanes is None else cast("Mapping[object, object]", lanes)
        )
        if problems := automation_problems(items, "Automation"):
            raise SongError(problems)
        pairs: list[tuple[Target, Lane]] = []
        for key, raw in items.items():
            lane = raw if isinstance(raw, Lane) else Lane(cast("Sequence[Point]", raw))
            pairs.append((parse_target(key, "Automation"), lane))
        object.__setattr__(self, "pairs", tuple(pairs))

    @override
    def __getitem__(self, target: Target) -> Lane:
        for key, lane in self.pairs:
            if key == target:
                return lane
        raise KeyError(target)

    @override
    def __iter__(self) -> Iterator[Target]:
        return iter(target for target, _ in self.pairs)

    @override
    def __len__(self) -> int:
        return len(self.pairs)


NO_AUTOMATION = Automation()


def automation_to_data(automation: Automation) -> dict[str, list[PointData]]:
    """Return the lanes as plain data in the song format's shape, in authored order."""
    return {
        target.text: [_point_to_data(point) for point in lane.points]
        for target, lane in automation.pairs
    }


def lane_to_data(lane: Lane) -> list[PointData]:
    """Return a lane's points as plain data."""
    return [_point_to_data(point) for point in lane.points]


def gain_value(gain: Gain) -> Gain:
    """Return a lane as it is and a number as a float."""
    return gain if isinstance(gain, Lane) else float(gain)


def gain_to_data(gain: Gain) -> float | list[PointData]:
    """Return a gain as plain data: a number written in the one spelling, or its points."""
    return lane_to_data(gain) if isinstance(gain, Lane) else plain_number(gain)


def _point_to_data(point: Point) -> PointData:
    data: PointData = {"at": position_to_data(point.at), "value": point.value, "shape": point.shape}
    if point.shape == "step":
        del data["shape"]
    return data


class Timed(Protocol):
    """A song's or graph's member that carries notes and automation on the timeline."""

    @property
    def notes(self) -> tuple[Note, ...]: ...

    @property
    def automation(self) -> Automation: ...


def timed_extents(members: Sequence[tuple[str, Timed]]) -> list[Extent]:
    """Return the extents of members' notes and automation points, each located below the
    member's own location, such as `tracks[0]`. The members' values must be valid."""
    extents: list[Extent] = []
    for prefix, member in members:
        extents += [
            Extent(f"{prefix}.notes[{index}].at", note.at, note.length)
            for index, note in enumerate(member.notes)
        ]
        for target, lane in member.automation.pairs:
            extents += [
                Extent(f"{prefix}.automation.{target.text}[{index}].at", point.at)
                for index, point in enumerate(lane.points)
            ]
    return extents


def expression_placement_problems(
    timeline: Timeline, members: Sequence[tuple[str, Timed]]
) -> list[str]:
    """Check the timing of the members' note expressions on a built timeline: each kind's points
    run strictly forward and the last does not ramp (the timeline's ordering law for a series of
    offsets from the note start), and every point resolves to a sample before the note's end
    sample. The members' values must be valid."""
    series: list[list[Step]] = []
    problems: list[str] = []
    for prefix, member in members:
        for index, note in enumerate(member.notes):
            if not note.expressions:
                continue
            where = f"{prefix}.notes[{index}]"
            start = timeline.sample(note.at)
            end = max(timeline.sample(timeline.end(note.at, note.length)), start + 1)
            for kind, points in note.expressions.pairs:
                series.append(
                    [
                        Step(f"{where}.expressions.{kind}[{n}]", point.at, point.shape == "linear")
                        for n, point in enumerate(points)
                    ]
                )
                problems += [
                    f"{where}.expressions.{kind}[{number}].at: must fall before the end of the "
                    f"note at {position_text(note.at)}, got {duration_to_data(point.at)!r}; "
                    "a point that rounds onto the note's end sample is too late"
                    for number, point in enumerate(points)
                    if timeline.sample(timeline.end(note.at, point.at)) >= end
                ]
    return problems + placement_problems(timeline, (), series=series)


def timed_steps(members: Sequence[tuple[str, Timed]]) -> list[list[Step]]:
    """Return each lane of the members' automation as the steps the timeline's ordering law checks,
    each located at its point."""
    return [
        [
            Step(f"{prefix}.automation.{target.text}[{index}]", point.at, point.shape == "linear")
            for index, point in enumerate(lane.points)
        ]
        for prefix, member in members
        for target, lane in member.automation.pairs
    ]


# A level: decibels, or a lane of decibels and `"off"` over time.


def gain_problems(gain: object, where: str) -> list[str]:
    """Check a gain: a number of decibels within the gain range, or a lane whose values are such
    numbers or `"off"`."""
    if isinstance(gain, Lane):
        return [
            f"{where}[{index}].value: must be a number of decibels from {GAIN_MIN_DB} to "
            f"{GAIN_MAX_DB}, or {OFF!r}, got {point.value!r}"
            for index, point in enumerate(gain.points)
            if point.value != OFF and gain_db_problems(point.value, "")
        ]
    return gain_db_problems(gain, where)


def gain_steps(where: str, gain: object) -> list[Step]:
    """Return a gain lane's points as the steps the timeline's ordering law checks, each located
    at its point, or none for a number."""
    if not isinstance(gain, Lane):
        return []
    return [
        Step(f"{where}[{index}]", point.at, point.shape == "linear")
        for index, point in enumerate(gain.points)
    ]


def breakpoints(lane: Lane, timeline: Timeline) -> tuple[int, ...]:
    """Return the samples of a lane's points, relative to the render start. A sample may lie
    before the render start or at or after its end. Controller and gain lanes resolve their
    points through this one function."""
    return tuple(timeline.sample(point.at) for point in lane.points)


@dataclass(frozen=True)
class ResolvedLane:
    """A gain lane on the timeline's sample grid: the breakpoints' samples (not decreasing),
    values, and shapes."""

    samples: tuple[int, ...]
    values: tuple[PointValue, ...]
    shapes: tuple[Shape, ...]

    def to_data(self) -> JsonValue:
        return [
            # Adding 0.0 turns -0.0 into 0.0, so equal lanes digest equally.
            [sample, value if value == OFF else float(value) + 0.0, shape]
            for sample, value, shape in zip(self.samples, self.values, self.shapes, strict=True)
        ]

    def shifted(self, samples: int) -> "ResolvedLane":
        """Return the lane with every breakpoint `samples` earlier."""
        return ResolvedLane(tuple(s - samples for s in self.samples), self.values, self.shapes)


def resolve(lane: Lane, timeline: Timeline) -> ResolvedLane:
    """Return the lane's breakpoints on the timeline."""
    return ResolvedLane(
        breakpoints(lane, timeline),
        tuple(point.value for point in lane.points),
        tuple(point.shape for point in lane.points),
    )


def _amplitude(db: PointValue) -> float:
    return 0.0 if db == OFF else 10.0 ** (float(db) / 20.0)


def resolved_envelope(resolved: ResolvedLane, frames: int) -> "np.ndarray":
    """Return the linear amplitude of each of `frames` frames, as float64.

    The lane holds its first value before its first breakpoint and its last value after its last.
    A `step` holds its value until the next breakpoint. A `linear` ramp interpolates decibels
    between two decibel values and amplitude when either end is `"off"`, which is amplitude 0; the
    frame at a segment's end takes the next segment's value, so a ramp reaches its end value
    exactly there.
    """
    import numpy as np

    samples, values, shapes = resolved.samples, resolved.values, resolved.shapes
    out = np.empty(frames, dtype=np.float64)

    def clip(sample: int) -> int:
        return min(max(sample, 0), frames)

    out[: clip(samples[0])] = _amplitude(values[0])
    out[clip(samples[-1]) :] = _amplitude(values[-1])
    for index in range(len(samples) - 1):
        start, end = samples[index], samples[index + 1]
        low, high = clip(start), clip(end)
        if high <= low:
            continue
        first, second = values[index], values[index + 1]
        if shapes[index] == "step":
            out[low:high] = _amplitude(first)
            continue
        frame = np.arange(low, high, dtype=np.float64)
        if OFF in (first, second):
            one, two = _amplitude(first), _amplitude(second)
            out[low:high] = one + (two - one) * (frame - start) / (end - start)
        else:
            one, two = float(first), float(second)
            db = one + (two - one) * (frame - start) / (end - start)
            out[low:high] = 10.0 ** (db / 20.0)
    return out


def envelope(lane: Lane, timeline: Timeline) -> "np.ndarray":
    """Return a gain lane's linear amplitude for every frame of the timeline's render span."""
    return resolved_envelope(resolve(lane, timeline), timeline.frames)
