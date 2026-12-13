"""Automation lanes: values that change over time on a node's controllers.

A `Point` is a value at a position, and a `Lane` is a track's points for one `Target`. A `step`
point holds its value until the next point, and a `linear` point ramps to the next point. Before
its first point a lane holds that point's value. `Automation` maps each target to its lane, so a
repeated target cannot be written. A lane may have points anywhere on the timeline, including
before the render start or after the window's end: the lane's value at the render start is what
plays first, and changes past the end are dropped. The timeline's laws (strictly increasing
points, no trailing `linear` point) are checked with the other timing laws, because ordering
points that sit at markers needs the timeline.

The only target is `cc:<n>`, a MIDI controller from 0 to 119, whose values are integers from 0 to
127. Pan, effect parameters, and named instrument parameters are the next targets. Each needs its
port (Mixer, Effect, Instrument) to accept a lane.
"""

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NotRequired, Protocol, TypedDict, cast, override

from poser.core.errors import SongError
from poser.core.rules import Note, is_int, is_number
from poser.core.timeline import (
    Extent,
    Position,
    PositionLike,
    Step,
    parse_position,
    position_problem,
    position_to_data,
)

# MIDI controllers 120 to 127 are channel mode messages, such as All Notes Off, not controls.
CONTROL_MAX = 119
CONTROL_VALUE_MAX = 127
# `step` holds a value until the next point; `linear` ramps to that point.
type Shape = Literal["step", "linear"]
SHAPES: tuple[Shape, ...] = ("step", "linear")

_TARGET = re.compile(r"cc:(0|[1-9][0-9]*)")


def is_shape(value: object) -> bool:
    return value in SHAPES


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
    value: float
    shape: NotRequired[Shape]


@dataclass(frozen=True, init=False)
class Point:
    """A value at a position. The constructor reads `at` as a position: a number of beats, text
    such as `"250ms"`, or a `Beats`, `Seconds`, or `FromMarker`."""

    at: Position
    value: float
    shape: Shape = "step"

    def __init__(self, at: PositionLike, value: float, shape: Shape = "step") -> None:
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
    if "value" in values and not is_number(values["value"]):
        problems.append(f"{where}.value: must be a number, got {values['value']!r}")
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
