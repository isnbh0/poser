"""Build a track's automation from (beat, control, value, shape) rows, the way tests state it."""

from typing import NamedTuple

from poser.core.automation import Point
from poser.core.rules import Shape
from poser.core.timeline import Beats


class Change(NamedTuple):
    """One controller value at a beat, as a row of a test's table."""

    beat: float
    control: int
    value: int
    shape: Shape = "step"


def lanes(*changes: Change) -> dict[str, list[Point]]:
    """Return the changes as automation lanes, grouped by controller in order of appearance."""
    result: dict[str, list[Point]] = {}
    for change in changes:
        result.setdefault(f"cc:{change.control}", []).append(
            Point(Beats(change.beat), change.value, change.shape)
        )
    return result
