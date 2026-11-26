"""Watching a worker: it is timed out when it stops progressing, or runs past a loose cap.

A worker reports progress as markers: a phase name and how much of that phase's work is done. A
`Watch` says how long the worker may go without progress in each phase and how long it may run in
all. A `Watcher` applies a `Watch` to the markers it is given and says when a limit is passed. A
`Stopwatch` supplies the time, leaving out any stretch in which the watching process did not run.
"""

import math
from dataclasses import dataclass, replace
from typing import Literal

# The phase before the worker's first marker.
START = "start"

# The most watched time one reading of a `Stopwatch` adds.
MAX_STEP_S = 1.0


def _is_allowance(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


@dataclass(frozen=True)
class Watch:
    """How long a worker may go without progress in each phase, and how long it may run."""

    # From spawn to the first marker.
    start_s: float
    # Each phase's name and quiet seconds, in the order the phases may occur.
    phases: tuple[tuple[str, float], ...]
    # From spawn to exit.
    total_s: float

    def __post_init__(self) -> None:
        if not _is_allowance(self.start_s):
            raise ValueError(f"start_s must be a finite number above zero, got {self.start_s!r}")
        if not _is_allowance(self.total_s):
            raise ValueError(f"total_s must be a finite number above zero, got {self.total_s!r}")
        names: set[str] = set()
        for name, quiet_s in self.phases:
            if not isinstance(name, str) or not name:
                raise ValueError(f"a phase name must be a non-empty string, got {name!r}")
            if name == START:
                raise ValueError(f"a phase cannot be named {START!r}")
            if name in names:
                raise ValueError(f"phase {name!r} is declared twice")
            names.add(name)
            if not _is_allowance(quiet_s):
                raise ValueError(
                    f"phase {name!r} must allow a finite number above zero, got {quiet_s!r}"
                )

    def scaled(self, patience: float) -> "Watch":
        """This watch with every allowance multiplied by `patience`."""
        return replace(
            self,
            start_s=self.start_s * patience,
            phases=tuple((name, quiet_s * patience) for name, quiet_s in self.phases),
            total_s=self.total_s * patience,
        )


@dataclass(frozen=True)
class TimedOut:
    """Why a worker was timed out, and where it was."""

    # "quiet": no progress within the phase's allowance. "total": past the overall cap.
    limit: Literal["quiet", "total"]
    # START or a declared phase name.
    phase: str
    # The last marker's `done`; 0 in START.
    done: int
    # The last marker's `total`.
    total: int | None
    # The allowance that was exceeded, in seconds.
    allowed_s: float


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class Watcher:
    """Applies a `Watch` to a worker's markers. It reads no clock; every time is an argument."""

    def __init__(self, watch: Watch, now: float) -> None:
        self._watch = watch
        self._started = now
        self._progressed = now
        # The current phase's index in the watch's phases; -1 before the first marker.
        self._index = -1
        self._done = 0
        self._total: int | None = None

    def mark(self, phase: str, done: int, total: int | None, now: float) -> None:
        """Take one marker, observed at `now`.

        A later phase, or the same phase with a larger `done`, is progress and restarts the quiet
        clock. The same phase with the same `done` is not. A marker that moves backwards or is
        not one the watch declares raises `ValueError`.
        """
        if not _is_count(done) or done < 0:
            raise ValueError(f"done must be an integer of at least 0, got {done!r}")
        if total is not None and (not _is_count(total) or total < done):
            raise ValueError(f"total must be an integer of at least done ({done}), got {total!r}")
        names = [name for name, _ in self._watch.phases]
        if phase not in names:
            raise ValueError(f"phase {phase!r} is not declared")
        index = names.index(phase)
        if index < self._index:
            raise ValueError(f"phase {phase!r} comes before the current phase")
        if index == self._index:
            if total != self._total:
                raise ValueError(
                    f"total changed within phase {phase!r}: {self._total!r} then {total!r}"
                )
            if done < self._done:
                raise ValueError(f"done moved backwards in phase {phase!r}: {self._done} to {done}")
            if done == self._done:
                return
        self._index = index
        self._done = done
        self._total = total
        self._progressed = now

    def check(self, now: float) -> TimedOut | None:
        """The limit the worker has passed at `now`, if any; the quiet limit comes first."""
        if self._index < 0:
            phase, quiet_s = START, self._watch.start_s
        else:
            phase, quiet_s = self._watch.phases[self._index]
        if now - self._progressed > quiet_s:
            return TimedOut("quiet", phase, self._done, self._total, quiet_s)
        if now - self._started > self._watch.total_s:
            return TimedOut("total", phase, self._done, self._total, self._watch.total_s)
        return None


class Stopwatch:
    """Watched time: a clock that advances by at most `MAX_STEP_S` per reading.

    A caller that reads it once per short wait slice gets ordinary elapsed time. A stretch in
    which the caller did not run, such as the machine sleeping, counts as one step.
    """

    def __init__(self, now: float) -> None:
        self._previous = now
        self._watched = 0.0

    def read(self, now: float) -> float:
        """The watched seconds so far, given the monotonic reading `now`."""
        self._watched += min(max(now - self._previous, 0.0), MAX_STEP_S)
        self._previous = now
        return self._watched


def timed_out_detail(timed_out: TimedOut, what: str, progress: str | None, patience: float) -> str:
    """The one wording of a timeout.

    `what` is the caller's phrase for the phase, such as "loading the plugin", and `progress` its
    account of how far the work got, such as "37.2 of 215.0 s of audio".
    """
    after = f", after {progress}" if progress else ""
    if timed_out.limit == "quiet":
        reason = f"no progress for {timed_out.allowed_s:g} s"
    else:
        reason = f"ran past the {timed_out.allowed_s:g} s allowed in total"
    return (
        f"timed out {what}: {reason}{after}; if nothing is hung and this machine is slow, "
        f"raise [render] patience in poser.toml (now {patience:g})"
    )
