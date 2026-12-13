"""The timeline: the one place a song position becomes seconds or a sample.

Tempo is one `bpm`. A tempo map (a DAW tempo track) changes only `seconds` and its inverse
here.

A `Timeline` is built from a graph's tempo and last beat, by `Graph.timeline`. Every sample a
render, a performance, or a measurement uses comes from it, so the rounding rules live together:
positions round to the nearest sample, while the render span and measured spans truncate, as
Pedalboard does.

`SAMPLE_RATE` comes from `poser.core.audio`, imported inside the methods that need it: that module
loads numpy, and the graph and rules import this one, so a top-level import would load numpy into
every command.
"""

import math
from dataclasses import dataclass

# The silence after the last event that every stem keeps, so a release or reverb can ring out.
TAIL_S = 2.0

# The longest a song may run, to its last beat. Every frame count of a valid song fits in an int.
MAX_SONG_S = 3600.0


def seconds_at(bpm: float, beat: float) -> float:
    """Return the time in seconds of a beat at a tempo."""
    return beat * 60 / bpm


def length_problem(bpm: float, last_beat: float, where: str) -> str | None:
    """Return why a song whose last beat is `last_beat` runs past `MAX_SONG_S`, or None when it
    ends in time. The tempo must be valid."""
    try:
        seconds = float(seconds_at(bpm, last_beat))
    except OverflowError:
        seconds = math.inf
    if seconds <= MAX_SONG_S:
        return None
    return (
        f"{where}: must end within {MAX_SONG_S:.0f} seconds, but its last beat is at "
        f"{seconds:.0f} seconds"
    )


@dataclass(frozen=True)
class Timeline:
    """A song's tempo and last beat, and every conversion from a position to a time or sample.

    `last_beat` is the graph's last note end or controller change. The render starts at beat 0.
    """

    bpm: float
    last_beat: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.bpm) and self.bpm > 0):
            raise ValueError(f"Timeline.bpm must be a finite number above 0, got {self.bpm!r}")
        if not (math.isfinite(self.last_beat) and self.last_beat >= 0):
            raise ValueError(
                f"Timeline.last_beat must be a finite number of at least 0, got {self.last_beat!r}"
            )
        if problem := length_problem(self.bpm, self.last_beat, "Timeline"):
            raise ValueError(problem)

    def seconds(self, beat: float) -> float:
        """Return the time in seconds of a beat."""
        return seconds_at(self.bpm, beat)

    def sample(self, beat: float) -> int:
        """Return the sample a beat falls on, relative to the render start."""
        from poser.core.audio import SAMPLE_RATE

        return round(self.seconds(beat) * SAMPLE_RATE)

    @property
    def frames(self) -> int:
        """The render span in samples: the last beat plus the tail, truncated rather than
        rounded, as Pedalboard renders it. Pedalboard ignores messages after the end, so every
        change falls within."""
        from poser.core.audio import SAMPLE_RATE

        return int((self.seconds(self.last_beat) + TAIL_S) * SAMPLE_RATE)

    def span_samples(self, start_beat: float, end_beat: float) -> tuple[int, int]:
        """Return the sample bounds of a span of beats, each truncated."""
        from poser.core.audio import SAMPLE_RATE

        return (
            int(self.seconds(start_beat) * SAMPLE_RATE),
            int(self.seconds(end_beat) * SAMPLE_RATE),
        )

    @property
    def end_beat(self) -> float:
        """The song's last beat, for readings, reports, and the piano roll."""
        return self.last_beat
