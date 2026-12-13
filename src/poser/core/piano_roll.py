"""Immutable views of authored notes, independent of routing and rendered audio."""

from dataclasses import dataclass
from itertools import pairwise

from poser.core.graph import Graph
from poser.core.names import NodeName
from poser.core.rules import (
    BeatNote,
    beat_note,
    duplicate_name_problems,
    is_number,
    song_field_problems,
)


@dataclass(frozen=True)
class PianoRollPanel:
    """One named note panel. Invalid names or note collections raise ValueError."""

    name: str
    notes: tuple[BeatNote, ...]

    def __post_init__(self) -> None:
        if (problem := NodeName.problem(self.name)) is not None:
            raise ValueError(f"the panel name {problem}")
        if not isinstance(self.notes, list | tuple):
            raise ValueError("Panel notes must be a list or tuple of BeatNote values")
        for note in self.notes:
            if not isinstance(note, BeatNote):
                raise ValueError("Panel notes must contain only BeatNote values")
            if not (is_number(note.start) and is_number(note.end) and note.end > note.start):
                raise ValueError("Note start and end must be finite, with the end after the start")
        object.__setattr__(self, "notes", tuple(self.notes))


@dataclass(frozen=True)
class PianoRoll:
    """Authored events at a tempo; invalid tempo or panels raise ValueError.

    Lists are accepted and copied to tuples. Panel names are unique ignoring case,
    as in songs and graphs. Empty panels and an empty view are valid. `bars` are the beats at
    which declared bars start, ascending.
    """

    tempo: float
    panels: tuple[PianoRollPanel, ...]
    bars: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if problems := song_field_problems({"bpm": self.tempo}, "PianoRoll"):
            raise ValueError("\n".join(problems))
        if not isinstance(self.panels, list | tuple):
            raise ValueError("Panels must be a list or tuple of PianoRollPanel values")
        if any(not isinstance(panel, PianoRollPanel) for panel in self.panels):
            raise ValueError("Panels must contain only PianoRollPanel values")
        if problems := duplicate_name_problems(self.panels, "PianoRoll", group="panels"):
            raise ValueError("\n".join(problems))
        object.__setattr__(self, "panels", tuple(self.panels))
        if not isinstance(self.bars, list | tuple):
            raise ValueError("Bars must be a list or tuple of beats")
        if any(not (is_number(beat) and beat >= 0) for beat in self.bars):
            raise ValueError(f"Bars must be finite beats of at least 0, got {self.bars!r}")
        if any(first >= second for first, second in pairwise(self.bars)):
            raise ValueError(f"Bars must be ascending, got {self.bars!r}")
        object.__setattr__(self, "bars", tuple(self.bars))


def project_piano_roll(graph: Graph) -> PianoRoll:
    """Project the track nodes' authored notes in beats, including notes before beat 0, and the
    declared bar starts, without consulting instruments."""
    timeline = graph.timeline
    last = timeline.end_beat
    return PianoRoll(
        graph.bpm,
        tuple(
            PianoRollPanel(node.name, tuple(beat_note(timeline, note) for note in node.notes))
            for node in graph.instrument_nodes
        ),
        tuple(bar.beat for bar in graph.meter.bars(last)),
    )
