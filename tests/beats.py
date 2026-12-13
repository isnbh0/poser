"""Helpers that read a note's position and length as beats, for tests that place notes in beats."""

from poser.core.regions import Region
from poser.core.rules import Note
from poser.core.timeline import Beats


def start_of(note: Note) -> float:
    """Return the beat the note starts on."""
    assert isinstance(note.at, Beats)
    return note.at.value


def length_of(note: Note) -> float:
    """Return the note's length in beats."""
    assert isinstance(note.length, Beats)
    return note.length.value


def end_of(note: Note) -> float:
    """Return the beat the note ends on."""
    return start_of(note) + length_of(note)


def region_start(region: Region) -> float:
    """Return the beat the region starts on."""
    assert isinstance(region.start, Beats)
    return region.start.value


def region_end(region: Region) -> float:
    """Return the beat the region ends on."""
    assert isinstance(region.end, Beats)
    return region.end.value
