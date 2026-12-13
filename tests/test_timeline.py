"""The timeline: the one conversion from a song position to seconds and samples."""

import math
import random

import pytest

from poser.core.audio import SAMPLE_RATE
from poser.core.cache import TrackInput, unit_key
from poser.core.jsonvalue import JsonValue
from poser.core.performance import perform, performance_to_data
from poser.core.rules import length_problems
from poser.core.song import ControlChange, Note, Song, Track
from poser.core.timeline import MAX_SONG_S, TAIL_S, Timeline, length_problem, seconds_at


def test_frames_are_the_last_beat_and_the_tail_truncated() -> None:
    assert Timeline(bpm=120, last_beat=8).frames == int((4.0 + 2.0) * 48000)
    assert TAIL_S == 2.0


def test_sample_rounds_to_the_nearest_sample() -> None:
    timeline = Timeline(bpm=100, last_beat=1)
    assert 0.1 + 0.2 != 0.3
    assert timeline.sample(0.1 + 0.2) == timeline.sample(0.3)


def test_sample_never_decreases_with_the_beat() -> None:
    rng = random.Random(20261213)
    for _ in range(1000):
        timeline = Timeline(bpm=rng.uniform(1, 400), last_beat=0)
        first = rng.uniform(0, 1000)
        second = first + rng.uniform(0, 1e-3) * rng.choice([0, 1, 100])
        assert timeline.sample(first) <= timeline.sample(second)


def test_span_samples_truncate() -> None:
    timeline = Timeline(bpm=100, last_beat=2)
    assert timeline.span_samples(0.001, 1.0001) == (
        int(0.0006 * SAMPLE_RATE),
        int(0.60006 * SAMPLE_RATE),
    )


def test_end_beat_is_the_last_beat() -> None:
    assert Timeline(bpm=90, last_beat=3.5).end_beat == 3.5


def test_seconds_use_the_tempo() -> None:
    assert seconds_at(90, 3) == pytest.approx(2.0)
    assert Timeline(bpm=90, last_beat=3).seconds(3) == pytest.approx(2.0)


def test_a_timeline_past_the_longest_song_is_refused() -> None:
    beats = MAX_SONG_S * 2 + 1
    with pytest.raises(ValueError, match="must end within 3600 seconds") as raised:
        Timeline(bpm=120, last_beat=beats)
    song = Track("lead", "fake", (Note(beat=0, pitch=60, length=beats, velocity=100),))
    assert length_problems(120, [song], "Timeline") == [str(raised.value)]
    assert length_problem(120, beats, "Timeline") == str(raised.value)
    assert length_problem(120, MAX_SONG_S * 2, "Timeline") is None


@pytest.mark.parametrize("bpm", [0, -1, math.inf, math.nan])
def test_a_timeline_needs_a_positive_finite_tempo(bpm: float) -> None:
    with pytest.raises(ValueError, match="bpm"):
        Timeline(bpm=bpm, last_beat=1)


@pytest.mark.parametrize("last_beat", [-1, math.inf, math.nan])
def test_a_timeline_needs_a_finite_last_beat_of_at_least_zero(last_beat: float) -> None:
    with pytest.raises(ValueError, match="last_beat"):
        Timeline(bpm=120, last_beat=last_beat)


def test_a_graph_builds_its_timeline_from_its_tempo_and_last_beat() -> None:
    song = Song(bpm=100, tracks=(Track("lead", "fake", (Note(0, 60, 3, 100),)),))
    assert song.graph().timeline == Timeline(bpm=100, last_beat=3)


GOLDEN_UNIT_KEY = "a9a3c8ca79afaff06235502cc26769c68a9d3b14abcec93f341d0bebd12b084c"
GOLDEN_PERFORMANCE: JsonValue = {
    "samples": 211200,
    "events": [
        ["cc", 0, 1, 0],
        ["cc", 0, 7, 64],
        ["cc", 3600, 1, 1],
        ["on", 8640, 60, 100],
        ["cc", 10800, 1, 2],
        ["cc", 18000, 1, 3],
        ["cc", 25200, 1, 4],
        ["cc", 32400, 1, 5],
        ["cc", 39600, 1, 6],
        ["on", 43200, 64, 90],
        ["off", 44640, 60],
        ["cc", 46800, 1, 7],
        ["cc", 54000, 1, 8],
        ["off", 57600, 64],
        ["cc", 61200, 1, 9],
        ["cc", 68400, 1, 10],
        ["on", 86400, 67, 80],
        ["off", 115200, 67],
    ],
}


def test_refactor_keeps_performances_and_keys() -> None:
    """The golden values were computed before `Timeline` existed: a fractional-beat note, a linear
    controller ramp, and a note ending exactly on the last beat."""
    song = Song(
        bpm=100,
        tracks=(
            Track(
                "lead",
                "fake",
                (
                    Note(beat=0.1 + 0.2, pitch=60, length=1.25, velocity=100),
                    Note(beat=1.5, pitch=64, length=0.5, velocity=90),
                    Note(beat=3, pitch=67, length=1, velocity=80),
                ),
                cc=(
                    ControlChange(beat=0, control=1, value=0, shape="linear"),
                    ControlChange(beat=2.5, control=1, value=10),
                    ControlChange(beat=4, control=7, value=64),
                ),
            ),
            Track("bass", "fake", (Note(beat=0, pitch=40, length=4, velocity=100),)),
        ),
    )
    graph = song.graph()
    performance = perform(graph, graph.instrument_nodes[0])

    assert performance_to_data(performance) == GOLDEN_PERFORMANCE
    assert unit_key(TrackInput("a" * 64, performance)) == GOLDEN_UNIT_KEY
