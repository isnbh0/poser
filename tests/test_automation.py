"""Tests for automation lanes: targets, points, lanes, and what they play."""

from typing import cast

import pytest
from lanes import Change, lanes

from poser.core.automation import (
    NO_AUTOMATION,
    Automation,
    Lane,
    Point,
    Target,
    automation_to_data,
)
from poser.core.errors import SongError
from poser.core.performance import Control, perform
from poser.core.song import Note, Song, Track
from poser.core.timeline import Beats, FromMarker, Markers, Seconds, Window


def lead(**automation: list[Point]) -> Track:
    return Track("lead", "serum", (Note(0, 60, 4, 100),), automation=automation)


def played(track: Track, **song: object) -> list[tuple[int, int, int]]:
    graph = Song(120, (track,), **song).graph()  # ty: ignore[invalid-argument-type]
    return [
        (event.sample, event.control, event.value)
        for event in perform(graph, graph.instrument_nodes[0]).events
        if isinstance(event, Control)
    ]


# Targets


@pytest.mark.parametrize("number", [0, 1, 74, 119])
def test_a_target_is_a_controller_from_0_to_119(number: int) -> None:
    assert Target(number).text == f"cc:{number}"


@pytest.mark.parametrize("number", [-1, 120, 1.0, True, "1"])
def test_a_target_refuses_any_other_number(number: object) -> None:
    with pytest.raises(ValueError, match=r"Target\.number"):
        Target(number)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("key", ["cc:120", "cc:-1", "cc:01", "CC:1", "cc:", "pan", 7, None])
def test_automation_refuses_any_other_target(key: object) -> None:
    with pytest.raises(SongError, match="must be a target"):
        Automation({key: [Point(0, 1)]})  # ty: ignore[invalid-argument-type]


# Points and lanes


def test_a_point_reads_its_position_like_a_note_does() -> None:
    assert Point(2, 5).at == Beats(2)
    assert Point("250ms", 5).at == Seconds(0.25)
    assert Point("slam + 2", 5).at == FromMarker("slam", Beats(2))
    assert Point(0, 5).shape == "step"


@pytest.mark.parametrize(
    ("at", "value", "shape", "field"),
    [
        (float("nan"), 1, "step", "Point.at"),
        (0, "1", "step", "Point.value"),
        (0, float("inf"), "step", "Point.value"),
        (0, 1, "curve", "Point.shape"),
    ],
)
def test_a_point_refuses_a_bad_field(at: object, value: object, shape: object, field: str) -> None:
    with pytest.raises(SongError, match=field):
        Point(at, value, shape)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("points", [[], (), "x", [1], None])
def test_a_lane_is_a_non_empty_sequence_of_points(points: object) -> None:
    with pytest.raises(SongError, match=r"Lane\.points"):
        Lane(points)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("value", [-1, 128, 0.5])
def test_a_cc_value_is_an_integer_from_0_to_127(value: object) -> None:
    with pytest.raises(SongError, match=r"cc:1\[0\]\.value"):
        Automation({"cc:1": [Point(0, value)]})  # ty: ignore[invalid-argument-type]


def test_automation_keeps_authored_order_and_accepts_a_target_or_its_text() -> None:
    automation = Automation(
        cast("dict[str, list[Point]]", {"cc:74": [Point(0, 1)], Target(1): Lane([Point(0, 2)])})
    )

    assert [target.text for target in automation] == ["cc:74", "cc:1"]
    assert automation[Target(74)] == Lane([Point(0, 1)])
    assert len(automation) == 2
    assert Automation(automation) == automation
    assert not NO_AUTOMATION


def test_a_target_given_twice_is_refused() -> None:
    with pytest.raises(SongError, match="target given twice"):
        Automation(
            cast("dict[str, list[Point]]", {"cc:1": [Point(0, 1)], Target(1): [Point(0, 2)]})
        )


def test_automation_is_plain_data_in_authored_order() -> None:
    automation = Automation({"cc:7": [Point(0, 1, "linear"), Point("250ms", 9)]})

    assert automation_to_data(automation) == {
        "cc:7": [{"at": 0, "value": 1, "shape": "linear"}, {"at": "0.25s", "value": 9}],
    }


# The timeline's laws, checked where a song or graph is built


def test_points_must_run_forward_in_a_lane() -> None:
    with pytest.raises(SongError) as error:
        Song(120, (lead(**{"cc:1": [Point(2, 1), Point(1, 2)]}),))

    (problem,) = error.value.problems
    assert problem.startswith("Song.tracks[0].automation.cc:1[1].at: must be after the previous")


def test_a_repeated_position_is_refused() -> None:
    with pytest.raises(SongError, match=r"cc:1\[1\]\.at: must be after"):
        Song(120, (lead(**{"cc:1": [Point(1, 1), Point(1, 2)]}),))


def test_a_lane_may_not_end_on_a_linear_point() -> None:
    with pytest.raises(SongError, match=r"cc:1\[0\]\.shape: linear needs a later point"):
        Song(120, (lead(**{"cc:1": [Point(0, 1, "linear")]}),))


def test_a_marker_position_orders_against_a_beat_position() -> None:
    track = lead(**{"cc:1": [Point("slam", 1), Point(3, 2)]})

    with pytest.raises(SongError, match=r"cc:1\[1\]\.at: must be after"):
        Song(120, (track,), markers=Markers({"slam": 4}))


# What a lane plays


def test_a_lane_holds_its_first_value_from_the_start() -> None:
    assert played(
        Track("lead", "serum", (Note(0, 60, 1, 100),), automation=lanes(Change(2, 1, 64)))
    ) == [(0, 1, 64)]


def test_a_step_changes_the_value_at_its_point() -> None:
    events = played(lead(**{"cc:1": [Point(0, 0), Point(1, 90)]}))

    assert events == [(0, 1, 0), (24000, 1, 90)]


def test_a_linear_point_ramps_one_event_per_value_at_the_midpoint_rule() -> None:
    events = played(lead(**{"cc:1": [Point(0, 0, "linear"), Point(1, 4)]}))

    # Value k begins halfway between the line's crossings of k - 1 and k: beats 1/8, 3/8, 5/8, 7/8.
    assert events == [
        (0, 1, 0),
        (3000, 1, 1),
        (9000, 1, 2),
        (15000, 1, 3),
        (21000, 1, 4),
    ]


def test_a_repeated_value_sends_no_event() -> None:
    events = played(lead(**{"cc:1": [Point(0, 5), Point(1, 5), Point(2, 6)]}))

    assert events == [(0, 1, 5), (48000, 1, 6)]


def test_a_point_after_the_render_is_dropped() -> None:
    events = played(lead(**{"cc:1": [Point(0, 1), Point(8, 2)]}), window=Window(0, 4))

    assert events == [(0, 1, 1)]


def test_lanes_of_different_controllers_play_in_controller_order_at_one_sample() -> None:
    events = played(lead(**{"cc:74": [Point(0, 5)], "cc:1": [Point(0, 6)]}))

    assert events == [(0, 1, 6), (0, 74, 5)]


def test_a_lane_starting_before_the_render_plays_its_value_at_the_render_start() -> None:
    track = lead(**{"cc:1": [Point(-3, 0, "linear"), Point(1, 64)]})
    events = played(track, window=Window(0, 4), preroll=Beats(1))

    # The line is halfway from 0 to 64 at beat -1, the render start, which every lane opens on.
    assert events[0] == (0, 1, 32)
    assert all(sample >= 0 for sample, _, _ in events)
    assert events[-1][1:] == (1, 64)


def test_a_point_past_the_last_note_extends_the_default_window() -> None:
    song = Song(120, (lead(**{"cc:1": [Point(0, 1), Point(8, 2)]}),))

    assert song.timeline.window_end == 8 * 24000 + 2 * 48000
