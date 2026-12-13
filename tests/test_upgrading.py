"""Tests for the transform from the old song format, on plain mappings."""

from typing import cast

import pytest

from poser.adapters.yaml_roundtrip import RoundTripSongEditor
from poser.core.errors import SongError
from poser.core.upgrading import upgrade_song_data


def old_song(*changes: dict[str, object]) -> dict[str, object]:
    return {
        "bpm": 120,
        "tracks": [
            {
                "name": "lead",
                "sound": "synth",
                "notes": [{"beat": 1, "pitch": 60, "length": 1, "velocity": 100}],
                "cc": list(changes),
            }
        ],
    }


def change(beat: float, control: int, value: int, shape: str | None = None) -> dict[str, object]:
    return {"beat": beat, "control": control, "value": value} | ({"shape": shape} if shape else {})


def track_of(data: dict[str, object]) -> dict[str, object]:
    return cast("list[dict[str, object]]", data["tracks"])[0]


def lanes_of(data: dict[str, object]) -> dict[str, list[dict[str, object]]]:
    return cast("dict[str, list[dict[str, object]]]", track_of(data)["automation"])


def test_notes_marks_and_cc_move_to_the_new_keys() -> None:
    data = old_song(change(0, 74, 20, "linear"), change(8, 74, 100))
    data["marks"] = {"parts": [{"beat": 0, "end": 4, "text": "a"}]}

    assert upgrade_song_data(data) is True

    assert data == {
        "bpm": 120,
        "tracks": [
            {
                "name": "lead",
                "sound": "synth",
                "notes": [{"at": 1, "pitch": 60, "length": 1, "velocity": 100}],
                "automation": {
                    "cc:74": [
                        {"at": 0, "value": 20, "shape": "linear"},
                        {"at": 8, "value": 100},
                    ]
                },
            }
        ],
        "regions": {"parts": [{"start": 0, "end": 4, "text": "a"}]},
    }


def test_keys_keep_their_place_in_the_mapping() -> None:
    data = old_song(change(0, 1, 5))

    upgrade_song_data(data)

    notes = cast("list[dict[str, object]]", track_of(data)["notes"])
    assert list(track_of(data)) == ["name", "sound", "notes", "automation"]
    assert list(notes[0]) == ["at", "pitch", "length", "velocity"]


def test_a_song_in_the_new_format_is_not_changed() -> None:
    data: dict[str, object] = {
        "bpm": 120,
        "tracks": [{"name": "a", "sound": "s", "notes": [{"at": 0}]}],
        "regions": {},
    }
    before = repr(data)

    assert upgrade_song_data(data) is False

    assert repr(data) == before


def test_controllers_become_lanes_in_order_of_first_appearance() -> None:
    data = old_song(change(0, 74, 1), change(1, 7, 2), change(2, 74, 3))

    upgrade_song_data(data)

    assert list(lanes_of(data)) == ["cc:74", "cc:7"]
    assert lanes_of(data)["cc:74"] == [{"at": 0, "value": 1}, {"at": 2, "value": 3}]


def test_changes_at_one_beat_collapse_to_the_last() -> None:
    data = old_song(change(0, 1, 10), change(4, 1, 20), change(4, 1, 30), change(4, 1, 40))

    upgrade_song_data(data)

    assert lanes_of(data)["cc:1"] == [{"at": 0, "value": 10}, {"at": 4, "value": 40}]


def test_a_first_run_after_beat_zero_with_differing_values_holds_its_first_value() -> None:
    data = old_song(change(2, 1, 10), change(2, 1, 30), change(2, 1, 50))

    upgrade_song_data(data)

    assert lanes_of(data)["cc:1"] == [{"at": 0, "value": 10}, {"at": 2, "value": 50}]


@pytest.mark.parametrize(
    ("changes", "beat"),
    [
        ([change(2, 1, 10), change(2, 1, 10)], 2),
        ([change(2, 1, 10)], 2),
        ([change(0, 1, 10), change(0, 1, 30)], 0),
    ],
    ids=["equal values", "one change", "at beat zero"],
)
def test_a_first_run_needing_no_hold_adds_no_point(
    changes: list[dict[str, object]], beat: float
) -> None:
    data = old_song(*changes)

    upgrade_song_data(data)

    assert [point["at"] for point in lanes_of(data)["cc:1"]] == [beat]


def test_a_ramp_into_changes_that_agree_is_kept() -> None:
    data = old_song(
        change(0, 74, 0, "linear"), change(4, 74, 80), change(4, 74, 20), change(4, 74, 80)
    )

    upgrade_song_data(data)

    assert lanes_of(data)["cc:74"] == [
        {"at": 0, "value": 0, "shape": "linear"},
        {"at": 4, "value": 80},
    ]


def test_a_ramp_into_changes_that_end_differently_names_the_track_and_the_index() -> None:
    data = old_song(change(0, 74, 0, "linear"), change(4, 74, 80), change(4, 74, 20))

    with pytest.raises(SongError) as error:
        upgrade_song_data(data)

    (problem,) = error.value.problems
    assert "tracks[0] 'lead'" in problem
    assert "cc[0]" in problem
    assert "cc[2]" in problem
    assert "by hand" in problem


def test_a_step_into_changes_that_end_differently_is_fine() -> None:
    data = old_song(change(0, 74, 0), change(4, 74, 80), change(4, 74, 20))

    upgrade_song_data(data)

    assert lanes_of(data)["cc:74"] == [{"at": 0, "value": 0}, {"at": 4, "value": 20}]


COMMENTED = """bpm: 120
marks:
  parts:
    - beat: 0   # intro
      end: 4
      text: intro
tracks:
  - name: lead
    sound: synth
    notes:
      - beat: 0   # downbeat
        pitch: 60
        length: 1
        velocity: 100
    cc:
      - beat: 0   # open
        control: 74   # filter
        value: 10
      - beat: 2   # expression
        control: 11   # expression lane
        value: 90
        shape: linear   # ramp
"""


def test_end_of_line_comments_stay_on_the_renamed_keys() -> None:
    editor = RoundTripSongEditor()
    data = editor.load(COMMENTED)

    assert upgrade_song_data(data) is True

    lines = editor.dump(data).splitlines()

    def comment_on(line_start: str) -> str:
        (line,) = (line for line in lines if line.strip().startswith(line_start))
        return line.partition("#")[2].strip()

    assert comment_on("- start: 0") == "intro"
    assert comment_on("cc:74:") == "filter"
    assert comment_on("cc:11:") == "expression lane"
    assert [line.partition("#")[2].strip() for line in lines if "- at:" in line] == [
        "downbeat",
        "open",
        "expression",
    ]
    assert comment_on("shape: linear") == "ramp"
    assert sum("#" in line for line in lines) == 7


def test_an_empty_cc_list_becomes_empty_automation() -> None:
    data = old_song()

    assert upgrade_song_data(data) is True

    assert lanes_of(data) == {}
