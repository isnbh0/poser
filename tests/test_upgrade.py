"""`upgrade-song` on the golden corpus: upgraded songs perform as the old format did."""

import json
from pathlib import Path
from typing import cast

import pytest

from poser.adapters.song_formats import YamlSongFormat
from poser.cli.upgrade import main
from poser.core.audio import SAMPLE_RATE
from poser.core.performance import perform, performance_to_data
from poser.core.ports import UPGRADING_URL
from poser.core.song import OLD_FORMAT_GUIDE_URL, OLD_FORMAT_LINE, SongError

CORPUS = Path(__file__).resolve().parent / "fixtures" / "upgrade"
NAMES = sorted(path.name.removesuffix(".yaml") for path in CORPUS.glob("*.yaml"))


def copy_of(name: str, tmp_path: Path) -> Path:
    path = tmp_path / f"{name}.yaml"
    text = (CORPUS / f"{name}.yaml").read_bytes().decode("utf-8")
    path.write_bytes(text.encode("utf-8"))
    return path


def pitch_keyed(events: list[list[object]]) -> list[list[object]]:
    """Return a performance's events in the goldens' shape, where a note-off names its pitch."""
    pitches: dict[object, object] = {}
    keyed: list[list[object]] = []
    for event in events:
        if event[0] == "on":
            pitches[event[2]] = event[3]
            keyed.append([event[0], event[1], event[3], event[4]])
        elif event[0] == "off":
            keyed.append([event[0], event[1], pitches[event[2]]])
        else:
            keyed.append(event)
    return keyed


def in_playing_order(events: list[list[object]]) -> list[list[object]]:
    """Return the events ordered by sample, then off, controller, on, then by content.

    The old playback ran the events of one sample in the order the song listed them. Playback now
    orders notes by pitch and controllers by number, so the comparison ignores order within a
    run of one kind at one sample.
    """
    rank = {"off": 0, "cc": 1, "on": 2}
    return sorted(events, key=lambda e: (int(str(e[1])), rank[str(e[0])], json.dumps(e)))


def test_the_corpus_is_not_empty() -> None:
    assert len(NAMES) >= 10


@pytest.mark.parametrize("name", NAMES)
def test_loading_an_old_corpus_song_fails_with_the_upgrade_path(name: str) -> None:
    with pytest.raises(SongError) as error:
        YamlSongFormat().load(CORPUS / f"{name}.yaml")

    assert error.value.problems[-1] == OLD_FORMAT_LINE
    assert "uv run upgrade-song" in OLD_FORMAT_LINE
    assert f"follow {OLD_FORMAT_GUIDE_URL}" in OLD_FORMAT_LINE
    assert OLD_FORMAT_GUIDE_URL.startswith(UPGRADING_URL)


@pytest.mark.parametrize("name", NAMES)
def test_an_upgraded_song_performs_as_its_golden(name: str, tmp_path: Path) -> None:
    path = copy_of(name, tmp_path)
    golden = json.loads((CORPUS / f"{name}.golden.json").read_text(encoding="utf-8"))

    assert main([str(path)]) == 0

    graph = YamlSongFormat().load(path).graph()
    tracks = [(node.name, perform(graph, node)) for node in graph.instrument_nodes]
    assert [name for name, _ in tracks] == [track["name"] for track in golden["tracks"]]
    for (_, performance), track in zip(tracks, golden["tracks"], strict=True):
        data = performance_to_data(performance)
        assert isinstance(data, dict)
        events = cast("list[list[object]]", data["events"])
        assert in_playing_order(pitch_keyed(events)) == in_playing_order(
            track["performance"]["events"]
        )


# Rounding replaced truncation at the end of the render, so a song gains one frame when its end
# falls on a fraction of a sample at or above one half.
GAINS_A_FRAME = {"noise-0", "noise-1", "noise-2"}


def test_exactly_the_songs_whose_end_rounds_up_gain_a_frame(tmp_path: Path) -> None:
    gained: set[str] = set()
    for name in NAMES:
        path = copy_of(name, tmp_path)
        golden = json.loads((CORPUS / f"{name}.golden.json").read_text(encoding="utf-8"))
        assert main([str(path)]) == 0
        timeline = YamlSongFormat().load(path).graph().timeline
        assert timeline.render_start == 0
        truncated = int(timeline.window_end_s * SAMPLE_RATE)
        rounded = round(timeline.window_end_s * SAMPLE_RATE)
        assert timeline.frames == rounded
        for track in golden["tracks"]:
            assert track["performance"]["samples"] == truncated, name
        if rounded != truncated:
            gained.add(name)
    assert gained == GAINS_A_FRAME


def test_comments_and_key_order_survive_the_upgrade(tmp_path: Path) -> None:
    path = copy_of("old-yaml", tmp_path)

    assert main([str(path)]) == 0

    text = path.read_text(encoding="utf-8")
    assert "# Old-style hand-written song for the upgrade trial." in text
    assert "# opening A" in text
    assert "beat: 0, pitch" not in text
    assert text.index("regions:") > text.index("tracks:")
    assert text.index("automation:") > text.index("notes:")
    assert "cc:" not in text.replace("cc:74", "")
    assert "\nmarks:" not in text
    assert "\nregions:" in text


def test_a_song_in_the_current_format_is_left_byte_identical(tmp_path: Path) -> None:
    path = copy_of("old-yaml", tmp_path)
    main([str(path)])
    first = path.read_bytes()

    assert main([str(path)]) == 0

    assert path.read_bytes() == first


def test_check_exits_1_before_upgrading_0_after_and_2_for_no_song(tmp_path: Path) -> None:
    path = copy_of("demo", tmp_path)
    before = path.read_bytes()

    assert main(["--check", str(path)]) == 1
    assert path.read_bytes() == before
    assert main([str(path)]) == 0
    assert main(["--check", str(path)]) == 0
    nothing = tmp_path / "nothing.yaml"
    nothing.write_text("- just\n- a list\n", encoding="utf-8", newline="\n")
    assert main(["--check", str(nothing)]) == 2
    broken = tmp_path / "broken.yaml"
    broken.write_text("bpm: [1\n", encoding="utf-8", newline="\n")
    assert main(["--check", str(broken)]) == 2
    assert main(["--check", str(tmp_path / "missing.yaml")]) == 2


def test_a_song_that_is_not_valid_after_upgrading_is_not_written(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    text = "bpm: 120\ntracks:\n  - {name: a, sound: s, notes: [{beat: 0, pitch: 500}]}\n"
    path.write_text(text, encoding="utf-8", newline="\n")

    assert main([str(path)]) == 2
    assert path.read_text(encoding="utf-8") == text


def test_a_ramp_into_changes_that_end_differently_stops_naming_the_track_and_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "ramp.yaml"
    text = (
        "bpm: 120\n"
        "tracks:\n"
        "  - name: lead\n"
        "    sound: synth\n"
        "    notes:\n"
        "      - {beat: 0, pitch: 60, length: 1, velocity: 100}\n"
        "    cc:\n"
        "      - {beat: 0, control: 74, value: 0, shape: linear}\n"
        "      - {beat: 4, control: 74, value: 10}\n"
        "      - {beat: 4, control: 74, value: 50}\n"
    )
    path.write_text(text, encoding="utf-8", newline="\n")

    assert main([str(path)]) == 2

    assert path.read_text(encoding="utf-8") == text
    err = capsys.readouterr().err
    assert "'lead'" in err
    assert "cc[0]" in err
    assert "cc[2]" in err


def test_the_upgraded_text_is_checked_as_the_song_loader_reads_it(tmp_path: Path) -> None:
    # YAML 1.2 reads `yes` as text, but the song loader reads it as true.
    path = tmp_path / "yes.yaml"
    text = "bpm: 120\ntracks:\n  - {name: yes, sound: s, notes: [{beat: 0, pitch: 60}]}\n"
    path.write_text(text, encoding="utf-8", newline="\n")

    assert main([str(path)]) == 2
    assert path.read_text(encoding="utf-8") == text


def test_a_failing_file_does_not_stop_the_others_and_the_worst_status_wins(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = tmp_path / "broken.yaml"
    broken.write_text("bpm: [1\n", encoding="utf-8", newline="\n")
    old = copy_of("demo", tmp_path)
    current = copy_of("old-yaml", tmp_path)
    assert main([str(current)]) == 0

    assert main([str(broken), str(old), str(current)]) == 2

    YamlSongFormat().load(old)
    captured = capsys.readouterr()
    assert "broken.yaml" in captured.err
    assert f"{current}: already current" in captured.out
    assert main(["--check", str(broken), str(copy_of("noise-0", tmp_path))]) == 2


def test_check_exits_1_when_only_upgrades_are_pending_among_many(tmp_path: Path) -> None:
    old = copy_of("demo", tmp_path)
    current = copy_of("old-yaml", tmp_path)
    assert main([str(current)]) == 0

    assert main(["--check", str(current), str(old)]) == 1
    assert main(["--check", str(current)]) == 0


def test_a_python_song_is_pointed_to_the_hand_upgrade_and_the_others_go_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = tmp_path / "song.py"
    script.write_text("def build():\n    raise SystemExit\n", encoding="utf-8", newline="\n")
    old = copy_of("demo", tmp_path)

    assert main([str(script), str(old)]) == 2

    YamlSongFormat().load(old)
    err = capsys.readouterr().err
    assert f"{script}: Python songs are upgraded by hand; follow {OLD_FORMAT_GUIDE_URL}" in err


def test_several_files_are_upgraded_in_one_run(tmp_path: Path) -> None:
    first = copy_of("demo", tmp_path)
    second = copy_of("old-yaml", tmp_path)

    assert main([str(first), str(second)]) == 0

    for path in (first, second):
        YamlSongFormat().load(path)
