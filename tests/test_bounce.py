"""`bounce-node`: a node's audio written as a WAV and a sidecar, and placed back as a clip."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from fakes import NpyAudioFiles
from workspaces import INSTRUMENTS, CommandWorkspace, make_workspace

from poser.cli import bounce, render
from poser.cli.common import EXIT_ALL_PASS, EXIT_BAD_CONFIG, EXIT_SOME_FAILED, EXIT_SONG_BUSY
from poser.compose import file_writer, load
from poser.core.audio import SAMPLE_RATE, Audio
from poser.core.bouncing import Bounced, sidecar_path, write_bounce
from poser.core.delivery import DestinationError
from poser.core.names import SongId

EFFECTS = '[effects.drive]\nadapter = "{module}:effect"\n'
SOURCE = "songs/source.yaml"
PLACED = "songs/placed.yaml"
OUTPUT = "songs/takes/x.wav"
NOTE = {"at": 0, "pitch": 60, "length": 1, "velocity": 100}
# One second at 120 bpm, rendered from the window's start, so every song pins the same span.
TIMING = {"bpm": 120, "window": {"start": 0, "end": 2}, "preroll": 0}


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CommandWorkspace:
    monkeypatch.chdir(tmp_path)
    return make_workspace(tmp_path, monkeypatch, INSTRUMENTS + EFFECTS)


def write(path: str, data: dict[str, object]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(data), encoding="utf-8", newline="\n")


def write_source(**changes: object) -> None:
    track = {"name": "lead", "sound": "synth", "notes": [NOTE], "effects": ["drive"]}
    write(SOURCE, {**TIMING, "tracks": [track], **changes})


def write_placed(clip: dict[str, object]) -> None:
    write(PLACED, {**TIMING, "tracks": [{"name": "take", "clips": [clip]}]})


def stems(song: str, capsys: pytest.CaptureFixture[str]) -> dict[str, Path]:
    """Render the song and return each node's stem."""
    capsys.readouterr()
    assert render.main([song, "--json"]) == EXIT_ALL_PASS
    return {row["node"]: Path(row["stem"]) for row in json.loads(capsys.readouterr().out)}


def read(workspace: CommandWorkspace, path: Path, frames: int) -> np.ndarray:
    composition = load(workspace.config, workspace.root / "sounds", workspace.renders)
    return composition.audio_files().read(path, frames).samples


def sidecar(output: str = OUTPUT) -> dict[str, object]:
    return json.loads(Path(output + ".json").read_text(encoding="utf-8"))


def test_a_bounced_file_placed_as_a_clip_reproduces_the_node(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_source()
    source = stems(SOURCE, capsys)
    assert bounce.main([SOURCE, "lead.drive", "--output", OUTPUT]) == EXIT_ALL_PASS
    data = sidecar()
    frames = SAMPLE_RATE
    bounced = read(workspace, Path(OUTPUT), frames)
    assert data["frames"] == frames
    assert np.abs(bounced).max() > 0
    assert np.array_equal(bounced, read(workspace, source["lead.drive"], frames))

    write_placed(
        {"file": "takes/x.wav", "at": f"{data['start_s']!r}s", "length": f"{data['length_s']!r}s"}
    )

    assert np.array_equal(read(workspace, stems(PLACED, capsys)["take"], frames), bounced)


def test_the_sidecar_names_where_the_audio_came_from(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_source()
    assert bounce.main([SOURCE, "lead.drive", "--output", OUTPUT, "--json"]) == EXIT_ALL_PASS
    printed = json.loads(capsys.readouterr().out)
    data = sidecar()

    assert printed == data
    assert data["node"] == "lead.drive"
    assert data["span"] == "window"
    assert data["song_file_sha256"] == hashlib.sha256(Path(SOURCE).read_bytes()).hexdigest()
    assert data["wav_sha256"] == hashlib.sha256(Path(OUTPUT).read_bytes()).hexdigest()
    assert (data["start_sample"], data["start_s"]) == (0, 0.0)
    assert data["frames"] == SAMPLE_RATE
    assert data["length_s"] == 1.0
    assert data["sample_rate"] == SAMPLE_RATE
    assert data["unit_key"] == stems(SOURCE, capsys)["lead.drive"].parent.name


def test_the_render_span_starts_at_the_render_start(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_source(preroll="500ms")
    assert bounce.main([SOURCE, "lead", "--output", OUTPUT, "--span", "render"]) == EXIT_ALL_PASS
    data = sidecar()

    assert data["span"] == "render"
    assert data["start_sample"] == -SAMPLE_RATE // 2
    assert data["start_s"] == -0.5
    assert data["frames"] == SAMPLE_RATE + SAMPLE_RATE // 2


def test_an_existing_output_exits_2_and_stays_untouched(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_source()
    Path(OUTPUT).parent.mkdir(parents=True)
    Path(OUTPUT).write_bytes(b"mine")

    assert bounce.main([SOURCE, "lead", "--output", OUTPUT]) == EXIT_BAD_CONFIG

    assert Path(OUTPUT).read_bytes() == b"mine"
    assert not Path(OUTPUT + ".json").exists()
    error = capsys.readouterr().err
    assert "already exists" in error
    assert "remove it first" in error


def bounced() -> Bounced:
    return Bounced("lead", "k" * 64, "s" * 64, "window", 0, Audio(np.zeros((2, 480), np.float32)))


def test_a_sidecar_that_appears_during_the_render_stops_the_write(tmp_path: Path) -> None:
    output = tmp_path / "x.wav"
    sidecar_path(output).write_text("mine", encoding="utf-8", newline="\n")

    with pytest.raises(DestinationError, match="remove it first"):
        write_bounce(NpyAudioFiles(), file_writer(), bounced(), output)

    assert not output.exists()
    assert sidecar_path(output).read_text(encoding="utf-8") == "mine"


def test_a_sidecar_that_cannot_be_written_takes_the_wav_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "x.wav"

    def refuse(*args: object, **kwargs: object) -> str:
        raise OSError("disk full")

    monkeypatch.setattr("poser.core.bouncing.json.dumps", refuse)

    with pytest.raises(OSError, match="disk full"):
        write_bounce(NpyAudioFiles(), file_writer(), bounced(), output)

    assert not output.exists()


def test_an_output_in_the_render_store_exits_2(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_source()
    target = workspace.renders / "x.wav"

    assert bounce.main([SOURCE, "lead", "--output", str(target)]) == EXIT_BAD_CONFIG

    assert "protected render root" in capsys.readouterr().err
    assert not target.exists()


def test_an_output_that_is_a_clip_file_of_the_song_exits_2(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_source()
    write(
        SOURCE,
        {
            **TIMING,
            "tracks": [
                {"name": "lead", "sound": "synth", "notes": [NOTE]},
                {"name": "take", "clips": [{"file": "takes/x.wav", "at": 0, "length": "100ms"}]},
            ],
        },
    )

    assert bounce.main([SOURCE, "lead", "--output", OUTPUT]) == EXIT_BAD_CONFIG

    assert "is or contains a captured input" in capsys.readouterr().err
    assert not Path(OUTPUT).exists()


def test_an_unknown_node_exits_2(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_source()

    assert bounce.main([SOURCE, "missing", "--output", OUTPUT]) == EXIT_BAD_CONFIG

    assert "no node 'missing'" in capsys.readouterr().err
    assert not Path(OUTPUT).exists()


def test_a_node_that_fails_to_render_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    instruments = '[instruments.synth]\nadapter = "{module}:instrument"\nfail = "crashed"\n'
    make_workspace(tmp_path, monkeypatch, instruments + EFFECTS)
    write_source()

    assert bounce.main([SOURCE, "lead.drive", "--output", OUTPUT]) == EXIT_SOME_FAILED

    assert "lead.drive" in capsys.readouterr().err
    assert not Path(OUTPUT).exists()


def test_a_busy_song_exits_3(workspace: CommandWorkspace) -> None:
    write_source()
    composition = load(workspace.config, workspace.root / "sounds", workspace.renders)

    with composition.render_store().song(SongId(SOURCE)).lock():
        assert bounce.main([SOURCE, "lead", "--output", OUTPUT]) == EXIT_SONG_BUSY


def test_the_output_must_be_a_wav_file(workspace: CommandWorkspace) -> None:
    write_source()

    assert bounce.main([SOURCE, "lead", "--output", "songs/takes/x.flac"]) == EXIT_BAD_CONFIG
