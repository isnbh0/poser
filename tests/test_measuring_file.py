"""`measure-audio` and `measure_file`: levels, spans, dropout candidates, and targets for a file."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pytest
import yaml
from pedalboard.io import WriteableAudioFile
from workspaces import INSTRUMENTS, CommandWorkspace, make_workspace

from poser.adapters.measuring import StandardMeasurer
from poser.adapters.wav import WavDecoder
from poser.cli import measure
from poser.cli.common import EXIT_ALL_PASS, EXIT_BAD_CONFIG, EXIT_SOME_FAILED
from poser.core.audio import SAMPLE_RATE
from poser.core.graph import Graph
from poser.core.measuring import FileRefusedError, FileReport, Targets, measure_file
from poser.core.song import parse_song
from poser.core.timeline import Beats, Seconds

NOTE = {"at": 0, "pitch": 60, "length": 1, "velocity": 100}
LONG = 2.0  # Seconds: a song window of two seconds, and a file as long.


def tone(seconds: float = LONG, rate: int = SAMPLE_RATE, channels: int = 2) -> np.ndarray:
    count = round(seconds * rate)
    wave = 0.3 * np.sin(2 * np.pi * 440 * np.arange(count) / rate)
    return np.tile(wave.astype(np.float32), (channels, 1))


def silence(audio: np.ndarray, start_s: float, end_s: float, *channels: int) -> np.ndarray:
    """Zero a stretch of the given channels, or of every channel."""
    rate = SAMPLE_RATE
    for channel in channels or range(audio.shape[0]):
        audio[channel, round(start_s * rate) : round(end_s * rate)] = 0.0
    return audio


def write_wav(path: Path, audio: np.ndarray, rate: int = SAMPLE_RATE) -> Path:
    with WriteableAudioFile(  # ty: ignore[no-matching-overload]
        str(path), samplerate=rate, num_channels=audio.shape[0], bit_depth=32
    ) as output:
        output.write(audio.astype(np.float32))
    return path


def song_graph(window: dict[str, object] | None = None, **regions: object) -> Graph:
    data: dict[str, object] = {
        "bpm": 120,
        "tracks": [{"name": "lead", "sound": "synth", "notes": [NOTE]}],
        "window": window or {"start": 0, "end": "2s"},
    }
    if regions:
        data["regions"] = regions
    return parse_song(data).graph()


def deliberate(start: str, end: str, text: str = "rest") -> dict[str, object]:
    return {"start": start, "end": end, "text": text, "deliberate": True}


def measured(path: Path, graph: Graph | None = None, targets: Targets | None = None) -> FileReport:
    return measure_file(path, (WavDecoder(),), StandardMeasurer(), graph, targets)


def test_a_deliberate_region_keeps_its_silence_out_of_the_candidates(tmp_path: Path) -> None:
    audio = silence(silence(tone(), 0.5, 0.7), 1.2, 1.28)
    path = write_wav(tmp_path / "mix.wav", audio)
    graph = song_graph(parts=[deliberate("0.4s", "0.8s")])

    report = measured(path, graph)

    # One finding per channel, since both are silent.
    assert {(item.start_s, item.end_s) for item in report.dropout_candidates} == {(1.2, 1.28)}
    assert {item.start_beat for item in report.dropout_candidates} == {2.4}
    assert {item.channel for item in report.dropout_candidates} == {0, 1}
    quiet = {item.channel: item for item in report.deliberate_quiet}
    assert (quiet[0].start_s, quiet[0].end_s) == (0.5, 0.7)
    assert (quiet[0].layer, quiet[0].text) == ("parts", "rest")


def test_one_channel_gives_one_candidate_per_deliberate_run(tmp_path: Path) -> None:
    audio = silence(silence(tone(), 0.5, 0.7, 0), 1.2, 1.28, 0)
    path = write_wav(tmp_path / "mix.wav", audio)

    report = measured(path, song_graph(parts=[deliberate("0.4s", "0.8s")]))

    (candidate,) = report.dropout_candidates
    (quiet,) = report.deliberate_quiet
    assert (candidate.channel, candidate.start_s, candidate.end_s) == (0, 1.2, 1.28)
    assert (quiet.channel, quiet.start_s, quiet.end_s) == (0, 0.5, 0.7)


def test_without_a_song_every_silent_run_is_a_candidate_in_file_seconds(tmp_path: Path) -> None:
    audio = silence(silence(tone(), 0.5, 0.7, 0), 1.2, 1.28, 0)
    report = measured(write_wav(tmp_path / "mix.wav", audio))

    assert [(item.start_s, item.end_s) for item in report.dropout_candidates] == [
        (0.5, 0.7),
        (1.2, 1.28),
    ]
    assert all(item.start_beat is None for item in report.dropout_candidates)
    assert report.deliberate_quiet == ()
    assert report.region_levels == ()
    assert report.length_mismatch is None


def test_a_short_silence_is_not_a_candidate(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "mix.wav", silence(tone(), 0.5, 0.53))
    assert measured(path).dropout_candidates == ()


def test_leading_and_trailing_silence_are_not_candidates(tmp_path: Path) -> None:
    audio = silence(silence(tone(), 0.0, 0.2), 1.8, LONG)
    assert measured(write_wav(tmp_path / "mix.wav", audio)).dropout_candidates == ()


def test_silence_half_covered_by_a_deliberate_region_leaves_the_rest(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "mix.wav", silence(tone(), 0.6, 0.72))
    graph = song_graph(parts=[deliberate("0.5s", "0.66s")])

    report = measured(path, graph)

    assert {(item.start_s, item.end_s) for item in report.dropout_candidates} == {(0.66, 0.72)}
    assert {(item.start_s, item.end_s) for item in report.deliberate_quiet} == {(0.6, 0.66)}


def test_the_hash_is_the_files(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "mix.wav", tone())
    report = measured(path)
    assert report.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (report.frames, report.sample_rate, report.channels) == (SAMPLE_RATE * 2, SAMPLE_RATE, 2)
    assert report.listening == "not_auditioned"
    assert report.decoder == WavDecoder().definition


def test_a_file_one_sample_short_of_the_window_reports_a_length_mismatch(tmp_path: Path) -> None:
    graph = song_graph()
    full = SAMPLE_RATE * 2
    short = write_wav(tmp_path / "short.wav", tone()[:, : full - 1])
    exact = write_wav(tmp_path / "exact.wav", tone())

    mismatch = measured(short, graph).length_mismatch

    assert mismatch is not None
    assert (mismatch.file_frames, mismatch.window_frames) == (full - 1, full)
    assert measured(exact, graph).length_mismatch is None


def test_a_44k_file_as_long_as_the_window_has_no_length_mismatch(tmp_path: Path) -> None:
    graph = song_graph()
    path = write_wav(tmp_path / "mix.wav", tone(rate=44100), rate=44100)

    report = measured(path, graph)

    assert report.sample_rate == 44100
    assert report.length_mismatch is None


def test_file_sample_at_48k_is_the_window_relative_sample() -> None:
    graph = song_graph({"start": "1.3s", "end": "3.7s"})
    timeline = graph.timeline
    generator = random.Random(7)
    for _ in range(200):
        value = generator.uniform(-1, 9)
        position = Beats(value) if generator.random() < 0.5 else Seconds(value)
        assert timeline.file_sample(position, SAMPLE_RATE) == (
            timeline.sample(position) - timeline.window_offset
        )


def test_a_file_is_placed_from_the_windows_start(tmp_path: Path) -> None:
    graph = song_graph({"start": "1s", "end": "3s"}, parts=[deliberate("1.4s", "1.8s")])
    path = write_wav(tmp_path / "mix.wav", silence(tone(), 0.5, 0.7))

    report = measured(path, graph)

    (quiet,) = {(item.start_s, item.end_s) for item in report.deliberate_quiet}
    assert quiet == (1.5, 1.7)
    assert report.length_mismatch is None


def test_a_region_past_the_window_end_is_measured_over_its_inside_part(tmp_path: Path) -> None:
    graph = song_graph(
        parts=[
            {"start": "1.5s", "end": "3s", "text": "overhang"},
            {"start": "3s", "end": "4s", "text": "outside"},
        ],
        other=[{"start": "1.5s", "end": "2s", "text": "inside"}],
    )
    path = write_wav(tmp_path / "mix.wav", tone())

    overhang, outside, inside = measured(path, graph).region_levels

    assert overhang.rms_dbfs is not None
    assert (overhang.rms_dbfs, overhang.true_peak_dbtp) == (inside.rms_dbfs, inside.true_peak_dbtp)
    assert (outside.rms_dbfs, outside.true_peak_dbtp, outside.integrated_lufs) == (None,) * 3


def test_markers_are_measured_on_the_file(tmp_path: Path) -> None:
    data = {
        "bpm": 120,
        "tracks": [{"name": "lead", "sound": "synth", "notes": [NOTE]}],
        "window": {"start": 0, "end": "2s"},
        "markers": {"drop": 2, "late": "5s"},
    }
    path = write_wav(tmp_path / "mix.wav", tone())

    drop, late = measured(path, parse_song(data).graph()).marker_levels

    assert (drop.name, late.name) == ("drop", "late")
    assert drop.rms_dbfs is not None
    assert late.rms_dbfs is None


def test_three_channels_are_refused(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "surround.wav", tone(channels=3))
    with pytest.raises(FileRefusedError, match="3 channels"):
        measured(path)


def test_an_unclaimed_suffix_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "mix.flac"
    path.write_bytes(b"x")
    with pytest.raises(FileRefusedError, match=r"\.flac"):
        measured(path)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CommandWorkspace:
    monkeypatch.chdir(tmp_path)
    return make_workspace(tmp_path, monkeypatch, INSTRUMENTS)


def run(*argv: str | Path) -> int:
    return measure.main([str(item) for item in argv])


def test_the_command_prints_a_summary_and_json(
    workspace: CommandWorkspace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_wav(tmp_path / "mix.wav", silence(tone(), 0.5, 0.7, 0))

    assert run(path) == EXIT_ALL_PASS
    text = capsys.readouterr().out
    assert "true peak" in text
    assert "dropout candidate: channel 0, 0.500..0.700 s" in text
    assert "listening: not_auditioned" in text

    assert run(path, "--json") == EXIT_ALL_PASS
    data = json.loads(capsys.readouterr().out)
    assert data["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert data["dropout_candidates"][0]["channel"] == 0
    assert data["targets"] == []
    assert data["length_mismatch"] is None
    assert any("encoder lag" in note for note in data["notes"])


def test_the_command_writes_a_report_and_refuses_an_existing_one(
    workspace: CommandWorkspace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_wav(tmp_path / "mix.wav", tone())
    output = tmp_path / "out" / "report.json"

    assert run(path, "--output", output, "--json") == EXIT_ALL_PASS
    printed = json.loads(capsys.readouterr().out)
    assert json.loads(output.read_text(encoding="utf-8")) == printed

    assert run(path, "--output", output) == EXIT_BAD_CONFIG
    assert "already exists" in capsys.readouterr().err


def test_the_command_uses_the_song_for_regions_and_length(
    workspace: CommandWorkspace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    song = tmp_path / "song.yaml"
    song.write_text(
        yaml.safe_dump(
            {
                "bpm": 120,
                "tracks": [{"name": "lead", "sound": "synth", "notes": [NOTE]}],
                "window": {"start": 0, "end": "2s"},
                "regions": {"parts": [deliberate("0.4s", "0.8s")]},
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    path = write_wav(tmp_path / "mix.wav", silence(tone(), 0.5, 0.7)[:, :-1])

    assert run(path, "--song", song, "--json") == EXIT_ALL_PASS
    data = json.loads(capsys.readouterr().out)
    assert data["length_mismatch"] == {"file_frames": 95999, "window_frames": 96000}
    assert data["region_levels"][0]["text"] == "rest"
    assert data["dropout_candidates"] == []
    assert len(data["deliberate_quiet"]) == 2

    assert run(path, "--song", tmp_path / "missing.yaml") == EXIT_BAD_CONFIG


def test_a_loudness_within_tolerance_passes_and_one_outside_fails(
    workspace: CommandWorkspace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_wav(tmp_path / "mix.wav", tone())
    lufs = measured(path).measurements.integrated_lufs
    assert lufs is not None

    assert run(path, "--target-lufs", f"{lufs + 0.4}", "--json") == EXIT_ALL_PASS
    (result,) = json.loads(capsys.readouterr().out)["targets"]
    assert result["passed"] is True
    assert (result["name"], result["tolerance"]) == ("integrated_lufs", 0.5)

    assert run(path, "--target-lufs", f"{lufs + 0.6}") == EXIT_SOME_FAILED
    assert "FAIL" in capsys.readouterr().out
    assert run(path, "--target-lufs", f"{lufs + 0.6}", "--tolerance-lu", "1") == EXIT_ALL_PASS


def test_a_true_peak_above_the_ceiling_fails(
    workspace: CommandWorkspace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_wav(tmp_path / "mix.wav", tone())

    assert run(path, "--max-true-peak", "-20", "--json") == EXIT_SOME_FAILED
    (result,) = json.loads(capsys.readouterr().out)["targets"]
    assert result["passed"] is False
    assert result["measured"] > -20
    assert run(path, "--max-true-peak", "0") == EXIT_ALL_PASS


def test_a_loudness_target_fails_when_the_file_has_no_loudness(
    workspace: CommandWorkspace, tmp_path: Path
) -> None:
    path = write_wav(tmp_path / "short.wav", tone(0.1))
    assert run(path, "--target-lufs", "-14") == EXIT_SOME_FAILED


@pytest.mark.parametrize(
    "arguments",
    [("--tolerance-lu", "1"), ("--target-lufs", "-14", "--tolerance-lu", "-1")],
)
def test_bad_arguments_exit_2(
    workspace: CommandWorkspace, tmp_path: Path, arguments: tuple[str, ...]
) -> None:
    path = write_wav(tmp_path / "mix.wav", tone())
    assert run(path, *arguments) == EXIT_BAD_CONFIG


@pytest.mark.parametrize(
    "arguments",
    [
        ("--target-lufs", "nan"),
        ("--target-lufs", "-14", "--tolerance-lu", "inf"),
        ("--max-true-peak", "nan"),
        ("--max-true-peak", "inf"),
    ],
)
def test_non_finite_targets_exit_2_without_a_traceback(
    workspace: CommandWorkspace,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arguments: tuple[str, ...],
) -> None:
    path = write_wav(tmp_path / "mix.wav", tone())
    output = tmp_path / "report.json"

    assert run(path, *arguments, "--json") == EXIT_BAD_CONFIG
    assert run(path, *arguments, "--output", output) == EXIT_BAD_CONFIG
    captured = capsys.readouterr()
    assert "finite" in captured.err
    assert captured.out == ""
    assert not output.exists()


def test_unreadable_files_exit_2(
    workspace: CommandWorkspace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(tmp_path / "missing.wav") == EXIT_BAD_CONFIG
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"not audio")
    assert run(broken) == EXIT_BAD_CONFIG
    flac = tmp_path / "mix.flac"
    flac.write_bytes(b"x")
    assert run(flac) == EXIT_BAD_CONFIG
    assert ".flac" in capsys.readouterr().err
    surround = write_wav(tmp_path / "surround.wav", tone(channels=3))
    assert run(surround) == EXIT_BAD_CONFIG
    assert "3 channels" in capsys.readouterr().err
    truncated = write_wav(tmp_path / "truncated.wav", tone())
    truncated.write_bytes(truncated.read_bytes()[: truncated.stat().st_size * 6 // 10])
    assert run(truncated) == EXIT_BAD_CONFIG
    assert "shorter than its audio data" in capsys.readouterr().err
