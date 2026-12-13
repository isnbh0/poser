"""The ffmpeg decoder, against fake executables and, when installed, the real ones."""

import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fakes import adapter_context
from pedalboard.io import ReadableAudioFile, WriteableAudioFile

from poser.adapters import ffmpeg as ffmpeg_module
from poser.adapters.ffmpeg import GUIDE, SUFFIXES, FfmpegDecoder, create_decoder
from poser.adapters.measuring import StandardMeasurer
from poser.adapters.wav import WavDecoder
from poser.core.measuring import measure_file
from poser.core.names import Suffix
from poser.core.ports import AudioFileError, ConfigError

POSIX_ONLY = pytest.mark.skipif(
    sys.platform == "win32", reason="the fake executables are POSIX scripts"
)
RATE = 44100
FRAMES = 1000
ODD_NAME = "-odd.mp3"  # A name that ffprobe and ffmpeg would read as an option without `-i`.
COLON_NAME = "colon:name.flac"  # A relative name that ffmpeg would read as a protocol URL.


def probe_arguments(name: str) -> list[str]:
    """The ffprobe arguments for `name`, which both programs get as an absolute path."""
    return [
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=channels,sample_rate",
        "-of",
        "json",
        "-i",
        str(Path(name).absolute()),
    ]


def decode_arguments(name: str, channels: int = 2) -> list[str]:
    """The ffmpeg arguments for `name`: the output is pinned to the probed channels and rate."""
    return [
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(Path(name).absolute()),
        "-map",
        "0:a:0",
        "-ac",
        str(channels),
        "-ar",
        str(RATE),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-",
    ]


def executable(path: Path, body: str) -> Path:
    """Write a fake executable that appends its arguments to `<name>.argv` and then runs `body`."""
    log = path.with_name(path.name + ".argv")
    path.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        f"with open({str(log)!r}, 'a') as log:\n"
        "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        f"{body}",
        encoding="utf-8",
        newline="\n",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def calls(path: Path) -> list[list[str]]:
    """The argument lists a fake executable was run with, in order."""
    log = path.with_name(path.name + ".argv")
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def fakes(
    directory: Path,
    *,
    channels: int = 2,
    frames: int = FRAMES,
    extra_bytes: int = 0,
    code: int = 0,
    probe_code: int = 0,
    hang: bool = False,
) -> tuple[Path, Path]:
    probe = executable(
        directory / "ffprobe",
        f"""if sys.argv[1:] == ['-version']:
    sys.stdout.write('ffprobe version 9.9-fake\\nbuilt with nothing\\n')
    sys.exit(0)
if {probe_code}:
    sys.stderr.write('Invalid data found when processing input')
    sys.exit({probe_code})
sys.stdout.write('{{"streams": [{{"sample_rate": "{RATE}", "channels": {channels}}}]}}')
""",
    )
    ramp = np.arange(frames * channels, dtype="<f4") / (frames * channels)
    ffmpeg = executable(
        directory / "ffmpeg",
        f"""if sys.argv[1:] == ['-version']:
    sys.stdout.write('ffmpeg version 9.9-fake\\nbuilt with nothing\\n')
    sys.exit(0)
if {code}:
    sys.stderr.write('moov atom not found')
    sys.exit({code})
if {hang}:
    import time
    time.sleep(60)
sys.stdout.buffer.write({ramp.tobytes()!r} + b'\\0' * {extra_bytes})
""",
    )
    return ffmpeg, probe


def decoder(ffmpeg: Path, ffprobe: Path, tmp_path: Path) -> FfmpegDecoder:
    context = adapter_context(tmp_path, tmp_path, tmp_path)
    return create_decoder({"ffmpeg": str(ffmpeg), "ffprobe": str(ffprobe)}, context)


def test_the_decoder_claims_compressed_suffixes_and_not_wav() -> None:
    assert Suffix(".wav") not in SUFFIXES
    assert {str(suffix) for suffix in SUFFIXES} == {
        ".mp4",
        ".m4a",
        ".aac",
        ".mp3",
        ".flac",
        ".ogg",
        ".opus",
    }


def test_the_guide_names_every_claimed_suffix_and_the_priming_caveats(tmp_path: Path) -> None:
    adapter = decoder(tmp_path / "ffmpeg", tmp_path / "ffprobe", tmp_path)

    assert adapter.guide == GUIDE
    assert GUIDE.startswith("## ")
    for suffix in SUFFIXES:
        assert f"`{suffix}`" in GUIDE
    assert "ADTS" in GUIDE
    assert "MP4 or M4A container" in GUIDE
    assert "priming and padding" in GUIDE
    assert "length_mismatch" in GUIDE


@POSIX_ONLY
def test_decode_reshapes_interleaved_floats_to_channels_by_frames(tmp_path: Path) -> None:
    ffmpeg, ffprobe = fakes(tmp_path)
    audio = decoder(ffmpeg, ffprobe, tmp_path).decode(tmp_path / "x.mp3")

    assert audio.sample_rate == RATE
    assert audio.samples.dtype == np.float32
    assert audio.samples.shape == (2, FRAMES)
    interleaved = np.arange(FRAMES * 2, dtype="<f4") / (FRAMES * 2)
    assert np.array_equal(audio.samples[0], interleaved[0::2])
    assert np.array_equal(audio.samples[1], interleaved[1::2])


@POSIX_ONLY
def test_decode_runs_both_programs_by_absolute_path_with_the_documented_arguments(
    tmp_path: Path,
) -> None:
    ffmpeg, ffprobe = fakes(tmp_path)
    assert ffmpeg.is_absolute()
    assert ffprobe.is_absolute()

    decoder(ffmpeg, ffprobe, tmp_path).decode(Path(ODD_NAME))

    # The fakes sit outside PATH, so each ran only because its configured path was executed.
    assert calls(ffprobe) == [probe_arguments(ODD_NAME)]
    assert calls(ffmpeg) == [decode_arguments(ODD_NAME)]


@POSIX_ONLY
def test_decode_pins_the_output_to_the_probed_channels_and_rate(tmp_path: Path) -> None:
    ffmpeg, ffprobe = fakes(tmp_path, channels=1)

    decoder(ffmpeg, ffprobe, tmp_path).decode(tmp_path / "x.mp3")

    assert calls(ffmpeg) == [decode_arguments(str(tmp_path / "x.mp3"), channels=1)]


@POSIX_ONLY
def test_a_relative_path_with_a_colon_reaches_both_programs_as_an_absolute_path(
    tmp_path: Path,
) -> None:
    ffmpeg, ffprobe = fakes(tmp_path)

    decoder(ffmpeg, ffprobe, tmp_path).decode(Path(COLON_NAME))

    assert calls(ffprobe) == [probe_arguments(COLON_NAME)]
    assert calls(ffmpeg) == [decode_arguments(COLON_NAME)]
    assert Path(calls(ffmpeg)[0][4]).is_absolute()


@POSIX_ONLY
def test_probe_returns_the_probed_rate_channels_and_decoded_frame_count(tmp_path: Path) -> None:
    ffmpeg, ffprobe = fakes(tmp_path, channels=1, frames=777)
    adapter = decoder(ffmpeg, ffprobe, tmp_path)

    info = adapter.probe(tmp_path / "x.flac")

    assert (info.sample_rate, info.channels, info.frames) == (RATE, 1, 777)
    assert info.frames == adapter.decode(tmp_path / "x.flac").samples.shape[1]


@POSIX_ONLY
def test_probe_runs_the_same_arguments_as_decode(tmp_path: Path) -> None:
    ffmpeg, ffprobe = fakes(tmp_path)

    decoder(ffmpeg, ffprobe, tmp_path).probe(Path(ODD_NAME))

    assert calls(ffprobe) == [probe_arguments(ODD_NAME)]
    assert calls(ffmpeg) == [decode_arguments(ODD_NAME)]


@POSIX_ONLY
def test_a_stalled_ffmpeg_makes_probe_raise_promptly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ffmpeg, ffprobe = fakes(tmp_path, hang=True)
    monkeypatch.setattr(ffmpeg_module, "DECODE_TIMEOUT_S", 0.5)
    adapter = decoder(ffmpeg, ffprobe, tmp_path)

    started = time.monotonic()
    with pytest.raises(AudioFileError, match=r"did not finish decoding x\.mp3 in time"):
        adapter.probe(tmp_path / "x.mp3")

    assert time.monotonic() - started < 20


@POSIX_ONLY
def test_a_partial_frame_raises_an_audio_file_error(tmp_path: Path) -> None:
    ffmpeg, ffprobe = fakes(tmp_path, extra_bytes=4)
    adapter = decoder(ffmpeg, ffprobe, tmp_path)

    with pytest.raises(AudioFileError, match="whole number"):
        adapter.decode(tmp_path / "x.mp3")
    with pytest.raises(AudioFileError, match="whole number"):
        adapter.probe(tmp_path / "x.mp3")


@POSIX_ONLY
def test_a_nonzero_exit_raises_with_the_stderr(tmp_path: Path) -> None:
    ffmpeg, ffprobe = fakes(tmp_path, code=1)
    adapter = decoder(ffmpeg, ffprobe, tmp_path)

    with pytest.raises(AudioFileError, match="moov atom not found"):
        adapter.decode(tmp_path / "x.m4a")
    with pytest.raises(AudioFileError, match="moov atom not found"):
        adapter.probe(tmp_path / "x.m4a")


@POSIX_ONLY
def test_an_ffprobe_failure_raises_with_the_stderr_and_never_runs_ffmpeg(tmp_path: Path) -> None:
    ffmpeg, ffprobe = fakes(tmp_path, probe_code=1)
    adapter = decoder(ffmpeg, ffprobe, tmp_path)

    with pytest.raises(AudioFileError, match=r"ffprobe.*Invalid data found"):
        adapter.decode(tmp_path / "x.m4a")
    with pytest.raises(AudioFileError, match=r"ffprobe.*Invalid data found"):
        adapter.probe(tmp_path / "x.m4a")
    assert calls(ffmpeg) == []


@POSIX_ONLY
def test_unparsable_probe_output_raises(tmp_path: Path) -> None:
    ffmpeg, ffprobe = fakes(tmp_path)
    executable(ffprobe, "sys.stdout.write('not json')\n")

    with pytest.raises(AudioFileError, match="ffprobe"):
        decoder(ffmpeg, ffprobe, tmp_path).decode(tmp_path / "x.mp3")


@POSIX_ONLY
def test_definition_runs_each_program_once_and_caches_the_first_lines(tmp_path: Path) -> None:
    ffmpeg, ffprobe = fakes(tmp_path)
    adapter = decoder(ffmpeg, ffprobe, tmp_path)
    assert calls(ffmpeg) == calls(ffprobe) == []

    first = adapter.definition
    second = adapter.definition

    assert (
        first
        == second
        == {
            "decoder": "ffmpeg",
            "ffmpeg": "ffmpeg version 9.9-fake",
            "ffprobe": "ffprobe version 9.9-fake",
        }
    )
    assert calls(ffmpeg) == [["-version"]]
    assert calls(ffprobe) == [["-version"]]


def test_construction_validates_paths_and_runs_nothing(tmp_path: Path) -> None:
    context = adapter_context(tmp_path, tmp_path, tmp_path)
    missing = str(tmp_path / "nowhere" / "ffmpeg")

    assert create_decoder({"ffmpeg": missing, "ffprobe": missing}, context).suffixes == SUFFIXES
    with pytest.raises(ConfigError, match="absolute"):
        create_decoder({"ffmpeg": "ffmpeg", "ffprobe": missing}, context)
    with pytest.raises(ConfigError, match="ffprobe"):
        create_decoder({"ffmpeg": missing}, context)
    with pytest.raises(ConfigError, match="unknown option 'extra'"):
        create_decoder({"ffmpeg": missing, "ffprobe": missing, "extra": 1}, context)


def test_a_missing_executable_is_an_audio_file_error(tmp_path: Path) -> None:
    missing = tmp_path / "nowhere"
    with pytest.raises(AudioFileError, match="cannot run"):
        decoder(missing, missing, tmp_path).decode(tmp_path / "x.mp3")


@pytest.mark.real_ffmpeg
def test_real_ffmpeg_decodes_an_aac_file_to_the_wav_length_and_levels(tmp_path: Path) -> None:
    ffmpeg, ffprobe = os.environ.get("FFMPEG_PATH"), os.environ.get("FFPROBE_PATH")
    if not (ffmpeg and ffprobe):
        pytest.skip("FFMPEG_PATH and FFPROBE_PATH name the executables to test")
    wav = tmp_path / "mix.wav"
    seconds = np.arange(48000) / 48000
    wave = np.sin(2 * np.pi * 440 * seconds)
    # The channels differ in level, so a swapped or misread channel changes the assertions below.
    loud, quiet = 0.5, 0.1
    stereo = np.stack([loud * wave, quiet * wave]).astype(np.float32)
    with WriteableAudioFile(str(wav), samplerate=48000, num_channels=2) as writer:  # ty: ignore[no-matching-overload]
        writer.write(stereo)
    encoded = tmp_path / "mix.m4a"
    subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", str(wav), "-c:a", "aac", str(encoded)],
        check=True,
    )
    adapter = decoder(Path(ffmpeg), Path(ffprobe), tmp_path)
    with ReadableAudioFile(str(wav)) as source:  # ty: ignore[no-matching-overload]
        wav_frames = source.frames

    report = measure_file(encoded, (adapter, WavDecoder()), StandardMeasurer())

    assert report.decoder == adapter.definition
    assert abs(report.frames - wav_frames) <= 2048
    assert report.channels == 2
    assert report.sample_rate == 48000
    # Skip the codec's priming and tail, then compare each channel's level with the tone's.
    middle = adapter.decode(encoded).samples[:, 8000:-8000]
    peaks = np.abs(middle).max(axis=1)
    rms = np.sqrt(np.mean(middle.astype(np.float64) ** 2, axis=1))
    assert peaks[0] == pytest.approx(loud, abs=0.05)
    assert peaks[1] == pytest.approx(quiet, abs=0.02)
    assert rms[0] == pytest.approx(loud / np.sqrt(2), abs=0.03)
    assert rms[1] == pytest.approx(quiet / np.sqrt(2), abs=0.01)
