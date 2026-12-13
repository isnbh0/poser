"""Tests of the WAV adapter, which reads and writes stem-format audio."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from contracts import check_audio_files_contract
from helpers import assert_mode
from pedalboard.io import WriteableAudioFile

from poser.adapters.filesystem import native
from poser.adapters.wav import WavAudioFiles, WavDecoder, create_decoder
from poser.core.audio import SAMPLE_RATE
from poser.core.ports import AdapterContext, AudioFileError, AudioInfo, ConfigError

FRAMES = 4800


def write_wav(path: Path, audio: np.ndarray, rate: int = SAMPLE_RATE) -> Path:
    with WriteableAudioFile(  # ty: ignore[no-matching-overload]
        str(path), samplerate=rate, num_channels=audio.shape[0], bit_depth=32
    ) as output:
        output.write(audio.astype(np.float32))
    return path


def constant(value: float, frames: int = FRAMES, channels: int = 2) -> np.ndarray:
    return np.full((channels, frames), value, dtype=np.float32)


def test_wav_audio_files_meets_the_audio_files_contract(tmp_path: Path) -> None:
    check_audio_files_contract(WavAudioFiles(native()), tmp_path)


def test_read_returns_the_written_samples(tmp_path: Path) -> None:
    audio = constant(0.25)
    audio[1, 10] = -0.5
    path = write_wav(tmp_path / "stem.wav", audio)

    read = WavAudioFiles(native()).read(path, FRAMES)

    assert np.array_equal(read.samples, audio)


def truncate(path: Path) -> Path:
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    return path


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (
            lambda path: write_wav(path, constant(0.1), rate=44100),
            "sample rate 44100 Hz, expected 48000",
        ),
        (lambda path: write_wav(path, constant(0.1, 2 * FRAMES, 1)), "1 channels, expected 2"),
        (lambda path: write_wav(path, constant(0.1, channels=1)), "shorter than its audio data"),
        (lambda path: truncate(write_wav(path, constant(0.1))), "shorter than its audio data"),
        (
            lambda path: write_wav(path, constant(0.1, FRAMES + 100)),
            f"{FRAMES + 100} samples, expected {FRAMES}",
        ),
        (
            lambda path: write_wav(path, constant(0.1, FRAMES - 100)),
            "shorter than its audio data",
        ),
        (
            lambda path: path.write_bytes(b"not a wav file") and path,
            "shorter than its audio data",
        ),
        (
            lambda path: path.write_bytes(b"not a wav file" * FRAMES) and path,
            "cannot read stem:",
        ),
        (lambda path: path, "cannot read stem:"),
        (
            lambda path: truncate(write_wav(path, constant(0.1), rate=44100)),
            "shorter than its audio data",
        ),
    ],
    ids=[
        "44100_hz",
        "mono",
        "mono_and_short",
        "truncated",
        "more_frames",
        "fewer_frames",
        "short_non_wav",
        "non_wav",
        "missing",
        "truncated_at_44100_hz",
    ],
)
def test_read_refuses_a_file_that_is_not_a_stem(
    tmp_path: Path, make: Callable[[Path], object], message: str
) -> None:
    path = tmp_path / "stem.wav"
    make(path)

    with pytest.raises(AudioFileError, match=message):
        WavAudioFiles(native()).read(path, FRAMES)


def test_read_refuses_a_file_holding_a_nan(tmp_path: Path) -> None:
    audio = constant(0.1)
    audio[:, 1000:2000] = np.nan
    path = write_wav(tmp_path / "stem.wav", audio)

    with pytest.raises(AudioFileError, match="NaN or infinity"):
        WavAudioFiles(native()).read(path, FRAMES)


def test_write_leaves_no_temporary_file_when_writing_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(self: Path, target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", fail)
    audio = WavAudioFiles(native()).read(write_wav(tmp_path / "source.wav", constant(0.1)), FRAMES)
    (tmp_path / "out").mkdir()

    with pytest.raises(OSError, match="disk full"):
        WavAudioFiles(native()).write(tmp_path / "out" / "stem.wav", audio)
    assert list((tmp_path / "out").iterdir()) == []


def test_write_gives_the_file_the_umask_based_mode(tmp_path: Path) -> None:
    audio = WavAudioFiles(native()).read(write_wav(tmp_path / "source.wav", constant(0.1)), FRAMES)
    umask = os.umask(0o022)
    try:
        WavAudioFiles(native()).write(tmp_path / "stem.wav", audio)
    finally:
        os.umask(umask)
    assert_mode(tmp_path / "stem.wav", 0o644)


def test_the_wav_decoder_probes_and_decodes_stereo_and_mono(tmp_path: Path) -> None:
    decoder = WavDecoder()
    stereo = np.stack([np.linspace(-1, 1, FRAMES), np.linspace(1, -1, FRAMES)]).astype(np.float32)
    mono = constant(0.5, FRAMES // 2, channels=1)
    stereo_path = write_wav(tmp_path / "stereo.wav", stereo)
    mono_path = write_wav(tmp_path / "mono.wav", mono, rate=44100)

    assert decoder.suffixes == (".wav",)
    assert decoder.probe(stereo_path) == AudioInfo(SAMPLE_RATE, 2, FRAMES)
    assert decoder.probe(mono_path) == AudioInfo(44100, 1, FRAMES // 2)
    decoded = decoder.decode(stereo_path)
    assert decoded.sample_rate == SAMPLE_RATE
    assert decoded.samples.dtype == np.float32
    assert np.array_equal(decoded.samples, stereo)
    assert decoder.decode(mono_path).samples.shape == (1, FRAMES // 2)


def test_the_wav_decoder_definition_is_json_and_names_the_reader() -> None:
    definition = WavDecoder().definition
    assert isinstance(definition, dict)
    assert definition["decoder"] == "wav"
    assert isinstance(definition["pedalboard"], str)


def test_the_wav_decoder_refuses_unreadable_files(tmp_path: Path) -> None:
    decoder = WavDecoder()
    garbage = tmp_path / "garbage.wav"
    garbage.write_bytes(b"not a wav")
    for path in (garbage, tmp_path / "missing.wav"):
        with pytest.raises(AudioFileError):
            decoder.probe(path)
        with pytest.raises(AudioFileError):
            decoder.decode(path)


def write_pcm16(path: Path, audio: np.ndarray) -> Path:
    with WriteableAudioFile(  # ty: ignore[no-matching-overload]
        str(path), samplerate=SAMPLE_RATE, num_channels=audio.shape[0], bit_depth=16
    ) as output:
        output.write(audio.astype(np.float32))
    return path


@pytest.mark.parametrize("pcm16", [False, True], ids=["float32", "pcm16"])
def test_the_wav_decoder_refuses_a_truncated_file(tmp_path: Path, pcm16: bool) -> None:
    writer = write_pcm16 if pcm16 else write_wav
    path = truncate_to(writer(tmp_path / "clip.wav", constant(0.1, SAMPLE_RATE)), 0.6)
    decoder = WavDecoder()

    with pytest.raises(AudioFileError, match="shorter than its audio data"):
        decoder.probe(path)
    with pytest.raises(AudioFileError, match="shorter than its audio data"):
        decoder.decode(path)


def truncate_to(path: Path, fraction: float) -> Path:
    path.write_bytes(path.read_bytes()[: int(path.stat().st_size * fraction)])
    return path


def test_the_wav_decoder_accepts_a_complete_pcm16_file(tmp_path: Path) -> None:
    path = write_pcm16(tmp_path / "clip.wav", constant(0.1))

    assert WavDecoder().probe(path) == AudioInfo(SAMPLE_RATE, 2, FRAMES)
    assert WavDecoder().decode(path).samples.shape == (2, FRAMES)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_the_wav_decoder_refuses_non_finite_samples(tmp_path: Path, bad: float) -> None:
    audio = constant(0.1)
    audio[0, 5] = bad
    path = write_wav(tmp_path / "clip.wav", audio)

    with pytest.raises(AudioFileError, match="NaN or infinity"):
        WavDecoder().decode(path)


def test_the_wav_decoder_factory_takes_no_options() -> None:
    assert isinstance(create_decoder({}, cast("AdapterContext", None)), WavDecoder)
    with pytest.raises(ConfigError):
        create_decoder({"x": 1}, cast("AdapterContext", None))
