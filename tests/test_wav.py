"""Tests of the WAV adapter, which reads and writes stem-format audio."""

import os
import struct
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from contracts import check_audio_files_contract
from helpers import assert_mode, write_wav
from pedalboard.io import WriteableAudioFile

from poser.adapters.filesystem import native
from poser.adapters.wav import (
    WAV_HEADER_BYTES,
    WavAudioFiles,
    WavDecoder,
    audio_offset,
    create_decoder,
)
from poser.core.audio import SAMPLE_RATE
from poser.core.ports import AdapterContext, AudioFileError, AudioInfo, ConfigError

FRAMES = 4800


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


def write_pcm(path: Path, audio: np.ndarray, bit_depth: int) -> Path:
    with WriteableAudioFile(  # ty: ignore[no-matching-overload]
        str(path), samplerate=SAMPLE_RATE, num_channels=audio.shape[0], bit_depth=bit_depth
    ) as output:
        output.write(audio.astype(np.float32))
    return path


def write_pcm16(path: Path, audio: np.ndarray) -> Path:
    return write_pcm(path, audio, 16)


def minimal_wav(path: Path, bits: int, cut: int = 0) -> Path:
    """Write a stereo WAV with the smallest header, 44 bytes, minus `cut` bytes from the end."""
    data = bytes(FRAMES * 2 * bits // 8)
    fmt = struct.pack(
        "<HHIIHH",
        3 if bits == 32 else 1,
        2,
        SAMPLE_RATE,
        SAMPLE_RATE * 2 * bits // 8,
        2 * bits // 8,
        bits,
    )
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(data)) + data
    whole = b"RIFF" + struct.pack("<I", len(body)) + body
    path.write_bytes(whole[: len(whole) - cut])
    return path


def test_the_wav_decoder_refuses_a_file_cut_by_fewer_bytes_than_its_header(
    tmp_path: Path,
) -> None:
    complete = minimal_wav(tmp_path / "complete.wav", 24)
    cut = minimal_wav(tmp_path / "cut.wav", 24, cut=40)

    assert WavDecoder().probe(complete) == AudioInfo(SAMPLE_RATE, 2, FRAMES)
    with pytest.raises(AudioFileError, match="shorter than its audio data"):
        WavDecoder().probe(cut)
    with pytest.raises(AudioFileError, match="shorter than its audio data"):
        WavDecoder().decode(cut)


def test_a_stem_cut_by_fewer_bytes_than_its_header_is_refused(tmp_path: Path) -> None:
    files = WavAudioFiles(native())
    complete = minimal_wav(tmp_path / "complete.wav", 32)
    cut = minimal_wav(tmp_path / "cut.wav", 32, cut=40)

    assert files.read(complete, FRAMES).samples.shape == (2, FRAMES)
    with pytest.raises(AudioFileError, match="shorter than its audio data"):
        files.read(cut, FRAMES)


def test_a_file_with_a_padded_header_cut_by_a_few_bytes_is_refused(tmp_path: Path) -> None:
    # Pedalboard writes a junk chunk before the audio data, so the header is longer than 44 bytes.
    path = write_wav(tmp_path / "stem.wav", constant(0.1))
    assert audio_offset(path) > WAV_HEADER_BYTES
    path.write_bytes(path.read_bytes()[:-4])

    with pytest.raises(AudioFileError, match="shorter than its audio data"):
        WavAudioFiles(native()).read(path, FRAMES)
    with pytest.raises(AudioFileError, match="shorter than its audio data"):
        WavDecoder().probe(path)


def test_a_file_whose_chunks_cannot_be_walked_is_held_to_the_smallest_header(
    tmp_path: Path,
) -> None:
    path = tmp_path / "odd.wav"
    path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")

    assert audio_offset(path) == WAV_HEADER_BYTES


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
