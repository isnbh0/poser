"""WAV files in the stem format, read and written through Pedalboard."""

import os
import re
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path

import numpy as np

from poser.adapters.filesystem import FileSystem, native, write_file
from poser.adapters.loading import refuse_options
from poser.adapters.windows_host import missing_runtime
from poser.core.audio import (
    NUM_CHANNELS,
    SAMPLE_RATE,
    STEM_BIT_DEPTH,
    Audio,
    AudioProblem,
    make_audio,
)
from poser.core.jsonvalue import JsonValue
from poser.core.names import Suffix
from poser.core.ports import (
    AdapterContext,
    AudioFileError,
    AudioInfo,
    DecodedAudio,
    UnsupportedPlatformError,
)

try:
    from pedalboard.io import ReadableAudioFile, WriteableAudioFile
except ImportError as error:
    refusal = missing_runtime(error)
    if refusal is None:
        raise
    raise UnsupportedPlatformError(refusal) from error


# Every WAV file holds at least a RIFF header (12 bytes), a `fmt ` chunk (24) and a `data` chunk
# header (8) before its audio data.
WAV_HEADER_BYTES = 44


def audio_offset(path: Path) -> int:
    """Where a WAV file's audio data starts, just past its `data` chunk header, found by walking
    the RIFF chunks. A file whose chunks cannot be walked to a `data` chunk gives the smallest
    header, `WAV_HEADER_BYTES`, and the reader judges the rest. Raises OSError."""
    with path.open("rb") as file:
        head = file.read(12)
        if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:] != b"WAVE":
            return WAV_HEADER_BYTES
        while len(chunk := file.read(8)) == 8:
            if chunk[:4] == b"data":
                return file.tell()
            size = int.from_bytes(chunk[4:], "little")
            file.seek(size + size % 2, os.SEEK_CUR)
    return WAV_HEADER_BYTES


class WavAudioFiles:
    """Stem-format audio as 32-bit float WAV files, written through the file-system facility's
    `write_file`."""

    def __init__(self, fs: FileSystem) -> None:
        self._fs = fs

    @property
    def suffix(self) -> Suffix:
        return Suffix(".wav")

    def read(self, path: Path, frames: int) -> Audio:
        # The reader takes the frame count from the header and pads missing data with zeros, so a
        # truncated file would otherwise pass as quieter audio.
        try:
            size = path.stat().st_size
            start = audio_offset(path)
        except OSError as error:
            raise AudioFileError(f"cannot read stem: {error}") from error
        if size < start + frames * NUM_CHANNELS * STEM_BIT_DEPTH // 8:
            raise AudioFileError("stem file is shorter than its audio data")
        try:
            # Pedalboard's stubs mark `__new__` as a classmethod, which ty cannot match to any
            # call.
            with ReadableAudioFile(str(path)) as stem:  # ty: ignore[no-matching-overload]
                rate, channels, length = stem.samplerate, stem.num_channels, stem.frames
                if rate != SAMPLE_RATE:
                    raise AudioFileError(f"sample rate {rate:g} Hz, expected {SAMPLE_RATE}")
                if channels != NUM_CHANNELS:
                    raise AudioFileError(f"{channels} channels, expected {NUM_CHANNELS}")
                if length != frames:
                    raise AudioFileError(f"{length} samples, expected {frames}")
                data = stem.read(length)
        except (OSError, ValueError, RuntimeError) as error:
            raise AudioFileError(f"cannot read stem: {error}") from error
        audio = make_audio(data, frames)
        if isinstance(audio, AudioProblem):
            raise AudioFileError(audio.message)
        return audio

    def write(self, path: Path, audio: Audio) -> None:
        def fill(temp: Path) -> None:
            with WriteableAudioFile(  # ty: ignore[no-matching-overload]
                str(temp),
                samplerate=SAMPLE_RATE,
                num_channels=NUM_CHANNELS,
                bit_depth=STEM_BIT_DEPTH,
            ) as output:
                output.write(audio.samples)

        # Pedalboard picks the file format from the extension, so the name must end in .wav.
        write_file(self._fs, path, fill, suffix=".wav")


class WavDecoder:
    """Reads clip files: WAV files of any sample format Pedalboard reads, as float32."""

    @property
    def suffixes(self) -> tuple[Suffix, ...]:
        return (Suffix(".wav"),)

    @property
    def definition(self) -> JsonValue:
        # The decoded samples depend on the library that reads the file, so its version is part
        # of what a render's key holds.
        return {"decoder": "wav", "pedalboard": version("pedalboard")}

    def probe(self, path: Path) -> AudioInfo:
        try:
            with ReadableAudioFile(str(path)) as source:  # ty: ignore[no-matching-overload]
                check_complete(path, source)
                return AudioInfo(int(source.samplerate), source.num_channels, source.frames)
        except (OSError, ValueError, RuntimeError) as error:
            raise AudioFileError(f"cannot read {path.name}: {error}") from error

    def decode(self, path: Path) -> DecodedAudio:
        try:
            with ReadableAudioFile(str(path)) as source:  # ty: ignore[no-matching-overload]
                check_complete(path, source)
                rate = int(source.samplerate)
                data = source.read(source.frames)
        except (OSError, ValueError, RuntimeError) as error:
            raise AudioFileError(f"cannot read {path.name}: {error}") from error
        if not np.isfinite(data).all():
            raise AudioFileError(f"cannot read {path.name}: samples hold NaN or infinity")
        try:
            return DecodedAudio(data.astype("float32", copy=False), rate)
        except ValueError as error:
            raise AudioFileError(f"cannot read {path.name}: {error}") from error


def check_complete(path: Path, source: ReadableAudioFile) -> None:
    """Refuse a file that ends before the audio data its header's frame count needs.

    The reader takes the frame count from the header and pads missing data with zeros, so a
    truncated file would otherwise pass as complete audio. Raises ValueError or OSError.
    """
    match = re.search(r"(\d+)$", str(source.file_dtype))
    if match is None:
        return
    data_bytes = source.frames * source.num_channels * int(match.group(1)) // 8
    needed = audio_offset(path) + data_bytes
    if path.stat().st_size < needed:
        raise ValueError("file is shorter than its audio data")


def create_decoder(options: Mapping[str, JsonValue], _context: AdapterContext) -> WavDecoder:
    """The factory for the `wav` decoder. Takes no options."""
    refuse_options(options)
    return WavDecoder()


def create(options: Mapping[str, JsonValue], _context: AdapterContext) -> WavAudioFiles:
    """The factory for `wav`. Takes no options.

    Raises UnsupportedPlatformError on a platform the file-system facility has no backend for.
    """
    refuse_options(options)
    return WavAudioFiles(native())
