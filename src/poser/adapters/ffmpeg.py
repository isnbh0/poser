"""Compressed audio files, decoded through ffmpeg and ffprobe.

The decoder claims `.mp4 .m4a .aac .mp3 .flac .ogg .opus`, never `.wav`, which the `wav` decoder
reads. It runs `ffprobe` for a file's rate and channels and `ffmpeg` for its samples as 32-bit
float, at the file's own rate and channel count, and builds nothing until a method runs.
"""

import json
import subprocess
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import IO, cast

import numpy as np

from poser.core.jsonvalue import JsonValue
from poser.core.names import Suffix
from poser.core.ports import (
    AdapterContext,
    AudioFileError,
    AudioInfo,
    ConfigError,
    DecodedAudio,
)

SUFFIXES = tuple(
    Suffix(item) for item in (".mp4", ".m4a", ".aac", ".mp3", ".flac", ".ogg", ".opus")
)
OPTION_KEYS = {"ffmpeg", "ffprobe"}
SAMPLE_BYTES = 4  # A 32-bit float sample.
PROBE_TIMEOUT_S = 30.0
DECODE_TIMEOUT_S = 600.0
CHUNK_BYTES = 1 << 20
GUIDE = """\
## The ffmpeg decoder

The `ffmpeg` decoder reads `.mp4`, `.m4a`, `.aac`, `.mp3`, `.flac`, `.ogg`, and `.opus` files
through the `ffmpeg` and `ffprobe` executables named in `poser.toml`, for `measure-audio` and for
audio-track clips. It decodes the file's first audio stream at the file's own sample rate and
channel count, and its `decoder` definition in a measurement report holds the first line of
`ffmpeg -version` and of `ffprobe -version`.

A decoded MP3's length can differ from its source by the encoder's priming and padding, which is a
likely cause of `length_mismatch`. A raw ADTS `.aac` file carries encoder priming samples that
a decoder may keep or drop, so its length is not the delivery's: measure a delivery's length in an
MP4 or M4A container.
"""


def _stderr_text(stderr: bytes) -> str:
    return stderr.decode("utf-8", errors="replace").strip()


class FfmpegDecoder:
    """Reads compressed audio files through the `ffmpeg` and `ffprobe` executables."""

    def __init__(self, ffmpeg: Path, ffprobe: Path, patience: float = 1.0) -> None:
        self._ffmpeg = ffmpeg
        self._ffprobe = ffprobe
        self._patience = patience
        self._versions: tuple[str, str] | None = None

    @property
    def suffixes(self) -> tuple[Suffix, ...]:
        return SUFFIXES

    @property
    def guide(self) -> str:
        return GUIDE

    @property
    def definition(self) -> JsonValue:
        """The decoder's name and the version lines of ffmpeg and ffprobe, which `-version` prints
        the first time it is read."""
        if self._versions is None:
            self._versions = (self._version(self._ffmpeg), self._version(self._ffprobe))
        return {"decoder": "ffmpeg", "ffmpeg": self._versions[0], "ffprobe": self._versions[1]}

    def _version(self, executable: Path) -> str:
        what = f"{executable.name} -version"
        lines = self._run([str(executable), "-version"], PROBE_TIMEOUT_S, what).splitlines()
        return lines[0].strip() if lines else ""

    def probe(self, path: Path) -> AudioInfo:
        rate, channels = self._stream(path)
        total = 0
        expired = threading.Event()
        with tempfile.TemporaryFile() as errors:
            process = self._start(path, rate, channels, errors)
            stdout = cast("IO[bytes]", process.stdout)  # `_start` pipes it.

            def expire() -> None:
                expired.set()
                process.kill()

            timer = threading.Timer(DECODE_TIMEOUT_S * self._patience, expire)
            timer.start()
            try:
                while chunk := stdout.read(CHUNK_BYTES):
                    total += len(chunk)
                process.wait()
            finally:
                timer.cancel()
                if process.poll() is None:
                    process.kill()
                    process.wait()
                stdout.close()
            if expired.is_set():
                raise AudioFileError(f"ffmpeg did not finish decoding {path.name} in time")
            errors.seek(0)
            message = _stderr_text(errors.read())
        self._check(path, process.returncode, message, total, channels)
        return AudioInfo(rate, channels, total // (SAMPLE_BYTES * channels))

    def decode(self, path: Path) -> DecodedAudio:
        rate, channels = self._stream(path)
        try:
            completed = subprocess.run(
                self._decode_command(path, rate, channels),
                capture_output=True,
                timeout=DECODE_TIMEOUT_S * self._patience,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise AudioFileError(f"ffmpeg did not finish decoding {path.name} in time") from error
        except OSError as error:
            raise AudioFileError(f"cannot run ffmpeg: {error}") from error
        self._check(
            path,
            completed.returncode,
            _stderr_text(completed.stderr),
            len(completed.stdout),
            channels,
        )
        data = np.frombuffer(completed.stdout, dtype="<f4").reshape(-1, channels).T
        try:
            return DecodedAudio(np.ascontiguousarray(data, dtype=np.float32), rate)
        except ValueError as error:
            raise AudioFileError(f"cannot read {path.name}: {error}") from error

    def _decode_command(self, path: Path, rate: int, channels: int) -> list[str]:
        # The absolute path keeps a relative name with a colon from reading as a protocol URL,
        # and `-ac` and `-ar` pin the output to the layout the probe reported, so a file whose
        # layout changes midway cannot be read back at the wrong channel count.
        return [
            str(self._ffmpeg),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path.absolute()),
            "-map",
            "0:a:0",
            "-ac",
            str(channels),
            "-ar",
            str(rate),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-",
        ]

    def _start(
        self, path: Path, rate: int, channels: int, errors: IO[bytes]
    ) -> subprocess.Popen[bytes]:
        try:
            return subprocess.Popen(
                self._decode_command(path, rate, channels), stdout=subprocess.PIPE, stderr=errors
            )
        except OSError as error:
            raise AudioFileError(f"cannot run ffmpeg: {error}") from error

    def _check(self, path: Path, code: int, message: str, size: int, channels: int) -> None:
        if code != 0:
            raise AudioFileError(f"ffmpeg could not decode {path.name} (exit {code}): {message}")
        if size % (SAMPLE_BYTES * channels):
            raise AudioFileError(
                f"ffmpeg decoded {path.name} to {size} bytes, not a whole number of "
                f"{channels}-channel float frames: {message}"
            )

    def _run(self, command: list[str], timeout: float, what: str) -> str:
        try:
            completed = subprocess.run(
                command, capture_output=True, timeout=timeout * self._patience, check=False
            )
        except subprocess.TimeoutExpired as error:
            raise AudioFileError(f"{what} did not finish in time") from error
        except OSError as error:
            raise AudioFileError(f"cannot run {what}: {error}") from error
        if completed.returncode != 0:
            raise AudioFileError(
                f"{what} failed (exit {completed.returncode}): {_stderr_text(completed.stderr)}"
            )
        return completed.stdout.decode("utf-8", errors="replace")

    def _stream(self, path: Path) -> tuple[int, int]:
        """Return the rate and channel count of the file's first audio stream."""
        command = [
            str(self._ffprobe),
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=channels,sample_rate",
            "-of",
            "json",
            "-i",
            str(path.absolute()),
        ]
        text = self._run(command, PROBE_TIMEOUT_S, f"ffprobe on {path.name}")
        try:
            streams = json.loads(text)["streams"]
            rate, channels = int(streams[0]["sample_rate"]), int(streams[0]["channels"])
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise AudioFileError(
                f"ffprobe found no audio stream with a rate and channels in {path.name}"
            ) from error
        if rate < 1 or channels < 1:
            raise AudioFileError(f"ffprobe reported {rate} Hz and {channels} channels")
        return rate, channels


def _path_option(options: Mapping[str, JsonValue], key: str) -> Path:
    value = options.get(key)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"the ffmpeg decoder needs {key}, the absolute path of the executable")
    path = Path(value)
    if not path.is_absolute():
        raise ConfigError(f"{key} must be an absolute path, got {value!r}")
    return path


def create_decoder(options: Mapping[str, JsonValue], context: AdapterContext) -> FfmpegDecoder:
    """The factory for the `ffmpeg` decoder. Takes `ffmpeg` and `ffprobe`, each the absolute path
    of its executable; nothing runs until a method does."""
    if unknown := sorted(set(options) - OPTION_KEYS):
        raise ConfigError(f"unknown option {unknown[0]!r}; the options are ffmpeg and ffprobe")
    return FfmpegDecoder(
        _path_option(options, "ffmpeg"), _path_option(options, "ffprobe"), context.patience
    )
