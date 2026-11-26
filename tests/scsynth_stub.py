#!/usr/bin/env python3
"""A stub `scsynth` executable for machine-independent adapter tests.

It mimics `scsynth -N cmd _ out rate header fmt [-o channels]`: it validates the command file
against the real NRT record layout — `(int32 length, bundle)` with the schedule time in the
bundle's timetag — and writes a deterministic IEEE-float WAV of the engine's length, one block
past the score's end. Environment variables stage failures, mirroring what scsynth 3.14 does
and does not do:

- `SCSTUB_EXIT=7` — print a message to stderr and exit 7 (a crashed engine).
- `SCSTUB_SLEEP=2` — sleep N seconds before opening the output (an engine hung while starting).
- `SCSTUB_WOKE=<path>` — write that file when the sleep or the stall ends, so a test sees the
  stub outlive its kill.
- `SCSTUB_STAGES=4` — open the output, write its header, and then write the audio in N equal
  pieces, each landing in the file as it is written (an engine whose output grows as it renders).
- `SCSTUB_PAUSE=0.2` — with `SCSTUB_STAGES`, sleep N seconds before each piece.
- `SCSTUB_STALL=2` — with `SCSTUB_STAGES`, sleep N seconds after the first piece (an engine hung
  while rendering).
- `SCSTUB_FLOOD=1000000` — print N bytes to stdout and N to stderr before rendering, more than a
  pipe holds (a dense score's chatter).
- `SCSTUB_SHORT=1` — write one block instead of the score's full length (padding exercise).
- `SCSTUB_NAN=1` — write NaN into the first block (the adapter owns finiteness).
- `SCSTUB_STDOUT=<message>` — print that message to stdout and exit 1 (an engine whose
  diagnosis lands on stdout).

The real engine's behaviors mirrored here: malformed records are a loud failure; a score whose
messages are unusable still renders silence silently; and, as on an account that never ran
SuperCollider, loading synthdefs at startup (no `-D 0`) prints `*** ERROR: open directory failed`
and the render goes on.
"""

import math
import os
import struct
import sys
import time
from pathlib import Path

BLOCK = 64
# The bytes `wav_bytes` writes before the audio.
HEADER_BYTES = 44


def timetag_seconds(bundle: bytes) -> float:
    if bundle[:8] != b"#bundle\0":
        raise ValueError(f"record is not a bundle: {bundle[:8]!r}")
    seconds, fraction = struct.unpack(">II", bundle[8:16])
    return (seconds << 32 | fraction) / 2**32


def read_records(path: Path) -> list[float]:
    """Validate the command file's records and return the bundle timetags, in file order."""
    data = path.read_bytes()
    records = []
    position = 0
    while position < len(data):
        if len(data) - position < 4:
            raise ValueError("truncated record length")
        (length,) = struct.unpack(">i", data[position : position + 4])
        if length < 16:  # "#bundle\0" + timetag.
            raise ValueError(f"bad record length {length}")
        position += 4
        if len(data) - position < length:
            raise ValueError(
                f"truncated record: {length} bytes claimed, {len(data) - position} left"
            )
        records.append(timetag_seconds(data[position : position + length]))
        position += length
    if not records:
        raise ValueError("command file is empty")
    return records


def wav_bytes(rate: int, channels: int, frames: int) -> bytes:
    """Return an IEEE-float WAV of `frames` frames, one sine in every channel."""
    fmt = struct.pack("<HHIIHH", 3, channels, rate, rate * channels * 4, channels * 4, 32)
    data = bytearray()
    for frame in range(frames):
        value = math.sin(2 * math.pi * 440 * frame / rate) * 0.25
        if os.environ.get("SCSTUB_NAN") == "1" and frame < BLOCK:
            value = math.nan
        data += struct.pack("<f", value) * channels
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(data)) + bytes(data)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def write_in_stages(path: Path, blob: bytes, stages: int) -> None:
    """Write the header and then the audio in `stages` pieces, unbuffered, with the pauses and
    the stall the environment asks for."""
    pause = float(os.environ.get("SCSTUB_PAUSE", "0"))
    header, audio = blob[:HEADER_BYTES], blob[HEADER_BYTES:]
    with path.open("wb", buffering=0) as file:
        file.write(header)
        for stage in range(stages):
            time.sleep(pause)
            file.write(audio[len(audio) * stage // stages : len(audio) * (stage + 1) // stages])
            if stage == 0 and (stall := os.environ.get("SCSTUB_STALL")):
                time.sleep(float(stall))
                if woke := os.environ.get("SCSTUB_WOKE"):
                    Path(woke).write_bytes(b"")


def main(argv: list[str]) -> int:
    mode = os.environ.get("SCSTUB_EXIT")
    if mode:
        print("stub was told to die this way", file=sys.stderr)
        return int(mode)
    if message := os.environ.get("SCSTUB_STDOUT"):
        print(message)
        return 1
    if sleep := os.environ.get("SCSTUB_SLEEP"):
        time.sleep(float(sleep))
        if woke := os.environ.get("SCSTUB_WOKE"):
            Path(woke).write_bytes(b"")
    if flood := os.environ.get("SCSTUB_FLOOD"):
        for stream in (sys.stdout, sys.stderr):
            stream.write("x" * int(flood))
            stream.flush()
    load = argv.index("-D") if "-D" in argv else None
    if load is None or argv[load + 1] != "0":
        print("*** ERROR: open directory failed '<account>/synthdefs'")
    if "-U" in argv:
        print(
            "stub: -U replaces the Extensions folders, so extension UGens would not load",
            file=sys.stderr,
        )
        return 1
    if "-N" not in argv:
        print("stub: no -N in argv", file=sys.stderr)
        return 1
    at = argv.index("-N")
    score_path, input_path, output_path, rate, header, fmt = argv[at + 1 : at + 7]
    if input_path != "_":
        print("stub: expected _ for the input file", file=sys.stderr)
        return 1
    if header != "WAV" or fmt != "float":
        print(f"stub: only WAV float is supported, got {header} {fmt}", file=sys.stderr)
        return 1
    try:
        timetags = read_records(Path(score_path))
    except ValueError as error:
        print(f"stub: bad command file: {error}", file=sys.stderr)
        return 1
    frames = round(timetags[-1] * int(rate) / BLOCK) * BLOCK + BLOCK
    if os.environ.get("SCSTUB_SHORT") == "1":
        frames = BLOCK
    blob = wav_bytes(int(rate), 2, frames)
    if stages := os.environ.get("SCSTUB_STAGES"):
        write_in_stages(Path(output_path), blob, int(stages))
    else:
        Path(output_path).write_bytes(blob)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
