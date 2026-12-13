"""`measure-audio`: measure an audio file from outside poser, such as a delivery.

It reports the file's levels, true peak, and bands, and the silent stretches that a listener should
audition. With `--song`, the file's first sample is the song window's start, so the song's regions
and markers are measured on the file. A target that the file misses exits 1.
"""

import argparse
import json
import math
from pathlib import Path

from poser.cli.common import (
    EXIT_ALL_PASS,
    EXIT_BAD_CONFIG,
    EXIT_SOME_FAILED,
    command,
    fail,
    load_composition,
)
from poser.cli.workspace import WorkspaceError, fill_path_options
from poser.compose import file_writer
from poser.core.bouncing import refuse_existing
from poser.core.delivery import DestinationError
from poser.core.loading import load_song
from poser.core.measuring import (
    DEFAULT_TOLERANCE_LU,
    FileRefusedError,
    FileReport,
    TargetResult,
    Targets,
    file_report_to_data,
    measure_file,
)
from poser.core.ports import AudioFileError, ConfigError
from poser.core.report import RegionLevel
from poser.core.song import SongError

PROG = "measure-audio"


def _level(value: float | None, unit: str) -> str:
    return "n/a" if value is None else f"{value:.2f} {unit}"


def _region_line(region: RegionLevel) -> str:
    return (
        f"region {region.layer} {region.start}..{region.end} {region.text!r}: "
        f"rms {_level(region.rms_dbfs, 'dBFS')}, "
        f"true peak {_level(region.true_peak_dbtp, 'dBTP')}, "
        f"loudness {_level(region.integrated_lufs, 'LUFS')}"
    )


def _target_line(result: TargetResult) -> str:
    wanted = f"{result.target}" + ("" if result.tolerance is None else f" +/-{result.tolerance}")
    measured = None if result.measured is None else round(result.measured, 2)
    return (
        f"target {result.name} {wanted}: measured {measured}, {'pass' if result.passed else 'FAIL'}"
    )


def summary(report: FileReport, path: Path) -> list[str]:
    """Return the human summary of a report, one line each."""
    measurements = report.measurements
    bands = ", ".join(f"{name} {level:.1f}" for name, level in measurements.bands_db.items())
    lines = [
        (
            f"{path}: {report.channels} channel(s), {report.sample_rate} Hz, "
            f"{report.frames} frames ({report.frames / report.sample_rate:.3f} s)"
        ),
        f"sha256 {report.sha256}",
        (
            f"peak {_level(measurements.peak_dbfs, 'dBFS')}, "
            f"true peak {_level(measurements.true_peak_dbtp, 'dBTP')}, "
            f"loudness {_level(measurements.integrated_lufs, 'LUFS')}, "
            f"clipped samples {measurements.clipped_samples}"
        ),
        f"bands {bands}",
    ]
    mismatch = report.length_mismatch
    if mismatch is not None:
        lines.append(
            f"length_mismatch: the file has {mismatch.file_frames} frames, "
            f"the song's window {mismatch.window_frames}"
        )
    lines.extend(_region_line(region) for region in report.region_levels)
    lines.extend(
        f"marker {marker.name}: rms {_level(marker.rms_dbfs, 'dBFS')}"
        for marker in report.marker_levels
    )
    lines.extend(
        f"dropout candidate: channel {found.channel}, {found.start_s:.3f}..{found.end_s:.3f} s"
        for found in report.dropout_candidates
    )
    lines.extend(
        f"deliberate quiet: channel {quiet.channel}, "
        f"{quiet.start_s:.3f}..{quiet.end_s:.3f} s ({quiet.layer}: {quiet.text})"
        for quiet in report.deliberate_quiet
    )
    lines.extend(_target_line(result) for result in report.targets)
    lines.append(f"listening: {report.listening}")
    lines.extend(f"note: {note}" for note in report.notes)
    return lines


@command
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__)
    parser.add_argument("file", type=Path, help="the audio file to measure")
    parser.add_argument(
        "--song",
        type=Path,
        help="a song whose window the file's first sample starts, to measure its regions",
    )
    parser.add_argument("--target-lufs", type=float, help="the integrated loudness to meet")
    parser.add_argument(
        "--tolerance-lu",
        type=float,
        help=f"how far from --target-lufs the loudness may be (default {DEFAULT_TOLERANCE_LU})",
    )
    parser.add_argument("--max-true-peak", type=float, help="the highest true peak, in dBTP")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument(
        "--output", type=Path, help="also write the report as JSON to a file that must not exist"
    )
    parser.add_argument("--config", type=Path, help="workspace config (default: poser.toml)")
    args = parser.parse_args(argv)

    for flag, value in (
        ("--target-lufs", args.target_lufs),
        ("--tolerance-lu", args.tolerance_lu),
        ("--max-true-peak", args.max_true_peak),
    ):
        if value is not None and not math.isfinite(value):
            fail(PROG, f"{flag} must be a finite number, got {value}")
            return EXIT_BAD_CONFIG
    if args.tolerance_lu is not None and args.target_lufs is None:
        fail(PROG, "--tolerance-lu needs --target-lufs")
        return EXIT_BAD_CONFIG
    if args.tolerance_lu is not None and not args.tolerance_lu >= 0:
        fail(PROG, f"--tolerance-lu must be at least 0, got {args.tolerance_lu}")
        return EXIT_BAD_CONFIG
    targets = Targets(
        lufs=args.target_lufs,
        tolerance_lu=DEFAULT_TOLERANCE_LU if args.tolerance_lu is None else args.tolerance_lu,
        max_true_peak_dbtp=args.max_true_peak,
    )
    if not args.file.is_file():
        fail(PROG, f"no such file: {args.file}")
        return EXIT_BAD_CONFIG
    try:
        if args.output is not None:
            refuse_existing(args.output)
        fill_path_options(args)
        composition = load_composition(args)
        decoders = composition.decoders()
        measurer = composition.measurer()
        graph = None
        if args.song is not None:
            graph = load_song(args.song, composition.song_formats()).graph
        report = measure_file(args.file, decoders, measurer, graph, targets)
        text = ""
        if args.json or args.output is not None:
            text = json.dumps(file_report_to_data(report), indent=2, allow_nan=False)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            file_writer().write(
                args.output,
                lambda temp: temp.write_text(text + "\n", encoding="utf-8", newline="\n"),
                replace=False,
                suffix=".json",
            )
    except (
        WorkspaceError,
        ConfigError,
        DestinationError,
        FileRefusedError,
        AudioFileError,
        SongError,
        FileExistsError,
        OSError,
        ValueError,
    ) as error:
        fail(PROG, error)
        return EXIT_BAD_CONFIG
    if args.json:
        print(text)
    else:
        print("\n".join(summary(report, args.file)))
    return EXIT_SOME_FAILED if report.failed else EXIT_ALL_PASS
