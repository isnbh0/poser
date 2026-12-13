"""Measuring an audio file from outside poser: its levels, its regions and markers when a song says
where they lie, and the silent stretches a listener should audition.

The file is read by whichever configured decoder claims its suffix, at the file's own rate. With a
song's graph, the file's first sample is the song window's start, and the song's regions and
markers are placed on the file through `Timeline.file_sample`. Nothing here listens: the report
says `listening: "not_auditioned"`.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from poser.core.graph import Graph
from poser.core.jsonvalue import JsonValue
from poser.core.ports import AudioDecoder, Measurer
from poser.core.report import (
    Dropout,
    MarkerLevel,
    Measurements,
    PlacedRegion,
    Placer,
    QuietRegion,
    RegionLevel,
    deliberate_spans,
    dropout_candidates,
    dropout_finding,
    dropout_to_data,
    marker_level_to_data,
    marker_levels,
    measurements_of,
    measurements_to_data,
    place_regions,
    quiet_region_finding,
    quiet_region_to_data,
    region_bounds,
    region_level_to_data,
    region_levels,
)
from poser.core.timeline import Position, Seconds, Timeline

MAX_CHANNELS = 2
DEFAULT_TOLERANCE_LU = 0.5
HASH_CHUNK = 1 << 20
LISTENING = "not_auditioned"
NOTES: tuple[str, ...] = ("encoder delay and timestamp continuity are not measured",)


class FileRefusedError(Exception):
    """A file poser will not measure: no configured decoder reads its suffix, it holds no audio,
    or it has more than two channels. The message says which."""


@dataclass(frozen=True)
class Targets:
    """What a file is asked to meet: a loudness within a tolerance of a target, and a true-peak
    ceiling. Either may be absent."""

    lufs: float | None = None
    tolerance_lu: float = DEFAULT_TOLERANCE_LU
    max_true_peak_dbtp: float | None = None


@dataclass(frozen=True)
class TargetResult:
    """One target, the measured value, and whether the file met it. A target on a value the file
    does not have, such as the loudness of a file shorter than 400 ms, fails."""

    name: str
    target: float
    tolerance: float | None
    measured: float | None
    passed: bool


@dataclass(frozen=True)
class LengthMismatch:
    """The file holds `file_frames` samples, and the song's window is `window_frames` samples long
    at the file's rate."""

    file_frames: int
    window_frames: int


@dataclass(frozen=True)
class FileReport:
    sha256: str
    frames: int
    sample_rate: int
    channels: int
    decoder: JsonValue
    measurements: Measurements
    region_levels: tuple[RegionLevel, ...]
    marker_levels: tuple[MarkerLevel, ...]
    dropout_candidates: tuple[Dropout, ...]
    deliberate_quiet: tuple[QuietRegion, ...]
    targets: tuple[TargetResult, ...]
    length_mismatch: LengthMismatch | None
    listening: str = LISTENING
    notes: tuple[str, ...] = NOTES

    @property
    def failed(self) -> bool:
        """Whether any target failed."""
        return not all(result.passed for result in self.targets)


def file_sha256(path: Path) -> str:
    """Return the SHA-256 of the file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def pick_decoder(path: Path, decoders: Sequence[AudioDecoder]) -> AudioDecoder:
    """Return the decoder that claims the file's suffix. Raises FileRefusedError when none does."""
    suffix = path.suffix.lower()
    for decoder in decoders:
        if suffix in decoder.suffixes:
            return decoder
    claimed = sorted({str(item) for decoder in decoders for item in decoder.suffixes})
    raise FileRefusedError(
        f"no configured decoder reads {suffix or 'a file without a suffix'}; "
        f"configured suffixes: {', '.join(claimed) or 'none'}"
    )


def target_results(targets: Targets, measurements: Measurements) -> tuple[TargetResult, ...]:
    """Judge the measurements against the targets."""
    results: list[TargetResult] = []
    if targets.lufs is not None:
        measured = measurements.integrated_lufs
        passed = measured is not None and abs(measured - targets.lufs) <= targets.tolerance_lu
        results.append(
            TargetResult("integrated_lufs", targets.lufs, targets.tolerance_lu, measured, passed)
        )
    if targets.max_true_peak_dbtp is not None:
        measured = measurements.true_peak_dbtp
        results.append(
            TargetResult(
                "true_peak_dbtp",
                targets.max_true_peak_dbtp,
                None,
                measured,
                measured <= targets.max_true_peak_dbtp,
            )
        )
    return tuple(results)


def file_placer(timeline: Timeline, sample_rate: int, frames: int) -> Placer:
    """Return the placer for a file of `frames` samples at `sample_rate` whose first sample is the
    timeline's window start: a span's bounds clipped to the file, empty when wholly outside."""

    def place(start: Position, end: Position) -> tuple[int, int]:
        first = min(max(timeline.file_sample(start, sample_rate), 0), frames)
        last = min(max(timeline.file_sample(end, sample_rate), 0), frames)
        return first, last

    return place


def measure_file(
    path: Path,
    decoders: Sequence[AudioDecoder],
    measurer: Measurer,
    graph: Graph | None = None,
    targets: Targets | None = None,
) -> FileReport:
    """Measure an audio file.

    Raises FileRefusedError for a suffix no decoder reads, a file with no samples, or more than two
    channels, and AudioFileError when the decoder cannot read the file. With a graph, the file's
    first sample is the song window's start: regions and markers are placed on it, clipped to the
    file, findings are on the song's timeline, and a file whose length differs from the window's
    reports `length_mismatch`.
    """
    targets = Targets() if targets is None else targets
    decoder = pick_decoder(path, decoders)
    sha256 = file_sha256(path)
    decoded = decoder.decode(path)
    samples, rate = decoded.samples, decoded.sample_rate
    channels, frames = samples.shape
    if channels > MAX_CHANNELS:
        raise FileRefusedError(
            f"{path} has {channels} channels; only mono and stereo files are measured"
        )
    if frames < 1:
        raise FileRefusedError(f"{path} holds no audio")

    placed: tuple[PlacedRegion, ...] = ()
    markers: tuple[MarkerLevel, ...] = ()
    mismatch: LengthMismatch | None = None
    origin_s = 0.0
    timeline: Timeline | None = None
    if graph is not None:
        timeline = graph.timeline
        origin_s = timeline.window_start_s
        place = file_placer(timeline, rate, frames)
        placed = place_regions(graph.regions, place)
        window_frames = timeline.file_sample(Seconds(timeline.window_end_s), rate)
        if window_frames != frames:
            mismatch = LengthMismatch(frames, window_frames)
        markers = marker_levels(samples, timeline.markers, place)

    levels = measurer.measure(samples, rate, region_bounds(placed))
    measurements = measurements_of(samples, levels, ())
    quiet = dropout_candidates(samples, rate, deliberate_spans(placed))
    return FileReport(
        sha256=sha256,
        frames=frames,
        sample_rate=rate,
        channels=channels,
        decoder=decoder.definition,
        measurements=measurements,
        region_levels=region_levels(samples, placed, levels.spans),
        marker_levels=markers,
        dropout_candidates=tuple(
            dropout_finding(run, rate, origin_s, timeline) for run in quiet.candidates
        ),
        deliberate_quiet=tuple(
            quiet_region_finding(run, rate, origin_s, timeline) for run in quiet.deliberate_quiet
        ),
        targets=target_results(targets, measurements),
        length_mismatch=mismatch,
    )


def file_report_to_data(report: FileReport) -> dict[str, JsonValue]:
    """Return the report as JSON data."""
    mismatch = report.length_mismatch
    return {
        "sha256": report.sha256,
        "frames": report.frames,
        "sample_rate": report.sample_rate,
        "channels": report.channels,
        "decoder": report.decoder,
        "measurements": measurements_to_data(report.measurements),
        "region_levels": [region_level_to_data(level) for level in report.region_levels],
        "marker_levels": [marker_level_to_data(level) for level in report.marker_levels],
        "dropout_candidates": [dropout_to_data(item) for item in report.dropout_candidates],
        "deliberate_quiet": [quiet_region_to_data(item) for item in report.deliberate_quiet],
        "length_mismatch": None
        if mismatch is None
        else {"file_frames": mismatch.file_frames, "window_frames": mismatch.window_frames},
        "targets": [
            {
                "name": result.name,
                "target": result.target,
                "tolerance": result.tolerance,
                "measured": result.measured,
                "passed": result.passed,
            }
            for result in report.targets
        ],
        "listening": report.listening,
        "notes": list(report.notes),
    }
