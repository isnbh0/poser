"""The analysis report: its schema, its JSON form, and the built-in analysis policy."""

import json
import math
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import accumulate, islice
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, Literal, cast

import numpy as np

from poser.core.audio import SILENCE_DBFS, to_dbfs
from poser.core.automation import OFF, Gain, Lane, Shape, is_shape
from poser.core.graph import NODE_KINDS, Graph, NodeKind
from poser.core.jsonvalue import JsonValue, json_object
from poser.core.meter import Stretch
from poser.core.performance import Truncation
from poser.core.regions import Region, Regions
from poser.core.revisions import (
    Cause,
    facets_from_data,
    facets_to_data,
)
from poser.core.rules import plain_number, span_problems
from poser.core.song import is_int, is_number
from poser.core.statuses import SkipStatus, SoundFailureStatus, UnrenderedStatus
from poser.core.timeline import (
    Beats,
    FromMarker,
    Position,
    Seconds,
    Timeline,
    abs_seconds,
    position_to_data,
)

MIX_NAME = "mix"
# The report's name in a record.
REPORT_NAME = "report.json"

# Mixing's usual frequency bands, in Hz, for comparing a track's balance between versions.
BANDS: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "sub": (20.0, 60.0),
        "bass": (60.0, 250.0),
        "low_mid": (250.0, 500.0),
        "mid": (500.0, 2000.0),
        "high_mid": (2000.0, 6000.0),
        "high": (6000.0, 20000.0),
    }
)
# The length in beats of a level span where the song declares no meter.
UNMETERED_SPAN_BEATS = 4
LEVEL_FLOOR_DBFS = -120.0
# EBU R128 and many streaming platforms cap true peak at -1 dBTP.
MIX_CEILING_DBTP = -1.0
# The marker level policy: a marker's level is the RMS over this many seconds on each side of it.
MARKER_SPAN_S = 0.25
# The dropout policy. These follow no single standard, since QC tools differ, so analysis records
# them in its definition. A silent run is a stretch of 1 ms-hop windows of DROPOUT_WINDOW_S each,
# all below SILENCE_DBFS; a run of at least DROPOUT_MIN_S that is not deliberate is a candidate.
DROPOUT_WINDOW_S = 0.010
DROPOUT_HOP_S = 0.001
DROPOUT_MIN_S = 0.05


class Defect(StrEnum):
    """A problem that fails the analysis.

    `headroom` means the mix's true peak, measured per ITU-R BS.1770, is above MIX_CEILING_DBTP.
    """

    SILENT = "silent"
    CLIPPING = "clipping"
    HEADROOM = "headroom"


def _finite(owner: str, name: str, value: object, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not is_number(value):
        raise ValueError(f"{owner}.{name} must be a finite number, got {value!r}")


def _bands(owner: str, value: object) -> Mapping[str, float]:
    """Return a read-only copy of band levels, which must have exactly the keys of BANDS."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{owner}.bands_db must be a mapping, got {value!r}")
    bands = dict(cast("Mapping[object, object]", value))
    if set(bands) != set(BANDS):
        raise ValueError(f"{owner}.bands_db must have the keys {list(BANDS)}, got {list(bands)}")
    for name, level in bands.items():
        _finite(owner, f"bands_db[{name!r}]", level)
    return MappingProxyType(cast("dict[str, float]", bands))


def _span_levels(owner: str, value: object) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        raise ValueError(f"{owner}.span_dbfs must be a sequence, got {value!r}")
    levels = tuple(cast("Sequence[object]", value))
    for index, level in enumerate(levels):
        _finite(owner, f"span_dbfs[{index}]", level)
    return cast("tuple[float, ...]", levels)


def _members[T](owner: str, name: str, value: object, kind: type[T]) -> tuple[T, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        raise ValueError(f"{owner}.{name} must be a sequence, got {value!r}")
    items = tuple(cast("Sequence[object]", value))
    for item in items:
        if not isinstance(item, kind):
            raise ValueError(f"{owner}.{name} must hold only {kind.__name__}, got {item!r}")
    return cast("tuple[T, ...]", items)


def _clipped(owner: str, value: object, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not (is_int(value) and value >= 0):
        raise ValueError(f"{owner}.clipped_samples must be an integer of at least 0, got {value!r}")


@dataclass(frozen=True)
class SpanLevels:
    """The true peak and integrated loudness a measurer reports for one span of samples."""

    true_peak_dbtp: float
    integrated_lufs: float | None

    def __post_init__(self) -> None:
        _finite("SpanLevels", "true_peak_dbtp", self.true_peak_dbtp)
        _finite("SpanLevels", "integrated_lufs", self.integrated_lufs, optional=True)


@dataclass(frozen=True)
class Levels:
    """What a level measurer returns for some audio: the whole audio's loudness, true peak, and
    bands, and `spans`, one `SpanLevels` per requested span."""

    integrated_lufs: float | None
    bands_db: Mapping[str, float]
    true_peak_dbtp: float
    spans: tuple[SpanLevels, ...] = ()

    def __post_init__(self) -> None:
        _finite("Levels", "integrated_lufs", self.integrated_lufs, optional=True)
        object.__setattr__(self, "bands_db", _bands("Levels", self.bands_db))
        _finite("Levels", "true_peak_dbtp", self.true_peak_dbtp)
        object.__setattr__(self, "spans", _members("Levels", "spans", self.spans, SpanLevels))


@dataclass(frozen=True)
class Measurements:
    peak_dbfs: float
    true_peak_dbtp: float
    integrated_lufs: float | None
    clipped_samples: int
    bands_db: Mapping[str, float]
    span_dbfs: tuple[float, ...]

    def __post_init__(self) -> None:
        _finite("Measurements", "peak_dbfs", self.peak_dbfs)
        _finite("Measurements", "true_peak_dbtp", self.true_peak_dbtp)
        _finite("Measurements", "integrated_lufs", self.integrated_lufs, optional=True)
        _clipped("Measurements", self.clipped_samples)
        object.__setattr__(self, "bands_db", _bands("Measurements", self.bands_db))
        object.__setattr__(self, "span_dbfs", _span_levels("Measurements", self.span_dbfs))


@dataclass(frozen=True)
class LevelSpan:
    """The beats one level covers, and `number`, the bar's number, or None outside a meter."""

    beat: float
    end: float
    number: int | None = None

    def __post_init__(self) -> None:
        if problems := span_problems(self.beat, self.end, "LevelSpan", "beat"):
            raise ValueError("\n".join(problems))
        if self.number is not None and not (is_int(self.number) and self.number >= 1):
            raise ValueError(
                f"LevelSpan.number must be None or an integer of at least 1, got {self.number!r}"
            )


def level_spans(graph: Graph) -> tuple[LevelSpan, ...]:
    """Return the spans a graph's levels cover: its window, clipped as region spans are.

    A metered stretch gives its bars, numbered as `Meter.bars` numbers them. An unmetered stretch
    gives unnumbered spans of UNMETERED_SPAN_BEATS counted from its start. The spans run to the
    window's end, the last cut there, and a span that starts before the window starts at it. A
    span wholly outside the window is dropped.
    """
    timeline = graph.timeline
    first_beat = timeline.beats(Seconds(timeline.window_start_s))
    last = timeline.beats(Seconds(timeline.window_end_s))
    numbered = iter(graph.meter.bars(last))
    spans: list[LevelSpan] = []
    for stretch in graph.meter.stretches(last):
        if stretch.bar is None:
            unmetered = Stretch(stretch.start, stretch.end, UNMETERED_SPAN_BEATS)
            spans += [LevelSpan(beat, end) for beat, end in unmetered.bars()]
        else:
            bars = islice(numbered, len(stretch.bars()))
            spans += [LevelSpan(bar.beat, bar.end, bar.number) for bar in bars]
    inside: list[LevelSpan] = []
    for span in spans:
        first, last_sample = timeline.window_bounds(Beats(span.beat), Beats(span.end))
        if first < last_sample:
            beat, end = max(span.beat, first_beat), min(span.end, last)
            inside.append(LevelSpan(beat, end, span.number))
    return tuple(inside)


@dataclass(frozen=True)
class RegionLevel:
    """The levels over one region, as the song authored it: its layer, `start` and `end` as
    position data (beats or text such as `"2.5s"`), and its `text`.

    The levels are None for a region wholly outside the measured audio, and cover only the part
    inside it for a region that extends past. `rms_dbfs` is the RMS level, and the true peak and
    integrated loudness come from the measurer over the region's samples; the loudness is also
    None where the part inside is shorter than 400 ms or silent.
    """

    layer: str
    start: float | str
    end: float | str
    text: str
    rms_dbfs: float | None
    true_peak_dbtp: float | None
    integrated_lufs: float | None

    def __post_init__(self) -> None:
        _key("RegionLevel", "layer", self.layer)
        for name in ("start", "end"):
            value = getattr(self, name)
            if not (is_number(value) or (isinstance(value, str) and value)):
                raise ValueError(f"RegionLevel.{name} must be a number or text, got {value!r}")
        if not isinstance(self.text, str):
            raise ValueError(f"RegionLevel.text must be a str, got {self.text!r}")
        for name in ("rms_dbfs", "true_peak_dbtp", "integrated_lufs"):
            _finite("RegionLevel", name, getattr(self, name), optional=True)


@dataclass(frozen=True)
class MarkerLevel:
    """The RMS level in dBFS over MARKER_SPAN_S either side of a marker, clipped to the measured
    audio, or None for a marker whose span lies wholly outside it."""

    name: str
    rms_dbfs: float | None

    def __post_init__(self) -> None:
        _key("MarkerLevel", "name", self.name)
        _finite("MarkerLevel", "rms_dbfs", self.rms_dbfs, optional=True)


@dataclass(frozen=True)
class _Found:
    """Where a finding lies on one channel: `start_s` and `end_s` are seconds on the timeline when
    the audio is placed on one, and from the audio's first sample otherwise. `start_beat` and
    `end_beat` are the same instants in beats, None without a timeline."""

    channel: int
    start_s: float
    end_s: float
    start_beat: float | None
    end_beat: float | None

    def __post_init__(self) -> None:
        owner = type(self).__name__
        if not (is_int(self.channel) and self.channel >= 0):
            raise ValueError(f"{owner}.channel must be an integer of at least 0: {self.channel!r}")
        _finite(owner, "start_s", self.start_s)
        _finite(owner, "end_s", self.end_s)
        _finite(owner, "start_beat", self.start_beat, optional=True)
        _finite(owner, "end_beat", self.end_beat, optional=True)
        if self.start_s > self.end_s:
            raise ValueError(f"{owner}.start_s must not exceed end_s: {self.start_s!r}")
        if (self.start_beat is None) != (self.end_beat is None):
            raise ValueError(f"{owner} holds both beats or neither")
        if (
            self.start_beat is not None
            and self.end_beat is not None
            and self.start_beat > self.end_beat
        ):
            raise ValueError(f"{owner}.start_beat must not exceed end_beat: {self.start_beat!r}")


@dataclass(frozen=True)
class Dropout(_Found):
    """A stretch of one channel that is silent where nothing said it should be: a finding for a
    listener, never a defect."""


@dataclass(frozen=True)
class QuietRegion(_Found):
    """Silence inside a `deliberate` region, which is not a candidate. It names the region by its
    layer and text."""

    layer: str
    text: str

    def __post_init__(self) -> None:
        super().__post_init__()
        _key("QuietRegion", "layer", self.layer)
        if not isinstance(self.text, str):
            raise ValueError(f"QuietRegion.text must be a str, got {self.text!r}")


def _key(owner: str, name: str, value: object, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not (isinstance(value, str) and value):
        raise ValueError(f"{owner}.{name} must be a non-empty str, got {value!r}")


def _detail(owner: str, value: object) -> None:
    if not (isinstance(value, str) and value):
        raise ValueError(f"{owner}.detail must be a non-empty str, got {value!r}")


@dataclass(frozen=True)
class GainPoint:
    """One point of a node's gain lane as authored: its position, its decibels or `"off"`, and its
    shape."""

    at: float | str
    value: float | Literal["off"]
    shape: Shape

    def __post_init__(self) -> None:
        if not (is_number(self.at) or (isinstance(self.at, str) and self.at)):
            raise ValueError(f"GainPoint.at must be a number or text, got {self.at!r}")
        if self.value != OFF:
            _finite("GainPoint", "value", self.value)
        if not is_shape(self.shape):
            raise ValueError(f"GainPoint.shape must be step or linear, got {self.shape!r}")


@dataclass(frozen=True)
class GainLane:
    """A node's gain when it changes over time, as a lane's points."""

    points: tuple[GainPoint, ...]

    def __post_init__(self) -> None:
        points = _members("GainLane", "points", self.points, GainPoint)
        if not points:
            raise ValueError("GainLane.points must hold at least one point")
        object.__setattr__(self, "points", points)


def gain_record(gain: Gain) -> float | GainLane:
    """Return a node's gain as the report holds it: the number, or its lane's points."""
    if not isinstance(gain, Lane):
        return gain
    return GainLane(
        tuple(
            GainPoint(position_to_data(point.at), point.value, point.shape) for point in gain.points
        )
    )


def _gain_to_data(gain: float | GainLane) -> JsonValue:
    if isinstance(gain, GainLane):
        return {
            "lane": [
                {"at": point.at, "value": point.value, "shape": point.shape}
                for point in gain.points
            ]
        }
    return gain


def _gain_from_data(data: JsonValue) -> float | GainLane:
    if isinstance(data, dict):
        fields = _exact_fields("gain", data, {"lane"})
        lane = fields["lane"]
        if not isinstance(lane, list):
            raise ValueError(f"a gain lane must be a list of points, got {lane!r}")
        points: list[GainPoint] = []
        for item in lane:
            point = _exact_fields("gain point", item, {"at", "value", "shape"})
            points.append(
                GainPoint(
                    cast("float | str", point["at"]),
                    cast("float | Literal['off']", point["value"]),
                    cast("Shape", point["shape"]),
                )
            )
        return GainLane(tuple(points))
    return cast("float", data)


@dataclass(frozen=True)
class _Node:
    """What every node record holds: the node as the graph has it."""

    name: str
    kind: NodeKind
    upstream: tuple[str, ...]
    gain: float | GainLane

    def __post_init__(self) -> None:
        owner = type(self).__name__
        if not isinstance(self.name, str):
            raise ValueError(f"{owner}.name must be a str, got {self.name!r}")
        if self.kind not in NODE_KINDS:
            raise ValueError(f"{owner}.kind must be one of {NODE_KINDS}, got {self.kind!r}")
        if not isinstance(self.gain, GainLane):
            _finite(owner, "gain", self.gain)
        object.__setattr__(self, "upstream", _members(owner, "upstream", self.upstream, str))


@dataclass(frozen=True)
class _Measured(_Node):
    """A node whose stem was read and measured.

    The keys are the ones a fresh stem of the node would carry, so two reports show which nodes
    changed between song versions. `node_key` is the key of the node's render unit, shared by a
    cycle group's members. `sound_key` digests its sound or recipe, and is None for a delay, which
    has neither. `inputs` holds the digest of each cause's part of the unit's render input.
    """

    node_key: str
    sound_key: str | None
    measurements: Measurements
    defects: tuple[Defect, ...]
    inputs: Mapping[Cause, str] = field(default_factory=dict[Cause, str], kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        owner = type(self).__name__
        _key(owner, "node_key", self.node_key)
        _key(owner, "sound_key", self.sound_key, optional=True)
        if not isinstance(self.measurements, Measurements):
            raise ValueError(f"{owner}.measurements must be Measurements: {self.measurements!r}")
        object.__setattr__(self, "defects", _members(owner, "defects", self.defects, Defect))


@dataclass(frozen=True)
class AnalyzedNode(_Measured):
    """A node of a complete analysis, drawn as `spectrogram`, a path relative to the record."""

    spectrogram: str
    status: ClassVar[str] = "analyzed"

    def __post_init__(self) -> None:
        super().__post_init__()
        _key("AnalyzedNode", "spectrogram", self.spectrogram)


@dataclass(frozen=True)
class MeasuredNode(_Measured):
    """A readable node of an incomplete analysis, which draws no images."""

    status: ClassVar[str] = "measured"


@dataclass(frozen=True)
class UnrenderedNode(_Node):
    """A node the plan keys with no readable stem under its key."""

    node_key: str
    sound_key: str | None
    status: UnrenderedStatus
    detail: str
    inputs: Mapping[Cause, str] = field(default_factory=dict[Cause, str], kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        _key("UnrenderedNode", "node_key", self.node_key)
        _key("UnrenderedNode", "sound_key", self.sound_key, optional=True)
        if not isinstance(self.status, UnrenderedStatus):
            raise ValueError(f"UnrenderedNode.status must be an UnrenderedStatus: {self.status!r}")
        _detail("UnrenderedNode", self.detail)


@dataclass(frozen=True)
class UnplannedNode(_Node):
    """A node the plan cannot key, with the status render-song gives it. `sound_key` is None when
    the node's own sound or recipe does not resolve, or for a delay."""

    sound_key: str | None
    status: SoundFailureStatus | SkipStatus
    detail: str

    def __post_init__(self) -> None:
        super().__post_init__()
        _key("UnplannedNode", "sound_key", self.sound_key, optional=True)
        if not isinstance(self.status, SoundFailureStatus | SkipStatus):
            raise ValueError(f"UnplannedNode.status must be a plan failure: {self.status!r}")
        _detail("UnplannedNode", self.detail)


type NodeRecord = AnalyzedNode | MeasuredNode | UnrenderedNode | UnplannedNode

# Every node status value a report can hold.
ANALYSIS_STATUSES: tuple[str, ...] = tuple(
    dict.fromkeys(
        [
            AnalyzedNode.status,
            MeasuredNode.status,
            *(str(status) for status in UnrenderedStatus),
            *(str(status) for status in SoundFailureStatus),
            *(str(status) for status in SkipStatus),
        ]
    )
)


@dataclass(frozen=True)
class MixReport:
    """The mix, with `inputs`, the digest of each cause's part of its key's payload."""

    path: str
    measurements: Measurements
    spectrogram: str
    defects: tuple[Defect, ...]
    region_levels: tuple[RegionLevel, ...]
    marker_levels: tuple[MarkerLevel, ...]
    dropout_candidates: tuple[Dropout, ...]
    inputs: Mapping[Cause, str] = field(default_factory=dict[Cause, str], kw_only=True)

    def __post_init__(self) -> None:
        _key("MixReport", "path", self.path)
        if not isinstance(self.measurements, Measurements):
            raise ValueError(f"MixReport.measurements must be Measurements: {self.measurements!r}")
        _key("MixReport", "spectrogram", self.spectrogram)
        object.__setattr__(self, "defects", _members("MixReport", "defects", self.defects, Defect))
        for name, kind in (
            ("region_levels", RegionLevel),
            ("marker_levels", MarkerLevel),
            ("dropout_candidates", Dropout),
        ):
            object.__setattr__(self, name, _members("MixReport", name, getattr(self, name), kind))


@dataclass(frozen=True)
class TruncationFinding:
    """A note a `per_pitch` sound cut short, or dropped, because a later note of its pitch
    started while it sounded. It is a finding, not a defect: it never fails a render or an
    analysis.

    `at` is where the earlier note starts, as the song places it: a number of beats, or position
    text such as `"2.5s"`, as a gain point's `at` is. `cut_at` is where the later note starts, in
    the same form; it equals `at` when both notes start together and the earlier note is dropped.
    `samples_removed` counts from the note's end, or from the render's end for a note that had
    none, and `expressions_removed` counts the expression events that fell after the note's new
    end.
    """

    node: str
    pitch: float
    at: float | str
    cut_at: float | str
    samples_removed: int
    expressions_removed: int

    def __post_init__(self) -> None:
        _key("TruncationFinding", "node", self.node)
        _finite("TruncationFinding", "pitch", self.pitch)
        for name in ("at", "cut_at"):
            value = getattr(self, name)
            if not (is_number(value) or (isinstance(value, str) and value)):
                raise ValueError(
                    f"TruncationFinding.{name} must be a number or text, got {value!r}"
                )
        for name in ("samples_removed", "expressions_removed"):
            value = getattr(self, name)
            if not (is_int(value) and value >= 0):
                raise ValueError(
                    f"TruncationFinding.{name} must be an integer of at least 0, got {value!r}"
                )


def truncation_finding(node: str, truncation: Truncation) -> TruncationFinding:
    """Return the finding a node's truncation makes."""
    return TruncationFinding(
        node,
        truncation.pitch,
        position_to_data(truncation.at),
        position_to_data(truncation.cut_at),
        truncation.samples_removed,
        truncation.expressions_removed,
    )


def _position_label(at: float | str) -> str:
    return f"beat {at}" if is_number(at) else repr(at)


def truncation_text(finding: TruncationFinding) -> str:
    """Return a finding as one line, such as `lead: shortened the note at pitch 57 at beat 0 to
    end at beat 2, where a later note of its pitch starts; removed 28800 samples (0.600 s) and 0
    expression events`. A dropped note reads `dropped the note at pitch 57 at beat 0, which a
    later note of its pitch starts with`."""
    at = _position_label(finding.at)
    if finding.cut_at == finding.at:
        what = f"dropped the note at pitch {finding.pitch} at {at}, which a later note of its "
        what += "pitch starts with"
    else:
        cut = _position_label(finding.cut_at)
        what = (
            f"shortened the note at pitch {finding.pitch} at {at} to end at {cut}, where a "
            "later note of its pitch starts"
        )
    seconds = abs_seconds(finding.samples_removed)
    return (
        f"{finding.node}: {what}; removed {finding.samples_removed} samples ({seconds:.3f} s) "
        f"and {finding.expressions_removed} expression events"
    )


def truncation_to_data(finding: TruncationFinding) -> dict[str, JsonValue]:
    return {
        "node": finding.node,
        "pitch": finding.pitch,
        "at": finding.at,
        "cut_at": finding.cut_at,
        "samples_removed": finding.samples_removed,
        "expressions_removed": finding.expressions_removed,
    }


TRUNCATION_KEYS = {"node", "pitch", "at", "cut_at", "samples_removed", "expressions_removed"}


def _truncation_from_data(data: JsonValue) -> TruncationFinding:
    fields = _exact_fields("truncation", data, TRUNCATION_KEYS)
    return TruncationFinding(
        cast("str", fields["node"]),
        cast("float", fields["pitch"]),
        cast("float | str", fields["at"]),
        cast("float | str", fields["cut_at"]),
        cast("int", fields["samples_removed"]),
        cast("int", fields["expressions_removed"]),
    )


def _truncations_from_data(data: JsonValue) -> tuple[TruncationFinding, ...]:
    if not isinstance(data, list):
        raise ValueError(f"truncations must be a list, got {data!r}")
    return tuple(_truncation_from_data(item) for item in data)


def _spans(owner: str, spans: object, nodes: Iterable[object], mix: object = None) -> None:
    """Check a report's spans, and that every measured level list has one level per span."""
    count = len(_members(owner, "spans", spans, LevelSpan))
    measured = [
        (f"node {node.name!r}", node.measurements) for node in nodes if isinstance(node, _Measured)
    ]
    if isinstance(mix, MixReport):
        measured.append(("the mix", mix.measurements))
    for name, measurements in measured:
        if len(measurements.span_dbfs) != count:
            raise ValueError(
                f"{owner}: {name} has {len(measurements.span_dbfs)} span_dbfs levels for "
                f"{count} spans"
            )


def _identity(owner: str, song: object, song_sha256: object) -> None:
    if not isinstance(song, str):
        raise ValueError(f"{owner}.song must be a str, got {song!r}")
    if not isinstance(song_sha256, str):
        raise ValueError(f"{owner}.song_sha256 must be a str, got {song_sha256!r}")


@dataclass(frozen=True)
class CompleteReport:
    """An analysis in which every node analyzed, so it has a mix.

    `record_key` addresses the record the report is kept in, and `mix_key` the mix it holds; a
    report cannot be constructed without them, so no path writes a record without its keys.
    `song_sha256` digests the song text that record holds, so one song version always has one
    digest. `reused` says how this run obtained the report: False when it measured and drew, True
    when it found the record already in the store and read this report back from it. It is never
    written into a record; like a render result's `cached`, it describes the run, not the audio.
    """

    song: str
    record_key: str
    mix_key: str
    song_sha256: str
    spans: tuple[LevelSpan, ...]
    nodes: tuple[AnalyzedNode, ...]
    mix: MixReport
    reused: bool = False
    truncations: tuple[TruncationFinding, ...] = ()

    def __post_init__(self) -> None:
        _identity("CompleteReport", self.song, self.song_sha256)
        object.__setattr__(
            self,
            "truncations",
            _members("CompleteReport", "truncations", self.truncations, TruncationFinding),
        )
        _key("CompleteReport", "record_key", self.record_key)
        _key("CompleteReport", "mix_key", self.mix_key)
        if not isinstance(self.reused, bool):
            raise ValueError(f"CompleteReport.reused must be a bool, got {self.reused!r}")
        nodes = _members("CompleteReport", "nodes", self.nodes, AnalyzedNode)
        object.__setattr__(self, "nodes", nodes)
        if not isinstance(self.mix, MixReport):
            raise ValueError(f"CompleteReport.mix must be a MixReport, got {self.mix!r}")
        _spans("CompleteReport", self.spans, nodes, self.mix)
        object.__setattr__(self, "spans", tuple(self.spans))


@dataclass(frozen=True)
class IncompleteReport:
    """An analysis in which some node has no readable stem, so nothing is mixed or drawn.

    An incomplete analysis addresses no record: its report is kept as a draft, swept by the next
    analysis, so it holds `record_key`, the key of the record it would have completed, but no
    `mix_key`, and it never carries a mix.
    """

    song: str
    record_key: str
    song_sha256: str
    spans: tuple[LevelSpan, ...]
    nodes: tuple[MeasuredNode | UnrenderedNode | UnplannedNode, ...]
    truncations: tuple[TruncationFinding, ...] = ()

    def __post_init__(self) -> None:
        _identity("IncompleteReport", self.song, self.song_sha256)
        object.__setattr__(
            self,
            "truncations",
            _members("IncompleteReport", "truncations", self.truncations, TruncationFinding),
        )
        _key("IncompleteReport", "record_key", self.record_key)
        nodes = _members("IncompleteReport", "nodes", self.nodes, _Node)
        if any(isinstance(node, AnalyzedNode) for node in nodes):
            raise ValueError("an IncompleteReport holds measured nodes, not analyzed ones")
        if all(isinstance(node, MeasuredNode) for node in nodes):
            raise ValueError("an IncompleteReport needs a node that is not measured")
        object.__setattr__(self, "nodes", nodes)
        _spans("IncompleteReport", self.spans, nodes)
        object.__setattr__(self, "spans", tuple(self.spans))


type Report = CompleteReport | IncompleteReport


def measurements_to_data(measurements: Measurements) -> JsonValue:
    return {
        "peak_dbfs": measurements.peak_dbfs,
        "true_peak_dbtp": measurements.true_peak_dbtp,
        "integrated_lufs": measurements.integrated_lufs,
        "clipped_samples": measurements.clipped_samples,
        "bands_db": dict(measurements.bands_db),
        "span_dbfs": list(measurements.span_dbfs),
    }


def _node_to_data(node: NodeRecord) -> JsonValue:
    data: dict[str, JsonValue] = {
        "name": node.name,
        "kind": node.kind,
        "upstream": list(node.upstream),
        "gain": _gain_to_data(node.gain),
        "status": str(node.status),
    }
    match node:
        case AnalyzedNode() | MeasuredNode():
            data.update(
                node_key=node.node_key,
                sound_key=node.sound_key,
                inputs=facets_to_data(node.inputs),
                measurements=measurements_to_data(node.measurements),
                defects=[str(defect) for defect in node.defects],
            )
            if isinstance(node, AnalyzedNode):
                data["spectrogram"] = node.spectrogram
        case UnrenderedNode():
            data.update(
                node_key=node.node_key,
                sound_key=node.sound_key,
                inputs=facets_to_data(node.inputs),
                detail=node.detail,
            )
        case UnplannedNode():
            data.update(sound_key=node.sound_key, detail=node.detail)
    return data


def region_level_to_data(level: RegionLevel) -> JsonValue:
    return {
        "layer": level.layer,
        "start": level.start,
        "end": level.end,
        "text": level.text,
        "rms_dbfs": level.rms_dbfs,
        "true_peak_dbtp": level.true_peak_dbtp,
        "integrated_lufs": level.integrated_lufs,
    }


def marker_level_to_data(level: MarkerLevel) -> JsonValue:
    return {"name": level.name, "rms_dbfs": level.rms_dbfs}


def dropout_to_data(dropout: Dropout) -> dict[str, JsonValue]:
    """Return a dropout candidate as JSON data."""
    return {
        "channel": dropout.channel,
        "start_s": dropout.start_s,
        "end_s": dropout.end_s,
        "start_beat": dropout.start_beat,
        "end_beat": dropout.end_beat,
    }


def quiet_region_to_data(quiet: QuietRegion) -> dict[str, JsonValue]:
    """Return a deliberate-quiet piece as JSON data: a candidate's fields, and its region."""
    return {
        "channel": quiet.channel,
        "start_s": quiet.start_s,
        "end_s": quiet.end_s,
        "start_beat": quiet.start_beat,
        "end_beat": quiet.end_beat,
        "layer": quiet.layer,
        "text": quiet.text,
    }


def _mix_to_data(mix: MixReport) -> JsonValue:
    return {
        "path": mix.path,
        "measurements": measurements_to_data(mix.measurements),
        "spectrogram": mix.spectrogram,
        "defects": [str(defect) for defect in mix.defects],
        "region_levels": [region_level_to_data(level) for level in mix.region_levels],
        "marker_levels": [marker_level_to_data(level) for level in mix.marker_levels],
        "dropout_candidates": [dropout_to_data(dropout) for dropout in mix.dropout_candidates],
        "inputs": facets_to_data(mix.inputs),
    }


def _span_to_data(span: LevelSpan) -> JsonValue:
    data: dict[str, JsonValue] = {"beat": plain_number(span.beat), "end": plain_number(span.end)}
    if span.number is not None:
        data["number"] = span.number
    return data


def _report_scalars_to_data(report: Report) -> dict[str, JsonValue]:
    data: dict[str, JsonValue] = {
        "status": "complete" if isinstance(report, CompleteReport) else "incomplete",
        "song": report.song,
        "record_key": report.record_key,
    }
    if isinstance(report, CompleteReport):
        data["mix_key"] = report.mix_key
    data["song_sha256"] = report.song_sha256
    return data


def report_to_data(report: Report) -> JsonValue:
    """Return the report as JSON data: tuples as lists, and mappings as objects.

    `reused` describes the run, not the analysis, so it is not part of a record's bytes.
    """
    data = _report_scalars_to_data(report)
    data["spans"] = [_span_to_data(span) for span in report.spans]
    data["nodes"] = [_node_to_data(node) for node in report.nodes]
    data["truncations"] = [truncation_to_data(finding) for finding in report.truncations]
    if isinstance(report, CompleteReport):
        data["mix"] = _mix_to_data(report.mix)
    return data


COMPLETE_REPORT_KEYS = {
    "status",
    "song",
    "record_key",
    "mix_key",
    "song_sha256",
    "spans",
    "nodes",
    "truncations",
    "mix",
}
INCOMPLETE_REPORT_KEYS = {
    "status",
    "song",
    "record_key",
    "song_sha256",
    "spans",
    "nodes",
    "truncations",
}
MEASUREMENT_KEYS = {
    "peak_dbfs",
    "true_peak_dbtp",
    "integrated_lufs",
    "clipped_samples",
    "bands_db",
    "span_dbfs",
}
MIX_KEYS = {
    "path",
    "measurements",
    "spectrogram",
    "defects",
    "region_levels",
    "marker_levels",
    "dropout_candidates",
    "inputs",
}
REGION_LEVEL_KEYS = {
    "layer",
    "start",
    "end",
    "text",
    "rms_dbfs",
    "true_peak_dbtp",
    "integrated_lufs",
}
MARKER_LEVEL_KEYS = {"name", "rms_dbfs"}
DROPOUT_KEYS = {"channel", "start_s", "end_s", "start_beat", "end_beat"}
QUIET_REGION_KEYS = DROPOUT_KEYS | {"layer", "text"}
_NODE_BASE_KEYS = {"name", "kind", "upstream", "gain", "status"}
_ANALYZED_KEYS = _NODE_BASE_KEYS | {
    "node_key",
    "sound_key",
    "inputs",
    "measurements",
    "defects",
    "spectrogram",
}
_MEASURED_KEYS = _NODE_BASE_KEYS | {"node_key", "sound_key", "inputs", "measurements", "defects"}
_UNRENDERED_KEYS = _NODE_BASE_KEYS | {"node_key", "sound_key", "inputs", "detail"}
_UNPLANNED_KEYS = _NODE_BASE_KEYS | {"sound_key", "detail"}


def _exact_fields(owner: str, data: JsonValue, keys: set[str]) -> dict[str, JsonValue]:
    """Return JSON data as a mapping holding exactly `keys`, raising ValueError otherwise."""
    if not isinstance(data, dict) or set(data) != keys:
        raise ValueError(f"{owner} must hold exactly {sorted(keys)}, got {data!r}")
    return data


def _span_from_data(data: JsonValue) -> LevelSpan:
    if not isinstance(data, dict) or not {"beat", "end"} <= set(data) <= {"beat", "end", "number"}:
        raise ValueError(f"a span must hold beat and end, and a number, got {data!r}")
    return LevelSpan(
        cast("float", data["beat"]),
        cast("float", data["end"]),
        cast("int | None", data.get("number")),
    )


def _measurements_from_data(data: JsonValue) -> Measurements:
    fields = _exact_fields("measurements", data, MEASUREMENT_KEYS)
    return Measurements(
        peak_dbfs=cast("float", fields["peak_dbfs"]),
        true_peak_dbtp=cast("float", fields["true_peak_dbtp"]),
        integrated_lufs=cast("float | None", fields["integrated_lufs"]),
        clipped_samples=cast("int", fields["clipped_samples"]),
        bands_db=cast("dict[str, float]", fields["bands_db"]),
        span_dbfs=tuple(cast("list[float]", fields["span_dbfs"])),
    )


def _node_from_data(data: JsonValue) -> NodeRecord:
    if not isinstance(data, dict) or not isinstance(data.get("status"), str):
        raise ValueError(f"a node must be an object with a status, got {data!r}")
    status = data["status"]
    name = cast("str", data.get("name"))
    kind = cast("NodeKind", data.get("kind"))
    upstream = tuple(cast("list[str]", data.get("upstream", [])))
    gain = _gain_from_data(data.get("gain"))
    if status == "analyzed":
        fields = _exact_fields("node", data, _ANALYZED_KEYS)
        return AnalyzedNode(
            name,
            kind,
            upstream,
            gain,
            cast("str", fields["node_key"]),
            cast("str | None", fields["sound_key"]),
            _measurements_from_data(fields["measurements"]),
            tuple(Defect(defect) for defect in cast("list[str]", fields["defects"])),
            cast("str", fields["spectrogram"]),
            inputs=facets_from_data(fields["inputs"]),
        )
    if status == "measured":
        fields = _exact_fields("node", data, _MEASURED_KEYS)
        return MeasuredNode(
            name,
            kind,
            upstream,
            gain,
            cast("str", fields["node_key"]),
            cast("str | None", fields["sound_key"]),
            _measurements_from_data(fields["measurements"]),
            tuple(Defect(defect) for defect in cast("list[str]", fields["defects"])),
            inputs=facets_from_data(fields["inputs"]),
        )
    if status in {str(value) for value in UnrenderedStatus}:
        fields = _exact_fields("node", data, _UNRENDERED_KEYS)
        return UnrenderedNode(
            name,
            kind,
            upstream,
            gain,
            cast("str", fields["node_key"]),
            cast("str | None", fields["sound_key"]),
            UnrenderedStatus(status),
            cast("str", fields["detail"]),
            inputs=facets_from_data(fields["inputs"]),
        )
    if status in {str(value) for value in SoundFailureStatus}:
        fields = _exact_fields("node", data, _UNPLANNED_KEYS)
        return UnplannedNode(
            name,
            kind,
            upstream,
            gain,
            cast("str | None", fields["sound_key"]),
            SoundFailureStatus(status),
            cast("str", fields["detail"]),
        )
    if status in {str(value) for value in SkipStatus}:
        fields = _exact_fields("node", data, _UNPLANNED_KEYS)
        return UnplannedNode(
            name,
            kind,
            upstream,
            gain,
            cast("str | None", fields["sound_key"]),
            SkipStatus(status),
            cast("str", fields["detail"]),
        )
    raise ValueError(f"a node's status is not one a report holds, got {status!r}")


def _list_field(owner: str, value: JsonValue) -> list[JsonValue]:
    if not isinstance(value, list):
        raise ValueError(f"{owner} must be a list, got {value!r}")
    return value


def _region_level_from_data(data: JsonValue) -> RegionLevel:
    fields = _exact_fields("region level", data, REGION_LEVEL_KEYS)
    return RegionLevel(
        cast("str", fields["layer"]),
        cast("float | str", fields["start"]),
        cast("float | str", fields["end"]),
        cast("str", fields["text"]),
        cast("float | None", fields["rms_dbfs"]),
        cast("float | None", fields["true_peak_dbtp"]),
        cast("float | None", fields["integrated_lufs"]),
    )


def _marker_level_from_data(data: JsonValue) -> MarkerLevel:
    fields = _exact_fields("marker level", data, MARKER_LEVEL_KEYS)
    return MarkerLevel(cast("str", fields["name"]), cast("float | None", fields["rms_dbfs"]))


def dropout_from_data(data: JsonValue) -> Dropout:
    """Parse a dropout candidate: the inverse of `dropout_to_data`."""
    fields = _exact_fields("dropout", data, DROPOUT_KEYS)
    return Dropout(
        cast("int", fields["channel"]),
        cast("float", fields["start_s"]),
        cast("float", fields["end_s"]),
        cast("float | None", fields["start_beat"]),
        cast("float | None", fields["end_beat"]),
    )


def quiet_region_from_data(data: JsonValue) -> QuietRegion:
    """Parse a deliberate-quiet piece: the inverse of `quiet_region_to_data`."""
    fields = _exact_fields("deliberate quiet", data, QUIET_REGION_KEYS)
    return QuietRegion(
        cast("int", fields["channel"]),
        cast("float", fields["start_s"]),
        cast("float", fields["end_s"]),
        cast("float | None", fields["start_beat"]),
        cast("float | None", fields["end_beat"]),
        cast("str", fields["layer"]),
        cast("str", fields["text"]),
    )


def _mix_from_data(data: JsonValue) -> MixReport:
    fields = _exact_fields("mix", data, MIX_KEYS)
    return MixReport(
        cast("str", fields["path"]),
        _measurements_from_data(fields["measurements"]),
        cast("str", fields["spectrogram"]),
        tuple(Defect(defect) for defect in cast("list[str]", fields["defects"])),
        tuple(
            _region_level_from_data(item)
            for item in _list_field("region_levels", fields["region_levels"])
        ),
        tuple(
            _marker_level_from_data(item)
            for item in _list_field("marker_levels", fields["marker_levels"])
        ),
        tuple(
            dropout_from_data(item)
            for item in _list_field("dropout_candidates", fields["dropout_candidates"])
        ),
        inputs=facets_from_data(fields["inputs"]),
    )


def report_from_data(data: JsonValue) -> Report:
    """Parse a report's JSON data back into a Report: the inverse of `report_to_data`.

    Raises ValueError for data a report cannot hold, so a damaged record never reads as a report.
    """
    if not isinstance(data, dict) or not isinstance(data.get("status"), str):
        raise ValueError(f"a report must be an object with a status, got {data!r}")
    status = data["status"]
    if status == "complete":
        fields = _exact_fields("report", data, COMPLETE_REPORT_KEYS)
        return CompleteReport(
            cast("str", fields["song"]),
            cast("str", fields["record_key"]),
            cast("str", fields["mix_key"]),
            cast("str", fields["song_sha256"]),
            tuple(_span_from_data(span) for span in cast("list[JsonValue]", fields["spans"])),
            tuple(
                cast(
                    "tuple[AnalyzedNode, ...]",
                    tuple(
                        _node_from_data(node) for node in cast("list[JsonValue]", fields["nodes"])
                    ),
                )
            ),
            _mix_from_data(fields["mix"]),
            truncations=_truncations_from_data(fields["truncations"]),
        )
    if status == "incomplete":
        fields = _exact_fields("report", data, INCOMPLETE_REPORT_KEYS)
        return IncompleteReport(
            cast("str", fields["song"]),
            cast("str", fields["record_key"]),
            cast("str", fields["song_sha256"]),
            tuple(_span_from_data(span) for span in cast("list[JsonValue]", fields["spans"])),
            tuple(
                cast(
                    "tuple[MeasuredNode | UnrenderedNode | UnplannedNode, ...]",
                    tuple(
                        _node_from_data(node) for node in cast("list[JsonValue]", fields["nodes"])
                    ),
                )
            ),
            _truncations_from_data(fields["truncations"]),
        )
    raise ValueError(f"a report's status must be complete or incomplete, got {status!r}")


def read_report(record: Path) -> Report | None:
    """Read the report in a record's directory, or None when the file is missing, unreadable,
    or not a report of the current schema."""
    try:
        text = (record / REPORT_NAME).read_text(encoding="utf-8")
        return report_from_data(json.loads(text))
    except (OSError, UnicodeDecodeError, ValueError):
        return None


@dataclass(frozen=True)
class RecordReport:
    """What a record's report tells the store that keeps it: the record key the report names,
    the digest of the song text the record holds, and the unit keys its nodes render with.

    This type is the whole mapping from a record's `report.json` to what the store reads of it,
    and it lives beside the writers above: a report field renames in one module, and the store
    hand-parses no field name.
    """

    record_key: str | None
    """The record the report names itself as, or None when it names none the store can read."""
    song_sha256: str | None
    """The song digest the report holds, or None when it carries none the store can read."""
    unit_keys: frozenset[str] | None
    """Every unit key the report's nodes name, or None when its nodes cannot be read as a
    report's."""


def record_report(text: str) -> RecordReport | None:
    """Read a record's report for the store that keeps it, or None when the text cannot be a
    report's JSON object at all: the store then treats what the record holds as unknowable.

    A report the schema would refuse can still carry what the store reads, so a readable
    `record_key` or `song_sha256` survives, and nodes that are not a report's yield no
    `unit_keys` while a node without a key contributes none: the identity check and GC liveness
    each take what they can read, and the caller turns damage into its own conservative
    behavior. This is the one place that owns the report's field names on the reading side.
    """
    try:
        fields = json_object(json.loads(text))
    except ValueError:
        return None
    if fields is None:
        return None
    record_key = fields.get("record_key")
    song_sha256 = fields.get("song_sha256")
    nodes = fields.get("nodes")
    keys: set[str] | None = set()
    if not isinstance(nodes, list):
        keys = None
    else:
        for node in nodes:
            entry = json_object(node)
            if entry is None:
                keys = None
                break
            key = entry.get("node_key")
            if isinstance(key, str):
                keys.add(key)
    return RecordReport(
        record_key if isinstance(record_key, str) else None,
        song_sha256 if isinstance(song_sha256, str) else None,
        None if keys is None else frozenset(keys),
    )


def span_dbfs(audio: np.ndarray, bounds: Sequence[tuple[int, int]]) -> list[float]:
    """Return the RMS level in dBFS between each `(start, stop)` pair of sample indexes. A stop
    past the audio is clamped to its length."""
    mono = audio.mean(axis=0, dtype=np.float64)
    levels = []
    for start, end in bounds:
        span = mono[start : min(end, mono.size)]
        rms = math.sqrt(float(np.mean(span**2))) if span.size else 0.0
        level = 20.0 * math.log10(rms) if rms > 0 else LEVEL_FLOOR_DBFS
        levels.append(round(max(level, LEVEL_FLOOR_DBFS), 2))
    return levels


def measurements_of(
    samples: np.ndarray, levels: Levels, span_dbfs: Sequence[float]
) -> Measurements:
    """Return the measurements of `samples`: the sample peak and the clipping count from one
    `np.abs` pass, the measurer's `levels`, and the given span levels."""
    magnitudes = np.abs(samples)
    return Measurements(
        peak_dbfs=to_dbfs(float(magnitudes.max(initial=0.0))),
        true_peak_dbtp=levels.true_peak_dbtp,
        integrated_lufs=levels.integrated_lufs,
        clipped_samples=int(np.count_nonzero(magnitudes > 1.0)),
        bands_db=levels.bands_db,
        span_dbfs=tuple(span_dbfs),
    )


type Placer = Callable[[Position, Position], tuple[int, int]]
"""Places a span of the timeline on the measured audio: the `(first, last)` sample bounds,
clipped to the audio and empty for a span wholly outside it. A graph's analysis uses
`Timeline.window_bounds`."""


@dataclass(frozen=True)
class PlacedRegion:
    """A region and its sample bounds in the measured audio, empty when it lies outside."""

    layer: str
    region: Region
    start: int
    end: int


def place_regions(regions: Regions, place: Placer) -> tuple[PlacedRegion, ...]:
    """Place every region of every layer, in authored order."""
    return tuple(
        PlacedRegion(layer, region, *place(region.start, region.end))
        for layer, members in regions.pairs
        for region in members
    )


def region_bounds(placed: Sequence[PlacedRegion]) -> list[tuple[int, int]]:
    """Return the bounds a measurer measures for these regions: those with samples, in order."""
    return [(item.start, item.end) for item in placed if item.start < item.end]


def region_levels(
    samples: np.ndarray, placed: Sequence[PlacedRegion], measured: Sequence[SpanLevels]
) -> tuple[RegionLevel, ...]:
    """Return each region's levels over its part of `samples`. `measured` is the measurer's
    `Levels.spans` for `region_bounds(placed)`; a region with no samples gets None levels."""
    wanted = len(region_bounds(placed))
    if len(measured) != wanted:
        raise ValueError(f"the measurer returned {len(measured)} span levels for {wanted} regions")
    spans = iter(measured)
    levels: list[RegionLevel] = []
    for item in placed:
        region = item.region
        start, end = position_to_data(region.start), position_to_data(region.end)
        if item.start < item.end:
            span = next(spans)
            rms = span_dbfs(samples, [(item.start, item.end)])[0]
            levels.append(
                RegionLevel(
                    item.layer,
                    start,
                    end,
                    region.text,
                    rms,
                    round(span.true_peak_dbtp, 2),
                    None if span.integrated_lufs is None else round(span.integrated_lufs, 2),
                )
            )
        else:
            levels.append(RegionLevel(item.layer, start, end, region.text, None, None, None))
    return tuple(levels)


def marker_levels(
    samples: np.ndarray, markers: Mapping[str, Position], place: Placer
) -> tuple[MarkerLevel, ...]:
    """Return the RMS level over MARKER_SPAN_S either side of each marker, in marker order, None
    where that span lies wholly outside the audio."""
    levels: list[MarkerLevel] = []
    for name in markers:
        first, last = place(
            FromMarker(name, Seconds(-MARKER_SPAN_S)), FromMarker(name, Seconds(MARKER_SPAN_S))
        )
        rms = span_dbfs(samples, [(first, last)])[0] if first < last else None
        levels.append(MarkerLevel(name, rms))
    return tuple(levels)


@dataclass(frozen=True)
class DeliberateSpan:
    """A deliberate region's sample bounds in the measured audio, with the region it names."""

    start: int
    end: int
    layer: str
    text: str


def deliberate_spans(placed: Sequence[PlacedRegion]) -> tuple[DeliberateSpan, ...]:
    """Return the `deliberate` regions, in any layer, that have samples in the audio."""
    return tuple(
        DeliberateSpan(item.start, item.end, item.layer, item.region.text)
        for item in placed
        if item.region.deliberate and item.start < item.end
    )


@dataclass(frozen=True)
class QuietRun:
    """A silent run of one channel, in samples of the audio: `start` is its first sample and `end`
    the sample after its last."""

    channel: int
    start: int
    end: int


@dataclass(frozen=True)
class DeliberateQuietRun(QuietRun):
    """A piece of silence inside a deliberate region, which it names."""

    layer: str
    text: str


@dataclass(frozen=True)
class Dropouts:
    """What `dropout_candidates` finds: the candidates, and the silence inside deliberate
    regions."""

    candidates: tuple[QuietRun, ...]
    deliberate_quiet: tuple[DeliberateQuietRun, ...]


def dropout_candidates(
    samples: np.ndarray, sample_rate: int, deliberate: Sequence[DeliberateSpan]
) -> Dropouts:
    """Find the silent runs of each channel that nothing marks as deliberate.

    A run is a maximal stretch of windows below SILENCE_DBFS, DROPOUT_WINDOW_S long at a hop of
    DROPOUT_HOP_S, taking only windows wholly inside the audio. It spans from its first window's
    start to its last window's end. A run that includes the audio's first or last window is
    leading or trailing quiet, not a loss, and is dropped. The deliberate spans, from any layer,
    are subtracted from each run: the pieces inside go to `deliberate_quiet`, and the leftover
    pieces of at least DROPOUT_MIN_S are candidates. Durations convert at `sample_rate`, and
    offsets are samples from the audio's first, so a caller places them on its own timeline.
    """
    window = max(1, round(DROPOUT_WINDOW_S * sample_rate))
    hop = max(1, round(DROPOUT_HOP_S * sample_rate))
    shortest = round(DROPOUT_MIN_S * sample_rate)
    frames = samples.shape[1]
    if frames < window:
        return Dropouts((), ())
    ordered = sorted(deliberate, key=lambda span: (span.start, span.end))
    span_starts = [span.start for span in ordered]
    # `reach[i]` is the furthest end among the first i + 1 spans, so the spans before the first
    # index whose reach passes a run's start all end before the run does.
    reach = list(accumulate((span.end for span in ordered), max))
    ceiling = 10.0 ** (SILENCE_DBFS / 10.0)
    starts = np.arange(0, frames - window + 1, hop)
    candidates: list[QuietRun] = []
    quiet: list[DeliberateQuietRun] = []
    for channel in range(samples.shape[0]):
        data = samples[channel].astype(np.float64)
        total = np.concatenate(([0.0], np.cumsum(data * data)))
        silent = (total[starts + window] - total[starts]) / window < ceiling
        edges = np.diff(np.concatenate(([0], silent.astype(np.int8), [0])))
        for first, after in zip(
            np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
        ):
            if first == 0 or after == len(silent):
                continue
            run_start, run_end = int(starts[first]), int(starts[after - 1]) + window
            cursor = run_start
            near = ordered[bisect_right(reach, run_start) : bisect_left(span_starts, run_end)]
            for span in near:
                low, high = max(span.start, cursor), min(span.end, run_end)
                if low >= high:
                    continue
                if low - cursor >= shortest:
                    candidates.append(QuietRun(channel, cursor, low))
                quiet.append(DeliberateQuietRun(channel, low, high, span.layer, span.text))
                cursor = high
            if run_end - cursor >= shortest:
                candidates.append(QuietRun(channel, cursor, run_end))
    return Dropouts(tuple(candidates), tuple(quiet))


def _placed_seconds(
    run: QuietRun, sample_rate: int, origin_s: float, timeline: Timeline | None
) -> tuple[float, float, float | None, float | None]:
    start_s = round(origin_s + run.start / sample_rate, 6)
    end_s = round(origin_s + run.end / sample_rate, 6)
    if timeline is None:
        return start_s, end_s, None, None
    return (
        start_s,
        end_s,
        round(timeline.beats(Seconds(start_s)), 6),
        round(timeline.beats(Seconds(end_s)), 6),
    )


def dropout_finding(
    run: QuietRun, sample_rate: int, origin_s: float = 0.0, timeline: Timeline | None = None
) -> Dropout:
    """Return a run as a report finding. `origin_s` is the audio's first sample on the timeline,
    `Timeline.window_start_s` for the window and 0 for a file with no song. Given a `timeline`,
    the finding also holds its beats."""
    return Dropout(run.channel, *_placed_seconds(run, sample_rate, origin_s, timeline))


def quiet_region_finding(
    run: DeliberateQuietRun,
    sample_rate: int,
    origin_s: float = 0.0,
    timeline: Timeline | None = None,
) -> QuietRegion:
    """Return a piece of deliberate quiet as a report finding, placed as `dropout_finding`
    places a candidate."""
    return QuietRegion(
        run.channel,
        *_placed_seconds(run, sample_rate, origin_s, timeline),
        layer=run.layer,
        text=run.text,
    )


def silent_defects(measurements: Measurements) -> list[Defect]:
    return [Defect.SILENT] if measurements.peak_dbfs < SILENCE_DBFS else []


def mix_defects(measurements: Measurements) -> list[Defect]:
    defects = silent_defects(measurements)
    if measurements.clipped_samples > 0:
        defects.append(Defect.CLIPPING)
    if measurements.true_peak_dbtp > MIX_CEILING_DBTP:
        defects.append(Defect.HEADROOM)
    return defects


def report_failed(report: Report) -> bool:
    """Return whether the analysis failed: it is incomplete, or a node or the mix has a defect."""
    match report:
        case IncompleteReport():
            return True
        case CompleteReport():
            return bool(report.mix.defects) or any(node.defects for node in report.nodes)
