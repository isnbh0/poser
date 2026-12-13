"""Analysis: mixing a song's current stems, measuring them, and keeping the report as a record.

Each node's stem is found by its render unit's key in the current plan, never from a listing, so a
stem rendered from other inputs cannot enter the mix. Analysis is a fold over the artifact DAG: it
computes the mix key and record key from the plan first, and if the store already holds that
record, it relinks `latest` and reads the report back without measuring or drawing. A fresh run
measures, draws, and publishes the record at its key; an analysis that cannot complete publishes
nothing and leaves its report in a draft the next analysis sweeps. Paths in the report are
relative to the record.
"""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np

from poser.core.audio import SAMPLE_RATE, SILENCE_DBFS, Audio
from poser.core.automation import Lane, ResolvedLane, resolve, resolved_envelope
from poser.core.cache import RECORD_SCHEMA_VERSION, mix_payload, record_key
from poser.core.graph import Graph, GraphNode
from poser.core.jsonvalue import JsonValue, digest
from poser.core.loading import LoadedSong
from poser.core.names import Identifier, NodeName, SongId
from poser.core.planning import (
    EMPTY_EFFECTS,
    ResolvedEffectNode,
    ResolvedInstrument,
    Unplanned,
    plan,
    resolve_all,
)
from poser.core.ports import (
    AudioDecoder,
    AudioFileError,
    AudioFiles,
    Effect,
    Instrument,
    Measurer,
    Mixer,
    MixInput,
    RecordDraft,
    RecordWriter,
    RenderStore,
    SongStore,
    StoredUnit,
    Visualizer,
    WorkerPool,
)
from poser.core.rendering import (
    Notify,
    ignore_progress,
    read_baseline,
    require_stem_format,
    unit_revisions,
)
from poser.core.report import (
    BANDS,
    DROPOUT_HOP_S,
    DROPOUT_MIN_S,
    DROPOUT_WINDOW_S,
    MARKER_SPAN_S,
    MIX_NAME,
    REPORT_NAME,
    AnalyzedNode,
    CompleteReport,
    IncompleteReport,
    Levels,
    LevelSpan,
    MeasuredNode,
    Measurements,
    MixReport,
    Report,
    UnplannedNode,
    UnrenderedNode,
    deliberate_spans,
    dropout_candidates,
    dropout_finding,
    gain_record,
    level_spans,
    marker_levels,
    measurements_of,
    mix_defects,
    place_regions,
    read_report,
    region_bounds,
    region_levels,
    report_to_data,
    silent_defects,
    span_dbfs,
    truncation_finding,
)
from poser.core.revisions import Baseline, Cause, Changes, changes_to_data, facets
from poser.core.session import restore_latest, song_session
from poser.core.statuses import UnrenderedStatus
from poser.core.timeline import Beats, Timeline

NOT_RENDERED_DETAIL = "render-song has not rendered this node's current inputs"


def analysis_definition(tools: "AnalysisTools") -> JsonValue:
    """The analysis definition every record key digests: the analysis adapters' identities and
    the bands policy. Each adapter's identity holds its name and the versions of the libraries
    whose answers a record keeps, so a library upgrade stops every old record key matching and
    each song's next analysis measures and draws once more -- declared identity, as a stem's
    `adapter_version` is. A changed adapter or a changed policy raises
    `cache.RECORD_SCHEMA_VERSION`, as a changed rendering raises `RENDER_FORMAT`.
    """
    return {
        "mixer": tools.mixer.definition,
        "measurer": tools.measurer.definition,
        "visualizer": tools.visualizer.definition,
        "bands": {name: list(band) for name, band in BANDS.items()},
        "dropouts": {
            "window_s": DROPOUT_WINDOW_S,
            "hop_s": DROPOUT_HOP_S,
            "min_s": DROPOUT_MIN_S,
            "silence_dbfs": SILENCE_DBFS,
        },
        "markers": {"span_s": MARKER_SPAN_S},
    }


def measure(
    audio: Audio, graph: Graph, measurer: Measurer, spans: Sequence[LevelSpan]
) -> Measurements:
    """Measure audio: its peak, clipping, and the level of each span here, and its loudness and
    bands through the measurer. `audio` is a node's stem or the mix cut to the graph's window, and
    `spans` are the graph's `level_spans`. The one `np.abs` pass feeds both the peak and the
    clipping count."""
    return _measure(audio, graph, measurer, spans, ())[0]


def _measure(
    audio: Audio,
    graph: Graph,
    measurer: Measurer,
    spans: Sequence[LevelSpan],
    measured_spans: Sequence[tuple[int, int]],
) -> tuple[Measurements, Levels]:
    """Measure audio as `measure` does, asking the measurer also for the levels of
    `measured_spans`, and return the measurements with the measurer's levels."""
    samples = audio.samples
    levels = measurer.measure(samples, SAMPLE_RATE, measured_spans)
    timeline = graph.timeline
    bounds = [timeline.window_bounds(Beats(span.beat), Beats(span.end)) for span in spans]
    return measurements_of(samples, levels, span_dbfs(samples, bounds)), levels


def windowed(audio: Audio, timeline: Timeline) -> Audio:
    """Return the part of a render-span stem that the timeline's window covers."""
    start = timeline.window_offset
    return Audio(audio.samples[:, start : start + timeline.window_frames])


@dataclass(frozen=True)
class AnalysisTools:
    """The analysis adapters, carried as one argument."""

    mixer: Mixer
    measurer: Measurer
    visualizer: Visualizer


def report_json(report: Report) -> str:
    """Return the report as the JSON text kept in files."""
    # allow_nan=False makes a non-finite number an error instead of invalid JSON.
    return json.dumps(report_to_data(report), indent=2, allow_nan=False) + "\n"


@dataclass(frozen=True)
class Analysis:
    """One analysis run: the report, and what changed since the revision baseline.

    `changes` is the run's output, never part of the report: a record is addressed by its content,
    so a run that reuses one still compares its current plan with its own baseline. It holds an
    entry for each node the plan could key, by the node's name, and `mix_changes` is None when the
    report is incomplete.
    """

    report: Report
    changes: Mapping[str, Changes]
    mix_changes: Changes | None


def analysis_json(analysis: Analysis) -> str:
    """Return the report as `report_json` does, with `changes` added to each node's entry (null
    for a node the plan could not key) and to a complete report's mix."""
    data = report_to_data(analysis.report)
    if not isinstance(data, dict):
        raise ValueError("a report's data is an object")
    for entry in cast("list[dict[str, JsonValue]]", data["nodes"]):
        found = analysis.changes.get(cast("str", entry["name"]))
        entry["changes"] = changes_to_data(found)
    if isinstance(analysis.report, CompleteReport):
        cast("dict[str, JsonValue]", data["mix"])["changes"] = changes_to_data(analysis.mix_changes)
    return json.dumps(data, indent=2, allow_nan=False) + "\n"


def analyze_song(
    loaded: LoadedSong,
    song_name: str,
    renders: RenderStore,
    song_id: SongId,
    instruments: Mapping[Identifier, Instrument],
    audio_files: AudioFiles,
    record_writer: RecordWriter,
    tools: AnalysisTools,
    *,
    decoders: Sequence[AudioDecoder],
    song_dir: Path,
    effects: Mapping[Identifier, Effect] = EMPTY_EFFECTS,
    notify: Notify = ignore_progress,
) -> Analysis:
    """Mix and measure a song's stems, and keep the analysis as the record its key addresses.

    Returns the report with what changed in each node and the mix since the revision baseline
    (`captured_baseline`), computed anew each run.

    The song's effect references are checked against the configured recipes first. When the store
    already holds the record this song's inputs address, `latest` is relinked to it and its stored
    report is returned, marked `reused`, without measuring or drawing. `song_name` is the song
    file's name without its suffix. An analysis that fails, or reports failed nodes, and keeps no
    record relinks `latest` to the record the session opened with, and says so through `notify`
    when that record is gone. Raises SongError for a track or node naming an unknown effect
    recipe, SongBusyError when another run holds the song's lock, and ValueError when the store's
    stem suffix differs from the audio files' or the mixer returns the wrong length. An OSError
    from the store, the audio files, the mixer, or the visualizer propagates after the lock is
    released.
    """
    require_stem_format(renders, audio_files)
    with song_session(renders, song_id) as store:
        return _analyze(
            loaded,
            song_name,
            store,
            instruments,
            effects,
            audio_files,
            record_writer,
            tools,
            decoders=decoders,
            song_dir=song_dir,
            notify=notify,
        )


def _analyze(
    loaded: LoadedSong,
    song_name: str,
    store: SongStore,
    instruments: Mapping[Identifier, Instrument],
    effects: Mapping[Identifier, Effect],
    audio_files: AudioFiles,
    record_writer: RecordWriter,
    tools: AnalysisTools,
    *,
    decoders: Sequence[AudioDecoder],
    song_dir: Path,
    # Accepted so render and analysis callers stay uniform, and ignored: analysis renders
    # nothing.
    workers_factory: Callable[[], WorkerPool] | None = None,  # noqa: ARG001
    notify: Notify = ignore_progress,
) -> Analysis:
    """Mix and measure inside a caller-owned song session. `workers_factory` is accepted so
    render and analysis callers stay uniform, and ignored: analysis renders nothing. A failed
    analysis that keeps no record relinks `latest` to the record the session opened with."""
    loaded.check_effects([*effects])
    graph = loaded.graph
    timeline = graph.timeline
    frames = timeline.frames
    spans = level_spans(graph)
    resolutions = resolve_all(graph, instruments, effects, decoders=decoders, song_dir=song_dir)
    planned = plan(graph, resolutions)
    # Before the reuse check, so a crash's drafts never linger behind an early return. Drafts
    # only: analysis must not collect the stems a just-finished render published and has not
    # recorded yet, so the fresh stems of the edit→render→analyze loop survive to be measured.
    store.sweep()
    # The record `latest` named when the session opened, never the one this run writes.
    baseline = read_baseline(store)
    revisions = unit_revisions(planned, baseline)
    song_text = record_writer.dump(loaded.source)
    song_sha256 = hashlib.sha256(song_text.encode("utf-8")).hexdigest()
    suffix = tools.visualizer.suffix

    # The plan's keys, before any work: each node's unit key, whether its stem is in the store,
    # and which nodes cannot be planned at all.
    keys: dict[NodeName, str] = {}
    sound_keys: dict[NodeName, str | None] = {}
    found: dict[NodeName, StoredUnit] = {}
    unplanned: dict[NodeName, UnplannedNode] = {}
    for node in graph.nodes:
        name = NodeName(node.name)
        upstream = tuple(wire.from_name for wire in graph.incoming(node.name))
        resolved = resolutions[node.name]
        sound = (
            resolved.sound_key
            if isinstance(resolved, ResolvedInstrument | ResolvedEffectNode)
            else None
        )
        sound_keys[name] = sound
        unit, _ = planned.place(name)
        if isinstance(unit, Unplanned):
            status, detail = unit.failure_of(name)
            unplanned[name] = UnplannedNode(
                node.name, node.kind, upstream, gain_record(node.gain), sound, status, detail
            )
            continue
        keys[name] = unit.key
        stored = store.find(unit.key)
        # As the render path checks: a unit whose meta lists fewer stems than its plan's nodes
        # is stale, and its node reports unrendered instead of indexing past the meta.
        if stored is not None and len(stored.stems()) == len(unit.nodes):
            found[name] = stored

    # The mix's key covers the mix's bytes: its leaves' stems, in mix order, at their gains. It
    # needs every leaf planned; a mix the plan cannot key is not a mix any record holds.
    mixing = _mix_plan(graph, keys, baseline)
    analysis_key = record_key(
        RECORD_SCHEMA_VERSION,
        analysis_definition(tools),
        None if mixing is None else mixing.key,
        song_sha256,
        song_name,
    )
    # What changed is this run's output: a record is addressed by its content, so one a run
    # reuses says nothing of what came before it.
    changes = {str(name): revision.changes for name, revision in revisions.items()}
    mix_changes = None if mixing is None else mixing.changes

    if not unplanned and len(found) == len(keys):
        # Every node's current stem is in the store, so the record this input addresses is the
        # one to keep: a key hit is validity by construction, and there is no staleness check to
        # forget. A stored record whose own bytes disagree with the address is damaged, not a
        # different analysis: it reads as nothing, and the publish below heals it.
        current = _stored_report(store, analysis_key, song_sha256)
        if current is not None:
            store.point_latest(analysis_key)
            return Analysis(replace(current, reused=True), changes, mix_changes)

    stems: dict[NodeName, Audio] = {}
    failures: dict[NodeName, UnrenderedNode | UnplannedNode] = dict(unplanned)
    for node in graph.nodes:
        name = NodeName(node.name)
        if name in unplanned:
            continue
        upstream = tuple(wire.from_name for wire in graph.incoming(node.name))
        _, index = planned.place(name)
        stored = found.get(name)
        if stored is None:
            status, detail = UnrenderedStatus.NOT_RENDERED, NOT_RENDERED_DETAIL
        else:
            try:
                stems[name] = windowed(audio_files.read(stored.stem_path(index), frames), timeline)
                continue
            except AudioFileError as error:
                status, detail = UnrenderedStatus.UNREADABLE_STEM, str(error)
        failures[name] = UnrenderedNode(
            node.name,
            node.kind,
            upstream,
            gain_record(node.gain),
            keys[name],
            sound_keys[name],
            status,
            detail,
            inputs=revisions[name].facets,
        )

    complete = not failures
    findings = tuple(truncation_finding(str(name), found) for name, found in planned.truncations())
    report: Report
    # The record write is the one stretch that clears `latest`, so it is the one the restore
    # covers: a failure here publishes nothing, and an incomplete analysis leaves only a
    # swept draft -- either way the record the session opened with goes back under `latest`.
    try:
        with store.write_record(
            song_text, record_writer.suffix, record_key=analysis_key, latest=complete
        ) as record:
            analyzed: list[AnalyzedNode] = []
            incomplete: list[MeasuredNode | UnrenderedNode | UnplannedNode] = []
            for position, node in enumerate(graph.nodes):
                name = NodeName(node.name)
                if name in failures:
                    incomplete.append(failures[name])
                    continue
                audio = stems[name]
                measurements = measure(audio, graph, tools.measurer, spans)
                upstream = tuple(wire.from_name for wire in graph.incoming(node.name))
                defects = tuple(silent_defects(measurements))
                if complete:
                    image = record.path(f"images/node-{position}{suffix}")
                    tools.visualizer.draw(audio, image, node.name)
                    analyzed.append(
                        AnalyzedNode(
                            node.name,
                            node.kind,
                            upstream,
                            gain_record(node.gain),
                            keys[name],
                            sound_keys[name],
                            measurements,
                            defects,
                            record.relative(image),
                            inputs=revisions[name].facets,
                        )
                    )
                else:
                    incomplete.append(
                        MeasuredNode(
                            node.name,
                            node.kind,
                            upstream,
                            gain_record(node.gain),
                            keys[name],
                            sound_keys[name],
                            measurements,
                            defects,
                            inputs=revisions[name].facets,
                        )
                    )

            if complete:
                mixing = _planned(mixing)
                mix_report = replace(
                    _mix(graph, stems, spans, audio_files, tools, record), inputs=mixing.facets
                )
                report = CompleteReport(
                    song_name,
                    analysis_key,
                    mixing.key,
                    song_sha256,
                    spans,
                    tuple(analyzed),
                    mix_report,
                    truncations=findings,
                )
            else:
                report = IncompleteReport(
                    song_name, analysis_key, song_sha256, spans, tuple(incomplete), findings
                )
            record.path(REPORT_NAME).write_text(report_json(report), encoding="utf-8", newline="\n")
    except BaseException:
        restore_latest(store, notify)
        raise
    if complete:
        # The record published and its stems are pinned by it, so liveness is now the keyed
        # records' unit keys together with this plan's: collect the objects neither names. A
        # reused record took the early return above, and an incomplete one published nothing;
        # neither run changed the store, so neither collects.
        store.sweep(planned.keys())
    else:
        restore_latest(store, notify)
    return Analysis(report, changes, mix_changes if complete else None)


@dataclass(frozen=True)
class _MixPlan:
    """The mix a plan makes: its key, the digest of its payload, and the facets and changes of
    that payload against the baseline."""

    key: str
    facets: Mapping[Cause, str]
    changes: Changes


def _planned(mixing: _MixPlan | None) -> _MixPlan:
    """The mix plan of a complete analysis, which has planned every leaf."""
    if mixing is None:
        raise RuntimeError("a complete analysis has planned every leaf")
    return mixing


def _mix_plan(graph: Graph, keys: Mapping[NodeName, str], baseline: Baseline) -> _MixPlan | None:
    """Return the mix the graph's leaves make: their stems, in graph order, each at its `gain`.
    None when a leaf is unplanned, for no record holds a mix the plan cannot key."""
    leaves = _leaves(graph)
    if not all(NodeName(leaf.name) in keys for leaf in leaves):
        return None
    payload = mix_payload(_mix_definition(graph), [keys[NodeName(leaf.name)] for leaf in leaves])
    key = digest(payload)
    found = facets(payload)
    return _MixPlan(key, found, baseline.of_mix(key, found))


def _mix_definition(graph: Graph) -> JsonValue:
    """Return what the mix applies to the leaf stems beyond their bytes: each leaf's fader and
    the window cut."""
    timeline = graph.timeline
    faders: list[JsonValue] = []
    for leaf in _leaves(graph):
        fader = _fader(leaf, timeline)
        faders.append(fader.to_data() if isinstance(fader, ResolvedLane) else fader)
    return {
        "faders": faders,
        "window_offset": timeline.window_offset,
        "window_frames": timeline.window_frames,
    }


def _fader(leaf: GraphNode, timeline: Timeline) -> float | ResolvedLane:
    """Return a leaf's fader as decibels, or as a lane whose breakpoints are samples of the
    window: the window's first sample is 0, as in the windowed stems the mix sums."""
    if isinstance(leaf.gain, Lane):
        return resolve(leaf.gain, timeline).shifted(timeline.window_offset)
    return float(leaf.gain)


def _stored_report(store: SongStore, analysis_key: str, song_sha256: str) -> CompleteReport | None:
    """The complete report at the record's key address, or None when the store holds no record
    there, one whose report does not parse, or one whose own bytes disagree with the address: a
    report names its record key and its song's digest, and one that names others is damaged, not
    a different analysis, so the caller re-analyzes and the publish swaps the damage out.
    """
    report = read_report(store.record_path(analysis_key))
    if not isinstance(report, CompleteReport):
        return None
    if report.record_key != analysis_key or report.song_sha256 != song_sha256:
        return None
    return report


def _mix(
    graph: Graph,
    stems: Mapping[NodeName, Audio],
    spans: tuple[LevelSpan, ...],
    audio_files: AudioFiles,
    tools: AnalysisTools,
    record: RecordDraft,
) -> MixReport:
    """Mix the leaf stems into the record, draw the mix, and measure it."""
    frames = graph.timeline.window_frames
    inputs: list[MixInput] = []
    for node in _leaves(graph):
        name = NodeName(node.name)
        fader = _fader(node, graph.timeline)
        if isinstance(fader, ResolvedLane):
            # A fader lane scales the stem here, so the mixer applies no gain of its own.
            scaled = stems[name].samples * resolved_envelope(fader, frames)
            inputs.append(MixInput(name, Audio(scaled.astype(np.float32)), 0.0))
        else:
            inputs.append(MixInput(name, stems[name], fader))
    mixed = tools.mixer.mix(inputs, frames)
    if mixed.frames != frames:
        raise ValueError(f"the mixer returned {mixed.frames} frames, expected {frames}")
    mix_image = record.path(f"images/{MIX_NAME}{tools.visualizer.suffix}")
    tools.visualizer.draw(mixed, mix_image, MIX_NAME)
    mix_path = record.path(f"audio/{MIX_NAME}{audio_files.suffix}")
    audio_files.write(mix_path, mixed)
    timeline = graph.timeline
    placed = place_regions(graph.regions, timeline.window_bounds)
    measurements, levels = _measure(mixed, graph, tools.measurer, spans, region_bounds(placed))
    quiet = dropout_candidates(mixed.samples, SAMPLE_RATE, deliberate_spans(placed))
    return MixReport(
        record.relative(mix_path),
        measurements,
        record.relative(mix_image),
        tuple(mix_defects(measurements)),
        region_levels(mixed.samples, placed, levels.spans),
        marker_levels(mixed.samples, timeline.markers, timeline.window_bounds),
        tuple(
            dropout_finding(run, SAMPLE_RATE, timeline.window_start_s, timeline)
            for run in quiet.candidates
        ),
    )


def _leaves(graph: Graph) -> tuple[GraphNode, ...]:
    """Return the nodes no wire feeds from: the ones whose stems the mix sums, each at its own
    `gain`. Without wires, every node is a leaf, so the mix is the song's stems as before."""
    fed = {wire.from_name for wire in graph.wires}
    return tuple(node for node in graph.nodes if node.name not in fed)
