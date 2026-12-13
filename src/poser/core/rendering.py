"""Rendering: turning each unit of a song's render plan into stems, reusing stems whose key is
unchanged.

The plan (`poser.core.planning`) divides the graph into units, a node or a whole cycle group, and
gives each planned unit a render input and its digest as key. Each render function receives only
its unit: the input and the resolved adapter whose identity the input digests, so a render cannot
read anything its key does not cover. The instrument or effect adapter writes raw audio to a
temporary file the core owns. The core alone makes it `Audio`, decides whether it is `rendered` or
`silent`, and publishes the unit's stems in the store under the unit's key, so no adapter can get a
bad stem kept. A unit whose key the store already holds is reused, and a unit that fails publishes
nothing. A track whose sound begins late after its first note is rendered again, up to
`RENDER_ATTEMPTS` times, because a plugin that loads its samples in the background can miss notes
played before they arrive. If every attempt starts late by the same amount, the start is the
sound's own and the track renders; if by different amounts, the track fails as `late_start`.
Units whose inputs are ready render concurrently, up to the run's concurrency, and every unit
waits for its upstream units first, so every upstream stem a unit reads was published or found in
the same run before the unit starts. Units with the same key — identical render inputs — render
once under a per-key lock, and every unit of them consumes the published key. A feedback graph's
cycle groups render one job per group, stepped through fixed blocks with previous-block feedback
buffers that live in the job.
"""

import threading
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from poser.core.audio import (
    NUM_CHANNELS,
    SAMPLE_RATE,
    SILENCE_DBFS,
    Audio,
    AudioProblem,
    measure_peak_dbfs,
    read_raw_audio,
)
from poser.core.automation import ResolvedLane, resolved_envelope
from poser.core.cache import DelayMemberInput, EffectMemberInput, StemRef
from poser.core.loading import LoadedSong
from poser.core.names import Identifier, NodeName, SongId
from poser.core.performance import NoteOn, Performance, Truncation
from poser.core.planning import (
    EMPTY_EFFECTS,
    ClipUnit,
    DelayUnit,
    EffectUnit,
    GroupUnit,
    Plan,
    Planned,
    ResolvedClip,
    ResolvedEffectNode,
    TrackUnit,
    Unit,
    Unplanned,
    file_sha256,
    plan,
    resolve_all,
)
from poser.core.ports import (
    AudioDecoder,
    AudioFileError,
    AudioFiles,
    DelayMember,
    Effect,
    EffectMember,
    EffectRenderRequest,
    GroupEffect,
    GroupRenderRequest,
    Instrument,
    RenderFailure,
    RenderRequest,
    RenderStore,
    Scratch,
    SongStore,
    StoredUnit,
    WorkerPool,
    _finite,
    _require,
    default_concurrency,
)
from poser.core.report import CompleteReport, UnplannedNode, read_report
from poser.core.revisions import Baseline, Cause, Changes, Stored, facets
from poser.core.session import (
    captured_baseline,
    register_workers,
    restore_latest,
    run_workers,
    song_session,
)
from poser.core.statuses import RenderFailureStatus, SkipStatus, SoundFailureStatus, StemStatus

# How many times a track is rendered when its first note comes out silent.
RENDER_ATTEMPTS = 3
# How long after the first note-on sound may begin before the render counts as starting late, so
# a plugin's output latency or a soft attack is not mistaken for a missed note.
LATE_START_TOLERANCE_SAMPLES = SAMPLE_RATE // 10

type Notify = Callable[[str], None]


def ignore_progress(_: str) -> None:
    """Drop a progress line."""


@dataclass(frozen=True)
class RenderTiming:
    """What one render measured of itself: the units it rendered, how long their audio lasts
    together, and its own wall time."""

    published: int
    audio_seconds: float
    wall_seconds: float


def render_summary(timing: RenderTiming) -> str:
    """The one line a render prints about its timing: `rendered N units (X.Xs audio) in Y.Ys
    (Z.Zx realtime)`."""
    ratio = timing.audio_seconds / timing.wall_seconds if timing.wall_seconds > 0.0 else 0.0
    return (
        f"rendered {timing.published} units ({timing.audio_seconds:.1f}s audio) "
        f"in {timing.wall_seconds:.1f}s ({ratio:.1f}x realtime)"
    )


def unit_seconds(unit: Planned) -> float:
    """How long one of the unit's renders lasts, in seconds: every output of a unit is as long
    as the unit's input."""
    match unit:
        case TrackUnit():
            return unit.input.performance.samples / SAMPLE_RATE
        case _:
            return unit.input.frames / SAMPLE_RATE


def late_start_s(samples: np.ndarray, performance: Performance) -> float | None:
    """Return how long after the first note-on the audio first rises above silence, in seconds,
    when that is longer than LATE_START_TOLERANCE_SAMPLES; otherwise None.

    None also covers a performance without notes and audio silent from the first note-on to the
    end, which is the sound's own result. Audio already sounding at the first note-on counts as
    on time, so a sound that never falls silent cannot be judged.
    """
    onset = next((e.sample for e in performance.events if isinstance(e, NoteOn)), None)
    if onset is None:
        return None
    loud = np.abs(samples[:, onset:]).max(axis=0) > 10 ** (SILENCE_DBFS / 20)
    if not loud.any():
        return None
    delay = int(np.argmax(loud))
    return delay / SAMPLE_RATE if delay > LATE_START_TOLERANCE_SAMPLES else None


@dataclass(frozen=True)
class Rendered:
    """A node with a stem: rendered this run, or found under its key when `cached`.

    `truncations` are the findings of the node's plan, reported whether the stem rendered now or
    was found: notes its sound's voices cut short. They never fail the render.
    """

    node: NodeName
    status: StemStatus
    peak_dbfs: float
    stem: Path
    cached: bool = False
    truncations: tuple[Truncation, ...] = ()
    changes: Changes | None = None

    def __post_init__(self) -> None:
        _require("Rendered", "node", self.node, NodeName)
        _require("Rendered", "status", self.status, StemStatus)
        _finite("Rendered", "peak_dbfs", self.peak_dbfs)
        _require("Rendered", "stem", self.stem, Path)
        _require("Rendered", "cached", self.cached, bool)


@dataclass(frozen=True)
class NotRendered:
    """A node left without a stem, and why."""

    node: NodeName
    status: SoundFailureStatus | SkipStatus | RenderFailureStatus
    detail: str
    changes: Changes | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.node, NodeName):
            raise ValueError(f"NotRendered.node must be a NodeName, got {self.node!r}")
        if not isinstance(self.status, SoundFailureStatus | SkipStatus | RenderFailureStatus):
            raise ValueError(f"NotRendered.status must be a failure status, got {self.status!r}")
        if not (isinstance(self.detail, str) and self.detail):
            raise ValueError(f"NotRendered.detail must be a non-empty str, got {self.detail!r}")


@dataclass(frozen=True)
class Removed:
    """A node the baseline record holds that the song's graph no longer has. It has no status and
    no stem, and `render_song` lists it after the graph's nodes."""

    node: NodeName
    status: None = None

    def __post_init__(self) -> None:
        _require("Removed", "node", self.node, NodeName)


type NodeResult = Rendered | NotRendered
type SongResult = NodeResult | Removed


def read_baseline(store: SongStore) -> Baseline:
    """Return what the revision baseline record holds of each node and the mix: the record
    `latest` named when the song session opened, or, when a render had cleared it, the most
    recently written one. Never a record this run writes.

    The baseline is empty when the song holds no record, or when the record's report is
    unreadable or of another schema. A node the record held without a key, or without stored
    inputs, has none to compare.
    """
    key = captured_baseline()
    report = None if key is None else read_report(store.record_path(key))
    if report is None:
        return Baseline()
    nodes: dict[str, Stored | None] = {}
    for node in report.nodes:
        if isinstance(node, UnplannedNode) or not node.inputs:
            nodes[node.name] = None
        else:
            nodes[node.name] = Stored(node.node_key, node.inputs)
    mix = None
    if isinstance(report, CompleteReport) and report.mix.inputs:
        mix = Stored(report.mix_key, report.mix.inputs)
    return Baseline(nodes, mix)


@dataclass(frozen=True)
class Revision:
    """A keyed node's facets, and what changed in it since the baseline."""

    facets: Mapping[Cause, str]
    changes: Changes


def unit_revisions(planned: Plan, baseline: Baseline) -> dict[NodeName, Revision]:
    """Return each keyed node's facets and what changed in it since the baseline. A cycle group's
    members share its unit's facets, so they share its changes. A node the plan cannot key has no
    entry."""
    found: dict[NodeName, Revision] = {}
    for unit in planned.units:
        if isinstance(unit, Unplanned):
            continue
        current = facets(unit.input.to_data())
        for name in unit.nodes:
            found[name] = Revision(current, baseline.node(name, unit.key, current))
    return found


def require_stem_format(renders: RenderStore, audio_files: AudioFiles) -> None:
    """Raise ValueError unless the store names stems with the audio files' suffix."""
    if renders.stem_suffix != audio_files.suffix:
        raise ValueError(
            f"the render store's stem suffix {renders.stem_suffix} differs from the audio "
            f"files' suffix {audio_files.suffix}"
        )


def delay_line(history: np.ndarray, block: np.ndarray, delay_samples: int) -> np.ndarray:
    """Return `block` through the delay equation: out[t] = in[t - delay_samples], where `history`
    holds every input frame before the block, silence before the line fills, and no dry term.

    Slicing only, so any block size and any delay work without copying the line, and the samples
    are exactly the input's, moved.
    """
    frames = block.shape[1]
    out = np.zeros_like(block)
    filled = history.shape[1]  # Input frames the line already holds.
    first = max(0, delay_samples - filled)  # The first output whose read reaches the line.
    if first < frames:
        read = filled + first - delay_samples  # The input frame output frame `first` reads.
        take = frames - first
        past = min(filled - read, take)  # Reads that land in `history`.
        if past > 0:
            out[:, first : first + past] = history[:, read : read + past]
        if take > past:
            out[:, first + past :] = block[:, : take - past]
    return out


def delay_signal(line: np.ndarray, start: int, count: int, delay_samples: int) -> np.ndarray:
    """Return the delay equation's output for `count` frames from `start`, reading the line that
    holds the delay's input by absolute sample index: out[t] = in[t - delay_samples], silence
    before the line fills, and no dry term.

    A wire out of a delay member of a block pass reads its source this way, so a reader takes the
    delay's true output signal whether the delay has run in the block yet or not; an in-cycle
    delay reads only frames earlier blocks wrote.
    """
    out = np.zeros((line.shape[0], count), dtype=np.float32)
    first = max(start - delay_samples, 0)  # The first line frame any output reads.
    last = min(start + count - delay_samples, line.shape[1])  # One past the last.
    if last > first:
        out[:, first - start + delay_samples : last - start + delay_samples] = line[:, first:last]
    return out


@dataclass(frozen=True)
class _RenderRun:
    """One render's plan, store, and settings, and each node's result so far."""

    plan: Plan
    store: SongStore
    audio_files: AudioFiles
    force: bool
    notify: Notify
    scratch: Scratch
    results: dict[NodeName, NodeResult] = field(default_factory=dict[NodeName, NodeResult])
    workers: WorkerPool | None = None
    """The run's resolved pool: the caller's explicit one, else the registered factory's
    product, else None for the fresh one-shot path."""
    published: set[str] = field(default_factory=set[str])
    """Keys published by this run, which a unit with an identical input reuses even when
    forced."""
    removed: set[str] = field(default_factory=set[str])
    """Keys this run deleted, as a failed forced render does; the store changed, so its
    cleanup walks are due however few publishes it made."""
    finds: dict[str, StoredUnit | None] = field(default_factory=dict[str, StoredUnit | None])
    """The store's answers to `find`, memoized for the run. A publish overwrites the entry with
    a fresh lookup, so a memoized miss never outlives the write that answers it."""
    locks: dict[str, threading.Lock] = field(default_factory=dict[str, threading.Lock])
    """One lock per unit key, made on first use: identical-input units render one after the
    other under it, so only the first renders and the rest find its unit."""


def _find(run: _RenderRun, key: str) -> StoredUnit | None:
    """The published unit with this key, asked of the store once per run."""
    if key not in run.finds:
        run.finds[key] = run.store.find(key)
    return run.finds[key]


def render_song(
    loaded: LoadedSong,
    renders: RenderStore,
    song_id: SongId,
    instruments: Mapping[Identifier, Instrument],
    audio_files: AudioFiles,
    *,
    decoders: Sequence[AudioDecoder],
    song_dir: Path,
    effects: Mapping[Identifier, Effect] = EMPTY_EFFECTS,
    scratch: Scratch,
    force: bool,
    notify: Notify = ignore_progress,
    print_summary: bool = True,
    concurrency: int | None = None,
    workers: WorkerPool | None = None,
    workers_factory: Callable[[], WorkerPool] | None = None,
) -> list[SongResult]:
    """Render each unit whose key the store does not hold, or every unit if forced.

    The run's renders are served through `workers`, the caller's own pool, when given; else
    the pool `workers_factory` builds is registered once per run inside the song session,
    which closes it; with neither, they are served through any pool already registered, and
    none takes the fresh one-shot path. `[render] pool = false` reaches this use case as no
    factory at all, so the decision lives at the composition boundary.

    Clip files resolve against `song_dir`, the directory of the song file, and are read by the
    `decoders`.

    The song's effect references are checked against the configured recipes first. Units whose
    upstream stems are ready render concurrently, up to `concurrency` at a time, or the
    machine's CPU count capped at four when None; a unit starts only after every unit it reads
    stems from has finished, so a unit reads stems its run just wrote or found current. Units
    with the same key render once, and every node of them consumes the published key. A
    feedback graph's cycle group renders as one job, stepped through fixed blocks,
    under its adapter's time limits for the whole job. Every adapter sets its own limits. A node
    whose upstream did not produce a stem is not rendered, and a group none of whose external
    inputs are met fails whole. Each rendering of a track again after a
    late start is reported to `notify` as one line. Unless `print_summary` is false, one summary
    line, `rendered N units (X.Xs audio) in Y.Ys (Z.Zx realtime)`, is printed for the units this
    run rendered; `render-song --json` passes false, so its stdout stays machine-readable.
    Raises SongError for a track or node naming
    an unknown effect recipe, SongBusyError when another run holds the song's lock, and
    ValueError when the store's stem suffix differs from the audio files' or a node's inputs do
    not sum to finite audio.

    Each result's `changes` is against the revision baseline (`captured_baseline`). The results
    end with a `Removed` for each node of the baseline the graph no longer has.
    """
    require_stem_format(renders, audio_files)
    with song_session(renders, song_id) as store:
        results, timing, _ = render_in_session(
            loaded,
            store,
            instruments,
            audio_files,
            effects,
            decoders=decoders,
            song_dir=song_dir,
            scratch=scratch,
            force=force,
            notify=notify,
            concurrency=concurrency,
            workers=workers,
            workers_factory=workers_factory,
        )
        gone = read_baseline(store).removed(node.name for node in loaded.graph.nodes)
    if print_summary:
        print(render_summary(timing))
    return [*results, *(Removed(NodeName(name)) for name in gone)]


def render_in_session(
    loaded: LoadedSong,
    store: SongStore,
    instruments: Mapping[Identifier, Instrument],
    audio_files: AudioFiles,
    effects: Mapping[Identifier, Effect],
    *,
    decoders: Sequence[AudioDecoder],
    song_dir: Path,
    scratch: Scratch,
    force: bool,
    notify: Notify,
    concurrency: int | None = None,
    workers: WorkerPool | None = None,
    workers_factory: Callable[[], WorkerPool] | None = None,
) -> tuple[list[NodeResult], RenderTiming, Plan]:
    """Render inside a caller-owned song session; never acquire a second lock. Returns the
    results with the run's timing: the units it published, their audio's total length, and the
    run's wall time, and the plan the run rendered, whose keys name the stems it wrote. Each
    result's `changes` is against the session's revision baseline. A run that raises, or reports
    failed nodes, and publishes nothing relinks `latest` to the record the session opened with,
    so the store is left as it began."""
    if concurrency is None:
        concurrency = default_concurrency()
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError(f"concurrency must be a whole number of at least one, got {concurrency!r}")
    # One pool decision per run: the caller's explicit pool wins; else the factory's product
    # is registered with the session, which owns and closes it; else whatever is registered
    # already -- normally None, the fresh one-shot path.
    if workers is not None:
        pool = workers
    elif workers_factory is not None:
        pool = register_workers(workers_factory)
    else:
        pool = run_workers()
    began = perf_counter()
    loaded.check_effects([*effects])
    graph = loaded.graph
    planned = plan(
        graph, resolve_all(graph, instruments, effects, decoders=decoders, song_dir=song_dir)
    )
    store.sweep()
    baseline = read_baseline(store)
    run = _RenderRun(planned, store, audio_files, force, notify, scratch, workers=pool)
    # Restat: a run whose every planned unit the store already holds whole is a no-op — it
    # publishes nothing and changes nothing, so the record `latest` names is still current and
    # the cleanup walks wait for a run that changes the store. Any other run may supersede
    # stems, so `latest` is cleared before any of them render. The session captured its key
    # when it opened, so a run that then fails or reports failures and publishes nothing
    # relinks it, leaving the store as it began.
    all_current = all(
        (stored := _find(run, unit.key)) is not None and len(stored.stems()) == len(unit.nodes)
        for unit in planned.units
        if not isinstance(unit, Unplanned)
    )
    if run.force or not all_current:
        store.clear_latest()
    try:
        timed = _render_all(run, concurrency)
        if run.published or run.removed:
            # The store's keys changed: collect every object neither a keyed record nor this
            # plan names. The records pin the stems they analyzed; the plan pins the fresh
            # ones. Every unit has joined by here, so no unit's draft is in flight while the
            # store walks.
            store.sweep(planned.keys())
    except BaseException:
        restore_latest(store, notify)
        raise
    wall_seconds = perf_counter() - began
    rendered = [
        unit for unit, _ in timed if not isinstance(unit, Unplanned) and unit.key in run.published
    ]
    timing = RenderTiming(len(rendered), sum(unit_seconds(unit) for unit in rendered), wall_seconds)
    # The results come back in the plan's order, not completion order, so a run's report reads
    # the same whichever units finished first.
    ordered = [run.results[name] for unit in planned.units for name in unit.nodes]
    cut: dict[NodeName, list[Truncation]] = {}
    for name, truncation in planned.truncations():
        cut.setdefault(name, []).append(truncation)
    ordered = [
        replace(result, truncations=tuple(cut[result.node]))
        if isinstance(result, Rendered) and result.node in cut
        else result
        for result in ordered
    ]
    revisions = unit_revisions(planned, baseline)
    ordered = [
        replace(result, changes=revisions[result.node].changes)
        if result.node in revisions
        else result
        for result in ordered
    ]
    if any(isinstance(result, NotRendered) for result in ordered):
        restore_latest(store, notify)
    return ordered, timing, planned


def _render_all(run: _RenderRun, concurrency: int) -> list[tuple[Unit, float]]:
    """Render the plan's units on an executor of `concurrency` threads, every unit only after
    the units it reads stems from, and return one wall time per unit.

    The plan's units are already in dependency order, so the scheduler counts each unit's
    unfinished upstream units and submits it when its count reaches zero; a finished unit frees
    the units that read from it. A unit whose upstream failed still runs and reports the
    failure under its own names, and a unit whose key another unit of this run is rendering
    waits on their shared lock, re-checks the store, and reports the published unit as found.
    A unit that raises propagates here after the executor's in-flight jobs have finished, and
    the units it left unsubmitted never ran, as a serial run's exception leaves them.
    """
    pending = [0] * len(run.plan.units)
    dependents: dict[int, list[int]] = {}
    unit_at = {id(unit): index for index, unit in enumerate(run.plan.units)}
    for index, unit in enumerate(run.plan.units):
        for name in unit.nodes:
            for source in run.plan.upstream[name]:
                upstream, _ = run.plan.place(source)
                if upstream is unit:
                    # A cycle group reads its own members' blocks, not their units' results.
                    continue
                pending[index] += 1
                dependents.setdefault(unit_at[id(upstream)], []).append(index)
    ready = deque(index for index, count in enumerate(pending) if count == 0)
    timed: list[tuple[Unit, float]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        running: dict[Future[tuple[tuple[NodeResult, ...], float]], int] = {}
        while ready or running:
            while ready:
                index = ready.popleft()
                job = executor.submit(_timed_unit, run, run.plan.units[index])
                running[job] = index
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            # Applied in plan order, so the run's own bookkeeping reads the same whichever job
            # finished first; each unit's results name its own nodes only.
            for future in sorted(done, key=lambda item: running[item]):
                index = running.pop(future)
                results, seconds = future.result()
                timed.append((run.plan.units[index], seconds))
                for result in results:
                    run.results[result.node] = result
                for follower in dependents.pop(index, ()):
                    pending[follower] -= 1
                    if pending[follower] == 0:
                        ready.append(follower)
    return timed


def _timed_unit(run: _RenderRun, unit: Unit) -> tuple[tuple[NodeResult, ...], float]:
    """One unit's job: its results, and the job's wall time. A sleeping retry of a late start
    holds this unit's executor slot, as it holds one worker; the run goes on without it."""
    began = perf_counter()
    results = _render_unit(run, unit)
    return results, perf_counter() - began


def _render_unit(run: _RenderRun, unit: Unit) -> tuple[NodeResult, ...]:
    """Return one result per node of the unit, in the unit's node order.

    Safe beside any other unit's job: a planned unit renders under its key's lock, so units
    with identical inputs — the same key — render one after the other and only the first
    renders; the rest find its unit published and report it as found, exactly as a serial
    run's second identical unit does. The lock also keeps two same-key units from drafting one
    `objects/<key>/` directory at once, which the store's immutability refusal would make loud
    but wasteful.
    """
    if (skipped := _upstream_skips(run, unit)) is not None:
        # An upstream left no stem, so this unit's inputs cannot be met this run.
        return skipped
    if isinstance(unit, Unplanned):
        failures = ((name, *unit.failure_of(name)) for name in unit.nodes)
        return tuple(NotRendered(name, status, detail) for name, status, detail in failures)
    with run.locks.setdefault(  # `dict.setdefault` is atomic: concurrent first-comers share
        unit.key,
        threading.Lock(),  # one lock, and the lock outlives every waiter's need.
    ):
        return _render_input(run, unit)


def _render_input(run: _RenderRun, unit: Planned) -> tuple[NodeResult, ...]:
    """Render one planned unit whose upstream stems are ready, under its key's lock."""
    stored = _find(run, unit.key)
    current = not run.force or unit.key in run.published
    if current and stored is not None and len(stored.stems()) == len(unit.nodes):
        return _cached(unit.nodes, stored)
    began = perf_counter()
    rendered: tuple[Audio, ...] | _Failed
    match unit:
        case GroupUnit():
            rendered = _render_group(run, unit)
        case TrackUnit():
            rendered = _one(_render_track_node(run, unit))
        case ClipUnit():
            rendered = _one(_render_audio_node(unit))
        case EffectUnit():
            rendered = _one(_render_effect_node(run, unit))
        case DelayUnit():
            rendered = _one(_render_delay_node(run, unit))
    if isinstance(rendered, _Failed):
        # A failed unit leaves nothing under its key, so a unit a forced render meant to
        # measure again is removed, and a later run renders it again -- unless the store
        # refuses, because a keyed record pins the key: the record's stems must not dangle,
        # so the unit keeps them and the next analysis reads them from the store. An
        # unreadable report pins every key, as the sweep's liveness does. Each node's
        # failure is already reported below.
        if stored is not None:
            try:
                run.store.remove_unit(unit.key)
            except ValueError:
                pass  # A pinned stem keeps: the store, not the caller, upholds the law.
            else:
                run.removed.add(unit.key)
        return tuple(NotRendered(name, rendered.status, rendered.detail) for name in unit.nodes)
    return _publish(
        run,
        unit.key,
        unit.nodes,
        rendered,
        seconds=perf_counter() - began,
    )


@dataclass(frozen=True)
class _Failed:
    """Why a unit produced no audio; every node of the unit fails with it."""

    status: RenderFailureStatus | SoundFailureStatus
    detail: str


def _one(rendered: Audio | _Failed) -> tuple[Audio, ...] | _Failed:
    return rendered if isinstance(rendered, _Failed) else (rendered,)


def _publish(
    run: _RenderRun,
    key: str,
    nodes: tuple[NodeName, ...],
    outputs: tuple[Audio, ...],
    *,
    seconds: float,
) -> tuple[NodeResult, ...]:
    """Write a unit's finished renders as its stems, publish them under its key, and report them.

    Bytes under a key never change: identical stems are a no-op and different ones are refused by
    the store. `seconds` is the unit's render wall time, kept with its audio's duration in the
    published unit's metadata. The find after publishing refreshes the run's memo with a fresh
    lookup and raises on a miss, so a memoized pre-publish miss never survives a publish.
    """
    with run.store.write_unit(key) as draft:
        draft.time(seconds, outputs[0].frames / SAMPLE_RATE)
        for index, audio in enumerate(outputs):
            run.audio_files.write(draft.stem_path(index), audio)
            peak = measure_peak_dbfs(audio.samples)
            status = StemStatus.SILENT if peak < SILENCE_DBFS else StemStatus.RENDERED
            draft.describe(index, status, peak)
    stored = run.store.find(key)
    if stored is None:
        raise RuntimeError(f"the store did not publish unit {key}")
    run.finds[key] = stored
    run.published.add(key)
    return tuple(
        Rendered(name, meta.status, meta.peak_dbfs, stored.stem_path(index))
        for index, (name, meta) in enumerate(zip(nodes, stored.stems(), strict=True))
    )


def _upstream_skips(run: _RenderRun, unit: Unit) -> tuple[NodeResult, ...] | None:
    """Fail the unit naming its unmet upstream, or return None when every upstream has a stem.

    A node with an upstream outside the unit that produced no stem names that upstream; any other
    node of the unit names the first such node, since a cycle group renders whole or not at all.
    """
    unmet: dict[NodeName, NodeName] = {}
    for name in unit.nodes:
        for source in run.plan.upstream[name]:
            if source in unit.nodes:
                continue
            upstream = run.results.get(source)
            if not isinstance(upstream, Rendered):
                unmet[name] = source
                break
    if not unmet:
        return None
    trigger = next(name for name in unit.nodes if name in unmet)
    return tuple(
        NotRendered(
            name,
            SkipStatus.UPSTREAM_FAILED,
            f"upstream {unmet.get(name, trigger)!r} did not render",
        )
        for name in unit.nodes
    )


def _cached(nodes: tuple[NodeName, ...], stored: StoredUnit) -> tuple[NodeResult, ...]:
    """Return every node's result from the unit the store holds under its key."""
    return tuple(
        Rendered(name, meta.status, meta.peak_dbfs, stored.stem_path(index), cached=True)
        for index, (name, meta) in enumerate(zip(nodes, stored.stems(), strict=True))
    )


def _render_group(run: _RenderRun, unit: GroupUnit) -> tuple[Audio, ...] | _Failed:
    """Render one cycle group as a single block pass, one output per member in the unit's order.

    The group is a strongly connected component the constructor admitted: effect and delay nodes
    holding every cycle, with the instantaneous graph acyclic. Each member's external inputs are
    summed as for any node, and the adapter steps the whole group through fixed blocks inside one
    worker job, so the feedback buffers never become files and the adapter's time limits cover
    the whole job. A failure fails the whole group, since the loop needs every member.
    """
    found = _group_runner(unit.resolved)
    outputs: dict[NodeName, Audio] = {}
    if isinstance(found, RenderFailure):
        failure = found
    else:
        outputs, failure = _run_group(run, unit, found)
    if failure is not None:
        return _Failed(failure.status, failure.detail)
    return tuple(outputs[name] for name in unit.nodes)


def _group_runner(resolved: Mapping[str, ResolvedEffectNode]) -> GroupEffect | RenderFailure:
    """Return the adapter that runs the group's job, or why no single adapter can.

    Every effect member must resolve through one adapter, and that adapter must render groups; a
    delay member needs no adapter, since its line travels in the job as a declared number. A
    group of delays alone has no adapter to run it.
    """
    runners = [found.adapter for found in resolved.values()]
    if not runners:
        return RenderFailure(
            RenderFailureStatus.LOAD_FAILED,
            "the cycle group holds only delay nodes; a loop needs an effect whose adapter has a "
            "block pass to run it",
        )
    ids = sorted({adapter.adapter_id for adapter in runners})
    if len(ids) > 1:
        listed = ", ".join(str(identifier) for identifier in ids)
        return RenderFailure(
            RenderFailureStatus.LOAD_FAILED,
            f"the cycle group's effects resolve through different adapters ({listed}); every "
            "effect in a loop must come from one adapter",
        )
    runner = runners[0]
    if not isinstance(runner, GroupEffect):
        return RenderFailure(
            RenderFailureStatus.LOAD_FAILED,
            f"adapter {runner.adapter_id!r} cannot render a cycle group: it has no block pass",
        )
    return runner


def _run_group(
    run: _RenderRun, unit: GroupUnit, runner: GroupEffect
) -> tuple[dict[NodeName, Audio], RenderFailure | None]:
    """Build the group's request, run the adapter's one job, and read the outputs back.

    The request's member inputs are summed and scaled by their wires' gains as for any node, and
    the outputs are read while the job's temporary directory still holds them; the core alone
    makes them `Audio` and keeps them.
    """
    frames = unit.input.frames
    members: list[EffectMember | DelayMember] = []
    try:
        for member in unit.input.members:
            feeds = [feed for feed in unit.input.inputs if feed.member == member.name]
            audio = _sum_audio(
                run, [feed.ref for feed in feeds if feed.kind == "audio"], frames, member.name
            )
            controls = [feed.ref for feed in feeds if feed.kind == "control"]
            control = _read_stem(run, controls[0], frames) if controls else None
            match member:
                case EffectMemberInput():
                    recipe = unit.resolved[member.name].resolved
                    members.append(EffectMember(member.name, recipe, audio, control))
                case DelayMemberInput():
                    members.append(DelayMember(member.name, member.delay_samples, audio, control))
    except AudioFileError as error:
        return {}, RenderFailure(
            RenderFailureStatus.CRASHED, f"upstream wrote unusable audio: {error}"
        )
    with run.scratch.directory() as directory:
        request = GroupRenderRequest(
            frames=frames,
            members=tuple(members),
            wires=unit.input.wires,
            outputs=tuple((name, Path(directory) / f"{name}.npy") for name in unit.nodes),
            workers=run.workers,
        )
        failure = runner.render_group(request)
        if failure is not None:
            return {}, failure
        try:
            outputs = {
                name: run.audio_files.read(Path(directory) / f"{name}.npy", frames)
                for name in unit.nodes
            }
        except AudioFileError as error:
            return {}, RenderFailure(
                RenderFailureStatus.CRASHED, f"the group's worker wrote unusable audio: {error}"
            )
    return outputs, None


def _read_stem(run: _RenderRun, ref: StemRef, frames: int) -> Audio:
    """Return the upstream stem `ref` names, which this run published or found.

    Units render after their upstream units, so the upstream unit exists; a missing one is a bug.
    """
    stored = _find(run, ref.unit_key)
    if stored is None:
        raise RuntimeError(f"upstream unit {ref.unit_key} is not in the store")
    return run.audio_files.read(stored.stem_path(ref.index), frames)


def _sum_audio(run: _RenderRun, refs: Sequence[StemRef], frames: int, name: str) -> Audio:
    """Return the upstream stems scaled by their wires' gains and summed.

    A wire's gain lane scales its stem by the lane's envelope, frame by frame.

    The sum accumulates in float64 and rounds to stem format once, as the mixer's does, and a sum
    that overflows to a non-finite value raises ValueError instead of clipping, as the mixer's
    law has it.
    """
    total = np.zeros((NUM_CHANNELS, frames), dtype=np.float64)
    # A value beyond range becomes infinite, or not a number when infinities cancel, which numpy
    # reports as warnings; the check below reports it instead.
    with np.errstate(over="ignore", invalid="ignore"):
        for ref in refs:
            samples = _read_stem(run, ref, frames).samples
            if isinstance(ref.gain, ResolvedLane):
                total += samples * resolved_envelope(ref.gain, frames)
            else:
                total += samples * 10 ** (ref.gain / 20)
        summed = total.astype(np.float32)
    if not np.isfinite(summed).all():
        raise ValueError(
            f"node {name!r}'s inputs are not finite as a sum: a sum exceeds the float32 range"
        )
    return Audio(summed)


def _render_delay_node(run: _RenderRun, unit: DelayUnit) -> Audio | _Failed:
    """Render a delay node off a cycle: the pure delay equation on its summed inputs.

    A delay off any cycle is a straight-line node, so the equation runs here on numpy, not in a
    worker: out[t] = in[t - delay_samples], silence before the line fills, no dry term, and every
    input sample moved exactly.
    """
    try:
        audio = _sum_audio(run, unit.input.inputs, unit.input.frames, unit.name)
    except AudioFileError as error:
        return _Failed(RenderFailureStatus.CRASHED, f"upstream wrote unusable audio: {error}")
    empty = np.zeros((NUM_CHANNELS, 0), dtype=np.float32)
    return Audio(delay_line(empty, audio.samples, unit.input.delay_samples))


def _render_track_node(run: _RenderRun, unit: TrackUnit) -> Audio | _Failed:
    """Render a track node: the instrument plays the unit's performance into raw audio.

    A render whose sound begins late after its first note (`late_start_s`) is tried again, up to
    RENDER_ATTEMPTS times, each attempt under the instrument's time limits anew. A failed attempt
    is not retried. When every attempt starts late by the same amount, the late start is the
    sound's own and the last render is kept; otherwise the track fails as `late_start`.
    """
    adapter, sound = unit.resolved.adapter, unit.resolved.resolved
    name, performance, notify = unit.name, unit.input.performance, run.notify
    with run.scratch.directory() as directory:
        attempt = 1
        lateness: list[float] = []
        while True:
            path = Path(directory) / f"audio-{attempt}.npy"
            request = RenderRequest(sound, performance, path, attempt=attempt, workers=run.workers)
            failure = adapter.render(request)
            if isinstance(failure, RenderFailure):
                return _Failed(failure.status, failure.detail)
            audio = read_raw_audio(path, performance.samples)
            if isinstance(audio, AudioProblem):
                return _Failed(
                    RenderFailureStatus.CRASHED,
                    f"instrument wrote unusable audio: {audio.message}",
                )
            late_s = late_start_s(audio.samples, performance)
            if late_s is None:
                return audio
            lateness.append(late_s)
            if attempt == RENDER_ATTEMPTS:
                # A loading race varies between renders; a start that never moves is the sound's.
                if len(set(lateness)) == 1:
                    notify(
                        f"{name}: sound began {late_s:.2f} s after its first note in all "
                        f"{RENDER_ATTEMPTS} renders; keeping it as the sound's own start"
                    )
                    return audio
                return _Failed(
                    RenderFailureStatus.LATE_START,
                    (
                        f"sound began late after its first note in all {RENDER_ATTEMPTS} renders, "
                        f"not all by the same amount; in the last, {late_s:.2f} s after it"
                    ),
                )
            attempt += 1
            notify(
                f"{name}: sound began {late_s:.2f} s after its first note; rendering again "
                f"(attempt {attempt} of {RENDER_ATTEMPTS})"
            )


def _clip_audio(clip: ResolvedClip) -> np.ndarray | _Failed:
    """Decode a clip's file again and return the clip's samples as float64, shape (2, length).

    The file must still be what planning probed and hashed; any difference fails the node as
    `clip_changed`, naming the file. Fades and gain apply over the whole clip, as authored.
    """
    entry, info = clip.entry, clip.info
    try:
        # Hashed before and after decoding, so a rewrite around the decode cannot pass.
        before = file_sha256(clip.path)
        decoded = clip.decoder.decode(clip.path)
        after = file_sha256(clip.path)
    except (OSError, AudioFileError) as error:
        return _Failed(
            RenderFailureStatus.CLIP_CHANGED, f"{clip.file} cannot be read again: {error}"
        )
    samples = decoded.samples
    if (
        before != entry.sha256
        or after != entry.sha256
        or decoded.sample_rate != info.sample_rate
        or samples.shape != (info.channels, info.frames)
    ):
        return _Failed(
            RenderFailureStatus.CLIP_CHANGED,
            f"{clip.file} changed between planning and rendering",
        )
    part = samples[:, entry.offset : entry.offset + entry.length].astype(np.float64)
    if part.shape[0] == 1:
        part = np.repeat(part, NUM_CHANNELS, axis=0)
    length = entry.length
    envelope = np.full(length, 10 ** (entry.gain_db / 20), dtype=np.float64)
    if entry.fade_in:
        envelope[: entry.fade_in] *= np.arange(entry.fade_in) / entry.fade_in
    if entry.fade_out:
        # Sample length - 1 - m is scaled by m / fade_out, so the last sample is silent.
        envelope[length - entry.fade_out :] *= (
            np.arange(entry.fade_out - 1, -1, -1) / entry.fade_out
        )
    return part * envelope


def _render_audio_node(unit: ClipUnit) -> Audio | _Failed:
    """Render an audio track node: its clips, placed on the stem and summed.

    Samples before the render start and at or past the stem's end are dropped; overlapping clips
    sum. The sum accumulates in float64 and rounds to stem format once, and a non-finite sum
    raises ValueError, as for any node's inputs.
    """
    frames = unit.input.frames
    total = np.zeros((NUM_CHANNELS, frames), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for clip in unit.resolved.clips:
            placed = _clip_audio(clip)
            if isinstance(placed, _Failed):
                return placed
            start = clip.entry.start
            first, last = max(0, -start), min(clip.entry.length, frames - start)
            if first < last:
                total[:, start + first : start + last] += placed[:, first:last]
        summed = total.astype(np.float32)
    if not np.isfinite(summed).all():
        raise ValueError(
            f"node {unit.name!r}'s clips are not finite as a sum: a sum exceeds the float32 range"
        )
    return Audio(summed)


def _render_effect_node(run: _RenderRun, unit: EffectUnit) -> Audio | _Failed:
    """Render an effect node: the recipe processes the unit's upstream stems into raw audio.

    The audio inputs are summed and scaled by their wires' gains before the call, and a control
    wire's stem travels with the job for the recipe to steer by, its frames matching the audio's.
    """
    adapter, recipe = unit.resolved.adapter, unit.resolved.resolved
    name, frames = unit.name, unit.input.frames
    try:
        audio = _sum_audio(run, unit.input.inputs, frames, name)
        control = (
            None if unit.input.control is None else _read_stem(run, unit.input.control, frames)
        )
    except AudioFileError as error:
        return _Failed(RenderFailureStatus.CRASHED, f"upstream wrote unusable audio: {error}")
    with run.scratch.directory() as directory:
        request = EffectRenderRequest(
            audio, recipe, Path(directory) / "audio.npy", control=control, workers=run.workers
        )
        failure = adapter.render(request)
        if isinstance(failure, RenderFailure):
            return _Failed(failure.status, failure.detail)
        rendered = read_raw_audio(request.audio_path, frames)
    if isinstance(rendered, AudioProblem):
        return _Failed(
            RenderFailureStatus.CRASHED,
            f"effect wrote unusable audio: {rendered.message}",
        )
    return rendered
