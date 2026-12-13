"""Verified delivery: captured inputs, one loaded song, one lock, one publication.

Hashes bind declared bytes, not arbitrary Python external state or plugin determinism.
Only schema-owned artifact locations are portable.
"""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

from poser.core.analysis import AnalysisTools, _analyze
from poser.core.graph import AudioNode, Graph
from poser.core.jsonvalue import JsonValue
from poser.core.loading import load_song
from poser.core.names import Identifier, SongId, inner_relative_problem, is_inner_relative
from poser.core.ports import (
    AudioDecoder,
    AudioFiles,
    DeliveryWriter,
    Effect,
    Instrument,
    RecordWriter,
    RenderStore,
    Scratch,
    SongBusyError,
    SongFormat,
    WorkerPool,
)
from poser.core.rendering import (
    Notify,
    NotRendered,
    Rendered,
    ignore_progress,
    render_in_session,
    require_stem_format,
)
from poser.core.report import REPORT_NAME, CompleteReport, report_failed, report_to_data
from poser.core.session import song_session
from poser.core.song import SongError
from poser.core.statuses import StemStatus

# The record directories a bundle copies beside the record's report.
RECORD_ARTIFACT_DIRS = ("audio", "images")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class InputSnapshot:
    path: Path
    data: bytes | None

    @classmethod
    def capture(cls, path: Path, *, optional: bool = False) -> "InputSnapshot":
        try:
            if not path.is_file():
                if optional and not path.exists(follow_symlinks=False):
                    return cls(path, None)
                raise ValueError(f"not a regular input file: {path}")
            return cls(path, path.read_bytes())
        except FileNotFoundError:
            if optional:
                return cls(path, None)
            raise

    def unchanged(self) -> bool:
        try:
            return self == self.capture(self.path, optional=True)
        except (OSError, ValueError):
            return False


@dataclass(frozen=True)
class DeliveryInputs:
    source_root: Path
    configuration_root: Path
    song: InputSnapshot
    includes: tuple[InputSnapshot, ...]
    configuration: InputSnapshot
    lockfiles: tuple[tuple[InputSnapshot, tuple[str, ...]], ...]
    destination: Path
    clips: tuple[InputSnapshot, ...] = ()
    """The song's clip files, captured once the song has loaded."""

    def changed(self) -> tuple[Path, ...]:
        inputs = (
            self.song,
            *self.includes,
            *self.clips,
            self.configuration,
            *(snapshot for snapshot, _roles in self.lockfiles),
        )
        return tuple(item.path for item in inputs if not item.unchanged())


def _overlap(left: Path, right: Path) -> bool:
    return left.is_relative_to(right) or right.is_relative_to(left)


class DestinationError(ValueError):
    """The requested publication location is occupied or overlaps protected inputs/state."""


def _validate_roots(roots: tuple[Path, ...], destination: Path) -> None:
    if not isinstance(roots, tuple) or not roots:
        raise ValueError("protected roots must be a nonempty tuple")
    for root in roots:
        if not isinstance(root, Path) or not root.is_absolute() or root != root.resolve():
            raise ValueError(f"protected root is not a resolved absolute path: {root}")
        if _overlap(destination, root):
            raise DestinationError(f"destination overlaps protected render root: {root}")


def check_destination(
    destination: Path, renders: RenderStore, *, noun: str = "destination"
) -> Path:
    """Return the resolved `destination` after checking that it can be created: it does not exist,
    its parents are directories, and it overlaps none of the render store's protected roots.
    Raises DestinationError for a refusal, and ValueError when the roots cannot be established."""
    if destination.exists(follow_symlinks=False):
        raise DestinationError(f"{noun} already exists: {destination}")
    resolved = destination.resolve()
    for parent in resolved.parents:
        if parent.exists() and not parent.is_dir():
            raise DestinationError(f"{noun} parent is not a directory: {parent}")
    try:
        _validate_roots(renders.protected_roots(), resolved)
    except DestinationError:
        raise
    except Exception as error:
        raise ValueError(f"cannot establish protected render roots: {error}") from error
    return resolved


def refuse_inputs_under(
    destination: Path, inputs: Sequence[Path], *, noun: str = "destination"
) -> None:
    """Raise DestinationError when `destination`, resolved, is or contains one of the `inputs`."""
    resolved = destination.resolve()
    for path in inputs:
        if path.resolve().is_relative_to(resolved):
            raise DestinationError(f"{noun} is or contains a captured input: {path}")


def capture_inputs(
    source_root: Path,
    configuration: InputSnapshot,
    song: Path,
    includes: Sequence[Path],
    destination: Path,
    renders: RenderStore,
) -> DeliveryInputs:
    """Validate all argument/confinement boundaries before any song code is evaluated."""
    source_root = source_root.resolve()
    configuration_root = configuration.path.parent.resolve()
    requested_destination = destination.absolute()
    destination = check_destination(destination, renders)

    def source(path: Path, *, preserve_name: bool = False) -> InputSnapshot:
        resolved = path.resolve()
        if not resolved.is_relative_to(source_root):
            raise ValueError(f"source escapes source root: {path}")
        return InputSnapshot.capture(path.absolute() if preserve_name else resolved)

    captured_song = source(song)
    captured_includes: list[InputSnapshot] = []
    for include in includes:
        if problem := inner_relative_problem(include):
            raise ValueError(
                f"include {include} must name the same file inside the source root on every "
                f"platform: {problem}"
            )
        item = source(source_root / include, preserve_name=True)
        if item.path != captured_song.path and item not in captured_includes:
            captured_includes.append(item)
    locks: dict[Path, list[str]] = {}
    for root, role in ((source_root, "source-root"), (configuration_root, "configuration-root")):
        locks.setdefault(root / "uv.lock", []).append(role)
    captured_locks = tuple(
        (InputSnapshot.capture(path, optional=True), tuple(roles)) for path, roles in locks.items()
    )
    inputs = (
        captured_song,
        *captured_includes,
        configuration,
        *(snapshot for snapshot, _roles in captured_locks),
    )
    refuse_inputs_under(destination, [item.path for item in inputs])
    # Preserve the workspace guide namespace even when its file is absent.
    guide_path = configuration_root / "POSER.md"
    if any(
        _overlap(candidate, guide)
        for candidate in (requested_destination, destination)
        for guide in (guide_path, guide_path.resolve())
    ):
        raise DestinationError("destination overlaps workspace guide: POSER.md")
    return DeliveryInputs(
        source_root,
        configuration_root,
        captured_song,
        tuple(captured_includes),
        configuration,
        captured_locks,
        destination,
    )


def clip_files(graph: Graph, song_dir: Path) -> tuple[Path, ...]:
    """Return the clip files of the graph's audio tracks, each once, in authored order."""
    paths: dict[Path, None] = {}
    for node in graph.nodes:
        if isinstance(node, AudioNode):
            for clip in node.clips:
                paths[song_dir / clip.file] = None
    return tuple(paths)


def capture_clips(inputs: DeliveryInputs, graph: Graph) -> DeliveryInputs:
    """Return `inputs` with the graph's clip files captured, under the source-root confinement
    includes have. A clip file the root does not hold raises ValueError; a missing file is left
    for rendering to report as an unusable clip."""
    captured: dict[Path, InputSnapshot] = {}
    for path in clip_files(graph, inputs.song.path.parent):
        resolved = path.resolve()
        if not resolved.is_relative_to(inputs.source_root):
            raise ValueError(f"clip file escapes source root: {path}")
        if not resolved.exists():
            continue
        # Confined on the resolved path, bundled under the declared name, as includes are.
        captured[path.absolute()] = InputSnapshot.capture(path.absolute())
    return replace(inputs, clips=tuple(captured.values()))


@dataclass(frozen=True)
class DeliveryFailure:
    detail: str
    outcome: ClassVar[str]
    exit_code: ClassVar[int] = 1


class RenderFailed(DeliveryFailure):
    outcome = "render_failed"


class AnalysisFailed(DeliveryFailure):
    outcome = "analysis_failed"


class InputsChanged(DeliveryFailure):
    outcome = "changed_inputs"


class DestinationRefused(DeliveryFailure):
    outcome = "refused_destination"
    exit_code = 2


class InvalidInput(DeliveryFailure):
    outcome = "invalid_input"
    exit_code = 2


class SongBusy(DeliveryFailure):
    outcome = "busy"
    exit_code = 3


class DeliveryIOFailed(DeliveryFailure):
    outcome = "io_failed"


class ExecutionFailed(DeliveryFailure):
    outcome = "execution_failed"


@dataclass(frozen=True)
class PublishedDelivery:
    """A success requires an actual complete publication and a successful report."""

    destination: Path
    manifest_sha256: str
    report: CompleteReport
    outcome: ClassVar[str] = "published"
    exit_code: ClassVar[int] = 0

    def __post_init__(self) -> None:
        if not isinstance(self.report, CompleteReport) or report_failed(self.report):
            raise ValueError("published delivery requires a successful analysis")
        manifest = self.destination / "manifest.json"
        if not manifest.is_file() or sha256(manifest.read_bytes()) != self.manifest_sha256:
            raise ValueError("published delivery requires its verified manifest")
        data = json.loads(manifest.read_bytes())
        if not isinstance(data, dict) or data.get("schema_version") != 3:
            raise ValueError("published delivery requires schema version 3")
        required_fields = {
            "schema_version",
            "song_id",
            "record_key",
            "song_sha256",
            "sources",
            "artifacts",
            "includes",
            "clips",
            "configuration_sha256",
            "lockfiles",
            "poser_version",
            "listening",
        }
        if not required_fields.issubset(data) or data["listening"] != "not_auditioned":
            raise ValueError("published delivery manifest is incomplete")
        artifacts, sources = data.get("artifacts"), data.get("sources")
        if not isinstance(artifacts, dict) or not isinstance(sources, dict) or not sources:
            raise ValueError("published delivery requires source and artifact hashes")
        if (
            data.get("record_key") != self.report.record_key
            or data.get("song_sha256") != self.report.song_sha256
        ):
            raise ValueError("published delivery analysis identity does not match")
        song_id = data.get("song_id")
        if not isinstance(song_id, str) or f"source/{song_id}" not in sources:
            raise ValueError("published delivery requires the editable song source")
        mix = self.report.mix
        required = {REPORT_NAME, mix.path, mix.spectrogram, *sources}
        required.update(node.spectrogram for node in self.report.nodes)
        if not required.issubset(artifacts):
            raise ValueError("published delivery is missing required artifacts")
        if any(artifacts[name] != digest for name, digest in sources.items()):
            raise ValueError("published delivery source hashes disagree")
        for name, digest in artifacts.items():
            relative = Path(name)
            target = self.destination / relative
            if not is_inner_relative(relative) or not target.resolve().is_relative_to(
                self.destination.resolve()
            ):
                raise ValueError("published delivery has an unsafe artifact reference")
            if not target.is_file() or sha256(target.read_bytes()) != digest:
                raise ValueError(f"published delivery artifact does not match: {name}")
        bundled = json.loads((self.destination / REPORT_NAME).read_bytes())
        if bundled != report_to_data(self.report):
            raise ValueError("published delivery report does not match its successful analysis")


type DeliveryResult = PublishedDelivery | DeliveryFailure


def result_to_data(result: DeliveryResult) -> dict[str, JsonValue]:
    data: dict[str, JsonValue] = {"outcome": result.outcome}
    if isinstance(result, PublishedDelivery):
        data.update(
            bundle=str(result.destination),
            manifest="manifest.json",
            manifest_sha256=result.manifest_sha256,
        )
    else:
        data["diagnostic"] = result.detail
    return data


def _bundle(
    inputs: DeliveryInputs,
    report: CompleteReport,
    record: Path,
    poser_version: str,
    song_id: SongId,
) -> dict[Path, bytes]:
    """Return the bundle's files: the sources, the published record's report, audio, and images
    under the record's own relative paths, and the manifest."""
    files: dict[Path, bytes] = {}
    sources: dict[str, JsonValue] = {}
    for snapshot in (inputs.song, *inputs.includes, *inputs.clips):
        relative = Path("source") / snapshot.path.relative_to(inputs.source_root)
        if snapshot.data is None:
            raise ValueError("captured source has no bytes")
        files[relative] = snapshot.data
        sources[relative.as_posix()] = sha256(snapshot.data)

    files[Path(REPORT_NAME)] = (record / REPORT_NAME).read_bytes()
    for directory in RECORD_ARTIFACT_DIRS:
        for path in sorted((record / directory).rglob("*")):
            if path.is_file():
                files[path.relative_to(record)] = path.read_bytes()
    configuration_bytes = inputs.configuration.data
    if configuration_bytes is None:
        raise ValueError("configuration snapshot has no bytes")
    manifest: dict[str, JsonValue] = {
        "schema_version": 3,
        "song_id": str(song_id),
        "record_key": report.record_key,
        "song_sha256": report.song_sha256,
        "sources": sources,
        "artifacts": {path.as_posix(): sha256(data) for path, data in files.items()},
        "includes": [
            item.path.relative_to(inputs.source_root).as_posix() for item in inputs.includes
        ],
        "clips": [item.path.relative_to(inputs.source_root).as_posix() for item in inputs.clips],
        "configuration_sha256": sha256(configuration_bytes),
        "lockfiles": [
            {
                "roles": list(roles),
                "state": "absent" if snapshot.data is None else "present",
                "sha256": None if snapshot.data is None else sha256(snapshot.data),
            }
            for snapshot, roles in inputs.lockfiles
        ],
        "poser_version": poser_version,
        "listening": "not_auditioned",
    }
    files[Path("manifest.json")] = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
    return files


def export_song(
    inputs: DeliveryInputs,
    song_id: SongId,
    formats: Sequence[SongFormat],
    renders: RenderStore,
    instruments: Mapping[Identifier, Instrument],
    effects: Mapping[Identifier, Effect],
    audio_files: AudioFiles,
    record_writer: RecordWriter,
    tools: AnalysisTools,
    writer: DeliveryWriter,
    *,
    decoders: Sequence[AudioDecoder],
    poser_version: str,
    scratch: Scratch,
    force: bool,
    notify: Notify = ignore_progress,
    workers_factory: Callable[[], WorkerPool] | None = None,
) -> DeliveryResult:
    """Load once inside one session, render/analyze it, then stage and publish its evidence.

    The render's pool comes from `workers_factory`, registered once per run inside the song
    session exactly as `render_song` registers one. Each rendering of a track again after a
    late start is reported to `notify` as one line."""
    try:
        if not any(inputs.song.path.suffix in fmt.suffixes for fmt in formats):
            return InvalidInput(f"unsupported song suffix: {inputs.song.path.suffix}")
        require_stem_format(renders, audio_files)
        with song_session(renders, song_id) as store:
            if changed := inputs.changed():
                return InputsChanged(f"inputs changed: {', '.join(map(str, changed))}")
            loaded = load_song(inputs.song.path, formats)
            try:
                inputs = capture_clips(inputs, loaded.graph)
            except ValueError as error:
                return InvalidInput(str(error))
            results, _, _ = render_in_session(
                loaded,
                store,
                instruments,
                audio_files,
                effects,
                decoders=decoders,
                song_dir=inputs.song.path.parent,
                scratch=scratch,
                force=force,
                notify=notify,
                workers_factory=workers_factory,
            )
            # A silent stem fails export as well as a node without one.
            failed = [
                result
                for result in results
                if not (isinstance(result, Rendered) and result.status is StemStatus.RENDERED)
            ]
            if failed:
                return RenderFailed(
                    "; ".join(
                        f"{result.node}: {result.status}: "
                        f"{result.detail if isinstance(result, NotRendered) else ''}"
                        for result in failed
                    )
                )
            analysis = _analyze(
                loaded,
                inputs.song.path.stem,
                store,
                instruments,
                effects,
                audio_files,
                record_writer,
                tools,
                decoders=decoders,
                song_dir=inputs.song.path.parent,
                workers_factory=workers_factory,
                notify=notify,
            )
            report = analysis.report
            if not isinstance(report, CompleteReport) or report_failed(report):
                return AnalysisFailed(f"analysis record {report.record_key[:8]} failed")
            record = store.record_path(report.record_key)
            if not (record / report.mix.path).is_file():
                return AnalysisFailed(f"reported mix is missing: {record / report.mix.path}")
            files = _bundle(inputs, report, record, poser_version, song_id)
            with writer.stage(inputs.destination, files) as staged:
                if changed := inputs.changed():
                    return InputsChanged(f"inputs changed: {', '.join(map(str, changed))}")
                staged.publish()
            return PublishedDelivery(
                inputs.destination, sha256(files[Path("manifest.json")]), report
            )
    except SongBusyError as error:
        return SongBusy(str(error))
    except FileExistsError as error:
        return DestinationRefused(str(error))
    except SongError as error:
        return ExecutionFailed(str(error))
    except OSError as error:
        return DeliveryIOFailed(str(error))
    except Exception as error:  # noqa: BLE001 -- execution failures are explicit export outcomes.
        return ExecutionFailed(f"{type(error).__name__}: {error}")
