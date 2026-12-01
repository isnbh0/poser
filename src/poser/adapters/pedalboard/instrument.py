"""The Pedalboard instrument: a plugin, its preset sources, and its saved sounds.

Raise `adapter_version` whenever this adapter's code renders one identity differently. The
`pedalboard` library's version and the plugin's version are already in the identity, so upgrading
either re-renders its stems with no one bumping a version by hand. The identity is a recipe:
Serum's default patch does not repeat between renders, and its stems are still cached.
"""

import plistlib
import threading
import xml.parsers.expat
from collections.abc import Callable, Mapping
from importlib import metadata, resources
from pathlib import Path
from types import MappingProxyType
from typing import cast

from poser.adapters.filesystem import FileSystem, native
from poser.adapters.isolation import (
    WorkerCrashedError,
    WorkerTimedOutError,
    check_platform,
    run_isolated,
)
from poser.adapters.isolation import WorkerPool as PooledWorkers
from poser.adapters.loading import load_object
from poser.adapters.pedalboard.config import (
    LOAD,
    LOAD_SETTLE_S,
    PROCESS,
    RENDER,
    SAVED_SOURCE,
    WRITE,
    EffectConfig,
    PedalboardConfig,
    PedalboardLimits,
    effect_from_options,
    from_options,
    job_watch,
)
from poser.adapters.pedalboard.formats import (
    PRESET_FORMATS,
    PresetError,
    PresetFormat,
    SavedFormat,
    SavedSound,
)
from poser.adapters.pedalboard.plugin_files import pe_version, windows_binary
from poser.adapters.pedalboard.sources import (
    DEFAULT_DESCRIPTION,
    SourceScan,
    ambiguity,
    combine,
    describe,
    group_by_name,
    list_saved,
    saved_dir,
    scan_configured,
    scan_saved,
)
from poser.adapters.pedalboard.state import decode_state, encode_state
from poser.adapters.pedalboard.worker import (
    DUCK,
    capture_job,
    render_effect,
    render_group_job,
    render_job,
)
from poser.core.audio import SAMPLE_RATE, write_raw_audio
from poser.core.jsonvalue import Json, JsonValue, digest, json_object
from poser.core.names import Identifier, Suffix
from poser.core.performance import PitchSupport, performance_to_data
from poser.core.ports import (
    AdapterContext,
    Captured,
    CaptureFailure,
    CaptureRequest,
    ConfigError,
    DelayMember,
    EffectMember,
    EffectRenderRequest,
    GroupRenderRequest,
    RenderFailure,
    RenderRequest,
    ResolvedEffect,
    ResolvedSound,
    Scratch,
    SoundFailure,
    SoundListing,
    WorkerPool,
    default_concurrency,
)
from poser.core.session import offer_workers
from poser.core.sounds import SoundEntry, SoundRef
from poser.core.statuses import RenderFailureStatus, SoundFailureStatus
from poser.core.watching import START, timed_out_detail

LOCK_NAME = ".lock"  # Hidden, so scans skip it.
MALFORMED_RESULT = "worker wrote a malformed result"
# What a worker was doing in each phase, as a timeout's detail says it.
PHASE_WORK: Mapping[str, str] = MappingProxyType(
    {
        START: "starting the worker",
        LOAD: "loading the plugin",
        RENDER: "rendering",
        PROCESS: "running the effect",
        WRITE: "writing the audio",
    }
)


def _timed_out(error: WorkerTimedOutError, patience: float) -> RenderFailure:
    """Word a timed-out worker's failure: the phase it was in, and how far it had got."""
    timed_out = error.timed_out
    progress: str | None = None
    if timed_out.total is not None:
        if timed_out.phase == LOAD:
            progress = f"{timed_out.done} of {timed_out.total} plugins"
        elif timed_out.phase == RENDER:
            done_s, total_s = timed_out.done / SAMPLE_RATE, timed_out.total / SAMPLE_RATE
            progress = f"{done_s:.1f} of {total_s:.1f} s of audio"
    detail = timed_out_detail(timed_out, PHASE_WORK[timed_out.phase], progress, patience)
    return RenderFailure(RenderFailureStatus.TIMED_OUT, detail)


def _effect_result(result: JsonValue) -> RenderFailure | None:
    """Read an effect worker verb's result, mapping each failure it reports."""
    match result:
        case {"status": "ok", **rest} if not rest:
            return None
        case {"status": "load_failed", "detail": str(detail), **rest} if detail and not rest:
            return RenderFailure(RenderFailureStatus.LOAD_FAILED, detail)
        case _:
            return RenderFailure(RenderFailureStatus.CRASHED, MALFORMED_RESULT)


def pooled(concurrency: int) -> Callable[[], WorkerPool]:
    """The pool factory `[render] concurrency` wires: on the song session's first offer it
    builds a worker pool whose width for every plugin-set key is `concurrency`, so units that
    share one key serve through that many warm workers instead of queueing on one.

    Building the factory builds no pool: `offer_workers` calls it at most once, inside the
    session that owns whatever it starts.
    """
    return lambda: PooledWorkers(width=lambda _key: concurrency)


def plugin_version(path: Path) -> str | None:
    """Return a plugin's version, or None when it has none.

    A bundle's `Info.plist` comes first, as on macOS, and its build number counts, so a build-only
    update changes the version. Without one, the version is the fixed file version of the Windows
    binary `path` names (`plugin_files.pe_version`), which is read as bytes. An unreadable or
    corrupt source gives None, as a missing one does, so it never stops a sound from resolving.
    """
    version = _plist_version(path)
    if version is None:
        return pe_version(windows_binary(path))
    return version


def _plist_version(path: Path) -> str | None:
    try:
        with (path / "Contents" / "Info.plist").open("rb") as plist:
            info = plistlib.load(plist)
    except (OSError, ValueError, xml.parsers.expat.ExpatError):
        # plistlib.InvalidFileException is a ValueError.
        return None
    fields = json_object(info)
    if fields is None:
        return None
    short, build = fields.get("CFBundleShortVersionString"), fields.get("CFBundleVersion")
    if isinstance(short, str) and isinstance(build, str):
        return f"{short} ({build})"
    if isinstance(short, str):
        return short
    if isinstance(build, str):
        return build
    return None


def payload_state(payload: Json) -> str | None:
    """Return the base64 state in a payload this instrument made."""
    fields = json_object(payload.value())
    state = None if fields is None else fields.get("state")
    if fields is None or set(fields) != {"state"} or not (state is None or isinstance(state, str)):
        raise ValueError(f"not a Pedalboard payload: {payload.text}")
    return state


class PedalboardInstrument:
    """A plugin loaded through Pedalboard, with presets from its sources and saved sounds.

    Building one reads nothing and starts nothing. The first `sounds` or `resolve` scans the
    sources, and the instrument keeps that scan for its lifetime, except that `store` rescans the
    saved source. A render stops a worker that makes no progress within `limits`, each
    multiplied by `patience`.
    """

    def __init__(
        self,
        config: PedalboardConfig,
        sounds_dir: Path,
        formats: Mapping[Suffix, PresetFormat],
        fs: FileSystem,
        limits: PedalboardLimits,
        patience: float,
        *,
        pooling: bool = True,
        concurrency: int = default_concurrency(),
    ) -> None:
        if not formats:
            raise ValueError(f"instrument {config.name!r} needs at least one preset format")
        for suffix, fmt in formats.items():
            if suffix != fmt.suffix:
                raise ValueError(f"preset format for {suffix!r} has the suffix {fmt.suffix!r}")
        self._config = config
        self._sounds_dir = sounds_dir
        self._formats = dict(formats)
        self._fs = fs
        self._limits = limits
        self._patience = patience
        self._pooling = pooling
        self._concurrency = concurrency
        self._lock = threading.Lock()
        self._configured: SourceScan | None = None
        self._saved: SourceScan | None = None
        self._plugin_version: tuple[str | None] | None = None

    @property
    def adapter_id(self) -> Identifier:
        return Identifier("pedalboard")

    @property
    def adapter_version(self) -> str:
        # 4: process restored state before authored MIDI; stems from 3 may miss the first note.
        # 5: render in chunks, so every message lands on its exact sample; stems from 4 longer
        # than 128 seconds may place a message a sample off.
        # 6: batch event-free spans into calls capped by the same float32 models; the audio is
        # unchanged, and stems from 5 re-key once as the declared-code-identity law asks.
        return "6"

    @property
    def pitches(self) -> PitchSupport:
        # A plugin receives MIDI note numbers, which are whole.
        return PitchSupport.SEMITONES

    @property
    def guide(self) -> str:
        return resources.files(__package__).joinpath("guide.md").read_text(encoding="utf-8")

    def _scan(self) -> SourceScan:
        with self._lock:
            if self._configured is None or self._saved is None:
                self._configured = scan_configured(self._config, self._formats)
                self._saved = scan_saved(self._config, self._sounds_dir)
            return combine(self._configured, self._saved)

    def _refresh_saved(self) -> None:
        """Rescan the saved source after a store, if a scan was made."""
        with self._lock:
            if self._configured is not None:
                self._saved = scan_saved(self._config, self._sounds_dir)

    def _version(self) -> str | None:
        with self._lock:
            if self._plugin_version is None:
                self._plugin_version = (plugin_version(self._config.path),)
            return self._plugin_version[0]

    def _ref(self, name: str | None) -> SoundRef:
        return SoundRef(self._config.name, name)

    def sounds(self) -> SoundListing:
        scan = self._scan()
        entries = [SoundEntry(self._ref(None), DEFAULT_DESCRIPTION)]
        problems = list(scan.problems)
        for name in sorted(scan.files):
            path, fmt = scan.files[name]
            try:
                entries.append(SoundEntry(self._ref(name), describe(name, path, fmt)))
            except PresetError as error:
                problems.append(f"{name}: {error}")
        notes = tuple(scan.ignored[key] for key in sorted(scan.ignored))
        return SoundListing(tuple(entries), tuple(problems), notes)

    def resolve(self, ref: SoundRef) -> ResolvedSound | SoundFailure:
        state: bytes | None = None
        if ref.name is not None:
            scan = self._scan()
            source = ref.name.split("/", 1)[0]
            kind = "saved sound" if source == SAVED_SOURCE else "preset"
            if source in scan.unavailable:
                problem = scan.source_problems.get(Identifier(source), "source unavailable")
                return SoundFailure(SoundFailureStatus.LOAD_FAILED, f"{kind} {ref}: {problem}")
            found = scan.files.get(ref.name)
            if found is None:
                detail = f"{self._config.name!r} has no sound {ref.name!r}"
                if problem := scan.name_problems.get(ref.name):
                    detail = f"{detail}; {problem}"
                elif note := scan.ignored.get(source):
                    detail = f"{detail}; {note}"
                return SoundFailure(SoundFailureStatus.UNKNOWN_SOUND, detail)
            path, fmt = found
            try:
                state = fmt.read_state(path)
            except PresetError as error:
                return SoundFailure(SoundFailureStatus.LOAD_FAILED, f"{kind} {ref}: {error}")
        text = encode_state(state) if state else None
        # `keep` is in the identity: a plugin that keeps and one that loads fresh per render
        # are different render inputs, so flipping it re-keys the stems.
        identity = digest(
            {
                "path": str(self._config.path),
                "plugin_name": self._config.plugin_name,
                "plugin_version": self._version(),
                "pedalboard": metadata.version("pedalboard"),
                "state": text,
                "keep": self._config.keep,
            }
        )
        return ResolvedSound(ref, identity, Json.of({"state": text}))

    def _job(self, state: str | None) -> dict[str, JsonValue]:
        return {
            "path": str(self._config.path),
            "plugin_name": self._config.plugin_name,
            "state": state,
            "keep": self._config.keep,
        }

    def _pool_key(self) -> str:
        """The identity the plugin's worker serves: path, plugin name, and version, without the
        preset state. One worker serves every preset of the plugin; the preset is part of a
        sound's identity, not a worker's, and each job re-applies its own preset on the kept
        plugin. The adapter version is in every stem key already and changes no worker's
        behavior, so it is not here."""
        version = self._version()
        return "\x00".join((str(self._config.path), self._config.plugin_name or "", version or ""))

    def _workers(self, request: RenderRequest) -> WorkerPool | None:
        """The run's worker pool this render serves through, or None for the fresh path.

        The request's own pool wins, so the render use case can pass the session's registry
        per call. Otherwise the run's session is offered a pool this adapter builds, of the
        workspace's `[render] concurrency` warm workers per plugin-set key, so units that
        share one key serve side by side: outside a session there is no owner to close it, so
        the offer is None and the render is fresh. `[render] pool = false` keeps every render
        of this instrument on the fresh path.
        """
        if not self._pooling:
            return None
        if request.workers is not None:
            return request.workers
        return offer_workers(pooled(self._concurrency))

    def render(self, request: RenderRequest) -> RenderFailure | None:
        job = self._job(payload_state(request.sound.payload))
        job["performance"] = performance_to_data(request.performance)
        job["audio_path"] = str(request.audio_path)
        job["settle_s"] = LOAD_SETTLE_S[min(request.attempt, len(LOAD_SETTLE_S)) - 1]
        audio_s = request.performance.samples / SAMPLE_RATE
        watch = job_watch(self._limits, "instrument", audio_s, 1).scaled(self._patience)
        workers = self._workers(request)
        try:
            if workers is None or watch is None:
                result = run_isolated(render_job, job, watch)
            else:
                result = workers.run(render_job, self._pool_key(), job, watch)
        except WorkerTimedOutError as error:
            return _timed_out(error, self._patience)
        except WorkerCrashedError as error:
            return RenderFailure(RenderFailureStatus.CRASHED, str(error))
        match result:
            case {"status": "ok", **rest} if not rest:
                return None
            case {"status": "load_failed", "detail": str(detail), **rest} if detail and not rest:
                return RenderFailure(RenderFailureStatus.LOAD_FAILED, detail)
            case _:
                return RenderFailure(RenderFailureStatus.CRASHED, MALFORMED_RESULT)

    def capture(self, request: CaptureRequest) -> Captured | CaptureFailure:
        start = None if request.start is None else payload_state(request.start.payload)
        job = self._job(start)
        job["performance"] = performance_to_data(request.preview)
        job["preview_path"] = str(request.preview_path)
        try:
            # No watch, because the owner decides when to close the window.
            result = run_isolated(capture_job, job, None)
        except (WorkerTimedOutError, WorkerCrashedError) as error:
            return CaptureFailure(str(error))
        match result:
            case {"state": str(state), **rest} if not rest:
                try:
                    decode_state(state)
                except ValueError as error:
                    return CaptureFailure(f"worker returned an unusable state: {error}")
                return Captured(Json.of({"state": state}))
            case {"error": str(message), **rest} if message and not rest:
                return CaptureFailure(message)
            case _:
                return CaptureFailure(MALFORMED_RESULT)

    def check_name(self, name: Identifier, *, replace: bool) -> str | None:
        target = self._target(name, replace=replace)
        return target if isinstance(target, str) else None

    def _target(self, name: Identifier, *, replace: bool) -> Path | str:
        """Return the file a store of `name` writes, or why it cannot.

        Replacing writes over the existing file, whatever its suffix's case, so a case-sensitive
        volume never ends up with two files for one name.
        """
        directory = saved_dir(self._config, self._sounds_dir)
        target = directory / f"{name}{SavedFormat().suffix}"
        if not directory.is_dir():
            return target
        try:
            by_name = group_by_name(list_saved(directory))
        except PresetError as error:
            return str(error)
        for other in sorted(by_name):
            if other.lower() == name.lower() and other != name:
                return f"saved sound {other!r} differs only in case"
        existing = by_name.get(name, [])
        if len(existing) > 1:
            return ambiguity(f"saved sound {name!r}", existing)
        if existing and not replace:
            return f"saved sound {name!r} exists; pass --replace"
        return existing[0] if existing else target

    def store(
        self, name: Identifier, description: str, captured: Captured, *, replace: bool
    ) -> SoundRef | str:
        sound = SavedSound(description, decode_state(payload_state(captured.payload)))
        directory = saved_dir(self._config, self._sounds_dir)
        directory.mkdir(parents=True, exist_ok=True)
        # Wait for another store to finish.
        with self._fs.lock(directory / LOCK_NAME, wait=True):
            target = self._target(name, replace=replace)
            if isinstance(target, str):
                return target
            SavedFormat().write_sound(self._fs, target, sound)
        self._refresh_saved()
        return self._ref(f"{SAVED_SOURCE}/{name}")


class PedalboardEffect:
    """One configured effect recipe: a plugin file or a Pedalboard-native class, rendered
    through the effect worker verb.

    Building one reads nothing and starts nothing. `resolve` reads the plugin bundle's version
    for a path recipe; a builtin's recipe is fixed at build time. A render stops a worker that
    makes no progress within `limits`, each multiplied by `patience`.
    """

    def __init__(
        self,
        config: EffectConfig,
        scratch: Scratch,
        limits: PedalboardLimits,
        patience: float,
        *,
        pooling: bool = True,
        concurrency: int = default_concurrency(),
    ) -> None:
        self._config = config
        self._scratch = scratch
        self._limits = limits
        self._patience = patience
        self._pooling = pooling
        self._concurrency = concurrency
        self._plugin_version: tuple[str | None] | None = None

    @property
    def adapter_id(self) -> Identifier:
        return Identifier("pedalboard")

    @property
    def adapter_version(self) -> str:
        return "1"

    @property
    def guide(self) -> str:
        return resources.files(__package__).joinpath("guide.md").read_text(encoding="utf-8")

    def _version(self) -> str | None:
        if self._config.path is None:
            return None
        if self._plugin_version is None:
            self._plugin_version = (plugin_version(self._config.path),)
        return self._plugin_version[0]

    def resolve(self, recipe: str) -> ResolvedEffect | SoundFailure:
        if recipe != self._config.name:
            return SoundFailure(
                SoundFailureStatus.UNKNOWN_SOUND, f"no effect {recipe!r} in poser.toml"
            )
        identity = digest(
            {
                "path": None if self._config.path is None else str(self._config.path),
                "plugin_version": self._version(),
                "pedalboard": metadata.version("pedalboard"),
                "builtin": self._config.builtin,
                "parameters": dict(self._config.parameters),
            }
        )
        payload = Json.of(
            {
                "path": None if self._config.path is None else str(self._config.path),
                "builtin": self._config.builtin,
                "parameters": dict(self._config.parameters),
            }
        )
        return ResolvedEffect(recipe, identity, payload)

    def _workers(self) -> WorkerPool | None:
        """The run's worker pool this render serves through, or None for the fresh path.

        Effects keep no plugin between jobs -- a recipe's parameters are load-time, and a
        plugin's DSP carries between calls -- so a pooled effect worker amortizes the
        interpreter and its imports, not the plugin's load. The pool's width for its key is
        the workspace's `[render] concurrency`, as the instrument's is. `[render] pool =
        false` keeps every render of this effect on the fresh path.
        """
        if not self._pooling:
            return None
        return offer_workers(pooled(self._concurrency))

    def _pool_key(self) -> str:
        """The identity the effect's worker serves: the recipe's own, which covers its plugin,
        version, and parameters, and no per-job input."""
        resolved = self.resolve(self._config.name)
        if not isinstance(resolved, ResolvedEffect):
            # A configured recipe never fails to resolve; anything else is a poser bug.
            raise RuntimeError(f"the configured recipe failed to resolve: {resolved.detail}")  # noqa: TRY004
        return resolved.identity

    def render(self, request: EffectRenderRequest) -> RenderFailure | None:
        fields = json_object(request.recipe.payload.value())
        if fields is None or set(fields) != {"path", "builtin", "parameters"}:
            raise ValueError(f"not a Pedalboard effect payload: {request.recipe.payload.text}")
        if request.control is not None and fields["builtin"] != DUCK:
            # Whether a recipe takes a control wire is a render-time fact: build time loads no
            # plugin and promises no plugin surface, so poser promises a sidechain input only for
            # its own duck, and every other recipe refuses the control edge here, naming itself.
            return RenderFailure(
                RenderFailureStatus.LOAD_FAILED,
                f"effect {request.recipe.recipe!r} has no sidechain input, so it takes no "
                "control wire",
            )
        job: dict[str, JsonValue] = {
            "path": cast("JsonValue", fields["path"]),
            "builtin": cast("JsonValue", fields["builtin"]),
            "parameters": cast("JsonValue", fields["parameters"]),
            "frames": request.audio.frames,
            "audio_path": "",
            "control_path": None,
            "output_path": str(request.audio_path),
        }
        audio_s = request.audio.frames / SAMPLE_RATE
        watch = job_watch(self._limits, "effect", audio_s, 1).scaled(self._patience)
        workers = self._workers()
        try:
            # The input crosses as a file, so plugin-sized audio never crosses as JSON.
            with self._scratch.directory() as directory:
                input_path = Path(directory) / "input.npy"
                write_raw_audio(input_path, request.audio.samples)
                job["audio_path"] = str(input_path)
                if request.control is not None:
                    control_path = Path(directory) / "control.npy"
                    write_raw_audio(control_path, request.control.samples)
                    job["control_path"] = str(control_path)
                if workers is None or watch is None:
                    result = run_isolated(render_effect, job, watch)
                else:
                    result = workers.run(render_effect, self._pool_key(), job, watch)
        except WorkerTimedOutError as error:
            return _timed_out(error, self._patience)
        except WorkerCrashedError as error:
            return RenderFailure(RenderFailureStatus.CRASHED, str(error))
        return _effect_result(result)

    def render_group(self, request: GroupRenderRequest) -> RenderFailure | None:
        """Render a cycle group: one worker job loads every recipe once and steps the whole group
        through fixed blocks, so the loop's feedback never leaves the job.

        Each member's recipe payload must be one of this adapter's, and a member fed a control
        edge is refused here exactly as `render` refuses one, naming the recipe.
        """
        members: list[JsonValue] = []
        for member in request.members:
            recipe: JsonValue = None
            delay_samples: int | None = None
            match member:
                case DelayMember():
                    delay_samples = member.delay_samples
                case EffectMember():
                    fields = json_object(member.recipe.payload.value())
                    if fields is None or set(fields) != {"path", "builtin", "parameters"}:
                        raise ValueError(
                            f"not a Pedalboard effect payload: {member.recipe.payload.text}"
                        )
                    if member.control is not None and fields["builtin"] != DUCK:
                        # Whether a recipe takes a control wire is a render-time fact: build time
                        # loads no plugin and promises no plugin surface, so poser promises a
                        # sidechain input only for its own duck, and every other recipe refuses
                        # the control edge here, naming itself.
                        return RenderFailure(
                            RenderFailureStatus.LOAD_FAILED,
                            f"effect {member.recipe.recipe!r} has no sidechain input, so it takes "
                            "no control wire",
                        )
                    recipe = member.recipe.payload.value()
            members.append(
                {
                    "name": str(member.name),
                    "recipe": recipe,
                    "delay_samples": delay_samples,
                    "input_path": "",
                    "control_path": None,
                    "output_path": "",
                }
            )
        outputs = dict(request.outputs)
        job: dict[str, JsonValue] = {
            "frames": request.frames,
            "members": members,
            "wires": [
                [wire.from_name, wire.to_name, wire.kind, wire.gain_db] for wire in request.wires
            ],
        }
        # The worker reports one load per member, whether or not the member loads a plugin.
        audio_s = request.frames / SAMPLE_RATE
        watch = job_watch(self._limits, "group", audio_s, len(members)).scaled(self._patience)
        workers = self._workers()
        try:
            # Every member's input crosses as a file, so plugin-sized audio never crosses as
            # JSON. One pooled worker serves every group's job, loading its recipes per job.
            with self._scratch.directory() as directory:
                for index, member in enumerate(request.members):
                    input_path = Path(directory) / f"{member.name}.input.npy"
                    write_raw_audio(input_path, member.audio.samples)
                    slot = cast("dict[str, JsonValue]", members[index])
                    slot["input_path"] = str(input_path)
                    slot["output_path"] = str(outputs[member.name])
                    if member.control is not None:
                        control_path = Path(directory) / f"{member.name}.control.npy"
                        write_raw_audio(control_path, member.control.samples)
                        slot["control_path"] = str(control_path)
                if workers is None or watch is None:
                    result = run_isolated(render_group_job, job, watch)
                else:
                    result = workers.run(render_group_job, "cycle-group", job, watch)
        except WorkerTimedOutError as error:
            return _timed_out(error, self._patience)
        except WorkerCrashedError as error:
            return RenderFailure(RenderFailureStatus.CRASHED, str(error))
        return _effect_result(result)


def _preset_format(owner: str, entry: str) -> PresetFormat:
    """Return the preset format a `formats` entry names: a built-in name, or an import path to a
    factory taking no arguments."""
    if entry in PRESET_FORMATS:
        return PRESET_FORMATS[entry]
    if ":" not in entry:
        known = ", ".join(sorted(PRESET_FORMATS))
        raise ConfigError(
            f"{owner}: unknown preset format {entry!r}; use one of {known} or an import path"
        )
    factory = load_object(entry)
    if not callable(factory):
        raise ConfigError(f"{owner}: preset format {entry!r} is not a factory")
    made = factory()
    if not isinstance(made, PresetFormat):
        raise ConfigError(
            f"{owner}: {entry!r} made a {type(made).__name__}, which is not a PresetFormat"
        )
    if not isinstance(made.suffix, Suffix):
        raise ConfigError(
            f"{owner}: preset format {entry!r} has suffix {made.suffix!r}, not a Suffix"
        )
    return made


def create(
    name: Identifier, options: Mapping[str, JsonValue], context: AdapterContext
) -> PedalboardInstrument:
    """The factory for `pedalboard`. Relative paths in the options resolve against the workspace
    root, and saved sounds live under the command's sounds directory.

    Raises UnsupportedPlatformError on a platform without worker isolation or a file-system
    backend.
    """
    check_platform()
    fs = native()
    config = from_options(name, options, context.root)
    owner = f"instrument {config.name!r}"
    formats: dict[Suffix, PresetFormat] = {}
    for entry in config.formats:
        fmt = _preset_format(owner, entry)
        if fmt.suffix in formats:
            raise ConfigError(f"{owner}: two preset formats read {fmt.suffix!r} files")
        formats[fmt.suffix] = fmt
    return PedalboardInstrument(
        config,
        context.sounds_dir,
        formats,
        fs,
        PedalboardLimits(),
        context.patience,
        pooling=context.pool,
        concurrency=context.concurrency,
    )


def create_effect(
    name: Identifier, options: Mapping[str, JsonValue], context: AdapterContext
) -> PedalboardEffect:
    """The factory for an effect recipe. A relative `path` resolves against the workspace root.

    Raises UnsupportedPlatformError on a platform without worker isolation.
    """
    check_platform()
    config = effect_from_options(name, options, context.root)
    return PedalboardEffect(
        config,
        context.scratch,
        PedalboardLimits(),
        context.patience,
        pooling=context.pool,
        concurrency=context.concurrency,
    )
