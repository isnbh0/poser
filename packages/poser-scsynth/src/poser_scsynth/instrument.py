"""The scsynth instrument: sounds from folders, identities from bytes, one subprocess per render.

Building one reads nothing, starts no process, and writes no file. The first `sounds` or
`resolve` scans the sources once, and the scan stays for the instrument's lifetime. A sound is a
pair of files, `<name>.scsyndef` and `<name>.json`, the JSON holding `{"cc": {...}}`, the map
from controller number to synthdef parameter name, and optionally `{"expressions": {...}}`, the
map from `pressure` or `timbre` to a parameter name. The identity digests the bytes the render
will read, so an equal identity means an equal render input.

`render` runs one `scsynth -N` subprocess: the process boundary is the isolation, so no worker
machinery is needed. The render is total: exact frames or an exact failure, never an exception
for an engine fault. The engine writes its output file as it renders, so the render watches that
file grow and stops an engine that makes no progress within its `ScsynthLimits`.
"""

import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from poser.core.audio import NUM_CHANNELS, SAMPLE_RATE, write_raw_audio
from poser.core.jsonvalue import Json, JsonValue
from poser.core.names import Identifier
from poser.core.performance import ExpressionKind, PitchSupport
from poser.core.ports import (
    AdapterContext,
    RenderFailure,
    RenderRequest,
    ResolvedSound,
    Scratch,
    SoundFailure,
    SoundListing,
    Voices,
)
from poser.core.sounds import SoundEntry, SoundRef
from poser.core.statuses import RenderFailureStatus, SoundFailureStatus
from poser.core.text import AUTHORED_ENCODING
from poser.core.watching import START, Stopwatch, TimedOut, Watch, Watcher, timed_out_detail
from poser_scsynth.config import (
    BUILTIN_SOURCE,
    RENDER_PHASE,
    SAVED_SOURCE,
    ScsynthConfig,
    ScsynthLimits,
    from_options,
)
from poser_scsynth.formats import SoundRecipe
from poser_scsynth.scores import compile_score
from poser_scsynth.synthdefs import VOICE_BYTES, VOICE_META, VOICE_NAME

ENGINE_PATH_LIMIT = 258
"""The most characters in a path scsynth reads or writes.

scsynth carries no long-path manifest, so Windows opens no deeper path for it, whatever
LongPathsEnabled lets poser itself use. A render keeps the engine's command file and output
sound within the limit and reads and writes the results itself."""

ADAPTER_VERSION = "4"
SYNTHDEF_SUFFIX = ".scsyndef"
META_SUFFIX = ".json"
BUILTIN_SOUND = f"{BUILTIN_SOURCE}/{VOICE_NAME}"
DEFAULT_DESCRIPTION = "built-in sound"
SOUND_DESCRIPTION = "synth definition"
STDERR_TAIL = 500
# How long one wait on the engine lasts before its output file is measured again.
WAIT_SLICE_S = 0.1
# The bytes of one second of the engine's output: 32-bit float frames.
OUTPUT_BYTES_PER_S = 4 * NUM_CHANNELS * SAMPLE_RATE


@dataclass(frozen=True)
class SourceScan:
    """The files a scan found by sound name, and what it could not use.

    A name is `<source>/<relative path without suffix>`; the JSON sidecar is looked up beside
    the synthdef at resolve time, so the scan reads only names.
    """

    sounds: dict[str, Path]
    problems: tuple[str, ...] = ()
    unavailable: frozenset[str] = frozenset()
    source_problems: dict[str, str] = field(default_factory=dict)
    name_problems: dict[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


def _walk(directory: Path) -> dict[str, Path]:
    """Map the relative POSIX path of every non-hidden file under `directory` to its path.

    Symlinked folders count; link loops stop. Raises OSError for a folder it cannot read.
    """

    def unreadable(error: OSError) -> None:
        raise error

    files: dict[str, Path] = {}
    seen: set[str] = set()
    for folder, dirs, names in os.walk(directory, onerror=unreadable, followlinks=True):
        real = os.path.realpath(folder)
        if real in seen:
            dirs.clear()
            continue
        seen.add(real)
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            path = Path(folder, name)
            if name.startswith(".") or not path.is_file():
                continue
            files[path.relative_to(directory).as_posix()] = path
    return files


def _group_by_stem(found: dict[str, Path]) -> dict[str, list[Path]]:
    """Group relative paths by the path without its suffix."""
    groups: dict[str, list[Path]] = {}
    for relative, path in found.items():
        groups.setdefault(relative[: -len(path.suffix)], []).append(path)
    return groups


def scan_source(source: Identifier, directory: Path) -> SourceScan:
    """Scan one configured source, which may be missing or unreadable."""
    if not directory.is_dir():
        reason = "does not exist" if not directory.exists() else "is not a directory"
        problem = f"source {source!r} directory {directory} {reason}"
        return SourceScan({}, (problem,), frozenset({source}), {source: problem})
    try:
        found = _walk(directory)
    except OSError as error:
        problem = f"cannot read source {source!r}: {error}"
        return SourceScan({}, (problem,), frozenset({source}), {source: problem})

    defs = {rel: path for rel, path in found.items() if path.suffix.lower() == SYNTHDEF_SUFFIX}
    sounds: dict[str, Path] = {}
    problems: list[str] = []
    name_problems: dict[str, str] = {}
    for stem, paths in sorted(_group_by_stem(defs).items()):
        name = f"{source}/{stem}"
        if len(paths) > 1:
            problem = f"{name} is ambiguous: {' and '.join(str(path) for path in paths)}"
            problems.append(problem)
            name_problems[name] = problem
            continue
        sounds[name] = paths[0]
    usable = {SYNTHDEF_SUFFIX, META_SUFFIX}
    stray = sum(1 for path in found.values() if path.suffix.lower() not in usable)
    notes: tuple[str, ...] = ()
    if stray:
        note = (
            f"source {source!r} holds {stray} file(s) that are neither a .scsyndef nor a "
            "json sidecar"
        )
        notes = (note,)
    return SourceScan(sounds, tuple(problems), frozenset(), {}, name_problems, notes)


def scan_saved(config: ScsynthConfig, sounds_dir: Path) -> SourceScan:
    """Scan the saved source, directly in `<sounds dir>/<instrument name>`. A missing folder
    holds no sounds."""
    directory = sounds_dir / config.name
    if not directory.is_dir():
        return SourceScan({})
    try:
        listed = sorted(directory.iterdir())
    except OSError as error:
        problem = f"cannot read saved sounds folder {directory}: {error}"
        return SourceScan({}, (problem,), frozenset({SAVED_SOURCE}), {SAVED_SOURCE: problem})
    sounds: dict[str, Path] = {}
    for path in listed:
        if path.name.startswith(".") or not path.is_file():
            continue
        if path.suffix.lower() == SYNTHDEF_SUFFIX:
            sounds[f"{SAVED_SOURCE}/{path.stem}"] = path
    return SourceScan(sounds)


def combine(*scans: SourceScan) -> SourceScan:
    """Return one scan holding everything the scans of separate sources found."""
    return SourceScan(
        sounds={name: path for scan in scans for name, path in scan.sounds.items()},
        problems=tuple(problem for scan in scans for problem in scan.problems),
        unavailable=frozenset().union(*(scan.unavailable for scan in scans)),
        source_problems={
            source: text for scan in scans for source, text in scan.source_problems.items()
        },
        name_problems={name: text for scan in scans for name, text in scan.name_problems.items()},
        notes=tuple(note for scan in scans for note in scan.notes),
    )


def scratch(renders_dir: Path) -> Path:
    """The directory under which a render makes the engine's command file and output sound.

    The render's directory holds them while every path the engine reads or writes stays within
    `ENGINE_PATH_LIMIT` characters, as on macOS and Linux always, since the names inside add
    "/.scsynth-xxxxxxxx/score.osc" to the directory's path. On Windows past the limit, the
    system's temporary directory stands in, because scsynth opens no deeper path however long
    poser's own paths may be. The render's scratch port removes both files when it ends, or
    reports the directory it could not remove. The engine runs in the
    render's directory under it, so under the renders directory that directory stays within
    Windows' limit for a working directory.
    """
    if sys.platform == "win32" and (
        len(str(renders_dir)) + len("/.scsynth-xxxxxxxx/score.osc") > ENGINE_PATH_LIMIT
    ):
        return Path(tempfile.gettempdir())
    return renders_dir


def output_size(path: Path) -> int:
    """The bytes in the engine's output file so far; 0 when there is no file to read.

    The size comes from an open handle, which is current on every platform while another
    process writes the file.
    """
    try:
        with path.open("rb") as file:
            return file.seek(0, os.SEEK_END)
    except OSError:
        return 0


def wait_watched(
    process: subprocess.Popen[bytes], output_path: Path, watch: Watch, step_bytes: int
) -> TimedOut | None:
    """Wait for the engine to exit, and return the limit it passed if it passed one first.

    The output file's first bytes, and then each further `step_bytes` it gains, are markers of
    the render phase. The process is still running when a `TimedOut` is returned.
    """
    stopwatch = Stopwatch(time.monotonic())
    watcher = Watcher(watch, 0.0)
    written = 0
    while True:
        try:
            process.wait(timeout=WAIT_SLICE_S)
        except subprocess.TimeoutExpired:
            pass
        else:
            return None
        watched = stopwatch.read(time.monotonic())
        size = output_size(output_path)
        if size > 0 and (written == 0 or size >= written + step_bytes):
            written = size
            watcher.mark(RENDER_PHASE, size, None, watched)
        timed_out = watcher.check(watched)
        if timed_out is not None:
            return timed_out


def timed_out_failure(timed_out: TimedOut, audio_s: float, patience: float) -> RenderFailure:
    """The failure for an engine stopped at `timed_out` while rendering `audio_s` of audio."""
    if timed_out.phase == START:
        detail = timed_out_detail(timed_out, "starting scsynth", None, patience)
    else:
        # The file's few header bytes are ignored, and the engine renders a little past the
        # request's end, so the account stops at the request's length.
        done_s = min(timed_out.done / OUTPUT_BYTES_PER_S, audio_s)
        progress = f"about {done_s:.1f} of {audio_s:.1f} s of audio"
        detail = timed_out_detail(timed_out, "rendering", progress, patience)
    return RenderFailure(RenderFailureStatus.TIMED_OUT, detail)


class ScsynthInstrument:
    """A SuperCollider engine, its sound sources, and the sounds saved with save-sound.

    `limits` are the render limits at patience 1, and `patience` multiplies them.
    """

    def __init__(
        self,
        config: ScsynthConfig,
        sounds_dir: Path,
        renders_dir: Path,
        scratch: Scratch,
        limits: ScsynthLimits,
        patience: float,
    ) -> None:
        self._config = config
        self._sounds_dir = sounds_dir
        self._renders_dir = renders_dir
        self._scratch = scratch
        self._limits = limits
        self._patience = patience
        self._lock = threading.Lock()
        self._scan: SourceScan | None = None

    @property
    def adapter_id(self) -> Identifier:
        return Identifier("scsynth")

    @property
    def adapter_version(self) -> str:
        return ADAPTER_VERSION

    @property
    def pitches(self) -> PitchSupport:
        return PitchSupport.CONTINUOUS

    @property
    def guide(self) -> str:
        return resources.files(__package__).joinpath("guide.md").read_text(encoding="utf-8")

    def _ref(self, name: str | None) -> SoundRef:
        return SoundRef(self._config.name, name)

    def _scan_sources(self) -> SourceScan:
        """Scan the configured and saved sources, once, on first use."""
        with self._lock:
            if self._scan is None:
                scans = [
                    scan_source(source, directory)
                    for source, directory in sorted(self._config.sources.items())
                ]
                scans.append(scan_saved(self._config, self._sounds_dir))
                self._scan = combine(*scans)
            return self._scan

    def sounds(self) -> SoundListing:
        scan = self._scan_sources()
        entries = [
            SoundEntry(self._ref(None), DEFAULT_DESCRIPTION),
            SoundEntry(self._ref(BUILTIN_SOUND), DEFAULT_DESCRIPTION),
        ]
        entries += [SoundEntry(self._ref(name), SOUND_DESCRIPTION) for name in sorted(scan.sounds)]
        return SoundListing(tuple(entries), scan.problems, scan.notes)

    def resolve(self, ref: SoundRef) -> ResolvedSound | SoundFailure:
        if ref.name is None or ref.name == BUILTIN_SOUND:
            return self._resolved(ref, VOICE_BYTES, VOICE_META)
        scan = self._scan_sources()
        source = ref.name.split("/", 1)[0]
        if source in scan.unavailable:
            problem = scan.source_problems.get(source, "source unavailable")
            return SoundFailure(SoundFailureStatus.LOAD_FAILED, f"sound {ref}: {problem}")
        path = scan.sounds.get(ref.name)
        if path is None:
            detail = f"{self._config.name!r} has no sound {ref.name!r}"
            if problem := scan.name_problems.get(ref.name):
                detail = f"{detail}; {problem}"
            return SoundFailure(SoundFailureStatus.UNKNOWN_SOUND, detail)
        try:
            synthdef = path.read_bytes()
        except (OSError, ValueError) as error:
            return SoundFailure(SoundFailureStatus.LOAD_FAILED, f"sound {ref}: {error}")
        try:
            meta = json.loads(path.with_suffix(META_SUFFIX).read_text(encoding=AUTHORED_ENCODING))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            return SoundFailure(
                SoundFailureStatus.LOAD_FAILED, f"sound {ref}: its .json sidecar: {error}"
            )
        return self._resolved(ref, synthdef, meta)

    def _resolved(
        self, ref: SoundRef, synthdef: bytes, meta: object
    ) -> ResolvedSound | SoundFailure:
        """Check the sound's meta, digest its identity, and build the render payload."""
        try:
            recipe = SoundRecipe(synthdef, Json.of(meta))
        except ValueError as error:
            return SoundFailure(SoundFailureStatus.LOAD_FAILED, f"sound {ref}: {error}")
        mapped = {ExpressionKind(kind) for kind, _ in recipe.expressions}
        return ResolvedSound(
            ref,
            recipe.identity(ADAPTER_VERSION),
            recipe.payload,
            voices=Voices.PER_NOTE,
            expressions=frozenset({ExpressionKind.BEND, *mapped}),
        )

    def render(self, request: RenderRequest) -> RenderFailure | None:
        try:
            recipe = SoundRecipe.from_payload(request.sound.payload)
        except ValueError as error:
            return RenderFailure(RenderFailureStatus.LOAD_FAILED, f"scsynth payload: {error}")
        scsynth = self._config.scsynth
        if scsynth is None:
            return RenderFailure(RenderFailureStatus.LOAD_FAILED, "no scsynth binary is configured")
        if not scsynth.is_file():
            return RenderFailure(
                RenderFailureStatus.LOAD_FAILED, f"scsynth binary {scsynth} is missing"
            )
        score = compile_score(recipe, request.performance, SAMPLE_RATE)
        audio_s = request.performance.samples / SAMPLE_RATE
        self._renders_dir.mkdir(parents=True, exist_ok=True)
        with self._scratch.directory(
            parent=scratch(self._renders_dir), prefix=".scsynth-"
        ) as directory:
            failure = self._run(scsynth, score, Path(directory), audio_s)
            if failure is not None:
                return failure
            with warnings.catch_warnings():
                # libsndfile writes chunks scipy warns it does not know.
                warnings.simplefilter("ignore", wavfile.WavFileWarning)
                try:
                    rate, data = wavfile.read(Path(directory) / "output.wav")
                except (OSError, ValueError, EOFError, struct.error) as error:
                    return RenderFailure(
                        RenderFailureStatus.CRASHED, f"cannot read scsynth output: {error}"
                    )
        if rate != SAMPLE_RATE:
            return RenderFailure(
                RenderFailureStatus.CRASHED, f"scsynth output is at {rate} Hz, not {SAMPLE_RATE}"
            )
        return self._write(request, data)

    def _run(
        self, scsynth: Path, score: bytes, directory: Path, audio_s: float
    ) -> RenderFailure | None:
        """Run one `scsynth -N` subprocess and return why it failed, or None when it finished.

        scsynth runs in `directory` and receives only the relative names `score.osc` and
        `output.wav`, because on Windows it opens its command file with a narrow `fopen`, which
        reads a UTF-8 path in the ANSI code page; a working directory reaches the engine as
        UTF-16, so a non-ASCII renders or temporary directory never passes through that `fopen`.
        `scratch` keeps `directory` within `poser.core.paths.CREATE_PROCESS_CWD_LIMIT` characters
        when it is under the renders directory.

        The engine's stdout and stderr go to files in `directory`, never to pipes: a dense score
        prints enough to fill a pipe nobody drains, which would stall the engine. An engine that
        passes a limit of the watch for `audio_s` seconds of audio is killed and reaped, and so
        is one still running when an exception, such as an interrupt, ends the wait.
        """
        (directory / "score.osc").write_bytes(score)
        output_path = directory / "output.wav"
        # `-D 0` skips loading the account's synthdef folder at startup: the score sends every
        # synthdef, and on an account that never ran SuperCollider the folder is missing and
        # scsynth would report "*** ERROR: open directory failed".
        command = [
            str(scsynth),
            "-D",
            "0",
            "-N",
            "score.osc",
            "_",  # No input file.
            "output.wav",
            str(SAMPLE_RATE),
            "WAV",
            "float",
            "-o",
            str(NUM_CHANNELS),
        ]
        watch = self._limits.watch(audio_s).scaled(self._patience)
        step_bytes = max(1, round(self._limits.step_audio_s * OUTPUT_BYTES_PER_S))
        stdout_path = directory / "stdout.log"
        stderr_path = directory / "stderr.log"
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            try:
                process = subprocess.Popen(
                    command, stdout=stdout, stderr=stderr, cwd=str(directory)
                )
            except OSError as error:
                return RenderFailure(
                    RenderFailureStatus.LOAD_FAILED, f"cannot start scsynth: {error}"
                )
            try:
                timed_out = wait_watched(process, output_path, watch, step_bytes)
                if timed_out is not None:
                    process.kill()
                    process.wait()
                    return timed_out_failure(timed_out, audio_s, self._patience)
            except BaseException:
                process.kill()
                process.wait()
                raise
        messages = (stdout_path.read_bytes() + stderr_path.read_bytes()).decode(errors="replace")
        if process.returncode != 0:
            # What went wrong lands on stdout, as the message scan of a finished render below
            # assumes; the engine's stderr rarely names it.
            detail = f"scsynth exited {process.returncode}: {messages[-STDERR_TAIL:].strip()}"
            return RenderFailure(RenderFailureStatus.CRASHED, detail)
        # scsynth reports command/load errors on stdout and can still exit zero with silence.
        # Unknown control names are ignored by the engine and do not produce these diagnostics.
        failures = ("FAILURE IN SERVER", "*** ERROR", "exception in GraphDef", "ERROR:")
        if any(marker in messages for marker in failures):
            return RenderFailure(RenderFailureStatus.LOAD_FAILED, messages[-STDERR_TAIL:].strip())
        if not output_path.is_file():
            return RenderFailure(RenderFailureStatus.CRASHED, "scsynth wrote no output file")
        return None

    def _write(self, request: RenderRequest, data: np.ndarray) -> RenderFailure | None:
        """Reshape the engine's file to the exact stem and write it as raw audio.

        poser fixes the stem length (`core/audio.py`), so a short file is padded and a long one
        truncated. Non-finite engine output is a crash, never a successful raw-audio write.
        """
        if data.dtype != np.float32:
            return RenderFailure(RenderFailureStatus.CRASHED, "scsynth output is not float32")
        if not np.isfinite(data).all():
            return RenderFailure(RenderFailureStatus.CRASHED, "non-finite audio")
        if data.ndim != 2 or data.shape[1] != NUM_CHANNELS:
            return RenderFailure(
                RenderFailureStatus.CRASHED, f"scsynth output has shape {data.shape}, not (n, 2)"
            )
        audio = np.ascontiguousarray(data.T, dtype=np.float32)
        samples = request.performance.samples
        if audio.shape[1] < samples:
            padding = np.zeros((NUM_CHANNELS, samples - audio.shape[1]), dtype=np.float32)
            audio = np.concatenate([audio, padding], axis=1)
        audio = audio[:, :samples]
        if not np.isfinite(audio).all():
            return RenderFailure(RenderFailureStatus.CRASHED, "non-finite audio")
        write_raw_audio(request.audio_path, audio)
        return None


def create(
    name: Identifier, options: Mapping[str, JsonValue], context: AdapterContext
) -> ScsynthInstrument:
    """The factory for the adapter. Relative option paths resolve against the workspace root,
    saved sounds live under the command's sounds directory, and the workspace's patience
    multiplies the default render limits."""
    config = from_options(name, options, context.root)
    return ScsynthInstrument(
        config,
        context.sounds_dir,
        context.renders_dir,
        context.scratch,
        ScsynthLimits(),
        context.patience,
    )
