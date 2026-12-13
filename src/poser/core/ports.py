"""Ports: the protocols through which the core reaches everything outside it.

Every request and result type here is a frozen dataclass that checks its rules in its constructor,
so a value that crosses a port is checked once, when it is built. Audio crosses as `Audio`,
adapter-owned payloads as `Json`, names as name types, and failure statuses as exact enums, and
every collection is a tuple, so nothing a receiver does to a value can change what another sees.

`Audio`, `Performance`, and `Levels` are imported under `TYPE_CHECKING` and in the constructors
that check for them, so a plugin-free command can import the ports without loading numpy.
"""

import math
import os
from collections.abc import Callable, Collection, Mapping, MutableMapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from poser.core.evidence import PitchTally
from poser.core.graph import Graph, MemberWire
from poser.core.jsonvalue import Json, JsonValue
from poser.core.names import Identifier, NodeName, SongId, Suffix
from poser.core.performance import ExpressionKind, Voices
from poser.core.piano_roll import PianoRoll
from poser.core.reading import (
    Agrees,
    Contradicts,
    Reading,
    ReadingValue,
    Rejected,
    ScoreRequest,
    Unchecked,
)
from poser.core.song import Song, is_number
from poser.core.sounds import SoundEntry, SoundRef
from poser.core.statuses import (
    CORE_RENDER_FAILURES,
    RenderFailureStatus,
    SoundFailureStatus,
    StemStatus,
)
from poser.core.watching import Watch

if TYPE_CHECKING:
    import numpy as np

    from poser.core.audio import Audio
    from poser.core.performance import Performance, PitchSupport
    from poser.core.report import Levels


def _require(
    owner: str, field: str, value: object, kind: type[object] | tuple[type[object], ...]
) -> None:
    if not isinstance(value, kind):
        names = " or ".join(k.__name__ for k in kind) if isinstance(kind, tuple) else kind.__name__
        raise ValueError(f"{owner}.{field} must be a {names}, got {value!r}")


def _text(owner: str, field: str, value: object) -> None:
    if not (isinstance(value, str) and value):
        raise ValueError(f"{owner}.{field} must be non-empty text, got {value!r}")


def _int(owner: str, field: str, value: object) -> None:
    """Check a positive-int field: a whole number of at least one, and a bool never."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{owner}.{field} must be a positive int, got {value!r}")


def _finite(owner: str, field: str, value: object) -> None:
    """Check a finite-number field, so a nan or an infinity cannot pass for a measurement."""
    if not is_number(value):
        raise ValueError(f"{owner}.{field} must be a finite number, got {value!r}")


def _tuple_of[T](owner: str, field: str, value: object, kind: type[T]) -> tuple[T, ...]:
    """Return a sequence as a tuple, raising ValueError unless every item is a `kind`."""
    if not isinstance(value, Sequence) or isinstance(value, str):
        raise ValueError(f"{owner}.{field} must be a sequence, got {value!r}")
    items = tuple(cast("Sequence[object]", value))
    for item in items:
        if not isinstance(item, kind):
            raise ValueError(f"{owner}.{field} must hold only {kind.__name__}, got {item!r}")
    return cast("tuple[T, ...]", items)


@runtime_checkable
class WorkspaceInitializer(Protocol):
    """No-clobber publication with in-process rollback."""

    def leftovers(self, outputs: Mapping[str, bytes]) -> tuple[str, ...]:
        """Return the targets holding exactly their planned bytes and the temp files beside the
        targets, as an interrupted run leaves; raise ConfigError for a target holding anything
        else."""
        ...

    def remove_leftovers(self, outputs: Mapping[str, bytes]) -> tuple[str, ...]:
        """Delete targets holding exactly their planned bytes, and temp files; return them."""
        ...

    def publish(self, outputs: Mapping[str, bytes], *, expected_ignore: bytes | None) -> None:
        """Create every target without overwriting, merging `.gitignore` by compare-and-replace."""
        ...


# Song files


@runtime_checkable
class SongFormat(Protocol):
    """Reads one kind of song file into a Song or a Graph."""

    @property
    def suffixes(self) -> tuple[Suffix, ...]:
        """The file suffixes this format reads, such as `(".yaml", ".yml")`."""
        ...

    def load(self, path: Path) -> Song | Graph:
        """Read the song at `path`, raising SongError for any failure."""
        ...


@runtime_checkable
class RecordWriter(Protocol):
    """Writes a song or a graph as text for an analysis record."""

    @property
    def suffix(self) -> Suffix:
        """The record's song file is `song<suffix>`."""
        ...

    def dump(self, song: Song | Graph) -> str:
        """Return the song or graph as text, raising SongError if it cannot be written.

        Returns the same text on every call and for equal songs or graphs.
        """
        ...


@runtime_checkable
class PianoRollDrawer(Protocol):
    """Draw authored note data to an explicit PNG path, without publication policy."""

    def draw(self, roll: PianoRoll, path: Path) -> None:
        """Write a complete PNG to `path`."""
        ...


# Audio files


class AudioFileError(Exception):
    """A file cannot be read as stem-format audio."""


@runtime_checkable
class AudioFiles(Protocol):
    """Reads and writes audio in the stem format: SAMPLE_RATE, NUM_CHANNELS, 32-bit float."""

    @property
    def suffix(self) -> Suffix:
        """Stems are named `<track><suffix>`."""
        ...

    def read(self, path: Path, frames: int) -> "Audio":
        """Read stem-format audio of `frames` frames.

        Raises AudioFileError when the file is missing, unreadable, at another sample rate or
        channel count, holds a frame count other than `frames`, or holds non-finite samples.
        """
        ...

    def write(self, path: Path, audio: "Audio") -> None:
        """Write audio in the stem format.

        Writes through a temporary file with a unique name in the same directory, then replaces
        `path`, even a read-only file there, so a reader never sees a partial file and two
        writers never share a temporary file. Raises OSError on failure, after removing the
        temporary file when the platform allows.
        """
        ...


@dataclass(frozen=True)
class AudioInfo:
    """What an audio file's header says: its rate, channel count, and exact frame count."""

    sample_rate: int
    channels: int
    frames: int

    def __post_init__(self) -> None:
        for field_name, low in (("sample_rate", 1), ("channels", 1), ("frames", 0)):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(
                    f"AudioInfo.{field_name} must be an integer of at least {low}, got {value!r}"
                )


@dataclass(frozen=True)
class DecodedAudio:
    """An audio file's samples at its own rate: float32 of shape `(channels, frames)` with at
    least one channel and only finite values."""

    samples: "np.ndarray"
    sample_rate: int

    def __post_init__(self) -> None:
        import numpy as np  # Here, so importing the ports loads no numpy.

        samples = self.samples
        if not (
            isinstance(samples, np.ndarray)
            and samples.dtype == np.float32
            and samples.ndim == 2
            and samples.shape[0] >= 1
        ):
            raise ValueError("DecodedAudio.samples must be a float32 array of (channels, frames)")
        if not np.isfinite(samples).all():
            raise ValueError("DecodedAudio.samples must hold only finite values")
        rate = self.sample_rate
        if isinstance(rate, bool) or not isinstance(rate, int) or rate < 1:
            raise ValueError(f"DecodedAudio.sample_rate must be a positive integer, got {rate!r}")


@runtime_checkable
class AudioDecoder(Protocol):
    """Reads one kind of audio file from outside poser, at the file's own rate and channels."""

    @property
    def suffixes(self) -> tuple[Suffix, ...]:
        """The file suffixes this decoder reads, such as `(".wav",)`."""
        ...

    @property
    def definition(self) -> JsonValue:
        """The decoder's name and the versions of the libraries whose arithmetic a clip's audio
        depends on, which every key of a clip digests."""
        ...

    def probe(self, path: Path) -> AudioInfo:
        """Read the file's rate, channel count, and exact frame count, without decoding the
        samples when the format allows. Raises AudioFileError with a reason."""
        ...

    def decode(self, path: Path) -> DecodedAudio:
        """Read the file's samples. Raises AudioFileError with a reason."""
        ...


# General types


UPGRADING_URL = "https://github.com/isnbh0/poser/blob/main/docs/upgrading.md"
"""How to move a studio, and code written against poser, to the current poser."""

PREREQUISITES_URL = "https://github.com/isnbh0/poser/blob/main/docs/setup.md#prerequisites"
"""Which platforms poser runs on, and what each needs."""


class ConfigError(Exception):
    """A workspace config or an adapter's options cannot be used."""


class UnsupportedPlatformError(ConfigError):
    """An adapter needs a facility that has no backend on the running platform.

    The message names the platform, so the composition root passes it on without naming a
    config location: no config change can fix it.
    """


@runtime_checkable
class Scratch(Protocol):
    """Temporary directories whose cleanup never changes the outcome of the work inside them."""

    def directory(
        self, *, parent: Path | None = None, prefix: str = "poser-"
    ) -> AbstractContextManager[Path]:
        """Create a new empty directory and yield its path.

        The directory is created in `parent`, or in the system temp folder when `parent` is None,
        and its name starts with `prefix`. On exit, the directory and everything in it are
        removed. If removal fails with any OSError, the directory stays and one line on standard
        error names it, the error, and that it may be deleted once nothing holds it; the exit
        raises nothing, so the body's own exception, if any, propagates unchanged.
        """
        ...


def default_concurrency() -> int:
    """The default `[render] concurrency`: the machine's CPU count, capped at four.

    The cap bounds how many units render at once, since more units at once than CPUs mostly
    adds waiting. It is not the memory bound it was once described as: idle pooled workers
    cost interpreter memory per plugin-set key even while idle, and `[render] pool = false`
    removes even that.
    """
    return min(os.cpu_count() or 1, 4)


@dataclass(frozen=True)
class AdapterContext:
    """What a factory may know about the workspace it builds an adapter for.

    A factory may keep `scratch` for the adapter's temporary directories; building the adapter
    still creates none. Commands build contexts through `poser.compose.adapter_context`, and a
    `Composition` hands its factories the context with the workspace's `[render] patience`,
    `[render] pool`, and `[render] concurrency`. A command passes `concurrency` on to the
    render use case, which bounds its executor with it, and the workspace's pool factory
    reads it to size the pools it builds; the composition passes no factory when
    `[render] pool` is false.
    """

    root: Path  # The directory holding poser.toml. Relative option paths resolve against it.
    sounds_dir: Path
    renders_dir: Path
    scratch: Scratch = field(compare=False, repr=False)  # A service, not part of the workspace.
    # Multiplies every time limit an adapter sets on its renders; above 1 on a slow machine.
    patience: float = 1.0
    # Whether renders may serve through the run's pooled persistent workers; `[render] pool`,
    # which the composition honours at build: it hands the render use case a pool factory, or
    # none.
    pool: bool = True
    # How many units the render use case may render at once; `[render] concurrency`.
    concurrency: int = field(default_factory=default_concurrency)

    def __post_init__(self) -> None:
        for name in ("root", "sounds_dir", "renders_dir"):
            _require("AdapterContext", name, getattr(self, name), Path)
        _require("AdapterContext", "scratch", self.scratch, Scratch)
        patience = self.patience
        if (
            isinstance(patience, bool)
            or not isinstance(patience, (int, float))
            or not math.isfinite(patience)
            or patience <= 0
        ):
            raise ValueError(
                f"AdapterContext.patience must be a finite number above zero, got {patience!r}"
            )
        object.__setattr__(self, "patience", float(patience))
        if not isinstance(self.pool, bool):
            raise ValueError(f"AdapterContext.pool must be a boolean, got {self.pool!r}")
        concurrency = self.concurrency
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
            raise ValueError(
                f"AdapterContext.concurrency must be a whole number of at least one, "
                f"got {concurrency!r}"
            )


@runtime_checkable
class WorkerReport(Protocol):
    """Reports a worker's progress: the phase it is in, and how much of that phase is done."""

    def __call__(self, phase: str, done: int = 0, total: int | None = None) -> None: ...


type WorkerTarget = Callable[[JsonValue, WorkerReport], JsonValue]
"""A function a child process runs for one job: the job's data in, its JSON result out.

The function must live at a module's top level, so a child can import it by name; it reports
its progress through the report it is given, which the watching policy applies.
"""


@runtime_checkable
class WorkerPool(Protocol):
    """A run's persistent plugin workers, owned by the song session that renders.

    A render submits its job through the pool instead of a fresh process, so interpreter
    startup, imports, and a plugin's load are paid once per worker instead of once per job.
    The pool serves one plugin-set key through workers it grows up to its width -- the key's
    first job starts one, and a job that would wait starts another -- and a job at the width
    waits for one. It holds the fresh one-shot path's contract: the
    job's watch bounds every wait, a worker that stops progressing is stopped, and a worker
    that dies mid-job is replaced while its job re-runs once through the fresh path. The pool
    is the song session's to close, and nothing it starts outlives the session. A None pool
    renders through the fresh one-shot path, as does an adapter that keeps no persistent
    workers, such as one whose engine already amortizes its own process.
    """

    def run(self, target: WorkerTarget, key: str, job: JsonValue, watch: Watch | None) -> JsonValue:
        """Run one job on a worker serving `key`, and return its JSON result.

        `target` is importable by a child process and `watch` is the job's watching policy,
        exactly as the fresh path's `run_isolated` takes them; `key` names the plugin set the
        job renders for, without the preset state, so one worker serves every preset of one
        plugin.
        """
        ...

    def close(self) -> None:
        """Terminate every worker the pool started. Idempotent; the song session's exit calls
        it."""
        ...


@runtime_checkable
class Guided(Protocol):
    """An adapter that adds text to the workspace guide."""

    @property
    def guide(self) -> str:
        """Markdown starting with a `## ` heading. Reads package data only; never fails."""
        ...


@runtime_checkable
class AdviceProvider(Protocol):
    """An adapter that adds optional creative or workflow coaching to the workspace guide.

    Advice is separate from `Guided.guide`, the required reference, and appears only when
    `[guidance] advice` is enabled.
    """

    @property
    def advice(self) -> str:
        """Markdown starting with `## `. Reads package data only; never loads plugins."""
        ...


# Instruments


@dataclass(frozen=True)
class ResolvedSound:
    """A sound an instrument found, ready to render.

    `identity` is all the core knows of the sound: `sound_key` digests it with the adapter's id
    and version into every render key, so it must cover everything that changes the audio the
    instrument renders for the same request, such as preset bytes and parameters.

    `voices` declares how the sound plays overlapping notes of one pitch: the render plan
    truncates the earlier note on a `per_pitch` sound and passes overlaps through on a
    `per_note` one. `expressions` declares the note expressions the sound honors.
    """

    ref: SoundRef
    identity: str  # A recipe: equal when the render inputs are equal. Samples may still differ.
    payload: Json  # The instrument's own data for rendering. The core never reads it.
    voices: Voices = Voices.PER_PITCH
    expressions: frozenset[ExpressionKind] = frozenset()

    def __post_init__(self) -> None:
        _require("ResolvedSound", "ref", self.ref, SoundRef)
        _text("ResolvedSound", "identity", self.identity)
        _require("ResolvedSound", "payload", self.payload, Json)
        _require("ResolvedSound", "voices", self.voices, Voices)
        _require("ResolvedSound", "expressions", self.expressions, frozenset)
        for kind in self.expressions:
            _require("ResolvedSound", "expressions", kind, ExpressionKind)


@dataclass(frozen=True)
class SoundFailure:
    """Why an instrument could not resolve a sound."""

    status: SoundFailureStatus
    detail: str

    def __post_init__(self) -> None:
        _require("SoundFailure", "status", self.status, SoundFailureStatus)
        _text("SoundFailure", "detail", self.detail)


@dataclass(frozen=True)
class SoundListing:
    """The sounds an instrument offers."""

    entries: tuple[SoundEntry, ...]  # Sounds a song can name, the default sound first.
    problems: tuple[str, ...]  # Files or sources that could not be listed.
    # Files the sounds' sources hold that poser cannot read.
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        entries = _tuple_of("SoundListing", "entries", self.entries, SoundEntry)
        object.__setattr__(self, "entries", entries)
        problems = _tuple_of("SoundListing", "problems", self.problems, str)
        object.__setattr__(self, "problems", problems)
        notes = _tuple_of("SoundListing", "notes", self.notes, str)
        object.__setattr__(self, "notes", notes)


@dataclass(frozen=True)
class RenderRequest:
    """One render: a sound, what to play on it, and where to write the result."""

    sound: ResolvedSound  # From this instrument's own `resolve`.
    performance: "Performance"
    audio_path: Path  # Where to write the result with write_raw_audio.
    attempt: int = 1  # Which render of this performance in one run, counting from 1.
    # The run's pooled workers, passed per render call; None renders through the fresh path.
    workers: WorkerPool | None = None

    def __post_init__(self) -> None:
        from poser.core.performance import Performance

        _require("RenderRequest", "sound", self.sound, ResolvedSound)
        _require("RenderRequest", "performance", self.performance, Performance)
        _require("RenderRequest", "audio_path", self.audio_path, Path)
        _int("RenderRequest", "attempt", self.attempt)
        if self.workers is not None:
            _require("RenderRequest", "workers", self.workers, WorkerPool)


@dataclass(frozen=True)
class RenderFailure:
    """Why an instrument or an effect could not render, in a status an adapter may report."""

    status: RenderFailureStatus
    detail: str

    def __post_init__(self) -> None:
        _require("RenderFailure", "status", self.status, RenderFailureStatus)
        if self.status in CORE_RENDER_FAILURES:
            raise ValueError(f"RenderFailure.status {self.status} is decided by the core alone")
        _text("RenderFailure", "detail", self.detail)


@runtime_checkable
class Instrument(Protocol):
    """Something that resolves sound names and renders performances on them.

    The contract every instrument meets:

    - `sounds()` and `resolve()` load no plugin code and run in the parent process.
    - `resolve(ref)` receives only refs whose `instrument` is this instrument's configured name;
      `ref.name is None` means the default sound. While the instrument's sources are unchanged,
      `resolve` of a listed entry never returns UNKNOWN_SOUND, though it may return LOAD_FAILED
      when the sound's data cannot be read.
    - An instrument may read its sources once and keep what it read for its lifetime, except that
      a successful `SoundCapture.store` makes its sound listed and resolvable on the same instance.
    - `identity` is a recipe identity: equal when the render inputs are equal, without promising
      identical samples. It covers every input the adapter controls and can read cheaply.
    - `adapter_version` rises whenever the adapter's own code renders one identity differently.
    - An instrument declaring `pitches` as anything but `PitchSupport.CONTINUOUS` receives only
      performances whose pitches are all whole: the core's render plan builds every track's
      performance through `perform_for` and fails a track it cannot play as
      `unsupported_pitch`. `Performance` is public, so code outside the render path could still
      build a fractional one.
    - The `voices` of a sound `resolve` returns says how it plays overlapping notes of one pitch:
      on `per_pitch`, the plan truncates the earlier note and reports it, so the instrument never
      sees the overlap; on `per_note`, it receives both notes, each with its own voice.
    - The `expressions` of a sound `resolve` returns are the only kinds of `Expression` event its
      performances hold: the plan fails a track whose notes use another kind as
      `unsupported_expression`, so the instrument never sees one.
    - `render` returns in bounded time, whatever the plugin or engine does. The instrument sets
      its own limits, multiplied by the `AdapterContext.patience` its factory received, and stops
      a render that passes them. `poser.core.watching` is the supported way to meet this: a
      `Watch` holds the limits, and a `Watcher` applies them to the progress the render reports.
    """

    @property
    def adapter_id(self) -> Identifier:
        """The adapter's name, such as `pedalboard`."""
        ...

    @property
    def adapter_version(self) -> str:
        """Non-empty; raised when the output for one identity changes."""
        ...

    @property
    def pitches(self) -> "PitchSupport":
        """Which pitches the instrument plays. Declaring it reads nothing and starts nothing."""
        ...

    def sounds(self) -> SoundListing:
        """List the sounds a song can name on this instrument, the default sound first."""
        ...

    def resolve(self, ref: SoundRef) -> ResolvedSound | SoundFailure:
        """Find the sound `ref` names, or say why it cannot be used.

        Resolution reads configuration and files only: it loads no plugin and starts no process,
        so the core resolves every node before it renders any.
        """
        ...

    def render(self, request: RenderRequest) -> RenderFailure | None:
        """Render the performance on the sound, or return why it could not.

        Writes exactly `(NUM_CHANNELS, request.performance.samples)` float32 frames to
        `request.audio_path` with `write_raw_audio` and returns None, or returns a RenderFailure
        and may leave the file absent. Returns only after every writer of `audio_path` has
        finished. Never raises for plugin failures; anything it raises is a poser bug.
        LOAD_FAILED means a plugin or state that does not load, CRASHED a worker that died, and
        TIMED_OUT a render the instrument stopped under its own limits, which scale with
        `AdapterContext.patience`.

        A `NoteOn` with no later `NoteOff` sounds to the end of the render. A `NoteOff` names
        only its voice, so keep a voice-to-note map for the whole performance.

        The core renders a performance again when its first note comes out silent, with a higher
        `request.attempt`. An instrument may take more care on a later attempt, such as waiting
        longer for a plugin to finish loading before it plays.
        """
        ...


# Effects


@dataclass(frozen=True)
class ResolvedEffect:
    """An effect recipe an adapter resolved, ready to render.

    `identity` is all the core knows of the recipe: `sound_key` digests it with the adapter's id
    and version into every render key, so it must cover everything that changes the audio the
    recipe renders for the same request, such as plugin state and parameters.
    """

    recipe: str  # The configured recipe name the adapter resolved.
    identity: str  # A recipe: equal when the render inputs are equal. Samples may still differ.
    payload: Json  # The adapter's own data for rendering. The core never reads it.

    def __post_init__(self) -> None:
        _text("ResolvedEffect", "recipe", self.recipe)
        _text("ResolvedEffect", "identity", self.identity)
        _require("ResolvedEffect", "payload", self.payload, Json)


@dataclass(frozen=True)
class EffectRenderRequest:
    """One effect render: the summed upstream audio, the one control wire's stem when the node is
    fed one, the resolved recipe, and where to write."""

    audio: "Audio"
    recipe: ResolvedEffect  # From this adapter's own `resolve`.
    audio_path: Path  # Where to write the result with write_raw_audio.
    control: "Audio | None" = None  # The control wire's stem; frames match `audio` or it is None.
    # The run's pooled workers, passed per render call; None renders through the fresh path.
    workers: WorkerPool | None = None

    def __post_init__(self) -> None:
        from poser.core.audio import Audio

        _require("EffectRenderRequest", "audio", self.audio, Audio)
        _require("EffectRenderRequest", "recipe", self.recipe, ResolvedEffect)
        _require("EffectRenderRequest", "audio_path", self.audio_path, Path)
        if self.control is not None:
            _require("EffectRenderRequest", "control", self.control, Audio)
            if self.control.frames != self.audio.frames:
                raise ValueError(
                    f"EffectRenderRequest.control must hold the audio's {self.audio.frames} "
                    f"frames, got {self.control.frames}"
                )
        if self.workers is not None:
            _require("EffectRenderRequest", "workers", self.workers, WorkerPool)


@runtime_checkable
class Effect(Protocol):
    """Something that resolves one configured effect recipe and renders audio through it.

    The contract every effect meets:

    - `resolve()` loads no plugin code and runs in the parent process.
    - `resolve(recipe)` receives only the name this effect is configured under; the effect holds
      one recipe, so its identity is fixed at build time and `resolve` never fails for a
      configured one.
    - `render` receives `request.control` only when the rendered node was fed a control wire. An
      effect whose recipe cannot use a control edge returns a LOAD_FAILED failure whose detail
      names the recipe and the missing control input; whether a recipe takes one is a render-time
      fact, since build time loads no plugin and promises no plugin surface.
    - `identity` is a recipe identity: equal when the render inputs are equal, without promising
      identical samples. It covers every input the adapter controls and can read cheaply.
    - `adapter_version` rises whenever the adapter's own code renders one identity differently.
    - `render` returns in bounded time, whatever the plugin does. The effect sets its own limits,
      multiplied by the `AdapterContext.patience` its factory received, and stops a render that
      passes them. `poser.core.watching` is the supported way to meet this.
    """

    @property
    def adapter_id(self) -> Identifier:
        """The adapter's name, such as `pedalboard`."""
        ...

    @property
    def adapter_version(self) -> str:
        """Non-empty; raised when the output for one identity changes."""
        ...

    def resolve(self, recipe: str) -> ResolvedEffect | SoundFailure:
        """Return the recipe ready to render, or say why it cannot be used.

        Resolution reads configuration and files only: it loads no plugin and starts no process,
        so the core resolves every node before it renders any.
        """
        ...

    def render(self, request: EffectRenderRequest) -> RenderFailure | None:
        """Render the audio through the recipe, or return why it could not.

        Writes exactly as many frames as `request.audio` carries, at `SAMPLE_RATE` and
        `NUM_CHANNELS`, to `request.audio_path` with `write_raw_audio` and returns None, or
        returns a RenderFailure and may leave the file absent. A control edge the recipe cannot
        use is a LOAD_FAILED failure naming the recipe and the missing control input. Returns
        only after every writer of `audio_path` has finished. Never raises for plugin failures;
        anything it raises is a poser bug. LOAD_FAILED means a plugin or recipe that does not
        load, CRASHED a worker that died, and TIMED_OUT a render the effect stopped under its own
        limits, which scale with `AdapterContext.patience`.
        """
        ...


# Cycle groups


@dataclass(frozen=True)
class EffectMember:
    """An effect member of a cycle group: its resolved recipe, together with the audio and control
    the group is fed from outside itself."""

    name: NodeName
    recipe: ResolvedEffect
    audio: "Audio"  # The member's summed external audio, whole horizon; silence when it has none.
    control: "Audio | None" = None  # The member's one external control stem, or None.

    def __post_init__(self) -> None:
        from poser.core.audio import Audio

        _require("EffectMember", "name", self.name, NodeName)
        _require("EffectMember", "recipe", self.recipe, ResolvedEffect)
        _require("EffectMember", "audio", self.audio, Audio)
        if self.control is not None:
            _require("EffectMember", "control", self.control, Audio)


@dataclass(frozen=True)
class DelayMember:
    """A delay member of a cycle group: its declared samples, together with the audio and control
    the group is fed from outside itself."""

    name: NodeName
    delay_samples: int
    audio: "Audio"  # The member's summed external audio, whole horizon; silence when it has none.
    control: "Audio | None" = None  # The member's one external control stem, or None.

    def __post_init__(self) -> None:
        from poser.core.audio import Audio

        _require("DelayMember", "name", self.name, NodeName)
        _int("DelayMember", "delay_samples", self.delay_samples)
        _require("DelayMember", "audio", self.audio, Audio)
        if self.control is not None:
            _require("DelayMember", "control", self.control, Audio)


@dataclass(frozen=True)
class GroupRenderRequest:
    """One cycle group's render: its members, the wires between them, and each output's path.

    The adapter runs the block pass (C22) inside one worker job: it loads every recipe once,
    steps `frames` through fixed `BUFFER_SIZE` blocks in the instantaneous graph's order, keeps
    the feedback buffers in the job, and writes each member's whole output.

    Wires inside a cycle carry a scalar gain. A gain lane on such a wire would need the block
    pass to read an envelope per block; the graph rejects one until a later phase adds that.
    """

    frames: int  # Every member's input, control, and output hold exactly this many frames.
    members: tuple[EffectMember | DelayMember, ...]
    wires: tuple[MemberWire, ...]  # Wires whose ends are both members; nothing else.
    outputs: tuple[tuple[NodeName, Path], ...]  # One output path per member.
    # The run's pooled workers, passed per render call; None renders through the fresh path.
    workers: WorkerPool | None = None

    def __post_init__(self) -> None:
        _int("GroupRenderRequest", "frames", self.frames)
        if not isinstance(self.members, Sequence) or isinstance(self.members, str):
            raise ValueError(f"GroupRenderRequest.members must be a sequence, got {self.members!r}")
        members: list[EffectMember | DelayMember] = []
        for member in cast("Sequence[object]", self.members):
            if not isinstance(member, EffectMember | DelayMember):
                raise ValueError(
                    "GroupRenderRequest.members must hold only EffectMember or DelayMember, "
                    f"got {member!r}"
                )
            members.append(member)
        object.__setattr__(self, "members", tuple(members))
        if not members:
            raise ValueError("GroupRenderRequest.members must hold at least one member")
        names = [member.name for member in members]
        if len(set(names)) != len(names):
            raise ValueError(f"GroupRenderRequest.members repeats a name: {names}")
        for member in members:
            if member.audio.frames != self.frames or (
                member.control is not None and member.control.frames != self.frames
            ):
                raise ValueError(
                    f"group member {member.name!r}'s audio must hold the request's "
                    f"{self.frames} frames"
                )
        wires = _tuple_of("GroupRenderRequest", "wires", self.wires, MemberWire)
        for wire in wires:
            for end in (wire.from_name, wire.to_name):
                if end not in names:
                    raise ValueError(
                        f"GroupRenderRequest.wires names {end!r}, which is no member's name"
                    )
        object.__setattr__(self, "wires", wires)
        outputs = _tuple_of("GroupRenderRequest", "outputs", self.outputs, tuple)
        for output in outputs:
            name, path = output
            if not isinstance(name, NodeName) or not isinstance(path, Path):
                raise ValueError(
                    f"GroupRenderRequest.outputs must pair NodeNames with Paths, got {output!r}"
                )
        if {name for name, _ in outputs} != set(names):
            raise ValueError("GroupRenderRequest.outputs must hold exactly one path per member")
        object.__setattr__(self, "outputs", outputs)
        if self.workers is not None:
            _require("GroupRenderRequest", "workers", self.workers, WorkerPool)


@runtime_checkable
class GroupEffect(Protocol):
    """An effect adapter that renders a cycle group as one block pass.

    The contract a group renderer meets, beyond `Effect`'s:

    - `render_group` runs in the parent process but loads plugin code only inside its one worker
      job, exactly as `render` does.
    - It loads every member's recipe once, steps `request.frames` through fixed `BUFFER_SIZE`
      blocks in the instantaneous graph's order, lets a wire out of a delay member read the
      previous block's output, and keeps the feedback buffers in the job, never in the store.
    - It writes exactly `request.frames` float32 frames at `SAMPLE_RATE` and `NUM_CHANNELS` to
      every member's output path with `write_raw_audio`, or returns a RenderFailure naming the
      member that could not load, and may leave the files absent.
    - `render_group` returns in bounded time, under the adapter's own limits as `render` does,
      and `poser.core.watching` is the supported way to meet this.
    """

    @property
    def adapter_id(self) -> Identifier:
        """The adapter's name, such as `pedalboard`."""
        ...

    def render_group(self, request: GroupRenderRequest) -> RenderFailure | None:
        """Render the whole cycle group, or return why it could not.

        TIMED_OUT means a render the adapter stopped under its own limits, which scale with
        `AdapterContext.patience`.
        """
        ...


# Sound capture


@dataclass(frozen=True)
class CaptureRequest:
    """What the owner starts from when shaping a new sound, and what to preview it with."""

    name: Identifier  # The new sound's name, already accepted by check_name.
    start: ResolvedSound | None  # The sound to open on, from this instrument; None for default.
    preview: "Performance"  # Played on the captured sound to make the preview.
    preview_path: Path  # Where to write the preview with write_raw_audio.

    def __post_init__(self) -> None:
        from poser.core.performance import Performance

        _require("CaptureRequest", "name", self.name, Identifier)
        if self.start is not None:
            _require("CaptureRequest", "start", self.start, ResolvedSound)
        _require("CaptureRequest", "preview", self.preview, Performance)
        _require("CaptureRequest", "preview_path", self.preview_path, Path)


@dataclass(frozen=True)
class Captured:
    """A sound the owner shaped, not yet saved."""

    payload: Json  # The instrument's own data for `store`. The core never reads it.

    def __post_init__(self) -> None:
        _require("Captured", "payload", self.payload, Json)


@dataclass(frozen=True)
class CaptureFailure:
    """Why a capture produced no sound."""

    detail: str

    def __post_init__(self) -> None:
        _text("CaptureFailure", "detail", self.detail)


@runtime_checkable
class SoundCapture(Protocol):
    """An optional capability of an instrument: letting the owner shape and save a sound."""

    def check_name(self, name: Identifier, *, replace: bool) -> str | None:
        """Return a problem with saving a sound under `name`, or None.

        Runs before any window opens.
        """
        ...

    def capture(self, request: CaptureRequest) -> Captured | CaptureFailure:
        """Let the owner shape a sound, then render `request.preview` from it.

        Blocks until the owner is done, with no time limit, and returns only after every writer
        of `request.preview_path` has finished. Never raises for plugin failures.
        """
        ...

    def store(
        self, name: Identifier, description: str, captured: Captured, *, replace: bool
    ) -> SoundRef | str:
        """Save the sound so that `resolve` on this instance finds it as the returned ref, or
        return a problem.

        Returning the ref is the commit: the sound is saved from then on. Repeats check_name
        atomically with the save, so of two saves racing for one name, or for names that clash,
        one is saved and the other gets a problem. Raises OSError when writing fails, leaving no
        partial sound.
        """
        ...


# Analysis


@dataclass(frozen=True)
class MixInput:
    """One stem going into the mix, and the gain to apply to it."""

    track: NodeName  # The stem's node; a leaf, so its name may hold dots.
    audio: "Audio"
    gain_db: float  # Finite.

    def __post_init__(self) -> None:
        from poser.core.audio import Audio

        _require("MixInput", "track", self.track, NodeName)
        _require("MixInput", "audio", self.audio, Audio)
        if not is_number(self.gain_db):
            raise ValueError(f"MixInput.gain_db must be a finite number, got {self.gain_db!r}")


@runtime_checkable
class Mixer(Protocol):
    """Mixes stems into one audio."""

    @property
    def definition(self) -> JsonValue:
        """The mixer's part of the analysis definition every record key digests: its fixed
        name and the versions of the libraries whose arithmetic a record keeps."""
        ...

    def mix(self, stems: Sequence[MixInput], frames: int) -> "Audio":
        """Return the mix of the stems.

        Every stem has `frames` frames, and so does the result. A mix that overflows to a
        non-finite value cannot be an Audio, so the mixer raises ValueError and analysis stops.
        """
        ...


@runtime_checkable
class Measurer(Protocol):
    """Measures loudness, true peak, and band levels."""

    @property
    def definition(self) -> JsonValue:
        """The measurer's part of the analysis definition every record key digests: its fixed
        name and the versions of the libraries whose numbers a record keeps."""
        ...

    def measure(
        self, samples: "np.ndarray", sample_rate: int, spans: Sequence[tuple[int, int]]
    ) -> "Levels":
        """Return the samples' levels, and the true peak and loudness of each span.

        `samples` is a finite float32 array shaped `(channels, frames)`, with one or two
        channels and at least one frame, at `sample_rate`. Each span is a `(start, end)` pair of
        sample indices with `0 <= start < end <= frames`, and `Levels.spans` holds one entry per
        span, in order. A measurement that needs more audio, such as integrated loudness below
        the 400 ms gating block, reports None."""
        ...


@runtime_checkable
class Visualizer(Protocol):
    """Draws an image of audio."""

    @property
    def suffix(self) -> Suffix:
        """The image file's suffix, such as `.png`."""
        ...

    @property
    def definition(self) -> JsonValue:
        """The visualizer's part of the analysis definition every record key digests: its
        fixed name and the versions of the libraries whose images a record keeps."""
        ...

    def draw(self, audio: "Audio", path: Path, title: str) -> None:
        """Write an image of the audio to `path`, whose parent exists. Precondition: `audio` holds
        at least one frame, as every stem and mix does."""
        ...


# Framework readings


@runtime_checkable
class Framework(Protocol):
    """A lens over a song's score: reads every span of the song as known, ambiguous, or
    unknowable."""

    @property
    def name(self) -> Identifier:
        """The key under `frameworks` in a reading."""
        ...

    @property
    def guide(self) -> str:
        """A `## ` block for POSER.md describing the reading; reads only package data."""
        ...

    def read(self, request: ScoreRequest) -> Reading[ReadingValue]:
        """Return a Reading whose `end` equals `request.end`, for every request, including one
        that selects no tracks.

        Decides from the request alone, writes nothing, and starts nothing. "I cannot tell" is an
        Unknowable span, never an exception.
        """
        ...


@runtime_checkable
class Vocabulary(Protocol):
    """Translates the labels of the regions layer named `name` into values the vocabulary owns."""

    @property
    def name(self) -> Identifier:
        """The layer this vocabulary reads; a lowercase layer name."""
        ...

    @property
    def guide(self) -> str:
        """A `## ` block for POSER.md describing the labels it reads, from package data only."""
        ...

    def parse(self, text: str) -> ReadingValue | Rejected:
        """Return the value a label names, or Rejected with a one-line reason.

        Reads only its argument, writes nothing, and starts nothing.
        """
        ...


@runtime_checkable
class Claim(Protocol):
    """A vocabulary's value that says something the notes can contradict.

    A value that is not a Claim is never checked.
    """

    def check(self, tally: PitchTally) -> Agrees | Contradicts | Unchecked:
        """Compare the label with `tally`, what sounds in its region's span, where something does.

        Reads only its argument, writes nothing, and starts nothing.
        """
        ...


# Verified delivery publication


@runtime_checkable
class StagedDelivery(Protocol):
    """A complete private stage, cleaned on context exit unless published."""

    def publish(self) -> None:
        """Atomically publish with no-clobber semantics, or raise OSError."""
        ...


@runtime_checkable
class DeliveryWriter(Protocol):
    """Stage immutable bytes without exposing a partial destination."""

    def stage(
        self, destination: Path, files: Mapping[Path, bytes]
    ) -> AbstractContextManager[StagedDelivery]: ...


@runtime_checkable
class FileWriter(Protocol):
    """Publish one file whole, so a reader of its path finds the old file or the complete new
    one, never part of one."""

    def write(
        self,
        path: Path,
        fill: Callable[[Path], object],
        *,
        replace: bool,
        suffix: str = ".tmp",
        leftover: Callable[[Path, OSError], object] | None = None,
    ) -> None:
        """Publish at `path` the file `fill` writes into a fresh, empty temporary file in `path`'s
        directory, whose name ends in `suffix`. An exception from `fill` propagates, and nothing
        is published.

        With `replace`, a file at `path` is replaced, even a read-only one, and keeps its
        permission bits; a symbolic link at `path` is kept and the file it leads to replaced.
        Without `replace`, FileExistsError is raised when anything, a link included, is at
        `path`. A new file gets the umask-based permission bits.

        Failing to remove the temporary file never changes the outcome: `leftover`, when given,
        receives its path and the error. Without `leftover`, that failure is raised after the
        file is published, or added as a note to the exception of a failed write.
        """
        ...

    def remove(self, path: Path) -> None:
        """Delete the file at `path`, even one marked read-only. Raises FileNotFoundError when
        nothing is there, and PermissionError when the platform keeps refusing."""
        ...


@runtime_checkable
class SongTextEditor(Protocol):
    """Edit a YAML song's text so that what the author wrote besides the data, such as comments
    and key order, survives."""

    def load(self, text: str) -> MutableMapping[str, object]:
        """Return the song mapping the text holds, editable in place. Raises ValueError when the
        text is not YAML, holds a duplicate key, or is not a mapping."""
        ...

    def dump(self, data: MutableMapping[str, object]) -> str:
        """Return the text of a mapping `load` returned, with its comments and key order."""
        ...

    def plain(self, text: str) -> object:
        """Return the text's data as plain mappings, lists, and scalars, as the song loader
        reads it. Raises ValueError for text that is not YAML."""
        ...


# The render store


class SongBusyError(Exception):
    """Another render-song or analyze-song is running on the same song."""


@dataclass(frozen=True)
class StemMeta:
    """What a render measured of one stem it kept: its status and its peak."""

    status: StemStatus
    peak_dbfs: float

    def __post_init__(self) -> None:
        _require("StemMeta", "status", self.status, StemStatus)
        if not is_number(self.peak_dbfs):
            raise ValueError(f"StemMeta.peak_dbfs must be a finite number, got {self.peak_dbfs!r}")


@runtime_checkable
class StoredUnit(Protocol):
    """A published render unit: one stem per node of the unit, in the unit's node order."""

    def stem_path(self, index: int) -> Path:
        """The stem of the unit's node at `index`."""
        ...

    def stems(self) -> tuple[StemMeta, ...]:
        """What the render measured of each stem, in the unit's node order."""
        ...


@runtime_checkable
class UnitDraft(Protocol):
    """A unit being written, invisible to `find` until it publishes."""

    def stem_path(self, index: int) -> Path:
        """Where the stem of the unit's node at `index` goes. Parent exists on return. Raises
        ValueError when the stem's path, in the draft or as published, would pass the system's
        path limit."""
        ...

    def describe(self, index: int, status: StemStatus, peak_dbfs: float) -> None:
        """Record what the render measured of the stem at `index`."""
        ...

    def time(self, seconds: float, audio_seconds: float) -> None:
        """Record how long the unit's render took and how long its audio lasts, kept in the
        published unit's metadata. Raises ValueError when either is not a finite number of
        seconds."""
        ...


@runtime_checkable
class RecordDraft(Protocol):
    """An analysis record being written, invisible until it publishes."""

    def path(self, relative: str) -> Path:
        """Where the record's file at the relative path `relative` goes, inside the draft. `/`
        separates on every platform, and `\\` on Windows. Parent exists on return. Raises
        ValueError for a path that leaves the record, or one that, in the draft or as published,
        would pass the system's path limit."""
        ...

    def relative(self, path: Path) -> str:
        """The POSIX path of a file in the draft, from the record's root."""
        ...


@runtime_checkable
class SongStore(Protocol):
    """Everything kept for one song between and during runs.

    Rendered units are kept by key, so a unit that exists is current: a changed input is a
    different key. Units and records appear only complete, each by one rename, and node names
    never appear in a path.
    """

    def lock(self) -> AbstractContextManager[None]:
        """Held for a whole render or analysis. Raises SongBusyError at once if another run
        holds it. Released when the process dies."""
        ...

    def sweep(self, plan_keys: Collection[str] | None = None) -> None:
        """Delete the drafts an interrupted run left, and published units neither a keyed
        record nor `plan_keys` reference. The caller holds the lock."""
        ...

    def find(self, key: str) -> StoredUnit | None:
        """The published unit with this key, or None."""
        ...

    def write_unit(self, key: str) -> AbstractContextManager[UnitDraft]:
        """Write a unit, publishing it under `key` when the context exits cleanly and deleting
        it when the context raises. Every index from 0 up must be described. Bytes under a key
        never change: an existing unit is kept when its stems are byte-identical and refused
        otherwise."""
        ...

    def remove_unit(self, key: str) -> None:
        """Delete the published unit with this key, if there is one. The store upholds the
        liveness law itself: it raises ValueError naming the key when a keyed record pins it,
        or when a keyed record's report cannot be read, so no caller can dangle a record's
        stems."""
        ...

    def write_record(
        self, song_text: str, suffix: Suffix, *, record_key: str, latest: bool
    ) -> AbstractContextManager[RecordDraft]:
        """Write the record addressed by `record_key`, holding the song text as `song<suffix>`,
        publishing it when the context exits cleanly and leaving it as a swept draft when the
        context raises. With `latest`, the record publishes at its key address and becomes the
        latest record; without, it stays a draft and no key address is written. A latest record,
        when there is one, is the current record and is complete."""
        ...

    def record_path(self, record_key: str) -> Path:
        """The directory of the published record with this key."""
        ...

    def record_keys(self) -> tuple[str, ...]:
        """The published keyed records' keys, sorted. Drafts are none of them."""
        ...

    def latest_key(self) -> str | None:
        """The key of the record `latest` links to, or None when there is none.

        The store reads its own link, so no caller parses one: on Windows a junction holds an
        absolute path, which a link's target string alone does not name.
        """
        ...

    def point_latest(self, record_key: str) -> None:
        """Make `latest` link to the published record with this key, and make that record the
        newest, as `newest_record_key` and `prune_records` order records. The caller holds the
        lock."""
        ...

    def clear_latest(self) -> None:
        """Leave no latest record. Records themselves are kept."""
        ...

    def newest_record_key(self) -> str | None:
        """The key of the most recent keyed record -- the last one published or pointed at by
        `point_latest` -- ordered as `prune_records` orders them (directory mtime, ties broken
        by key), or None when the song holds none."""
        ...

    def prune_records(self, keep: int, protected: str | None = None) -> list[str]:
        """Delete all but the newest `keep` keyed records, oldest first, and return their keys.

        Records are ordered by their directory's mtime, ties broken by key. `protected` names
        a key that survives even when oldest, normally the current `latest` target, and is not
        counted in `keep`; drafts and legacy `history/` are never touched, and a pruned
        record's stems are the next store-changing walk's collection. Raises ValueError for a
        `keep` below one. The caller holds the lock.
        """
        ...


@runtime_checkable
class RenderStore(Protocol):
    """Where songs' results and saved sounds' previews are kept."""

    @property
    def stem_suffix(self) -> Suffix:
        """Given when the store is built; AudioFiles.suffix."""
        ...

    def song(self, song_id: SongId) -> SongStore:
        """The store for one song. No two song ids' stores share a file. Raises ValueError,
        before writing anything, for an id the store keeps for itself, one whose store would
        overlap another song's, or one whose results would pass the system's path limit."""
        ...

    def preview_path(self, instrument: Identifier, name: Identifier) -> Path:
        """Where a saved sound's preview goes. Parent exists on return. Raises ValueError,
        before creating anything, when the path would pass the system's path limit."""
        ...

    def protected_roots(self) -> tuple[Path, ...]:
        """The resolved roots that hold every store write and cleanup.

        The promise covers this store's lifetime, including previews and analysis. The method may
        inspect files; construction must not.
        """
        ...
