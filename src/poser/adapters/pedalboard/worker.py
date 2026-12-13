"""The Pedalboard worker: the functions `run_isolated` calls in a child process.

This is the only module under `poser.adapters` that imports `pedalboard` plugin code or `mido`.
It imports `pedalboard` inside the functions, so a parent that imports this module to name a
target loads no plugin code. Every performance renders through `render_fresh`, on a plugin it has
just loaded. Each target reports its progress as it goes, in the phases
`poser.adapters.pedalboard.config.job_watch` declares for its kind of job.
"""

import sys
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, cast

import mido
import numpy as np

from poser.adapters.isolation import MalformedJobError, job_fields, optional_str
from poser.adapters.pedalboard.config import (
    INITIALIZATION_TIMEOUT_S,
    LOAD,
    MAX_CALL_SAMPLES,
    PROCESS,
    RENDER,
    RENDER_CHUNK_SAMPLES,
    WRITE,
    render_chunks,
)
from poser.adapters.pedalboard.plugin_files import windows_binary
from poser.adapters.pedalboard.state import decode_state, encode_state
from poser.adapters.windows_host import missing_runtime
from poser.core.audio import (
    NUM_CHANNELS,
    SAMPLE_RATE,
    AudioProblem,
    read_raw_audio,
    write_raw_audio,
)
from poser.core.graph import BUFFER_SIZE, instantaneous_order
from poser.core.jsonvalue import JsonValue
from poser.core.performance import (
    Control,
    Event,
    Expression,
    NoteOff,
    NoteOn,
    Performance,
    performance_from_data,
)
from poser.core.ports import WorkerReport
from poser.core.rendering import delay_line, delay_signal
from poser.core.rules import is_int, is_number

if TYPE_CHECKING:
    from pedalboard import AudioUnitPlugin, VST3Plugin
    from pedalboard_native import MIDIMessageLike

# A plugin applies a controller change at the start of the processing block that contains it, so
# the block size bounds controller timing. The size itself is `BUFFER_SIZE` in `poser.core.graph`,
# where the feedback regime's one-block bound on in-cycle delays is enforced next to it.
SETTLE_S = 0.1

RENDER_KEYS = {"path", "plugin_name", "state", "performance", "audio_path", "settle_s", "keep"}
CAPTURE_KEYS = {"path", "plugin_name", "state", "performance", "preview_path"}
EFFECT_KEYS = {
    "path",
    "builtin",
    "parameters",
    "frames",
    "audio_path",
    "control_path",
    "output_path",
}

# Poser's own effects, which need no plugin and hold no state: a bus's passthrough summer, and
# the sidechain duck, the one effect that takes a control wire.
SUM = "sum"
DUCK = "duck"
# The duck's ballistics, as declared in a recipe's `parameters`: the follower rises to a louder
# control level over `attack_ms` and falls from a quieter one over `release_ms`, and at a
# full-scale control level the gain falls by exactly `amount_db`, in proportion below it.
DUCK_DEFAULTS: Mapping[str, float] = MappingProxyType(
    {"attack_ms": 10.0, "release_ms": 150.0, "amount_db": 6.0}
)


def midi_note(pitch: float) -> int:
    """Return a pitch as a MIDI note number, or raise ValueError for a fractional pitch.

    The core sends this adapter only whole pitches, which are ints, so a fractional one here is a
    poser bug.
    """
    if not isinstance(pitch, int):
        raise ValueError(f"a MIDI note number must be a whole pitch, got {pitch!r}")  # noqa: TRY004
    return pitch


def performance_messages(
    events: Iterable[Event], call_start: int, voice_notes: dict[int, int]
) -> list[mido.Message]:
    """Return one plugin call's events as MIDI messages for Pedalboard, in the order given.

    `call_start` is the sample the plugin call starts at. Pedalboard reads `time` as seconds
    from the start of the call's buffer, not mido deltas, converts it to a 32-bit float, and
    truncates `time * sample_rate` to a sample, so each time sits half a sample past its
    sample. A batched call's offsets reach `MAX_CALL_SAMPLES`, so `render_spans` checks every
    offset it emits against the same truncation and splits at an event the model would miss.

    `voice_notes` maps each voice to the MIDI note its note-on sent. A `NoteOff` names only its
    voice, and `render_spans` can put a voice's note-on and note-off in different calls, so the
    caller passes one map for the whole performance. The core truncates same-pitch overlaps
    before this adapter sees them, since a `per_pitch` sound has one voice per MIDI note.
    Expressions are ignored: the adapter declares none.

    MPE (one MIDI member channel per voice, carrying pitch bend, channel pressure, and CC74 for
    timbre) would let MPE-capable plugins declare `per_note` and all three expressions. The MPE
    specification sends each voice's initial bend, pressure, and CC74 on its channel before its
    note-on, so the adapter would emit a voice's expressions at its note-on sample first, though
    the core sorts them after the note-on. It needs a per-sound `mpe` option in `poser.toml` and
    a test against an MPE-capable plugin.
    """
    messages: list[mido.Message] = []
    for event in events:
        match event:
            case NoteOff(sample=sample, voice=voice):
                message = mido.Message("note_off", note=voice_notes.pop(voice))
            case Control(sample=sample, control=control, value=value):
                message = mido.Message("control_change", control=control, value=value)
            case NoteOn(sample=sample, voice=voice, pitch=pitch, velocity=velocity):
                voice_notes[voice] = midi_note(pitch)
                message = mido.Message("note_on", note=voice_notes[voice], velocity=velocity)
            case Expression():
                continue
        messages.append(message.copy(time=(sample - call_start + 0.5) / SAMPLE_RATE))
    return messages


def offset_lands_exactly(offset: int) -> bool:
    """Return whether Pedalboard truncates a message's float32 time to exactly `offset` samples
    into its call.

    The time sits half a sample past the count, as `render_duration_s`'s duration does, and is
    exact on the same terms: to 6144004 samples, about 128 s, where the float32 product first
    misses. `MAX_CALL_SAMPLES` is a quarter of that, so an offset inside a batched call is
    exact unless the environment's float32 arithmetic differs from this model, in which case
    `render_spans` splits the span at the event instead of letting the message land off its
    sample.
    """
    return int(np.float32((offset + 0.5) / SAMPLE_RATE) * np.float32(SAMPLE_RATE)) == offset


def chunk_events(performance: Performance) -> list[tuple[int, int, list[Event]]]:
    """Split a performance into the chunks `render_spans` groups into plugin calls: each
    chunk's start, its end, and the events whose sample it contains, in the performance's order.

    Every chunk but the last is a whole number of blocks, so the blocks fall where one call over
    the whole performance puts them. Every event's sample is below `performance.samples`, so
    every event is in exactly one chunk.
    """
    chunks: list[tuple[int, int, list[Event]]] = [
        (start, end, []) for start, end in render_chunks(performance.samples)
    ]
    for event in performance.events:
        chunks[event.sample // RENDER_CHUNK_SAMPLES][2].append(event)
    return chunks


def render_duration_s(samples: int) -> float:
    """Return the duration to ask Pedalboard for so that it renders exactly `samples` frames.

    Pedalboard converts the duration to a 32-bit float and truncates `duration * sample_rate`,
    so the duration sits half a sample past the count. That lands on the count exactly while
    the float32 product stays within half a sample of it, to 6144004 samples or about 128 s;
    a count the model misses raises ValueError, and `render_spans` never asks for one.
    """
    duration = (samples + 0.5) / SAMPLE_RATE
    if samples < 1 or int(np.float32(duration) * np.float32(SAMPLE_RATE)) != samples:
        raise ValueError(
            f"one plugin call renders a count of samples its float32 duration gives exactly, "
            f"got {samples}"
        )
    return duration


def render_spans(performance: Performance) -> list[tuple[int, int, list[Event]]]:
    """Return a performance's plugin calls: each call's start, its end, and the events whose
    sample it contains, in the performance's order.

    Consecutive chunks of `chunk_events` join one call until a run of them ends, the span would
    pass `MAX_CALL_SAMPLES` samples, or it would hold an event whose offset in it
    `offset_lands_exactly` refuses. A run ends where eventful chunks give way to event-free
    ones, so the calls are the event clusters, one call each, and the event-free spans between
    them, batched into calls of whole chunks. A span is therefore always unions of whole
    chunks, every call keeps the block layout the per-chunk renderer had, and a performance
    longer than one chunk is split into calls, never refused. Every event keeps its absolute
    sample: the call carrying it starts at a chunk boundary, and the message's time sits half a
    sample past the event's offset in that call.
    """
    chunks = chunk_events(performance)
    calls: list[tuple[int, int, list[Event]]] = []
    start, events, end = 0, [], 0
    for chunk_start, chunk_end, held in chunks:
        if chunk_start > start and (
            chunk_end - start > MAX_CALL_SAMPLES
            or bool(held) != bool(events)
            or any(not offset_lands_exactly(event.sample - start) for event in held)
        ):
            calls.append((start, chunk_start, events))
            start, events = chunk_start, []
        events.extend(held)
        end = chunk_end
    if chunks:
        calls.append((start, end, events))
    return calls


def _parse(
    value: JsonValue, keys: set[str], output: str, what: str
) -> tuple[Mapping[str, object], str | None, bytes | None, Performance, Path]:
    """Return a job's fields, plugin name, state, performance, and output path."""
    fields = job_fields(value, keys, what)
    path, plugin_name, state = fields["path"], fields["plugin_name"], fields["state"]
    target = fields[output]
    if not (isinstance(path, str) and optional_str(plugin_name) and optional_str(state)):
        raise MalformedJobError(what, value)
    if not isinstance(target, str):
        raise MalformedJobError(what, value)
    try:
        performance = performance_from_data(fields["performance"])
        raw_state = None if state is None else decode_state(state)
    except ValueError as error:
        raise MalformedJobError(what, value) from error
    return fields, plugin_name, raw_state, performance, Path(target)


def loadable_path(path: str) -> str:
    """Return the file Pedalboard loads for the configured `path`.

    On Windows, Pedalboard loads a VST3 only from its binary, so a bundle directory resolves to
    `Contents\\x86_64-win\\<bundle name>`. Any other path, on any platform, comes back exactly as
    given: Pedalboard loads a macOS bundle directly and maps a Linux bundle itself.

    Raises FileNotFoundError for a Windows bundle without that binary. When the bundle's
    `x86_64-win` folder holds `.vst3` files under other names, as in a copied or renamed bundle
    such as `Surge XT (1).vst3`, the message names them and both fixes; otherwise it says the
    bundle has no x64 binary. No other name is loaded in its place: with several, that would be a
    guess.
    """
    if sys.platform != "win32" or not Path(path).is_dir():
        return path
    binary = windows_binary(Path(path))
    if binary.is_file():
        return str(binary)
    message = f"{path} has no Windows x64 binary at {binary}"
    # Only files count: a directory there cannot be named as the path, which would load it as a
    # bundle.
    try:
        names = sorted(
            item.name
            for item in binary.parent.iterdir()
            if item.name.lower().endswith(".vst3") and item.is_file()
        )
    except OSError:  # No such folder, or one that cannot be listed: the plain message stands.
        names = []
    if names:
        found = ", ".join(repr(name) for name in names)
        message += (
            f"; on Windows poser loads the binary named after its bundle, and this bundle holds "
            f"{found}. Rename the bundle folder to match, or set the instrument's or effect's "
            "path to the binary itself."
        )
    raise FileNotFoundError(message)


def load_external(path: str, plugin_name: str | None) -> "VST3Plugin | AudioUnitPlugin":
    """Load the plugin at `path`, through `loadable_path`, with the class its suffix names, so a
    failure reports only that format's error. A path with another suffix tries every format.
    Raises whatever the plugin code raises."""
    path = loadable_path(path)
    # Imported here so the parent never loads plugin code, and per branch because pedalboard
    # defines `AudioUnitPlugin` only on macOS.
    suffix = Path(path).suffix.lower()
    if suffix == ".vst3":
        from pedalboard import VST3Plugin

        return VST3Plugin(
            path, plugin_name=plugin_name, initialization_timeout=INITIALIZATION_TIMEOUT_S
        )
    if suffix == ".component":
        from pedalboard import AudioUnitPlugin

        return AudioUnitPlugin(
            path, plugin_name=plugin_name, initialization_timeout=INITIALIZATION_TIMEOUT_S
        )
    from pedalboard import load_plugin

    # `load_plugin` is annotated as returning `ExternalPlugin`, which lacks `raw_state`, but it
    # returns one of these two classes.
    return cast(
        "VST3Plugin | AudioUnitPlugin",
        load_plugin(path, plugin_name=plugin_name, initialization_timeout=INITIALIZATION_TIMEOUT_S),
    )


def load_problem(error: Exception) -> str:
    """Describe a plugin-load failure: the missing-runtime fix when pedalboard itself could not
    load, otherwise the error's own message."""
    if isinstance(error, ImportError):
        refusal = missing_runtime(error)
        if refusal is not None:
            return refusal
    return str(error)


def load(path: str, plugin_name: str | None, state: bytes | None) -> "VST3Plugin | AudioUnitPlugin":
    """Load a plugin and restore a state into it. Raises whatever the plugin code raises."""
    plugin = load_external(path, plugin_name)
    if state is not None:
        plugin.raw_state = state
    return plugin


@dataclass(frozen=True)
class NotLoaded:
    """A plugin that could not be loaded as an instrument with its state, and why."""

    detail: str


def _load_failure(error: Exception) -> NotLoaded:
    """The job's load failure for plugin code that raised while loading or taking a state."""
    return NotLoaded(load_problem(error))


class LoadedEffect(Protocol):
    """What an effect plugin offers: its role, and processing that returns what it was given."""

    @property
    def is_instrument(self) -> bool: ...

    def __call__(self, audio: np.ndarray, sample_rate: int, **kwargs: int) -> np.ndarray: ...


def duck_parameters(parameters: Mapping[str, JsonValue]) -> dict[str, float]:
    """Return the duck's ballistics, filling its declared defaults and refusing anything else."""
    if unknown := sorted(set(parameters) - set(DUCK_DEFAULTS)):
        raise ValueError(f"duck takes only the parameters {sorted(DUCK_DEFAULTS)}, got {unknown}")
    values: dict[str, float] = {}
    for name, default in DUCK_DEFAULTS.items():
        value = parameters.get(name, default)
        if not is_number(value):
            raise ValueError(f"duck's {name} must be a number, got {value!r}")
        number = float(value)
        if number < 0 or (name != "amount_db" and number == 0):
            kind = "non-negative decibels" if name == "amount_db" else "milliseconds above zero"
            raise ValueError(f"duck's {name} must be {kind}, got {value!r}")
        values[name] = number
    return values


def follower(level: np.ndarray, attack_samples: float, release_samples: float) -> np.ndarray:
    """Follow `level` sample by sample: rising to a louder level over the attack, falling to a
    quieter one over the release.

    Each sample is the lower of two bounds on the past: an attack bound that rises linearly to
    every level it has seen, and a release bound that decays exponentially from every level it
    has seen. Both bounds are one running accumulate, so the follower is deterministic at any
    length and identical for equal control signals.
    """
    index = np.arange(level.size, dtype=np.float64)
    rise = 1.0 / attack_samples  # Linear rise: full scale in attack_samples samples.
    attack = np.minimum.accumulate(level - index * rise) + index * rise
    decay = 1.0 / release_samples  # Exponential fall, by one e-fold in release_samples samples.
    logged = np.maximum.accumulate(np.log(np.maximum(level, 1e-12)) + index * decay)
    return np.minimum(attack, np.exp(logged - index * decay))


def render_duck(
    audio: np.ndarray, control: np.ndarray | None, parameters: Mapping[str, float]
) -> np.ndarray:
    """Pull the audio down while the control signal is loud, by the declared ballistics.

    The control's level, as the mean of its channels, is followed with the declared attack and
    release; a full-scale control level pulls the gain down by exactly amount_db, in proportion
    below it. With no control wire nothing steers the follower, and the output is the input.
    """
    if control is None:
        return audio
    level = np.abs(control.mean(axis=0, dtype=np.float64))
    seconds = 1000.0 / SAMPLE_RATE
    pulled = follower(
        level,
        parameters["attack_ms"] / seconds,
        parameters["release_ms"] / seconds,
    )
    gain = 10.0 ** (-parameters["amount_db"] * np.clip(pulled, 0.0, 1.0) / 20.0)
    return cast("np.ndarray", (audio * gain[np.newaxis, :]).astype(np.float32))


def load_effect(
    path: str | None, builtin: str | None, parameters: Mapping[str, JsonValue]
) -> LoadedEffect:
    """Load an effect: a plugin from `path`, or the pedalboard-native class `builtin` names.

    Raises whatever the plugin code raises, including AttributeError for an unknown class name.
    """
    if path is not None:
        return cast("LoadedEffect", load_external(path, None))
    # The builtin's name was checked at build time, but the class exists only where the native
    # library does, so an unknown name is reported here, as a crashed worker.
    import pedalboard_native

    return getattr(pedalboard_native, cast("str", builtin))(**dict(parameters))


def render_effect_fresh(
    path: str | None,
    builtin: str | None,
    parameters: Mapping[str, JsonValue],
    audio: np.ndarray,
    control: np.ndarray | None,
    report: WorkerReport,
) -> np.ndarray | NotLoaded:
    """Load the effect on a new instance and process `audio` through it, with the control edge's
    samples when the node was fed a control wire.

    Reports `process` once the effect is loaded, before the one processing call. Poser's own
    effects load nothing and consume the control edge here; every other recipe takes no control
    edge, since only `duck` has a sidechain input poser can promise. An exception raised while
    processing escapes; the frame-count law is asserted below.
    """
    where = path if path is not None else cast("str", builtin)
    if builtin == SUM:
        report(PROCESS)
        return audio
    if builtin == DUCK:
        try:
            ballistics = duck_parameters(parameters)
            report(PROCESS)
            return render_duck(audio, control, ballistics)
        except Exception as error:  # noqa: BLE001
            return NotLoaded(str(error))
    if control is not None:
        return NotLoaded(f"{where} takes no control wire: it has no sidechain input")
    try:
        plugin = load_effect(path, builtin, parameters)
    except Exception as error:  # noqa: BLE001
        return _load_failure(error)
    if plugin.is_instrument:
        return NotLoaded(f"{where} is not an effect")
    report(PROCESS)
    return plugin(audio, SAMPLE_RATE, buffer_size=BUFFER_SIZE)


def render_effect(job: JsonValue, report: WorkerReport) -> JsonValue:
    """Render audio through an effect and write it to `output_path` with write_raw_audio.

    Reports `load` on entry, `process` before the one processing call, and `write` before
    writing. The audio is written unchecked; the core checks it. The control edge's audio, when
    the job carries one, must hold exactly `frames` frames, as the input must. The frame-count
    law is asserted here: an effect returns exactly the frames it was given, and one that does
    not is a crashed worker.
    """
    fields = job_fields(job, EFFECT_KEYS, "effect render job")
    path, builtin, parameters = fields["path"], fields["builtin"], fields["parameters"]
    frames, audio_path, output_path = fields["frames"], fields["audio_path"], fields["output_path"]
    control_path = fields["control_path"]
    if not (
        optional_str(path)
        and optional_str(builtin)
        and (path is None) != (builtin is None)
        and isinstance(parameters, dict)
        and is_int(frames)
        and frames >= 1
        and isinstance(audio_path, str)
        and isinstance(output_path, str)
        and optional_str(control_path)
    ):
        raise MalformedJobError("effect render job", job)
    report(LOAD)
    problem = read_raw_audio(Path(audio_path), frames)
    if isinstance(problem, AudioProblem):
        # A wrong-type input crashes the worker, like every rule the input breaks.
        raise ValueError(f"the effect's input is unusable: {problem.message}")  # noqa: TRY004
    control: np.ndarray | None = None
    if control_path is not None:
        read = read_raw_audio(Path(control_path), frames)
        if isinstance(read, AudioProblem):
            raise ValueError(f"the control wire's audio is unusable: {read.message}")
        control = read.samples
    result = render_effect_fresh(
        path,
        builtin,
        cast("Mapping[str, JsonValue]", parameters),
        problem.samples,
        control,
        report,
    )
    if isinstance(result, NotLoaded):
        return {"status": "load_failed", "detail": result.detail}
    if not isinstance(result, np.ndarray) or result.shape != problem.samples.shape:
        shape = getattr(result, "shape", type(result).__name__)
        raise ValueError(
            f"the effect returned {shape}, expected {problem.samples.shape}; an effect returns "
            "exactly the frames it is given"
        )
    report(WRITE)
    write_raw_audio(Path(output_path), result)
    return {"status": "ok"}


# A cycle group's block pass (C22): one job per group, fixed BUFFER_SIZE blocks, previous-block
# feedback. The buffers live here, in the job, never in the render store.
GROUP_KEYS = {"frames", "members", "wires"}
GROUP_MEMBER_KEYS = {
    "name",
    "recipe",
    "delay_samples",
    "input_path",
    "control_path",
    "output_path",
}


@dataclass
class GroupMemberJob:
    """One cycle-group member the block pass runs, with its buffers kept through the pass."""

    name: str
    recipe: Mapping[str, JsonValue] | None  # path/builtin/parameters, or None for a delay.
    delay_samples: int | None  # None exactly when the member is an effect.
    input_path: Path
    control_path: Path | None
    output_path: Path
    input: np.ndarray | None = None  # (2, frames) The member's summed external audio.
    control: np.ndarray | None = None  # The member's external control edge, whole horizon.
    buffer: np.ndarray | None = None  # (2, frames) The member's output so far.
    line: np.ndarray | None = None  # (2, frames) A delay member's input line, by sample index.
    plugin: LoadedEffect | None = None  # The recipe's one loaded instance, for an effect member.


def _group_members(value: object, what: str, job: JsonValue) -> dict[str, GroupMemberJob]:
    """Read a group job's members, each naming exactly one of a recipe and a delay."""
    if not isinstance(value, list) or not value:
        raise MalformedJobError(what, job)
    members: dict[str, GroupMemberJob] = {}
    for entry in value:
        fields = job_fields(entry, GROUP_MEMBER_KEYS, what)
        name, recipe, delay_samples = fields["name"], fields["recipe"], fields["delay_samples"]
        input_path, control_path, output_path = (
            fields["input_path"],
            fields["control_path"],
            fields["output_path"],
        )
        is_effect = isinstance(recipe, dict)
        is_delay = is_int(delay_samples) and delay_samples >= 1
        if not (
            isinstance(name, str)
            and name
            and name not in members
            and is_effect != is_delay
            and optional_str(control_path)
            and isinstance(input_path, str)
            and isinstance(output_path, str)
        ):
            raise MalformedJobError(what, job)
        members[name] = GroupMemberJob(
            name=name,
            recipe=cast("Mapping[str, JsonValue] | None", recipe) if is_effect else None,
            delay_samples=delay_samples if is_delay else None,
            input_path=Path(input_path),
            control_path=None if control_path is None else Path(control_path),
            output_path=Path(output_path),
        )
    return members


def _group_wires(
    value: object, names: set[str], what: str, job: JsonValue
) -> list[tuple[str, str, str, float]]:
    """Read a group job's inside wires, each [from, to, kind, gain] between two members."""
    if not isinstance(value, list):
        raise MalformedJobError(what, job)
    wires: list[tuple[str, str, str, float]] = []
    for entry in value:
        if not isinstance(entry, list) or len(entry) != 4:
            raise MalformedJobError(what, job)
        source, target, kind, gain = entry
        if not (
            isinstance(source, str)
            and isinstance(target, str)
            and source in names
            and target in names
            and kind in ("audio", "control")
            and is_number(gain)
        ):
            raise MalformedJobError(what, job)
        wires.append((source, target, str(kind), float(gain)))
    return wires


def _load_group_member(member: GroupMemberJob) -> str | None:
    """Load the member's recipe once and read its external control, or say why it cannot.

    Every recipe loads here, once for the whole pass, so its state carries between blocks. Only
    the duck has a sidechain input poser can promise, so any other member fed a control edge,
    from outside the group or across it, is refused by name.
    """
    where = (
        None
        if member.recipe is None
        else (
            member.recipe["path"] if member.recipe["path"] is not None else member.recipe["builtin"]
        )
    )
    if member.control_path is not None:
        frames = member.input.shape[1] if member.input is not None else 0
        read = read_raw_audio(member.control_path, frames)
        if isinstance(read, AudioProblem):
            return f"the control wire's audio is unusable: {read.message}"
        member.control = read.samples
    if member.recipe is None:
        return None
    builtin = member.recipe.get("builtin")
    if member.control is not None and builtin != DUCK:
        return f"{where} takes no control wire: it has no sidechain input"
    if builtin == SUM:
        return None
    if builtin == DUCK:
        try:
            duck_parameters(cast("Mapping[str, JsonValue]", member.recipe["parameters"]))
        except Exception as error:  # noqa: BLE001
            return str(error)
        return None
    try:
        plugin = load_effect(
            cast("str | None", member.recipe.get("path")),
            cast("str | None", builtin),
            cast("Mapping[str, JsonValue]", member.recipe["parameters"]),
        )
    except Exception as error:  # noqa: BLE001
        return load_problem(error)
    if plugin.is_instrument:
        return f"{where} is not an effect"
    member.plugin = plugin
    return None


def _group_effect_block(
    member: GroupMemberJob, block: np.ndarray, control: np.ndarray | None
) -> np.ndarray:
    """Process one block through the member's already-loaded recipe.

    A plugin is called per block, so its state carries between blocks and the loop's granularity
    is one block; the duck's follower therefore restarts each block, which the one-block bound on
    in-cycle delays declares. The frame-count law is asserted here as everywhere.
    """
    recipe = cast("Mapping[str, JsonValue]", member.recipe)
    builtin = recipe.get("builtin")
    if builtin == SUM:
        return block
    if builtin == DUCK:
        return render_duck(
            block, control, duck_parameters(cast("Mapping[str, JsonValue]", recipe["parameters"]))
        )
    out = cast("LoadedEffect", member.plugin)(block, SAMPLE_RATE, buffer_size=BUFFER_SIZE)
    if not isinstance(out, np.ndarray) or out.shape != block.shape:
        shape = getattr(out, "shape", type(out).__name__)
        raise ValueError(
            f"the effect returned {shape}, expected {block.shape}; an effect returns exactly "
            "the frames it is given"
        )
    return out


def render_group_job(job: JsonValue, report: WorkerReport) -> JsonValue:
    """Render one cycle group as a block pass and write every member's output.

    Reports `load` before loading each member, `render` before the first block, at every
    `RENDER_CHUNK_SAMPLES` of blocks and at the last block, and `write` before writing.

    One job per group: each recipe loads once, then the horizon steps through fixed BUFFER_SIZE
    blocks in the instantaneous order, which drops every wire leaving a delay member. Within a
    block each member reads its summed inputs, rounds them to float32 once, and writes its output
    buffer. A wire out of a delay member reads that delay's output signal, its input line read
    delay_samples earlier: silence before the line fills, no dry term, and for an in-cycle delay
    only frames earlier blocks wrote. The frame-count law holds by construction: every member's
    output is exactly `frames` frames.
    """
    what = "group render job"
    fields = job_fields(job, GROUP_KEYS, what)
    frames = fields["frames"]
    if not is_int(frames) or frames < 1:
        raise MalformedJobError(what, job)
    members = _group_members(fields["members"], what, job)
    wires = _group_wires(fields["wires"], set(members), what, job)
    for member in members.values():
        read = read_raw_audio(member.input_path, frames)
        if isinstance(read, AudioProblem):
            # A wrong-type input crashes the worker, like every rule the input breaks.
            raise ValueError(f"the group member's input is unusable: {read.message}")  # noqa: TRY004
        member.input = read.samples.astype(np.float32, copy=True)
        member.buffer = np.zeros_like(member.input)
        if member.delay_samples is not None:
            member.line = np.zeros_like(member.input)
    for index, member in enumerate(members.values()):
        report(LOAD, index, len(members))
        if problem := _load_group_member(member):
            return {"status": "load_failed", "detail": f"member {member.name!r}: {problem}"}
    delayed = {name for name, member in members.items() if member.line is not None}
    order = instantaneous_order(
        list(members),
        sorted(delayed),
        [(source, target) for source, target, _, _ in wires],
    )
    report(RENDER, 0, frames)
    report_at = RENDER_CHUNK_SAMPLES
    for start in range(0, frames, BUFFER_SIZE):
        end = min(start + BUFFER_SIZE, frames)
        for name in order:
            member = members[name]
            block = cast("np.ndarray", member.input)[:, start:end].astype(np.float64)
            control = None if member.control is None else member.control[:, start:end]
            for source, target, kind, gain in wires:
                if target != name:
                    continue
                if source in delayed:
                    sample = delay_signal(
                        cast("np.ndarray", members[source].line),
                        start,
                        end - start,
                        cast("int", members[source].delay_samples),
                    )
                else:
                    sample = cast("np.ndarray", members[source].buffer)[:, start:end]
                if kind == "audio":
                    block += sample.astype(np.float64) * 10 ** (gain / 20)
                else:
                    control = sample
            stepped = block.astype(np.float32)
            if member.line is not None:
                member.line[:, start:end] = stepped
                out = delay_line(member.line[:, :start], stepped, cast("int", member.delay_samples))
            else:
                out = _group_effect_block(member, stepped, control)
            cast("np.ndarray", member.buffer)[:, start:end] = out
        if end >= report_at or end == frames:
            report(RENDER, end, frames)
            report_at += RENDER_CHUNK_SAMPLES
    report(WRITE)
    for member in members.values():
        write_raw_audio(member.output_path, cast("np.ndarray", member.buffer))
    return {"status": "ok"}


def render_fresh(
    path: str,
    plugin_name: str | None,
    state: bytes | None,
    performance: Performance,
    report: WorkerReport,
    settle_s: float = 0.0,
    *,
    batched: bool = True,
) -> np.ndarray | NotLoaded:
    """Load a plugin, restore a state and process one no-MIDI block, then wait `settle_s` seconds
    for background loading and render the performance. Default patches skip the state block.

    The performance renders in the calls `render_spans` gives: consecutive event-free chunks
    batch into one call up to `MAX_CALL_SAMPLES`, so a sparse track pays the per-call cost a
    handful of times instead of once per chunk. `batched=False` renders one call per chunk, as
    the renderer did before batching; the byte-identity tests render both ways and compare, so
    a plugin whose sound is not continuous across call boundaries shows there and not in a
    stem. A call with `reset=False` sends no all-notes-off, flushes nothing and renders no
    tail, so a note held across a call boundary keeps sounding, and the calls together are the
    audio one call would return. Reports `load` first, `render` before the first call, so a
    hang in it is a hang while rendering, and `render` after each call.

    This is the fresh path's correctness reference: every performance renders on a plugin it
    has just loaded. A pooled worker renders instead through `render_kept`, which keeps one
    plugin between jobs and must produce exactly these bytes.

    Returns the audio as `(NUM_CHANNELS, samples)` float32, its values unchecked. A call of
    another shape raises ValueError. An exception raised while processing escapes.
    """
    report(LOAD)
    # Any exception from loading third-party plugin code, or from it rejecting a saved state, is
    # the result being reported.
    try:
        plugin = load(path, plugin_name, state)
    except Exception as error:  # noqa: BLE001
        return _load_failure(error)
    if not plugin.is_instrument:
        return NotLoaded(f"{path} is not an instrument")
    return _render_instance(plugin, state, performance, report, settle_s, batched=batched)


def _render_instance(
    plugin: "VST3Plugin | AudioUnitPlugin",
    state: bytes | None,
    performance: Performance,
    report: WorkerReport,
    settle_s: float,
    *,
    batched: bool = True,
) -> np.ndarray:
    """Prepare `plugin` for the performance and render it, exactly as `render_fresh` does after
    its load: the no-MIDI block when a state was restored, discarding only that output, the
    settle wait, and then the performance's calls, each with `reset=False`.

    An exception raised while processing escapes. Returns the audio as
    `(NUM_CHANNELS, samples)` float32, its values unchecked.
    """
    if state is not None:
        # Some plugins lose the first note without processing after state restoration. Prepare them
        # without MIDI before authored events; discard only this separate output.
        plugin(
            [],
            duration=render_duration_s(BUFFER_SIZE),
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
            buffer_size=BUFFER_SIZE,
            reset=False,
        )
    if settle_s > 0:
        time.sleep(settle_s)
    # This instance has played no authored notes, so there is no performance to clear. Pedalboard's
    # reset rebuilds the plugin and loses its preparation; that rebuild also plays an unrequested
    # note, which a long amp release or an effect tail carries into the render.
    report(RENDER, 0, performance.samples)
    audio = np.zeros((NUM_CHANNELS, performance.samples), dtype=np.float32)
    calls = render_spans(performance) if batched else chunk_events(performance)
    voice_notes: dict[int, int] = {}  # The whole performance's, across plugin calls.
    for start, end, events in calls:
        # Pedalboard's stubs take a `list` of its message union, and `list` is invariant.
        messages: list[MIDIMessageLike] = [*performance_messages(events, start, voice_notes)]
        chunk = plugin(
            messages,
            duration=render_duration_s(end - start),
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
            buffer_size=BUFFER_SIZE,
            reset=False,
        )
        expected = (NUM_CHANNELS, end - start)
        if not isinstance(chunk, np.ndarray) or chunk.shape != expected:
            shape = getattr(chunk, "shape", type(chunk).__name__)
            raise ValueError(
                f"the plugin returned {shape} for samples {start} to {end}, expected {expected}"
            )
        audio[:, start:end] = chunk
        report(RENDER, end, performance.samples)
    return audio


@dataclass(frozen=True)
class _Kept:
    """The plugin a serve worker keeps between jobs of one identity."""

    path: str
    plugin_name: str | None
    plugin: "VST3Plugin | AudioUnitPlugin"


class _KeptPlugin:
    """The plugin this worker process keeps between jobs, one at a time, and what the first
    reuse learned about restoring onto it.

    A serve worker serves one job at a time and holds no other thread's jobs, so the slot
    needs no lock; a one-shot process renders one job and exits, and its slot dies with it.
    `restorable` is None until the identity's first reuse, True when restoring the probe's
    state onto the kept plugin reproduced a fresh load's bytes exactly, and False when it
    diverged or could not be tried. The verdict covers the identity, not each preset: a
    plugin that restores one preset's bytes may still keep history under another, which the
    byte-identity tests vet per plugin family and the guide names. `default_state` is the
    state a fresh load of the plugin starts from, learned by the probe; None until then.
    """

    def __init__(self) -> None:
        self.kept: _Kept | None = None
        self.restorable: bool | None = None
        self.default_state: bytes | None = None


_SLOT = _KeptPlugin()

# The probe's performance: half a second of silence, enough to compare a restore against a
# fresh load without paying a real render's worth of time to learn the verdict.
PROBE_SAMPLES = SAMPLE_RATE // 2
_PROBE_PERFORMANCE = Performance(PROBE_SAMPLES, ())


def _silent(phase: str, done: int = 0, total: int | None = None) -> None:
    """Drop a probe's progress. The parent's watch covers the probe as the job's own start."""


def render_kept(
    path: str,
    plugin_name: str | None,
    state: bytes | None,
    performance: Performance,
    report: WorkerReport,
    settle_s: float = 0.0,
    *,
    keep: bool = False,
) -> np.ndarray | NotLoaded:
    """Render the performance on the plugin this worker keeps, or on one it loads now.

    With `keep`, the instrument declares its plugin keeps safely: the first job of an identity
    loads the plugin as `render_fresh` does and the worker keeps it, and the next job of the
    same identity restores its full preset state onto the kept plugin first -- the default
    patch's own state when the job carries none -- so the instance begins each job as a
    freshly loaded one would, then prepares and renders exactly as `render_fresh` does.
    Pedalboard's own `reset` is never called: its rebuild both loses the preparation and plays
    an unrequested note, which the state restore replaces as the reset mechanism. A restore
    the plugin rejects is the job's `load_failed`, as a fresh load's would be; the kept plugin
    survives for the next job.

    Restoring onto a kept instance is not automatically the same as a fresh load: an
    instrument declares `keep` only after its plugin has passed the byte-identity vetting
    (see the adapter guide), and the first reuse probes it anyway: one short no-notes
    performance renders on a fresh in-process load and on the restored kept plugin, and equal
    bytes let the kept plugin serve later jobs, paying no load and reporting no load phase.
    Diverging bytes mean the plugin keeps history a restore cannot reach, and every later job
    loads fresh, here in the pooled process: the interpreter and its imports stay paid once
    per worker, and the plugin's load is per job, reporting its phase. Without `keep`, every
    job takes that fresh-load path, which is the default: bytes are the fresh path's by
    construction, and a one-shot process renders one job, so the kept slot never warms there.
    """
    kept = _SLOT.kept
    if kept is not None and (kept.path, kept.plugin_name) != (path, plugin_name):
        kept = None  # A serve worker serves one identity; this is only a safety net.
        _SLOT.restorable = None
    if kept is None:
        report(LOAD)
        # Any exception from loading third-party plugin code, or from it rejecting a saved
        # state, is the result being reported. `load` is what applies the state, as the fresh
        # path does it; the default patch's own state is learned later, by the probe.
        try:
            plugin = load(path, plugin_name, state)
        except Exception as error:  # noqa: BLE001
            return _load_failure(error)
        if not plugin.is_instrument:
            return NotLoaded(f"{path} is not an instrument")
        _SLOT.kept = _Kept(path, plugin_name, plugin)
        return _render_instance(plugin, state, performance, report, settle_s)
    if not keep:
        # The undeclared default: the plugin's history is not promised restorable, so every
        # job loads fresh, in this pooled process. The interpreter and its imports stay paid
        # once per worker; the plugin's load is per job, and reports its phase, as any load
        # does. Bytes are the fresh path's by construction.
        report(LOAD)
        try:
            plugin = load(path, plugin_name, state)
        except Exception as error:  # noqa: BLE001
            return _load_failure(error)
        return _render_instance(plugin, state, performance, report, settle_s)
    if _SLOT.restorable is None:
        _probe(path, plugin_name, state)
    if _SLOT.restorable:
        restored = state if state is not None else _SLOT.default_state
        if restored is None:
            # The plugin offers no state to restore, so a kept instance cannot be made
            # pristine again: load fresh for this job, exactly as the fresh path does.
            return render_fresh(path, plugin_name, state, performance, report, settle_s)
        try:
            kept.plugin.raw_state = restored
        except Exception as error:  # noqa: BLE001
            return _load_failure(error)
        return _render_instance(kept.plugin, state, performance, report, settle_s)
    # The restore diverged from a fresh load, so every job of this identity loads fresh, here
    # in the pooled process: the interpreter and its imports stay paid once per worker; the
    # plugin's load is per job, and reports its phase, as any load does.
    report(LOAD)
    try:
        plugin = load(path, plugin_name, state)
    except Exception as error:  # noqa: BLE001
        return _load_failure(error)
    return _render_instance(plugin, state, performance, report, settle_s)


def _probe(path: str, plugin_name: str | None, state: bytes | None) -> None:
    """Learn, once per identity, whether restoring onto the kept plugin reproduces a fresh
    load's bytes, and store the verdict.

    One short no-notes performance renders twice, silently: on a fresh in-process load with
    the state restored, and on the kept plugin with the state restored onto it. Equal bytes
    make the restore the reset mechanism, and the kept plugin serves later jobs, paying no
    load and reporting no load phase; diverging bytes, or a probe that cannot be tried, mean
    the plugin keeps history a restore cannot reach, and every later job loads fresh. A job
    with no preset probes the default patch, whose state a fresh load gives; that state is
    kept for later jobs with no preset. The probe's re-load runs inside the job's start
    allowance, which a slow machine scales.
    """
    kept = _SLOT.kept
    assert kept is not None  # noqa: S101 - the caller keeps it.
    fresh_probe: np.ndarray | None = None
    restore_probe: np.ndarray | None = None
    try:
        fresh = load(path, plugin_name, state)
        raw_default = fresh.raw_state
        default_state = None if raw_default is None else bytes(raw_default)
        _SLOT.default_state = default_state
        probe_state = state if state is not None else default_state
        if probe_state is not None:
            fresh_probe = _render_instance(fresh, probe_state, _PROBE_PERFORMANCE, _silent, 0.0)
            kept.plugin.raw_state = probe_state
            restore_probe = _render_instance(
                kept.plugin, probe_state, _PROBE_PERFORMANCE, _silent, 0.0
            )
    except Exception:  # noqa: BLE001 - an untried probe is the fallback verdict.
        fresh_probe = None
        restore_probe = None
    _SLOT.restorable = (
        fresh_probe is not None
        and restore_probe is not None
        and bool(np.array_equal(fresh_probe, restore_probe))
    )


def render_job(job: JsonValue, report: WorkerReport) -> JsonValue:
    """Render a performance on a sound and write it to `audio_path` with write_raw_audio.

    The audio is written unchecked; the core checks it.
    """
    fields, plugin_name, state, performance, audio_path = _parse(
        job, RENDER_KEYS, "audio_path", "render job"
    )
    path = cast("str", fields["path"])  # `_parse` checked it.
    settle_s = fields["settle_s"]
    keep = fields["keep"]
    if not is_number(settle_s) or settle_s < 0 or not isinstance(keep, bool):
        raise MalformedJobError("render job", job)
    result = render_kept(path, plugin_name, state, performance, report, float(settle_s), keep=keep)
    if isinstance(result, NotLoaded):
        return {"status": "load_failed", "detail": result.detail}
    report(WRITE)
    write_raw_audio(audio_path, result)
    return {"status": "ok"}


def capture_state(plugin: "VST3Plugin | AudioUnitPlugin") -> bytes:
    """Return a plugin's `raw_state` after a short render with no notes.

    Serum's `raw_state`, read straight after a parameter change, restores the earlier sound. After
    the plugin processes any audio, it restores the change. `reset=False` keeps the instance the
    owner edited, because Pedalboard's reset recreates an instrument before rendering.
    """
    plugin([], duration=SETTLE_S, sample_rate=SAMPLE_RATE, num_channels=NUM_CHANNELS, reset=False)
    return bytes(plugin.raw_state)


def capture_job(job: JsonValue, report: WorkerReport) -> JsonValue:
    """Show the plugin's window, then render a preview from the state it leaves. The preview's
    render reports its progress, which no one watches: a capture runs for as long as the owner
    keeps the window open.

    Returns `{"state": base64}`, or `{"error": text}` when the plugin or its state fails.
    """
    fields, plugin_name, start, performance, preview_path = _parse(
        job, CAPTURE_KEYS, "preview_path", "capture job"
    )
    path = cast("str", fields["path"])  # `_parse` checked it.
    try:
        plugin = load(path, plugin_name, start)
    except Exception as error:  # noqa: BLE001
        return {"error": f"cannot load the plugin: {load_problem(error)}"}
    if not plugin.is_instrument:
        return {"error": f"{path} is not an instrument"}

    plugin.show_editor()  # Blocks until the owner closes the window.
    state = capture_state(plugin)
    # Release the edited instance, so only the preview's instance is alive while it renders.
    del plugin

    # A newly loaded plugin proves the captured state restores before the sound is kept.
    result = render_fresh(path, plugin_name, state, performance, report)
    if isinstance(result, NotLoaded):
        return {"error": f"cannot restore the captured state: {result.detail}"}
    write_raw_audio(preview_path, result)
    return {"state": encode_state(state)}
