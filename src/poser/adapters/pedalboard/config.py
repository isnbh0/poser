"""A Pedalboard instrument's or effect's options: its plugin, its preset sources, and its preset
formats."""

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from poser.core.audio import SAMPLE_RATE
from poser.core.graph import BUFFER_SIZE
from poser.core.jsonvalue import JsonValue
from poser.core.names import Identifier
from poser.core.ports import ConfigError
from poser.core.watching import Watch

INITIALIZATION_TIMEOUT_S = 30.0
# An instrument renders in chunks of this many samples, and a cycle group reports its progress
# this often: the whole blocks in one second, so a chunk boundary is always a block boundary.
RENDER_CHUNK_SAMPLES = (SAMPLE_RATE // BUFFER_SIZE) * BUFFER_SIZE
# The longest one instrument plugin call: consecutive chunks batch into one call up to this many
# samples. Pedalboard converts a call's duration to a 32-bit float and truncates
# `duration * sample_rate`, which `render_duration_s`'s half-sample margin makes exact only
# below the point the model first misses, 6144004 samples or about 128 s. This cap, 32 chunks or
# about 31.7 s, stays well inside that envelope, so a batched call is exact by construction.
MAX_CALL_SAMPLES = RENDER_CHUNK_SAMPLES * 32
# How long a render waits, after restoring a sound and before playing, on each attempt the core
# makes. A plugin can load a sound's samples in the background after its state is restored, and
# notes played before they arrive stay silent. Pedalboard's own warm-up runs only when the plugin
# loads, before the state, and the plugin offers no signal that loading finished. Serum 2's
# `PN - Piano Upright` started late on most renders with no wait and on none after 0.5 s or more.
LOAD_SETTLE_S = (0.0, 1.0, 4.0)
# The source of the sounds `save-sound` keeps, in `<sounds dir>/<instrument>/`.
SAVED_SOURCE = "saved"
DEFAULT_FORMATS = ("fxp", "saved")
OPTION_KEYS = frozenset({"path", "plugin_name", "sources", "formats", "keep"})
EFFECT_OPTION_KEYS = frozenset({"path", "builtin", "parameters"})


# The phases a worker reports, in the order they occur.
LOAD = "load"
RENDER = "render"
PROCESS = "process"
WRITE = "write"

JobKind = Literal["instrument", "effect", "group"]


@dataclass(frozen=True)
class PedalboardLimits:
    """How long a Pedalboard worker may go without progress in each phase, in seconds, before
    `[render] patience` scales them. The defaults are judgments: a chunk is about one second of
    audio, so they tolerate rendering 60 times slower than realtime, and loading leaves room for
    Pedalboard's warm-up on a slow disk."""

    # Process start, imports, and reading the job.
    start_s: float = 60.0
    # One plugin's load, state restore, no-MIDI block, and settle wait.
    load_s: float = 180.0
    # One instrument chunk, or one chunk's worth of a cycle group's blocks.
    render_s: float = 60.0
    # One effect call, which reports nothing: a fixed part, and a part per second of audio.
    process_s: float = 120.0
    process_s_per_audio_s: float = 60.0
    # Writing the output files: a fixed part, and a part per second of audio.
    write_s: float = 60.0
    write_s_per_audio_s: float = 1.0
    # What the overall cap allows a `render` phase per second of audio: twice the pace the
    # `render` allowance tolerates, so the quiet limits fire first on a worker that keeps going.
    total_render_s_per_audio_s: float = 120.0


def render_chunks(samples: int) -> list[tuple[int, int]]:
    """Split `[0, samples)` into consecutive `(start, end)` chunks of `RENDER_CHUNK_SAMPLES`; the
    last holds the remainder."""
    return [
        (start, min(start + RENDER_CHUNK_SAMPLES, samples))
        for start in range(0, samples, RENDER_CHUNK_SAMPLES)
    ]


def job_watch(limits: PedalboardLimits, kind: JobKind, audio_s: float, plugins: int) -> Watch:
    """Return the watch for one worker job, before patience scales it.

    `audio_s` is the request's length in seconds, and `plugins` the number of `load` markers the
    job makes, one per plugin it loads. The total is the start, every load, the work, and the
    write. The work is the `process` allowance for an effect. For a job with a `render` phase it
    is `total_render_s_per_audio_s` per second of audio, and never less than every chunk taking
    its whole `render` allowance, which matters only for audio shorter than about half a second.
    """
    write_s = limits.write_s + limits.write_s_per_audio_s * audio_s
    if kind == "effect":
        work_s = limits.process_s + limits.process_s_per_audio_s * audio_s
        work = (PROCESS, work_s)
    else:
        chunks = len(render_chunks(round(audio_s * SAMPLE_RATE)))
        work_s = max(limits.total_render_s_per_audio_s * audio_s, limits.render_s * chunks)
        work = (RENDER, limits.render_s)
    return Watch(
        start_s=limits.start_s,
        phases=((LOAD, limits.load_s), work, (WRITE, write_s)),
        total_s=limits.start_s + limits.load_s * plugins + work_s + write_s,
    )


def _check_plugin_platform(owner: str, path: Path) -> None:
    if path.suffix.lower() == ".component" and sys.platform != "darwin":
        raise ConfigError(
            f"{owner}: Audio Unit (.component) plugins require macOS; "
            f"current platform is {sys.platform!r}"
        )


@dataclass(frozen=True)
class PedalboardConfig:
    name: Identifier
    path: Path  # Absolute.
    plugin_name: str | None
    sources: Mapping[Identifier, Path]  # Absolute; never SAVED_SOURCE; read-only.
    formats: tuple[str, ...]  # Non-empty; names in PRESET_FORMATS or import paths.
    # Whether a pooled worker may keep this plugin loaded between renders. Off by default:
    # many plugins carry per-instance history a state restore cannot reach, and kept-instance
    # bytes then differ from the fresh path's. See the adapter guide for the vetting.
    keep: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, Identifier):
            raise ConfigError(f"instrument name must be an Identifier, got {self.name!r}")
        owner = f"instrument {self.name!r}"
        if not (isinstance(self.path, Path) and self.path.is_absolute()):
            raise ConfigError(f"{owner}: path must be an absolute path, got {self.path!r}")
        if self.plugin_name is not None and not (
            isinstance(self.plugin_name, str) and self.plugin_name.strip()
        ):
            raise ConfigError(f"{owner}: plugin_name must be non-empty text")
        if not isinstance(self.sources, Mapping):
            raise ConfigError(f"{owner}: sources must be a mapping, got {self.sources!r}")
        for source, directory in self.sources.items():
            if not isinstance(source, Identifier):
                raise ConfigError(f"{owner}: source name {source!r} is not an Identifier")
            if source == SAVED_SOURCE:
                raise ConfigError(f"{owner}: source name {SAVED_SOURCE!r} is reserved")
            if not (isinstance(directory, Path) and directory.is_absolute()):
                raise ConfigError(
                    f"{owner}: source {source!r} must be an absolute path, got {directory!r}"
                )
        object.__setattr__(self, "sources", MappingProxyType(dict(self.sources)))
        if not (
            isinstance(self.formats, tuple)
            and all(isinstance(fmt, str) and fmt for fmt in self.formats)
        ):
            raise ConfigError(f"{owner}: formats must be a tuple of names, got {self.formats!r}")
        if not self.formats:
            raise ConfigError(f"{owner}: formats must name at least one preset format")
        if len(set(self.formats)) != len(self.formats):
            raise ConfigError(f"{owner}: formats has a duplicate in {list(self.formats)}")
        if not isinstance(self.keep, bool):
            raise ConfigError(f"{owner}: keep must be a boolean, got {self.keep!r}")
        _check_plugin_platform(owner, self.path)


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def from_options(name: str, options: Mapping[str, JsonValue], base: Path) -> PedalboardConfig:
    """Return the config an instrument's options give, resolving relative paths against `base`.

    Raises ConfigError naming the instrument for any option it cannot use.
    """
    owner = f"instrument {name!r}"
    try:
        identifier = Identifier(name)
    except ValueError as error:
        raise ConfigError(f"{owner}: {error}") from error
    if unknown := sorted(set(options) - OPTION_KEYS):
        raise ConfigError(f"{owner}: unknown option {unknown[0]!r}")

    path = _text(options.get("path"))
    if path is None:
        raise ConfigError(f"{owner}: path must be non-empty text")

    # Absent means the bundle's only plugin; when present, it must name one.
    plugin_name = options.get("plugin_name")
    if "plugin_name" in options and _text(plugin_name) is None:
        raise ConfigError(f"{owner}: plugin_name must be non-empty text")

    raw_sources = options.get("sources", {})
    if not isinstance(raw_sources, dict):
        raise ConfigError(f"{owner}: sources must be a table of paths")
    sources: dict[Identifier, Path] = {}
    for source, directory in raw_sources.items():
        if (problem := Identifier.problem(source)) is not None:
            raise ConfigError(f"{owner}: source name {problem}")
        if source == SAVED_SOURCE:
            raise ConfigError(f"{owner}: source name {SAVED_SOURCE!r} is reserved")
        text = _text(directory)
        if text is None:
            raise ConfigError(f"{owner}: source {source!r} must be a non-empty path")
        sources[Identifier(source)] = base / text

    raw_keep = options.get("keep", False)
    if not isinstance(raw_keep, bool):
        raise ConfigError(f"{owner}: keep must be a boolean, got {raw_keep!r}")

    raw_formats = options.get("formats", list(DEFAULT_FORMATS))
    if not isinstance(raw_formats, list) or not all(
        isinstance(fmt, str) and fmt for fmt in raw_formats
    ):
        raise ConfigError(f"{owner}: formats must be a list of format names")
    formats = tuple(fmt for fmt in raw_formats if isinstance(fmt, str))
    if len(set(formats)) != len(formats):
        raise ConfigError(f"{owner}: formats has a duplicate in {list(formats)}")

    return PedalboardConfig(
        name=identifier,
        path=base / path,
        plugin_name=plugin_name if isinstance(plugin_name, str) else None,
        sources=sources,
        formats=formats,
        keep=raw_keep,
    )


@dataclass(frozen=True)
class EffectConfig:
    """One effect recipe: a plugin file, or a Pedalboard-native class with its parameters."""

    name: Identifier
    path: Path | None  # Absolute, when the recipe is a VST3 or Audio Unit effect.
    builtin: str | None  # A pedalboard-native class name, such as `Gain`.
    parameters: Mapping[str, JsonValue]  # For a builtin; read-only.

    def __post_init__(self) -> None:
        if not isinstance(self.name, Identifier):
            raise ConfigError(f"effect name must be an Identifier, got {self.name!r}")
        owner = f"effect {self.name!r}"
        if self.path is not None and not (isinstance(self.path, Path) and self.path.is_absolute()):
            raise ConfigError(f"{owner}: path must be an absolute path, got {self.path!r}")
        if self.builtin is not None and not (
            isinstance(self.builtin, str) and self.builtin.strip()
        ):
            raise ConfigError(f"{owner}: builtin must be non-empty text")
        if (self.path is None) == (self.builtin is None):
            raise ConfigError(f"{owner}: name exactly one of `path` or `builtin`")
        if self.path is not None and self.parameters:
            raise ConfigError(f"{owner}: parameters belong to a builtin, not to a plugin file")
        if not isinstance(self.parameters, Mapping):
            raise ConfigError(f"{owner}: parameters must be a table, got {self.parameters!r}")
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))
        if self.path is not None:
            _check_plugin_platform(owner, self.path)


def effect_from_options(name: str, options: Mapping[str, JsonValue], base: Path) -> EffectConfig:
    """Return the config an effect recipe's options give, resolving a relative path against `base`.

    Raises ConfigError naming the effect for any option it cannot use.
    """
    owner = f"effect {name!r}"
    try:
        identifier = Identifier(name)
    except ValueError as error:
        raise ConfigError(f"{owner}: {error}") from error
    if unknown := sorted(set(options) - EFFECT_OPTION_KEYS):
        raise ConfigError(f"{owner}: unknown option {unknown[0]!r}")

    path = _text(options.get("path"))
    builtin = _text(options.get("builtin"))
    if path is not None and builtin is not None:
        raise ConfigError(f"{owner}: name exactly one of `path` or `builtin`")
    if path is None and "builtin" not in options:
        raise ConfigError(f"{owner}: path must be non-empty text")
    if path is None and builtin is None:
        raise ConfigError(f"{owner}: builtin must be non-empty text")
    if builtin is not None and not (builtin.isascii() and builtin.isidentifier()):
        raise ConfigError(f"{owner}: builtin must name a pedalboard-native class, got {builtin!r}")

    raw_parameters = options.get("parameters", {})
    if not isinstance(raw_parameters, dict):
        raise ConfigError(f"{owner}: parameters must be a table, got {raw_parameters!r}")

    return EffectConfig(
        name=identifier,
        path=None if path is None else base / path,
        builtin=builtin,
        parameters=raw_parameters,
    )
