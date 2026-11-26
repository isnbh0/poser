"""A scsynth instrument's options: the engine binary and its sound sources.

The layout mirrors `poser.adapters.pedalboard.config`, minus everything a plugin host needs:
there is no plugin path, no preset formats, and no state. The `scsynth` option may be absent at
build time — building reads nothing but its arguments, and a missing binary is a render-time
`load_failed`, not a config error.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from poser.core.jsonvalue import JsonValue
from poser.core.names import Identifier
from poser.core.ports import ConfigError
from poser.core.watching import Watch

# The source of the sounds this adapter's owner keeps, in `<sounds dir>/<instrument>/`.
SAVED_SOURCE = "saved"
# The source this package's own sounds ship under, from phase 2 on. Reserved now.
BUILTIN_SOURCE = "builtin"
OPTION_KEYS = frozenset({"scsynth", "sources"})
# The one phase a render declares: the engine has opened its output file and is writing it.
RENDER_PHASE = "render"


@dataclass(frozen=True)
class ScsynthLimits:
    """How long one `scsynth` render may go without progress, in seconds at patience 1.

    The engine writes its output file as it renders, so the file's growth is the progress.
    """

    # From spawn until the output file first has bytes: the engine started and opened it.
    start_s: float = 120.0
    # How much audio the output file must gain to count as one step of progress.
    step_audio_s: float = 1.0
    # From one step to the next, which also covers reading the score's first bundle and its
    # synthdefs.
    render_s: float = 60.0
    # The whole run may take `start_s`, this much per second of audio, and `total_margin_s`.
    total_per_audio_s: float = 120.0
    total_margin_s: float = 60.0

    def watch(self, audio_s: float) -> Watch:
        """The limits of a render of `audio_s` seconds of audio.

        The total is never tighter than every step taking its whole quiet allowance, so an
        engine that keeps within `render_s` is stopped by that limit first. The two extra steps
        cover the second the engine renders past the request and its exit.
        """
        steps = math.ceil(audio_s / self.step_audio_s) + 2
        work_s = max(self.total_per_audio_s * audio_s, self.render_s * steps)
        total_s = self.start_s + work_s + self.total_margin_s
        return Watch(self.start_s, ((RENDER_PHASE, self.render_s),), total_s)


@dataclass(frozen=True)
class ScsynthConfig:
    name: Identifier
    scsynth: Path | None  # Absolute, when configured.
    sources: Mapping[Identifier, Path]  # Absolute; never SAVED_SOURCE or BUILTIN_SOURCE.

    def __post_init__(self) -> None:
        if not isinstance(self.name, Identifier):
            raise ConfigError(f"instrument name must be an Identifier, got {self.name!r}")
        owner = f"instrument {self.name!r}"
        if self.scsynth is not None and not (
            isinstance(self.scsynth, Path) and self.scsynth.is_absolute()
        ):
            raise ConfigError(f"{owner}: scsynth must be an absolute path, got {self.scsynth!r}")
        if not isinstance(self.sources, Mapping):
            raise ConfigError(f"{owner}: sources must be a mapping, got {self.sources!r}")
        for source, directory in self.sources.items():
            if not isinstance(source, Identifier):
                raise ConfigError(f"{owner}: source name {source!r} is not an Identifier")
            if source == SAVED_SOURCE:
                raise ConfigError(f"{owner}: source name {SAVED_SOURCE!r} is reserved")
            if source == BUILTIN_SOURCE:
                raise ConfigError(f"{owner}: source name {BUILTIN_SOURCE!r} is reserved")
            if not (isinstance(directory, Path) and directory.is_absolute()):
                raise ConfigError(
                    f"{owner}: source {source!r} must be an absolute path, got {directory!r}"
                )
        object.__setattr__(self, "sources", MappingProxyType(dict(self.sources)))


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def from_options(name: str, options: Mapping[str, JsonValue], base: Path) -> ScsynthConfig:
    """Return the config an instrument's options give, resolving relative paths against `base`.

    Raises ConfigError naming the instrument for any option it cannot use. A missing `scsynth`
    is allowed: building an adapter starts no process, and the engine is needed only at render
    time.
    """
    owner = f"instrument {name!r}"
    try:
        identifier = Identifier(name)
    except ValueError as error:
        raise ConfigError(f"{owner}: {error}") from error
    if unknown := sorted(set(options) - OPTION_KEYS):
        raise ConfigError(f"{owner}: unknown option {unknown[0]!r}")

    path = _text(options.get("scsynth"))
    if "scsynth" in options and path is None:
        raise ConfigError(f"{owner}: scsynth must be non-empty text")
    scsynth = None if path is None else base / path

    raw_sources = options.get("sources", {})
    if not isinstance(raw_sources, dict):
        raise ConfigError(f"{owner}: sources must be a table of paths")
    sources: dict[Identifier, Path] = {}
    for source, directory in raw_sources.items():
        if (problem := Identifier.problem(source)) is not None:
            raise ConfigError(f"{owner}: source name {problem}")
        if source == SAVED_SOURCE:
            raise ConfigError(f"{owner}: source name {SAVED_SOURCE!r} is reserved")
        if source == BUILTIN_SOURCE:
            raise ConfigError(f"{owner}: source name {BUILTIN_SOURCE!r} is reserved")
        text = _text(directory)
        if text is None:
            raise ConfigError(f"{owner}: source {source!r} must be a non-empty path")
        sources[Identifier(source)] = base / text

    return ScsynthConfig(identifier, scsynth, sources)
