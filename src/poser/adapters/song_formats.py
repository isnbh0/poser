"""Song formats: YAML song files and Python song scripts."""

import re
import runpy
from collections.abc import Mapping
from pathlib import Path
from typing import override

import yaml

from poser.adapters.filesystem import native, write_text_file
from poser.adapters.loading import refuse_options
from poser.core.graph import Graph, GraphError
from poser.core.jsonvalue import JsonValue
from poser.core.names import Suffix
from poser.core.ports import UPGRADING_URL, AdapterContext, SongFormat
from poser.core.song import OLD_FORMAT_LINE, Song, SongError, parse_song, song_to_data
from poser.core.text import AUTHORED_ENCODING


class _DuplicateKeyError(yaml.YAMLError):
    """A YAML mapping repeats a key, which `yaml.safe_load` would drop silently."""


_MERGE_TAG = "tag:yaml.org,2002:merge"


class _UniqueKeyLoader(yaml.SafeLoader):
    """The safe loader, refusing any mapping that repeats a key.

    Merging (`<<`) rewrites an anchored mapping's pairs in place, possibly before that mapping
    is built, so each mapping's own keys are recorded on first sight and checked from there.
    """

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self._own_keys: dict[int, list[yaml.Node]] = {}

    def _record(self, node: yaml.MappingNode) -> list[yaml.Node]:
        return self._own_keys.setdefault(
            id(node), [key for key, _ in node.value if key.tag != _MERGE_TAG]
        )

    @override
    def flatten_mapping(self, node: yaml.MappingNode) -> None:
        self._record(node)
        super().flatten_mapping(node)

    @override
    def construct_mapping(
        self,
        node: yaml.MappingNode,
        deep: bool = False,
    ) -> dict[object, object]:
        seen: set[object] = set()
        for key_node in self._record(node):
            key = self.construct_object(key_node, deep=deep)
            try:
                repeated = key in seen
            except TypeError:
                continue  # An unhashable key; the safe loader reports it.
            if repeated:
                line = key_node.start_mark.line + 1
                raise _DuplicateKeyError(f"duplicate key {key!r} at line {line}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def read_song_yaml(text: str) -> object:
    """Return the data of a YAML song's text as the song loader reads it: PyYAML's safe loader,
    refusing a repeated key. Raises `yaml.YAMLError` for text that is not such YAML."""
    return yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506


class YamlSongFormat:
    """Song data as YAML. It also writes a song or graph into analysis records."""

    @property
    def suffixes(self) -> tuple[Suffix, ...]:
        return (Suffix(".yaml"), Suffix(".yml"))

    @property
    def suffix(self) -> Suffix:
        return Suffix(".yaml")

    def load(self, path: Path) -> Song:
        try:
            data = read_song_yaml(path.read_text(encoding=AUTHORED_ENCODING))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
            raise SongError([f"cannot read {path}: {error}"]) from error
        return parse_song(data)

    def dump(self, song: Song | Graph) -> str:
        try:
            data = song_to_data(song) if isinstance(song, Song) else song.to_data()
            return yaml.safe_dump(data, sort_keys=False)
        except yaml.YAMLError as error:
            raise SongError([f"cannot write song: {error}"]) from error


class ScriptSongFormat:
    """A Python script whose `build()` returns a Song, or a Graph the author wired themselves."""

    @property
    def suffixes(self) -> tuple[Suffix, ...]:
        return (Suffix(".py"),)

    def load(self, path: Path) -> Song | Graph:
        # A song script is the owner's or agent's own code, run like any project script.
        try:
            build = runpy.run_path(str(path)).get("build")
        except (SongError, GraphError) as error:
            raise _in_script(path, error) from error
        except (Exception, SystemExit) as error:
            message = f"cannot run {path}: {type(error).__name__}: {error}"
            if _is_old_format(error):
                raise SongError([message, OLD_FORMAT_LINE]) from error
            if isinstance(error, ImportError) and (error.name or "").split(".")[0] == "poser":
                message += f"; if the song was written for an earlier poser, see {UPGRADING_URL}"
            raise SongError([message]) from error
        if not callable(build):
            raise SongError(
                [f"{path}: must define a function build() that returns a Song or a Graph"]
            )
        try:
            song = build()
        except (SongError, GraphError) as error:
            raise _in_script(path, error) from error
        except (Exception, SystemExit) as error:
            problems = [f"{path}: build() raised {type(error).__name__}: {error}"]
            raise SongError(
                [*problems, OLD_FORMAT_LINE] if _is_old_format(error) else problems
            ) from error
        if not isinstance(song, Song | Graph):
            raise SongError(
                [f"{path}: build() must return a Song or a Graph, got {type(song).__name__}"]
            )
        return song


_OLD_KEYWORD = re.compile(r"unexpected keyword argument '(beat|cc|marks|gain_db)'")
_OLD_NAMES = frozenset({"TrackNode", "Mark", "Marks", "ControlChange"})
_OLD_MODULES = frozenset({"poser.core.marks"})


def _is_old_format(error: BaseException) -> bool:
    """Return whether a script failed through the format before markers and automation: a
    constructor given a removed keyword, or an import of a removed name or module."""
    if isinstance(error, TypeError):
        return _OLD_KEYWORD.search(str(error)) is not None
    if isinstance(error, ImportError):
        named = re.search(r"cannot import name '(\w+)'", str(error))
        return error.name in _OLD_MODULES or (named is not None and named.group(1) in _OLD_NAMES)
    return False


def _in_script(path: Path, error: SongError | GraphError) -> SongError:
    """Return a script's song or graph error with the script's path before each problem."""
    return SongError([f"{path}: {problem}" for problem in error.problems])


SONG_FORMATS: tuple[SongFormat, ...] = (YamlSongFormat(), ScriptSongFormat())


def write_yaml_song(song: Song, path: Path) -> None:
    """Write a song as YAML, replacing `path` only once the file is complete, through the
    file-system facility's `write_file`.

    A symlinked `path` keeps its link and the target is replaced. The file keeps an existing
    target's permissions, even read-only ones, or gets the usual umask-based ones when new.
    Raises UnsupportedPlatformError on a platform the facility has no backend for.
    """
    try:
        text = YamlSongFormat().dump(song)
    except SongError as error:
        raise SongError([f"cannot write {path}: {error.__cause__}"]) from error
    try:
        write_text_file(native(), Path(path), text)
    except OSError as error:
        raise SongError([f"cannot write {path}: {error}"]) from error


def create_yaml(options: Mapping[str, JsonValue], _context: AdapterContext) -> YamlSongFormat:
    """The factory for `yaml`, as a song format and as the record writer. Takes no options."""
    refuse_options(options)
    return YamlSongFormat()


def create_script(options: Mapping[str, JsonValue], _context: AdapterContext) -> ScriptSongFormat:
    """The factory for `script`. Takes no options."""
    refuse_options(options)
    return ScriptSongFormat()
