"""Editing a YAML song's text with its comments and key order kept, on ruamel.yaml."""

import io
from collections.abc import MutableMapping
from typing import cast

import yaml
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from poser.adapters.song_formats import read_song_yaml


class RoundTripSongEditor:
    """The `SongTextEditor` on ruamel.yaml's round-trip mode."""

    def load(self, text: str) -> MutableMapping[str, object]:
        try:
            data = _round_trip().load(text)
        except YAMLError as error:
            raise ValueError(f"not valid YAML: {error}") from error
        if not isinstance(data, MutableMapping):
            raise ValueError(f"must be a mapping, got {type(data).__name__}")  # noqa: TRY004
        return cast("MutableMapping[str, object]", data)

    def dump(self, data: MutableMapping[str, object]) -> str:
        stream = io.StringIO()
        _round_trip().dump(data, stream)
        return stream.getvalue()

    def plain(self, text: str) -> object:
        # The loader `read-song` uses (YAML 1.1 scalars), so a check here is a check there.
        try:
            return read_song_yaml(text)
        except yaml.YAMLError as error:
            raise ValueError(f"not valid YAML: {error}") from error


def _round_trip() -> YAML:
    round_trip = YAML()
    round_trip.preserve_quotes = True
    round_trip.width = 100
    round_trip.indent(mapping=2, sequence=4, offset=2)
    return round_trip


def create() -> RoundTripSongEditor:
    """The editor commands build through `poser.compose.song_text_editor`."""
    return RoundTripSongEditor()
