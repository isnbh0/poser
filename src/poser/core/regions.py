"""Regions: the author's labels over spans of beats, in named layers.

A layer is named for what it describes, such as `chords`, `key`, or `parts`. Regions in a layer
are in order and do not overlap; a gap means nothing was said there. Regions never change audio or
readings. Every region object is valid: its constructor raises `SongError` listing every problem.
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from types import MappingProxyType
from typing import NotRequired, TypedDict, cast

from poser.core.rules import (
    SongError,
    field_path,
    is_number,
    line_problems,
    plain_number,
    span_problems,
)

LAYER_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*")

type LayerName = str


@dataclass(frozen=True)
class Region:
    """One label over the beats from `start` to `end`.

    `deliberate` says the label is intended whatever the notes under it are: a check that finds
    them contradicting it reports that as a note, not a warning.
    """

    start: float
    end: float
    text: str
    deliberate: bool = False

    def __post_init__(self) -> None:
        values = {
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "deliberate": self.deliberate,
        }
        if problems := region_problems(values, "Region"):
            raise SongError(problems)
        object.__setattr__(self, "start", float(self.start))
        object.__setattr__(self, "end", float(self.end))
        object.__setattr__(self, "text", str(self.text))


_EMPTY: dict[str, Sequence[Region]] = {}
_NO_LAYERS: Mapping[str, Sequence[Region]] = MappingProxyType(_EMPTY)


@dataclass(frozen=True, init=False)
class Regions:
    """A song's layers of regions, in authored order. Equal layers in equal order are equal."""

    pairs: tuple[tuple[LayerName, tuple[Region, ...]], ...]

    def __init__(self, layers: Mapping[str, Sequence[Region]] = _NO_LAYERS) -> None:
        if not isinstance(layers, Mapping):
            raise SongError(
                [f"Regions: must be a mapping of layer names to regions, got {layers!r}"]
            )
        items = cast("Mapping[object, object]", layers)
        pairs = list(items.items())
        if problems := _regions_problems(pairs, "Regions"):
            raise SongError(problems)
        typed = cast("list[tuple[str, Sequence[Region]]]", pairs)
        object.__setattr__(
            self, "pairs", tuple((str(name), tuple(regions)) for name, regions in typed)
        )

    @property
    def layers(self) -> Mapping[LayerName, tuple[Region, ...]]:
        """The layers by name, in authored order, read-only."""
        return MappingProxyType(dict(self.pairs))

    def __bool__(self) -> bool:
        return bool(self.pairs)

    def within(self, end: float) -> "Regions":
        """Return the regions clipped to a song ending at beat `end`.

        Regions starting at or after `end` are dropped, the rest end no later than `end`, and
        layers left empty are dropped. A kept region keeps its index in its layer, since only a
        layer's last regions can start at or after `end`.
        """
        if not (is_number(end) and math.isfinite(end) and end > 0):
            raise ValueError(f"Regions.within needs a positive finite end, got {end!r}")
        layers: dict[str, list[Region]] = {}
        for name, regions in self.pairs:
            kept = [
                region
                if region.end <= end
                else Region(region.start, end, region.text, region.deliberate)
                for region in regions
                if region.start < end
            ]
            if kept:
                layers[name] = kept
        return Regions(layers)


# The rules of regions live in these functions, used by the constructors (locations such as
# `Region.start` and `Regions.chords[1]`) and by `parse_song` (locations such as
# `regions.chords[1].start`).


def region_problems(values: Mapping[str, object], where: str) -> list[str]:
    """Check a region's fields that are present in `values`."""
    problems: list[str] = []
    if "start" in values and "end" in values:
        problems += span_problems(values["start"], values["end"], where, "start")
    else:
        problems += [
            f"{field_path(where, field)}: must be a finite number, got {values[field]!r}"
            for field in ("start", "end")
            if field in values and not is_number(values[field])
        ]
        start = values.get("start")
        if is_number(start) and start < 0:
            problems.append(f"{field_path(where, 'start')}: must not be negative, got {start!r}")
    if "text" in values:
        problems += line_problems(values["text"], field_path(where, "text"))
    if "deliberate" in values and not isinstance(values["deliberate"], bool):
        problems.append(
            f"{field_path(where, 'deliberate')}: must be true or false, got "
            f"{values['deliberate']!r}"
        )
    return problems


def layer_name_problems(name: object, where: str) -> list[str]:
    """Check a layer's name, at `<where>.<name>`."""
    if isinstance(name, str) and LAYER_PATTERN.fullmatch(name):
        return []
    got = "" if isinstance(name, str) else f", got {name!r}; quote it in YAML"
    plain = isinstance(name, str) and name.isprintable() and not any(c.isspace() for c in name)
    shown = name if plain and name else repr(name)
    return [
        (
            f"{where}.{shown}: layer names are lowercase letters, digits, _ and -, starting with "
            f"a letter or digit{got}"
        )
    ]


def layer_list_problems(regions: object, where: str) -> list[str]:
    """Check that a layer is a non-empty list, not the regions themselves."""
    if not isinstance(regions, list | tuple) or isinstance(regions, str):
        return [f"{where}: must be a list of regions"]
    if not regions:
        return [f"{where}: must list at least one region"]
    return []


def layer_order_problems(regions: Sequence[tuple[int, Region]], where: str) -> list[str]:
    """Check that a layer's valid regions, given with their indexes, are in order without overlap.

    Touching is allowed: a region may start where the previous one ends.
    """
    return [
        (
            f"{where}[{index}]: must start at or after the previous region's end, beat "
            f"{plain_number(previous.end)}, got beat {plain_number(region.start)}"
        )
        for (_, previous), (index, region) in pairwise(regions)
        if region.start < previous.end
    ]


def _regions_problems(pairs: Sequence[tuple[object, object]], where: str) -> list[str]:
    """Check layers built in code, whose regions are objects."""
    problems: list[str] = []
    seen: set[object] = set()
    for name, regions in pairs:
        at = f"{where}.{name}"
        problems += layer_name_problems(name, where)
        if name in seen:
            problems.append(f"{where}: duplicate layer name {name!r}")
        seen.add(name)
        layer_problems = layer_list_problems(regions, at)
        problems += layer_problems
        if layer_problems:
            continue
        items = cast("Sequence[object]", regions)
        problems += [
            f"{at}[{index}]: must be a Region, got {item!r}"
            for index, item in enumerate(items)
            if not isinstance(item, Region)
        ]
        problems += layer_order_problems(
            [(index, item) for index, item in enumerate(items) if isinstance(item, Region)], at
        )
    return problems


def regions_field_problems(regions: object, where: str) -> list[str]:
    """Check a song's or graph's `regions` field."""
    if isinstance(regions, Regions):
        return []
    return [f"{where}.regions: must be Regions, got {regions!r}"]


class RegionData(TypedDict):
    """A region's plain-data form, the song format's own shape for it."""

    start: float
    end: float
    text: str
    deliberate: NotRequired[bool]


type RegionsData = dict[str, list[RegionData]]


def layers_to_data(regions: Regions) -> RegionsData:
    """Return the layers as plain data, in authored order, with numbers in one spelling."""
    return {name: [_region_to_data(region) for region in layer] for name, layer in regions.pairs}


def _region_to_data(region: Region) -> RegionData:
    data: RegionData = {
        "start": plain_number(region.start),
        "end": plain_number(region.end),
        "text": region.text,
    }
    # A region that does not set the flag keeps the form it had before the flag existed.
    if region.deliberate:
        data["deliberate"] = True
    return data


# The empty regions: the default of every song and graph.
NO_REGIONS = Regions()
