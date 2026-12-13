"""Regions: the author's labels over spans of the timeline, in named layers.

A layer is named for what it describes, such as `chords`, `key`, or `parts`. Regions in a layer
are in order and do not overlap; a gap means nothing was said there. Regions never change audio or
readings. Every region object is valid: its constructor raises `SongError` listing every problem.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from types import MappingProxyType
from typing import NotRequired, TypedDict, cast

from poser.core.errors import SongError
from poser.core.rules import field_path, line_problems
from poser.core.timeline import (
    Position,
    PositionLike,
    Span,
    Timeline,
    compare_positions,
    parse_position,
    position_problem,
    position_to_data,
)

LAYER_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*")

type LayerName = str


@dataclass(frozen=True, init=False)
class Region:
    """One label over the span from `start` to `end`.

    `start` and `end` are positions: a number of beats, text such as `"slam + 2"` or `"1.5s"`, or
    a `Beats`, `Seconds`, or `FromMarker`. The constructor reads either into the model type.
    `deliberate` says the label is intended whatever the notes under it are: a check that finds
    them contradicting it reports that as a note, not a warning.
    """

    start: Position
    end: Position
    text: str
    deliberate: bool = False

    def __init__(
        self,
        start: PositionLike,
        end: PositionLike,
        text: str,
        deliberate: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        values = {"start": start, "end": end, "text": text, "deliberate": deliberate}
        if problems := region_problems(values, "Region"):
            raise SongError(problems)
        object.__setattr__(self, "start", parse_position(start, "Region.start"))
        object.__setattr__(self, "end", parse_position(end, "Region.end"))
        object.__setattr__(self, "text", str(text))
        object.__setattr__(self, "deliberate", deliberate)


@dataclass(frozen=True)
class BeatRegion:
    """A region resolved to beats on the timeline: what readings speak."""

    start: float
    end: float
    text: str
    deliberate: bool = False


def beat_region(timeline: Timeline, region: Region) -> BeatRegion:
    """Return the region with its bounds in beats on the timeline."""
    return BeatRegion(
        timeline.beats(region.start),
        timeline.beats(region.end),
        region.text,
        region.deliberate,
    )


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


# The rules of regions live in these functions, used by the constructors (locations such as
# `Region.start` and `Regions.chords[1]`) and by `parse_song` (locations such as
# `regions.chords[1].start`).


def region_problems(values: Mapping[str, object], where: str) -> list[str]:
    """Check a region's fields that are present in `values`."""
    problems: list[str] = []
    problems.extend(
        problem
        for name in ("start", "end")
        if name in values and (problem := position_problem(values[name], field_path(where, name)))
    )
    if "start" in values and "end" in values and not problems:
        order = compare_positions(
            parse_position(values["start"], where), parse_position(values["end"], where)
        )
        if order is not None and order >= 0:
            problems.append(
                f"{field_path(where, 'end')}: must be after start "
                f"{values['start']!r}, got {values['end']!r}"
            )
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
    problems: list[str] = []
    for (_, previous), (index, region) in pairwise(regions):
        order = compare_positions(region.start, previous.end)
        if order is not None and order < 0:
            problems.append(
                f"{where}[{index}]: must start at or after the previous region's end, "
                f"{position_to_data(previous.end)!r}, got {position_to_data(region.start)!r}"
            )
    return problems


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

    start: float | str
    end: float | str
    text: str
    deliberate: NotRequired[bool]


type RegionsData = dict[str, list[RegionData]]


def layers_to_data(regions: Regions) -> RegionsData:
    """Return the layers as plain data, in authored order, with numbers in one spelling."""
    return {name: [_region_to_data(region) for region in layer] for name, layer in regions.pairs}


def _region_to_data(region: Region) -> RegionData:
    data: RegionData = {
        "start": position_to_data(region.start),
        "end": position_to_data(region.end),
        "text": region.text,
    }
    # A region that does not set the flag keeps the form it had before the flag existed.
    if region.deliberate:
        data["deliberate"] = True
    return data


# The empty regions: the default of every song and graph.
NO_REGIONS = Regions()


def region_layers(regions: Regions, where: str) -> list[tuple[str, list[Span]]]:
    """Return each layer's spans, located at `<where>.regions.<layer>[<index>]`, for the timing
    laws."""
    return [
        (
            name,
            [
                Span(f"{field_path(where, 'regions')}.{name}[{index}]", region.start, region.end)
                for index, region in enumerate(layer)
            ],
        )
        for name, layer in regions.pairs
    ]
