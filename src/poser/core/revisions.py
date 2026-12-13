"""Revision accounting: what changed in a node, or in the mix, since the latest record.

A render unit's key digests its input's data, so every leaf of that data belongs to exactly one
cause, and a node's facets are one digest per cause over the leaves it owns. A record keeps each
keyed node's facets and the mix's. Comparing the facets of a node's current input with the
baseline's names what changed, and a changed key always changes some facet, because the tables
below cover every leaf and `facets` raises on one they do not.

Rename tracking is deferred: a renamed node reads as `New`, and its old name as removed.
"""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum

from poser.core.jsonvalue import JsonValue, digest


class Cause(StrEnum):
    """Why a node's or the mix's key changed: the part of its inputs that differs."""

    FORMAT = "format"
    SOUND = "sound"
    PERFORMANCE = "performance"
    CLIPS = "clips"
    UPSTREAM = "upstream"
    WIRE_GAIN = "wire_gain"
    DELAY = "delay"
    ROUTING = "routing"
    SPAN = "span"
    STEMS = "stems"
    FADER = "fader"


type Segment = str | int
type Path = tuple[Segment, ...]
type Row = tuple[Cause, Path]

# Stands for every list item in a path.
ANY = "*"

_FORMAT: tuple[Row, ...] = ((Cause.FORMAT, ("kind",)), (Cause.FORMAT, ("format",)))
_REF_ID: tuple[Path, ...] = ((0,), (1,))
_REF_GAIN: Path = (2,)


def _under(prefix: Path, causes: Mapping[Cause, Iterable[Path]]) -> tuple[Row, ...]:
    return tuple((cause, (*prefix, *path)) for cause, paths in causes.items() for path in paths)


def _refs(field: str) -> tuple[Row, ...]:
    """The rows of a list of `StemRef` data: unit key and index, then the gain."""
    return _under(
        (field, ANY),
        {Cause.UPSTREAM: _REF_ID, Cause.WIRE_GAIN: (_REF_GAIN,)},
    )


# Each render-input kind's leaf paths, by cause. A path covers its whole subtree, `ANY` stands for
# every list item, and an integer for the entry of a tuple-shaped list.
FACETS: Mapping[str, tuple[Row, ...]] = {
    "track": (
        *_FORMAT,
        (Cause.SOUND, ("sound",)),
        (Cause.PERFORMANCE, ("performance", "events")),
        (Cause.SPAN, ("performance", "samples")),
    ),
    "clips": (*_FORMAT, (Cause.CLIPS, ("clips",)), (Cause.SPAN, ("frames",))),
    "effect": (
        *_FORMAT,
        (Cause.SOUND, ("recipe",)),
        (Cause.SPAN, ("frames",)),
        *_refs("inputs"),
        *_under(("control",), {Cause.UPSTREAM: _REF_ID, Cause.WIRE_GAIN: (_REF_GAIN,)}),
    ),
    "delay": (
        *_FORMAT,
        (Cause.DELAY, ("delay_samples",)),
        (Cause.SPAN, ("frames",)),
        *_refs("inputs"),
    ),
    "group": (
        *_FORMAT,
        (Cause.SPAN, ("frames",)),
        (Cause.SOUND, ("members", ANY, "recipe")),
        (Cause.DELAY, ("members", ANY, "delay_samples")),
        (Cause.ROUTING, ("members", ANY, "name")),
        (Cause.ROUTING, ("members", ANY, "kind")),
        # A wire is [from, to, kind, gain].
        *_under(
            ("wires", ANY),
            {Cause.ROUTING: ((0,), (1,), (2,)), Cause.WIRE_GAIN: ((3,),)},
        ),
        # A feed is [member, ref, kind].
        (Cause.ROUTING, ("inputs", ANY, 0)),
        (Cause.ROUTING, ("inputs", ANY, 2)),
        *_under(
            ("inputs", ANY, 1),
            {Cause.UPSTREAM: _REF_ID, Cause.WIRE_GAIN: (_REF_GAIN,)},
        ),
    ),
}

# The mix payload (`cache.mix_payload`).
MIX_FACETS: tuple[Row, ...] = (
    *_FORMAT,
    (Cause.STEMS, ("stems",)),
    (Cause.FADER, ("mix", "faders")),
    (Cause.SPAN, ("mix", "window_offset")),
    (Cause.SPAN, ("mix", "window_frames")),
)


@dataclass(frozen=True)
class Unchanged:
    """Nothing the node's key digests differs from the baseline."""


@dataclass(frozen=True)
class New:
    """The baseline holds no node of this name."""


@dataclass(frozen=True)
class NoBaseline:
    """There is nothing to compare with: no readable record, or the baseline held the node
    without a key because it was unplanned then."""


@dataclass(frozen=True)
class Changed:
    """The causes whose facets differ from the baseline's, never none."""

    causes: frozenset[Cause]

    def __post_init__(self) -> None:
        causes = frozenset(self.causes)
        if not causes or not all(isinstance(cause, Cause) for cause in causes):
            raise ValueError(f"Changed needs one or more causes, got {self.causes!r}")
        object.__setattr__(self, "causes", causes)


type Changes = Unchanged | New | NoBaseline | Changed


def _matches(pattern: Path, path: Path) -> bool:
    """Whether `pattern` is a prefix of `path`, `ANY` standing for any list index."""
    if len(pattern) > len(path):
        return False
    return all(
        want == have or (want == ANY and isinstance(have, int))
        for want, have in zip(pattern, path, strict=False)
    )


def _leaves(value: JsonValue, path: Path = ()) -> Iterator[tuple[Path, JsonValue]]:
    if isinstance(value, dict) and value:
        for key in sorted(value):
            yield from _leaves(value[key], (*path, key))
    elif isinstance(value, list) and value:
        for index, item in enumerate(value):
            yield from _leaves(item, (*path, index))
    else:
        yield path, value


def _cause_of(rows: tuple[Row, ...], path: Path, value: JsonValue) -> Cause | None:
    """The one cause that owns the leaf, or None for a null or empty container that stands in for
    structure the rows address deeper, which holds no value of its own. Raises ValueError for a
    leaf no row covers or two rows of different causes cover."""
    causes = {cause for cause, pattern in rows if _matches(pattern, path)}
    if len(causes) == 1:
        return next(iter(causes))
    if causes:
        raise ValueError(f"the leaf {list(path)} belongs to several causes: {sorted(causes)}")
    if value is None or (isinstance(value, (list, dict)) and not value):
        deeper = any(
            _matches(pattern[: len(path)], path) for _, pattern in rows if len(pattern) > len(path)
        )
        if deeper:
            return None
    raise ValueError(f"the leaf {list(path)} has no cause")


def facets(data: JsonValue) -> dict[Cause, str]:
    """Return a render input's or a mix payload's facets: for each cause that owns a leaf of the
    data, the digest of its leaves' paths and values.

    The data is a render input's `to_data()` or `cache.mix_payload`. Raises ValueError for a
    kind no table lists, and for any leaf the kind's table does not cover, so a field added to an
    input without a cause fails the first run that builds that input.
    """
    if not isinstance(data, dict) or not isinstance(data.get("kind"), str):
        raise ValueError(f"facets needs tagged data, got {data!r}")
    kind = data["kind"]
    rows = MIX_FACETS if kind == "mix" else FACETS.get(kind)
    if rows is None:
        raise ValueError(f"no causes are defined for the kind {kind!r}")
    owned: dict[Cause, list[JsonValue]] = {}
    for path, value in _leaves(data):
        cause = _cause_of(rows, path, value)
        if cause is not None:
            leaf_path: list[JsonValue] = list(path)
            owned.setdefault(cause, []).append([leaf_path, value])
    return {cause: digest(leaves) for cause, leaves in sorted(owned.items())}


def changes(current: Mapping[Cause, str], previous: Mapping[Cause, str]) -> Unchanged | Changed:
    """Compare two facet maps: the causes whose digests differ, or that only one side has."""
    differing = {
        cause
        for cause in current.keys() | previous.keys()
        if current.get(cause) != previous.get(cause)
    }
    return Changed(frozenset(differing)) if differing else Unchanged()


@dataclass(frozen=True)
class Stored:
    """A keyed node's, or the mix's, key and facets as a record kept them."""

    key: str
    facets: Mapping[Cause, str]


@dataclass(frozen=True)
class Baseline:
    """The record a run compares with. `nodes` is None when there is no readable record of the
    current schema; otherwise it holds each node's stored facets, or None for a node the record
    held without a key."""

    nodes: Mapping[str, Stored | None] | None = None
    mix: Stored | None = None

    def node(self, name: str, key: str, current: Mapping[Cause, str]) -> Changes:
        """What changed in the keyed node since the baseline."""
        if self.nodes is None:
            return NoBaseline()
        if name not in self.nodes:
            return New()
        return _compare(f"node {name!r}", key, current, self.nodes[name])

    def of_mix(self, key: str, current: Mapping[Cause, str]) -> Changes:
        """What changed in the mix since the baseline."""
        if self.nodes is None:
            return NoBaseline()
        return _compare("the mix", key, current, self.mix)

    def removed(self, names: Iterable[str]) -> tuple[str, ...]:
        """The baseline's nodes, in its order, that `names` lacks."""
        present = set(names)
        return tuple(name for name in self.nodes or () if name not in present)


def _compare(owner: str, key: str, current: Mapping[Cause, str], stored: Stored | None) -> Changes:
    if stored is None:
        return NoBaseline()
    if stored.key == key:
        return Unchanged()
    found = changes(current, stored.facets)
    if isinstance(found, Unchanged):
        raise RuntimeError(f"the key of {owner} changed but none of its facets did")
    return found


def changes_to_data(value: Changes | None) -> JsonValue:
    """Return changes as JSON: "unchanged", "new", "no_baseline", the sorted causes, or null for a
    node with no key."""
    match value:
        case None:
            return None
        case Unchanged():
            return "unchanged"
        case New():
            return "new"
        case NoBaseline():
            return "no_baseline"
        case Changed(causes=causes):
            listed: list[JsonValue] = [str(cause) for cause in sorted(causes)]
            return listed


def changes_text(value: Changes | None) -> str:
    """The table cell for changes: `-` when unchanged, `new`, `?` when there is no baseline or no
    key, or the causes joined with `+`."""
    match value:
        case Unchanged():
            return "-"
        case New():
            return "new"
        case None | NoBaseline():
            return "?"
        case Changed(causes=causes):
            return "+".join(sorted(str(cause) for cause in causes))


def facets_to_data(value: Mapping[Cause, str]) -> JsonValue:
    """Return facets as a JSON object keyed by cause."""
    return {str(cause): value[cause] for cause in sorted(value)}


def facets_from_data(data: JsonValue) -> dict[Cause, str]:
    """Parse `facets_to_data`'s output, raising ValueError for anything else."""
    if not isinstance(data, dict):
        raise ValueError(f"facets must be an object, got {data!r}")
    parsed: dict[Cause, str] = {}
    for name, value in data.items():
        if not isinstance(value, str):
            raise ValueError(f"a facet must be a digest string, got {value!r}")
        parsed[Cause(name)] = value
    return parsed
