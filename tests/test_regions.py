"""Regions: the laws of `Region` and `Regions`, and their clip to the song, by enumeration."""

import math
from itertools import pairwise, product

import pytest
from beats import region_end, region_start

from poser.core.reading import ScoreRequest
from poser.core.regions import LAYER_PATTERN, BeatRegion, Region, Regions
from poser.core.rules import Note
from poser.core.song import Song, SongError, Track
from poser.core.timeline import Beats

BOUNDS = (-math.inf, -1, 0, 0.5, 1, 2, math.inf, math.nan)
TEXTS = ("", " ", "a", " a", "a ", "a\nb", "a\rb", "a b")


@pytest.mark.parametrize(("start", "end"), list(product(BOUNDS, BOUNDS)))
def test_a_region_needs_finite_bounds_with_start_before_end(start: float, end: float) -> None:
    valid = math.isfinite(start) and math.isfinite(end) and start < end
    if valid:
        region = Region(start, end, "x")
        assert (region.start, region.end) == (Beats(float(start)), Beats(float(end)))
    else:
        with pytest.raises(SongError, match=r"Region\.(start|end)"):
            Region(start, end, "x")


@pytest.mark.parametrize("text", TEXTS)
def test_a_region_text_is_one_line_without_outer_spaces(text: str) -> None:
    valid = bool(text) and "\n" not in text and "\r" not in text and text == text.strip()
    if valid:
        assert Region(0, 1, text).text == text
    else:
        with pytest.raises(SongError, match=r"Region\.text"):
            Region(0, 1, text)


@pytest.mark.parametrize(
    ("start", "end", "text"),
    [(0, 1, 5), (0, 1, None), (0, 1, b"a"), (True, 2, "a"), (0, True, "a"), ("0", 1, "a")],
)
def test_a_region_rejects_values_of_the_wrong_type(
    start: object, end: object, text: object
) -> None:
    with pytest.raises(SongError):
        Region(start, end, text)  # ty: ignore[invalid-argument-type]


def test_bounds_are_compared_as_the_floats_they_become() -> None:
    with pytest.raises(SongError, match=r"Region\.end: must be after start"):
        Region(2**53, 2**53 + 1, "x")


class Text(str):
    """A str subclass, which regions store as plain str."""

    __slots__ = ()


def test_text_and_layer_names_are_stored_as_plain_str() -> None:
    regions = Regions({Text("a"): [Region(0, 1, Text("x"))]})
    assert [type(name) for name in regions.layers] == [str]
    assert type(regions.layers["a"][0].text) is str


def test_a_region_reports_every_problem() -> None:
    with pytest.raises(SongError) as error:
        Region(-1, math.nan, "")
    assert [problem.split(":")[0] for problem in error.value.problems] == [
        "Region.end",
        "Region.text",
    ]
    with pytest.raises(SongError) as error:
        Region(2, 1, " x")
    assert [problem.split(":")[0] for problem in error.value.problems] == [
        "Region.end",
        "Region.text",
    ]


GRID = (0, 1, 2, 3)
GRID_REGIONS = [Region(beat, end, "x") for beat, end in product(GRID, GRID) if beat < end]


@pytest.mark.parametrize(("first", "second"), list(product(GRID_REGIONS, GRID_REGIONS)))
def test_regions_in_a_layer_are_ordered_and_do_not_overlap(first: Region, second: Region) -> None:
    if region_start(second) >= region_end(first):
        assert Regions({"a": [first, second]}).layers["a"] == (first, second)
    else:
        with pytest.raises(SongError, match=r"Regions\.a\[1\]"):
            Regions({"a": [first, second]})


@pytest.mark.parametrize("name", ["chords", "a", "0", "a-b_c"])
def test_layer_names_are_lowercase(name: str) -> None:
    assert LAYER_PATTERN.fullmatch(name)
    assert list(Regions({name: [Region(0, 1, "x")]}).layers) == [name]


@pytest.mark.parametrize("name", ["", "-x", "_x", "Chords", "a b", "a.b", "é"])
def test_layer_names_reject_others(name: str) -> None:
    with pytest.raises(SongError, match="layer names are lowercase"):
        Regions({name: [Region(0, 1, "x")]})


def test_layers_hold_at_least_one_region_and_only_regions() -> None:
    with pytest.raises(SongError, match=r"Regions\.a: must list at least one region"):
        Regions({"a": []})
    with pytest.raises(SongError, match=r"Regions\.a\[0\]: must be a Region"):
        Regions({"a": [(0, 1, "x")]})  # ty: ignore[invalid-argument-type]
    with pytest.raises(SongError, match=r"Regions\.a: must be a list of regions"):
        Regions({"a": "x"})  # ty: ignore[invalid-argument-type]
    with pytest.raises(SongError, match="must be a mapping"):
        Regions([("a", [Region(0, 1, "x")])])  # ty: ignore[invalid-argument-type]


def test_every_problem_is_reported() -> None:
    with pytest.raises(SongError) as error:
        Regions({"Upper": [Region(0, 1, "x")], "b": [Region(0, 2, "x"), Region(1, 3, "y")]})
    assert len(error.value.problems) == 2
    assert "Regions.Upper" in str(error.value)
    assert "Regions.b[1]" in str(error.value)


def test_equality_and_hashing_follow_layers_in_order() -> None:
    a, b = [Region(0, 1, "x")], [Region(1, 2, "y")]
    assert Regions({"a": a, "b": b}) == Regions({"a": tuple(a), "b": tuple(b)})
    assert hash(Regions({"a": a, "b": b})) == hash(Regions({"a": a, "b": b}))
    assert Regions({"a": a, "b": b}) != Regions({"b": b, "a": a})
    assert list(Regions({"b": b, "a": a}).layers) == ["b", "a"]
    assert not Regions()
    assert Regions({"a": a})


def test_layers_view_is_read_only() -> None:
    regions = Regions({"a": [Region(0, 1, "x")]})
    with pytest.raises(TypeError):
        regions.layers["b"] = ()  # ty: ignore[invalid-assignment]


WITHIN_GRID = (0, 1, 2, 3, 4)
ENDS = (0.5, 1, 2.5, 4, 5)


def layer_sequences() -> list[tuple[Region, ...]]:
    """Every non-overlapping, ordered layer of one to three regions over the grid."""
    spans = [(beat, end) for beat, end in product(WITHIN_GRID, WITHIN_GRID) if beat < end]
    return [
        tuple(Region(b, e, f"m{i}") for i, (b, e) in enumerate(chosen))
        for size in (1, 2, 3)
        for chosen in product(spans, repeat=size)
        if all(nxt[0] >= prev[1] for prev, nxt in pairwise(chosen))
    ]


def clipped_to(
    layers: dict[str, tuple[Region, ...]], end: float
) -> dict[str, tuple[BeatRegion, ...]]:
    """The layers as a score reading sees them in a song whose last beat is `end`."""
    note = Note(at=0, pitch=60, length=end, velocity=100)
    song = Song(bpm=120, tracks=(Track("lead", "fake", (note,)),), regions=Regions(layers))
    return dict(ScoreRequest.default(song.graph()).regions())


@pytest.mark.parametrize("end", ENDS)
def test_a_score_reading_keeps_and_clips_regions_before_the_end(end: float) -> None:
    for layer in layer_sequences():
        clipped = clipped_to({"a": layer, "b": (Region(4, 5, "late"),)}, end)
        kept = [region for region in layer if region_start(region) < end]
        expected = tuple(BeatRegion(region_start(m), min(region_end(m), end), m.text) for m in kept)
        assert clipped.get("a", ()) == expected
        assert ("b" in clipped) == (end > 4)
        assert all(clipped.values())


def test_a_region_is_not_deliberate_unless_it_says_so() -> None:
    assert Region(0, 1, "x").deliberate is False
    assert Region(0, 1, "x", True).deliberate is True
    assert Region(0, 1, "x", deliberate=True) != Region(0, 1, "x")


@pytest.mark.parametrize("value", [1, 0, "yes", "true", None])
def test_a_region_rejects_a_deliberate_flag_that_is_not_a_bool(value: object) -> None:
    with pytest.raises(SongError, match=r"Region\.deliberate: must be true or false"):
        Region(0, 1, "x", deliberate=value)  # ty: ignore[invalid-argument-type]


def test_a_score_reading_keeps_the_flag_on_a_region_it_cuts() -> None:
    layer = (Region(0, 2, "kept", deliberate=True), Region(2, 8, "cut", deliberate=True))

    assert clipped_to({"a": layer}, 4)["a"] == (
        BeatRegion(0, 2, "kept", deliberate=True),
        BeatRegion(2, 4, "cut", deliberate=True),
    )
