"""The reading types' laws, the score request, `read_song`'s error handling, and
`interpret_regions`."""

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import pytest
from fakes import adapter_context
from generated_songs import random_song
from lanes import Change, lanes

from poser.adapters.tonal import create_tonal
from poser.core.graph import EffectNode, Graph, InstrumentNode, Wire
from poser.core.interpreting import interpret_regions, read_song
from poser.core.jsonvalue import JsonValue
from poser.core.names import Identifier, NodeName
from poser.core.ports import Framework, Vocabulary
from poser.core.reading import (
    Agrees,
    Ambiguous,
    AuthoredRegions,
    Contradicts,
    FrameworkError,
    Known,
    LayerError,
    ParsedLayer,
    ParsedRegion,
    Reading,
    ReadingSpan,
    ReadingValue,
    Rejected,
    ScoreRequest,
    TextLayer,
    Unchecked,
    Unknowable,
    readings_to_data,
    regions_to_data,
)
from poser.core.regions import BeatRegion, Region, Regions
from poser.core.rules import Note, SongError
from poser.core.song import Song, Track
from poser.core.timeline import Window


@dataclass(frozen=True)
class Label:
    text: str

    def to_data(self) -> JsonValue:
        return {"label": self.text}

    def describe(self) -> str:
        return self.text


A, B = Label("a"), Label("b")
NOTE = Note(0, 60, 4, 100)


def span(start: float, end: float) -> ReadingSpan[Label]:
    return ReadingSpan(start, end, Known(A))


def song(*tracks: Track) -> Song:
    return Song(120, tracks)


KEYS = Track("keys", "synth", (NOTE,))
BASS = Track("bass", "synth", (Note(2, 36, 6, 100),))
DRUMS = Track("drums", "kit", (Note(0, 36, 1, 100),), pitched=False)


# Reading


def test_a_reading_accepts_one_span_and_a_contiguous_chain() -> None:
    assert Reading(4, (span(0, 4),)).spans == (span(0, 4),)
    chain = (span(0, 1.5), span(1.5, 3), span(3, 4))
    assert Reading(4, chain).spans == chain


@pytest.mark.parametrize(
    ("end", "spans", "problem"),
    [
        (4, (span(0, 1), span(2, 4)), "contiguous"),
        (4, (span(0, 2), span(1, 4)), "contiguous"),
        (4, (span(1, 4),), "start at 0"),
        (4, (span(0, 3),), "end at 4"),
        (4, (), "empty"),
        (0, (span(0, 1),), "above 0"),
        (-1, (span(0, 1),), "above 0"),
        (math.inf, (span(0, 1),), "finite"),
        (math.nan, (span(0, 1),), "finite"),
    ],
    ids=["gap", "overlap", "late-start", "short", "empty", "zero", "negative", "inf", "nan"],
)
def test_a_reading_rejects_a_broken_cover(
    end: float, spans: tuple[ReadingSpan[Label], ...], problem: str
) -> None:
    with pytest.raises(ValueError, match=problem):
        Reading(end, spans)


# Outcomes and spans


def test_ambiguous_needs_two_distinct_candidates() -> None:
    assert Ambiguous((A, B)).candidates == (A, B)
    with pytest.raises(ValueError, match="at least two"):
        Ambiguous((A,))
    with pytest.raises(ValueError, match="twice"):
        Ambiguous((A, B, Label("a")))


@pytest.mark.parametrize("reason", ["", "  ", "two\nlines", "trailing\n", "carriage\rreturn"])
def test_unknowable_needs_one_line_of_reason(reason: str) -> None:
    with pytest.raises(ValueError, match="one non-empty line"):
        Unknowable(reason)


@pytest.mark.parametrize(
    ("start", "end", "problem"),
    [
        (2, 2, "ReadingSpan.end: must be after start 2"),
        (3, 2, "ReadingSpan.end: must be after start 3"),
        (-1, 2, "ReadingSpan.start: must not be negative"),
        (0, math.inf, "ReadingSpan.end: must be a finite number"),
        (-math.inf, 1, "ReadingSpan.start: must be a finite number"),
        (math.nan, 1, "ReadingSpan.start: must be a finite number"),
        (0, math.nan, "ReadingSpan.end: must be a finite number"),
        (True, 2, "ReadingSpan.start: must be a finite number"),
        ("0", 2, "ReadingSpan.start: must be a finite number"),
        (2**53, 2**53 + 1, "ReadingSpan.end: must be after start"),
    ],
)
def test_a_span_needs_a_finite_start_before_its_end(start: float, end: float, problem: str) -> None:
    with pytest.raises(ValueError, match=re.escape(problem)):
        ReadingSpan(start, end, Unknowable("why"))


# ScoreRequest


def graph() -> Graph:
    return Graph(
        120,
        (
            InstrumentNode("keys", sound="synth", notes=(NOTE,)),
            InstrumentNode("drums", sound="kit", notes=(NOTE,), pitched=False),
            EffectNode("wet", effect="reverb"),
        ),
        (Wire("keys", "wet", "audio"),),
    )


@pytest.mark.parametrize(
    ("value", "tracks", "named"),
    [
        (song(KEYS), ("lead",), "'lead'"),
        (song(KEYS), ("keys", "keys"), "'keys' is selected twice"),
        (graph(), ("wet",), "'wet' is not a track"),
        (song(KEYS, DRUMS), ("drums",), "track 'drums' is unpitched"),
        (graph(), ("drums",), "track 'drums' is unpitched"),
    ],
    ids=["unknown", "duplicate", "effect-node", "unpitched", "unpitched-node"],
)
def test_a_request_rejects_a_track_it_cannot_read(
    value: Song | Graph, tracks: tuple[str, ...], named: str
) -> None:
    with pytest.raises(ValueError, match=named):
        ScoreRequest(
            value if isinstance(value, Graph) else value.graph(),
            tuple(NodeName(name) for name in tracks),
        )


def test_a_request_may_select_no_track() -> None:
    assert ScoreRequest(song(KEYS).graph(), ()).tracks == ()


def test_the_default_request_reads_every_pitched_track_in_order() -> None:
    assert ScoreRequest.default(song(BASS, DRUMS, KEYS).graph()).tracks == ("bass", "keys")
    assert ScoreRequest.default(graph()).tracks == ("keys",)
    assert ScoreRequest.default(song(DRUMS).graph()).tracks == ()


def test_a_request_ends_at_the_song_s_last_beat() -> None:
    assert ScoreRequest.default(song(KEYS, BASS).graph()).end == 8
    late = Track("keys", "synth", (NOTE,), automation=lanes(Change(10, 1, 64)))
    assert ScoreRequest.default(song(late).graph()).end == 10
    # Every track counts, including one the request does not read.
    assert ScoreRequest(song(KEYS, BASS).graph(), (NodeName("keys"),)).end == 8


def test_score_notes_leave_out_what_lies_before_beat_0() -> None:
    track = Track("keys", "synth", (Note(-4, 60, 2, 100), Note(-1, 62, 3, 90), Note(1, 64, 1, 80)))
    request = ScoreRequest.default(song(track).graph())

    notes = request.notes()

    assert [(note.start, note.end, note.pitch) for note in notes] == [(0, 2, 62), (1, 2, 64)]


def test_score_notes_are_clipped_at_the_window_end() -> None:
    track = Track("keys", "synth", (Note(0, 60, 8, 100), Note(3, 62, 4, 90), Note(3.5, 64, 1, 80)))
    cut = Song(120, (track,), window=Window(0, 4))
    request = ScoreRequest.default(cut.graph())

    notes = request.notes()

    assert request.end == 4
    assert [(note.start, note.end, note.pitch) for note in notes] == [
        (0, 4, 60),
        (3, 4, 62),
        (3.5, 4, 64),
    ]


# read_song


class Fake:
    def __init__(self, name: str, read: object) -> None:
        self._name = Identifier(name)
        self._read = read

    @property
    def name(self) -> Identifier:
        return self._name

    @property
    def guide(self) -> str:
        return f"## {self._name}\n"

    def read(self, request: ScoreRequest) -> Reading[ReadingValue]:
        result = self._read(request) if callable(self._read) else self._read
        return cast("Reading[ReadingValue]", result)


def good(request: ScoreRequest) -> Reading[ReadingValue]:
    return Reading(request.end, (ReadingSpan(0, request.end, Known(A)),))


def raises(request: ScoreRequest) -> Reading[ReadingValue]:
    raise RuntimeError("no luck")


@dataclass(frozen=True)
class NotAValue:
    text: str


NOT_A_VALUE = cast("ReadingValue", NotAValue("x"))


def test_read_song_records_each_broken_framework_as_an_error() -> None:
    request = ScoreRequest.default(song(KEYS).graph())
    broken = {
        "raises": Fake("raises", raises),
        "wrong-type": Fake("wrong-type", "a string"),
        "bad-value": Fake("bad-value", Reading(4, (ReadingSpan(0, 4, Known(NOT_A_VALUE)),))),
        "bad-candidate": Fake(
            "bad-candidate",
            Reading(4, (ReadingSpan(0, 4, Ambiguous((A, NOT_A_VALUE))),)),
        ),
        "short": Fake("short", Reading(3, (span(0, 3),))),
    }
    frameworks = [Fake("first", good), *broken.values(), Fake("last", good)]

    readings = read_song(request, frameworks)

    assert list(readings.frameworks) == [framework.name for framework in frameworks]
    assert readings.frameworks[Identifier("first")] == good(request)
    assert readings.frameworks[Identifier("last")] == good(request)
    errors = {name: readings.frameworks[Identifier(name)] for name in broken}
    assert all(isinstance(error, FrameworkError) for error in errors.values())
    details = {
        name: error.detail for name, error in errors.items() if isinstance(error, FrameworkError)
    }
    assert details["raises"] == "RuntimeError: no luck"
    assert "not a Reading" in details["wrong-type"]
    assert "not a ReadingValue" in details["bad-value"]
    assert "not a ReadingValue" in details["bad-candidate"]
    assert "3" in details["short"]
    assert "4" in details["short"]


def test_an_unknowable_reading_is_not_an_error() -> None:
    request = ScoreRequest(song(KEYS).graph(), ())
    unknowable = Reading(request.end, (ReadingSpan(0, request.end, Unknowable("silence")),))

    readings = read_song(request, [Fake("quiet", unknowable)])

    assert readings.frameworks[Identifier("quiet")] == unknowable


def test_readings_have_a_json_form() -> None:
    request = ScoreRequest.default(song(KEYS, BASS).graph())
    reading = Reading(
        8,
        (
            ReadingSpan(0, 2.5, Known(A)),
            ReadingSpan(2.5, 4, Ambiguous((A, B))),
            ReadingSpan(4, 8, Unknowable("too quiet")),
        ),
    )

    readings = read_song(request, [Fake("labels", reading), Fake("broken", raises)])

    assert readings_to_data(readings) == {
        "end": 8,
        "tracks": ["keys", "bass"],
        "frameworks": {
            "labels": {
                "spans": [
                    {"start": 0, "end": 2.5, "outcome": "known", "value": {"label": "a"}},
                    {
                        "start": 2.5,
                        "end": 4,
                        "outcome": "ambiguous",
                        "candidates": [{"label": "a"}, {"label": "b"}],
                    },
                    {"start": 4, "end": 8, "outcome": "unknowable", "reason": "too quiet"},
                ]
            },
            "broken": {"error": "RuntimeError: no luck"},
        },
    }


def test_frameworks_never_see_regions() -> None:
    seen: list[ScoreRequest] = []

    def record(request: ScoreRequest) -> Reading[ReadingValue]:
        seen.append(request)
        return good(request)

    marked = Song(120, (KEYS, BASS), regions=Regions({"parts": [Region(0, 4, "intro")]})).graph()
    assert marked.regions
    request = ScoreRequest(marked, (NodeName("bass"),))

    read_song(request, [Fake("recording", record)])

    (received,) = seen
    assert received.song.regions == Regions()
    assert received.tracks == ("bass",)
    assert received.song == replace(marked, regions=Regions())


MARKS = Regions(
    {
        "chords": [Region(0, 4, "Am"), Region(4, 8, "F"), Region(8, 64, "C")],
        "parts": [Region(0.5, 100, "all of it")],
    }
)


def test_regions_never_change_a_reading_of_a_generated_song() -> None:
    """A smoke test over real songs; `test_frameworks_never_see_regions` is the guard."""
    root = Path()
    tonal = cast("Framework", create_tonal({}, adapter_context(root, root, root)))
    for seed in range(300):
        song = random_song(seed)
        marked = replace(song, regions=MARKS)
        assert read_song(ScoreRequest.default(marked.graph()), [tonal]) == read_song(
            ScoreRequest.default(song.graph()), [tonal]
        ), seed


# Authored regions


@pytest.mark.parametrize("reason", ["", " a", "a ", "a\nb", "a\rb", 3])
def test_a_rejection_needs_one_line_of_reason(reason: object) -> None:
    with pytest.raises(ValueError, match=r"Rejected\.reason"):
        Rejected(cast("str", reason))


def test_a_rejection_keeps_its_reason() -> None:
    assert Rejected("not x or y").reason == "not x or y"


X, Y = Label("x"), Label("y")


def test_authored_regions_hold_every_region_within_their_end() -> None:
    layers = {
        "fake": ParsedLayer(Identifier("fake"), (ParsedRegion(BeatRegion(0, 4, "x"), X),)),
        "parts": TextLayer((BeatRegion(1, 2, "a"),)),
        "broken": LayerError(Identifier("fake2"), "RuntimeError: boom"),
    }
    authored = AuthoredRegions(4, layers)

    assert list(authored.layers) == ["fake", "parts", "broken"]
    with pytest.raises(TypeError):
        authored.layers["more"] = TextLayer((BeatRegion(0, 1, "a"),))  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    "layer",
    [
        ParsedLayer(Identifier("fake"), (ParsedRegion(BeatRegion(0, 4.5, "x"), X),)),
        TextLayer((BeatRegion(0, 1, "a"), BeatRegion(3, 5, "b"))),
    ],
    ids=["parsed", "text"],
)
def test_authored_regions_reject_a_region_ending_after_their_end(
    layer: ParsedLayer | TextLayer,
) -> None:
    with pytest.raises(ValueError, match="after the end"):
        AuthoredRegions(4, {"fake": layer})


@pytest.mark.parametrize(
    ("build", "problem"),
    [
        (lambda: AuthoredRegions(0, {}), "above 0"),
        (lambda: AuthoredRegions(math.inf, {}), "finite"),
        (lambda: AuthoredRegions(4, {"Fake": TextLayer((BeatRegion(0, 1, "a"),))}), "layer name"),
        (lambda: AuthoredRegions(4, {"fake": cast("TextLayer", "a")}), "ParsedLayer"),
        (lambda: TextLayer(()), "not be empty"),
        (lambda: TextLayer((BeatRegion(2, 3, "a"), BeatRegion(0, 1, "b"))), "in order"),
        (lambda: ParsedLayer(Identifier("fake"), ()), "not be empty"),
        (
            lambda: ParsedLayer(
                cast("Identifier", "a b"), (ParsedRegion(BeatRegion(0, 1, "x"), X),)
            ),
            "Id",
        ),
        (lambda: ParsedRegion(BeatRegion(0, 1, "x"), NOT_A_VALUE), "ReadingValue"),
        (lambda: LayerError(cast("Identifier", ""), "boom"), "Identifier"),
    ],
    ids=[
        "zero-end",
        "infinite-end",
        "uppercase-layer",
        "not-a-layer",
        "empty-text",
        "disorder",
        "empty-parsed",
        "bad-vocabulary",
        "not-a-value",
        "bad-error-vocabulary",
    ],
)
def test_authored_region_values_reject_broken_laws(
    build: Callable[[], object], problem: str
) -> None:
    with pytest.raises(ValueError, match=problem):
        build()


class FakeVocabulary:
    """Reads `x` and `y`, rejects other labels, and raises for `boom`."""

    def __init__(self, name: str = "fake", parse: Callable[[str], object] | None = None) -> None:
        self._name = Identifier(name)
        self._parse = parse

    @property
    def name(self) -> Identifier:
        return self._name

    @property
    def guide(self) -> str:
        return f"## {self._name}\n"

    def parse(self, text: str) -> ReadingValue | Rejected:
        if self._parse is not None:
            return cast("ReadingValue | Rejected", self._parse(text))
        if text == "boom":
            raise RuntimeError("boom")
        if text in ("x", "y"):
            return Label(text)
        return Rejected("not x or y")


def test_the_fake_vocabulary_is_a_vocabulary() -> None:
    assert isinstance(FakeVocabulary(), Vocabulary)


def marked(layers: dict[str, list[Region]]) -> Song:
    """A song ending at beat 4, with the given regions."""
    return Song(120, (KEYS,), regions=Regions(layers))


def test_interpreting_clips_regions_to_the_song_s_end() -> None:
    song = marked({"fake": [Region(0, 2, "x"), Region(2, 8, "y"), Region(9, 10, "x")]})

    authored = interpret_regions(ScoreRequest.default(song.graph()), [FakeVocabulary()])

    assert authored.end == 4
    assert authored.layers == {
        "fake": ParsedLayer(
            Identifier("fake"),
            (ParsedRegion(BeatRegion(0, 2, "x"), X), ParsedRegion(BeatRegion(2, 4, "y"), Y)),
        )
    }


def test_a_layer_no_vocabulary_reads_is_text() -> None:
    song = marked({"parts": [Region(0, 2, "boom")], "fake": [Region(0, 1, "x")]})

    authored = interpret_regions(ScoreRequest.default(song.graph()), [FakeVocabulary()])

    assert authored.layers["parts"] == TextLayer((BeatRegion(0, 2, "boom"),))
    assert isinstance(authored.layers["fake"], ParsedLayer)
    assert list(authored.layers) == ["parts", "fake"]


def test_interpreting_without_regions_gives_no_layers() -> None:
    assert interpret_regions(
        ScoreRequest.default(song(KEYS).graph()), [FakeVocabulary()]
    ) == AuthoredRegions(4, {})


def test_every_rejected_label_is_named_in_one_song_error() -> None:
    song = marked(
        {"fake": [Region(0, 1, "x"), Region(1, 2, "z")], "other": [Region(0, 1, "w")]},
    )

    with pytest.raises(SongError) as error:
        interpret_regions(
            ScoreRequest.default(song.graph()), [FakeVocabulary(), FakeVocabulary("other")]
        )

    assert error.value.problems == [
        "regions.fake[1]: 'z' is not a fake label: not x or y",
        "regions.other[0]: 'w' is not a other label: not x or y",
    ]


def test_a_vocabulary_that_raises_fails_only_its_layer() -> None:
    song = marked({"fake": [Region(0, 1, "x"), Region(1, 2, "boom")], "other": [Region(0, 1, "y")]})

    authored = interpret_regions(
        ScoreRequest.default(song.graph()), [FakeVocabulary(), FakeVocabulary("other")]
    )

    assert authored.layers["fake"] == LayerError(Identifier("fake"), "RuntimeError: boom")
    assert authored.layers["other"] == ParsedLayer(
        Identifier("other"), (ParsedRegion(BeatRegion(0, 1, "y"), Y),)
    )


@pytest.mark.parametrize("result", [None, "x", NotAValue("x")], ids=["none", "str", "object"])
def test_a_vocabulary_returning_neither_value_nor_rejection_fails_its_layer(
    result: object,
) -> None:
    song = marked({"fake": [Region(0, 1, "x")]})

    authored = interpret_regions(
        ScoreRequest.default(song.graph()), [FakeVocabulary(parse=lambda _: result)]
    )

    layer = authored.layers["fake"]
    assert isinstance(layer, LayerError)
    assert layer.vocabulary == "fake"
    assert "neither a ReadingValue nor Rejected" in layer.detail


def test_authored_regions_have_a_json_form() -> None:
    song = marked(
        {
            "fake": [Region(0, 1, "x"), Region(1.5, 6, "y")],
            "parts": [Region(0, 2, "intro")],
            "other": [Region(0, 1, "boom")],
        }
    )

    authored = interpret_regions(
        ScoreRequest.default(song.graph()), [FakeVocabulary(), FakeVocabulary("other")]
    )

    assert regions_to_data(authored) == {
        "fake": {
            "vocabulary": "fake",
            "regions": [
                {"start": 0, "end": 1, "text": "x", "value": {"label": "x"}},
                {"start": 1.5, "end": 4, "text": "y", "value": {"label": "y"}},
            ],
        },
        "parts": {"vocabulary": None, "regions": [{"start": 0, "end": 2, "text": "intro"}]},
        "other": {"vocabulary": "other", "error": "RuntimeError: boom"},
    }


# Check results


@pytest.mark.parametrize("check", ["contradicts", Rejected("no"), 1, True])
def test_a_parsed_region_refuses_a_check_that_is_not_a_result(check: object) -> None:
    with pytest.raises(ValueError, match=r"ParsedRegion\.check"):
        ParsedRegion(BeatRegion(0, 1, "x"), X, check)  # ty: ignore[invalid-argument-type]


def test_a_parsed_region_holds_a_result_or_none() -> None:
    assert ParsedRegion(BeatRegion(0, 1, "x"), X).check is None
    for check in (Agrees(), Contradicts("the notes differ"), Unchecked("nothing sounds")):
        assert ParsedRegion(BeatRegion(0, 1, "x"), X, check).check == check


@pytest.mark.parametrize("text", ["", " ", "a\nb", " a", 5, None])
def test_a_contradiction_and_an_unchecked_result_need_one_line_of_text(text: object) -> None:
    with pytest.raises(ValueError, match=r"Contradicts\.detail"):
        Contradicts(text)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match=r"Unchecked\.reason"):
        Unchecked(text)  # ty: ignore[invalid-argument-type]


def test_checks_and_flags_have_a_json_form() -> None:
    def parsed(beat: float, check: object, deliberate: bool = False) -> ParsedRegion:
        region = BeatRegion(beat, beat + 1, "x", deliberate=deliberate)
        return ParsedRegion(region, X, check)  # ty: ignore[invalid-argument-type]

    layer = ParsedLayer(
        Identifier("fake"),
        (
            parsed(0, None),
            parsed(1, Agrees()),
            parsed(2, Contradicts("the notes differ")),
            parsed(3, Unchecked("nothing sounds")),
            parsed(4, Contradicts("the notes differ"), deliberate=True),
            parsed(5, Agrees(), deliberate=True),
            parsed(6, None, deliberate=True),
        ),
    )
    text = TextLayer((BeatRegion(0, 1, "intro"), BeatRegion(1, 2, "verse", deliberate=True)))

    data = regions_to_data(AuthoredRegions(8, {"fake": layer, "parts": text}))

    value = {"label": "x"}
    assert data == {
        "fake": {
            "vocabulary": "fake",
            "regions": [
                {"start": 0, "end": 1, "text": "x", "value": value},
                {"start": 1, "end": 2, "text": "x", "value": value, "check": "agrees"},
                {
                    "start": 2,
                    "end": 3,
                    "text": "x",
                    "value": value,
                    "check": "contradicts",
                    "detail": "the notes differ",
                },
                {
                    "start": 3,
                    "end": 4,
                    "text": "x",
                    "value": value,
                    "check": "unchecked",
                    "detail": "nothing sounds",
                },
                {
                    "start": 4,
                    "end": 5,
                    "text": "x",
                    "value": value,
                    "check": "contradicts",
                    "detail": "the notes differ",
                    "deliberate": True,
                },
                {
                    "start": 5,
                    "end": 6,
                    "text": "x",
                    "value": value,
                    "check": "agrees",
                    "deliberate": True,
                },
                {"start": 6, "end": 7, "text": "x", "value": value, "deliberate": True},
            ],
        },
        "parts": {
            "vocabulary": None,
            "regions": [
                {"start": 0, "end": 1, "text": "intro"},
                {"start": 1, "end": 2, "text": "verse", "deliberate": True},
            ],
        },
    }
