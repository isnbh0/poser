"""The content-key properties: a key covers exactly what its artifact holds, so each input moves
its key, unchanged inputs reproduce it, and a record cannot exist without its keys.

The dimensions are the ones an edit can touch: a note event, a preset byte, a plugin version, the
analysis definition, a comment in the song text, and the song file's name.
"""

import dataclasses
import inspect
from importlib import metadata
from pathlib import Path
from typing import cast, override

import pytest
from fakes import (
    FakeEffect,
    FakeInstrument,
    FakeMeasurer,
    FakeMixer,
    FakeRecordWriter,
    FakeRenderStore,
    FakeSound,
    FakeVisualizer,
    NpyAudioFiles,
    TempScratch,
)
from helpers import mix_key_of

from poser.adapters import measuring
from poser.core.analysis import (
    AnalysisTools,
    _mix_definition,
    analysis_definition,
    analyze_song,
)
from poser.core.automation import Lane, Point
from poser.core.cache import StemRef, TrackInput, mix_key, record_key, unit_key
from poser.core.graph import EffectNode, InstrumentNode, Wire
from poser.core.jsonvalue import JsonValue
from poser.core.loading import LoadedSong
from poser.core.names import Identifier, NodeName, SongId
from poser.core.performance import perform
from poser.core.planning import Unplanned, plan, resolve_all
from poser.core.ports import SongStore
from poser.core.rendering import Rendered, render_song
from poser.core.report import BANDS, CompleteReport, IncompleteReport
from poser.core.song import Graph, Note, Song, Track
from poser.core.timeline import Markers, Window

SONG_ID = SongId("songs/demo.yaml")
BAR = (Note(at=0, pitch=60, length=4, velocity=100),)
KEY_A = "a" * 64


def make_song(*, pitch: int = 60, pad: str = "pad") -> Song:
    return Song(
        bpm=120,
        tracks=(
            Track("lead", "fake", BAR),
            Track("bass", f"fake:{pad}", (Note(at=0, pitch=pitch, length=4, velocity=100),)),
        ),
    )


class CommentingRecordWriter(FakeRecordWriter):
    """The same songs, serialized with one more comment line: a comment-only edit."""

    def __init__(self, comment: str) -> None:
        self.comment = comment

    @override
    def dump(self, song: Song | Graph) -> str:
        return f"{super().dump(song)}\n# {self.comment}\n"


class Harness:
    """Fakes for every port the analysis uses, with the song's stems rendered."""

    def __init__(self, tmp_path: Path, song: Song | None = None) -> None:
        self.instrument = FakeInstrument(
            "fake",
            {
                None: FakeSound(amplitude=0.5),
                "pad": FakeSound("a pad", "pad", 0.2),
                "padded": FakeSound("a padded pad", "padded", 0.25),
            },
        )
        self.renders = FakeRenderStore(tmp_path / "renders")
        self.store = self.renders.song(SONG_ID)
        self.audio_files = NpyAudioFiles()
        self.tools = AnalysisTools(FakeMixer(), FakeMeasurer(), FakeVisualizer())
        self.render(song or make_song())

    @property
    def instruments(self) -> dict[Identifier, FakeInstrument]:
        return {self.instrument.name: self.instrument}

    def render(self, song: Song) -> None:
        results = render_song(
            LoadedSong(song),
            self.renders,
            SONG_ID,
            self.instruments,
            self.audio_files,
            scratch=TempScratch(),
            force=False,
            decoders=(),
            song_dir=Path(),
        )
        assert all(isinstance(result, Rendered) for result in results)

    def analyze(
        self,
        song: Song | None = None,
        *,
        song_name: str = "demo",
        writer: FakeRecordWriter | None = None,
    ) -> CompleteReport:
        report = analyze_song(
            LoadedSong(song or make_song()),
            song_name,
            self.renders,
            SONG_ID,
            self.instruments,
            self.audio_files,
            writer or FakeRecordWriter(),
            self.tools,
            decoders=(),
            song_dir=Path(),
        ).report
        assert isinstance(report, CompleteReport), report
        return report


class DefinedMeasurer(FakeMeasurer):
    """The harness's fixed levels, under an analysis definition a test names."""

    def __init__(self, definition: JsonValue) -> None:
        super().__init__()
        self._definition = definition

    @property
    @override
    def definition(self) -> JsonValue:
        return self._definition


class NewerLibrary(FakeMeasurer):
    """The same levels, as a newer measuring library would claim to make them."""

    @property
    @override
    def definition(self) -> JsonValue:
        base = cast("dict[str, JsonValue]", super().definition)
        versions = dict(cast("dict[str, JsonValue]", base["versions"]), pyloudnorm="9.9")
        return {"name": base["name"], "versions": versions}


def keys_of(schema: int, definition: JsonValue, mix: str | None, sha: str, name: str) -> str:
    return record_key(schema, definition, mix, sha, name)


RECORD_INPUTS = tuple[int, JsonValue, str | None, str, str]


# The key functions: one input, one key.


@pytest.mark.parametrize(
    ("stem_keys", "more"),
    [
        ([KEY_A], ["c" * 64]),
        ([KEY_A, "b" * 64], [KEY_A, "c" * 64]),
        ([KEY_A], [KEY_A, "b" * 64]),
    ],
    ids=["one-of-one", "one-of-two", "count"],
)
def test_a_stem_key_is_part_of_a_mix_key(stem_keys: list[str], more: list[str]) -> None:
    assert mix_key([0.0 for _ in stem_keys], stem_keys) != mix_key([0.0 for _ in more], more)


def test_a_gain_and_its_order_are_part_of_a_mix_key() -> None:
    keys = [KEY_A, "b" * 64]
    flat = mix_key([0.0, -3.0], keys)
    assert mix_key([0.0, -6.0], keys) != flat
    assert mix_key([-3.0, 0.0], keys) != flat
    # The caller normalizes, as the analysis does with `float(gain)`.
    assert mix_key([0.0, -3.0], keys) == mix_key([float(0), -3.0], keys)


def test_unchanged_mix_inputs_reproduce_one_mix_key() -> None:
    keys = [KEY_A, "b" * 64]
    assert mix_key([-3.0, 0.0], keys) == mix_key([-3.0, 0.0], keys)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((1, {}, KEY_A, "s", "n"), (2, {}, KEY_A, "s", "n")),
        ((1, {}, KEY_A, "s", "n"), (1, {"x": 1}, KEY_A, "s", "n")),
        ((1, {}, KEY_A, "s", "n"), (1, {}, "b" * 64, "s", "n")),
        ((1, {}, KEY_A, "s", "n"), (1, {}, None, "s", "n")),
        ((1, {}, KEY_A, "s", "n"), (1, {}, KEY_A, "t", "n")),
        ((1, {}, KEY_A, "s", "n"), (1, {}, KEY_A, "s", "m")),
    ],
    ids=[
        "schema_version",
        "analysis_definition",
        "mix_key",
        "no_mix",
        "song_sha256",
        "song_name",
    ],
)
def test_one_record_key_input_changes_the_record_key(
    left: RECORD_INPUTS, right: RECORD_INPUTS
) -> None:
    assert keys_of(*left) != keys_of(*right)


def test_unchanged_record_inputs_reproduce_one_record_key() -> None:
    assert keys_of(1, {}, KEY_A, "s", "n") == keys_of(1, {}, KEY_A, "s", "n")


def test_a_record_key_refuses_an_unsound_input() -> None:
    with pytest.raises(ValueError, match="schema_version"):
        keys_of(0, {}, KEY_A, "s", "n")
    with pytest.raises(ValueError, match="mix_key"):
        keys_of(1, {}, "nope", "s", "n")
    with pytest.raises(ValueError, match="song_name"):
        keys_of(1, {}, KEY_A, "s", "")
    with pytest.raises(ValueError, match="stem 0"):
        mix_key([0.0], ["nope"])


# The analysis: what each editable dimension moves.


def test_one_dimension_at_a_time_moves_what_it_covers(tmp_path: Path) -> None:
    baseline = Harness(tmp_path)
    first = baseline.analyze()

    baseline.render(make_song(pitch=62))
    note_moved = baseline.analyze(make_song(pitch=62))
    assert note_moved.mix_key != first.mix_key
    assert note_moved.record_key != first.record_key

    baseline.render(make_song(pad="padded"))
    preset_moved = baseline.analyze(make_song(pad="padded"))
    assert preset_moved.mix_key != first.mix_key

    baseline.instrument = FakeInstrument(
        "fake",
        {None: FakeSound(amplitude=0.5), "pad": FakeSound("a pad", "pad", 0.2)},
        adapter_version="2",
    )
    baseline.render(make_song())
    version_moved = baseline.analyze()
    assert version_moved.mix_key != first.mix_key
    assert version_moved.record_key != first.record_key

    definition = dict(
        cast("dict[str, JsonValue]", baseline.tools.measurer.definition), changed=True
    )
    baseline.tools = dataclasses.replace(baseline.tools, measurer=DefinedMeasurer(definition))
    definition_moved = baseline.analyze()
    # The analysis definition is not a mix input: the mix key survives it.
    assert definition_moved.record_key != version_moved.record_key
    assert definition_moved.mix_key == version_moved.mix_key


def test_the_definition_assembles_the_tools_identities_and_the_bands() -> None:
    tools = AnalysisTools(FakeMixer(), FakeMeasurer(), FakeVisualizer())

    assert analysis_definition(tools) == {
        "mixer": tools.mixer.definition,
        "measurer": tools.measurer.definition,
        "visualizer": tools.visualizer.definition,
        "bands": {name: list(band) for name, band in BANDS.items()},
        "dropouts": {"window_s": 0.01, "hop_s": 0.001, "min_s": 0.05, "silence_dbfs": -60.0},
        "markers": {"span_s": 0.25},
    }


def test_a_bumped_library_version_takes_a_new_record(tmp_path: Path) -> None:
    """The adapters' library versions are part of the analysis identity: an upgrade stops the
    old record matching, so the song's next analysis measures again instead of replaying it."""
    harness = Harness(tmp_path)
    before = harness.analyze()

    harness.tools = dataclasses.replace(harness.tools, measurer=NewerLibrary())
    after = harness.analyze()

    assert after.record_key != before.record_key
    assert after.mix_key == before.mix_key
    assert not after.reused
    assert harness.store.record_path(after.record_key).is_dir()


def test_the_real_measurer_reads_its_libraries_versions_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The definition's versions come from the installed distributions, read at identity time,
    so an upgraded library moves the identity that stops old records matching."""
    measurer = measuring.StandardMeasurer()
    definition = measurer.definition
    versions = cast("dict[str, object]", definition)["versions"]
    assert set(cast("dict[str, object]", versions)) == {"numpy", "pyloudnorm", "scipy"}

    real = metadata.version

    def newer(name: str) -> str:
        return "9.9.9" if name == "pyloudnorm" else real(name)

    with monkeypatch.context() as patched:
        patched.setattr(measuring.metadata, "version", newer)
        assert measurer.definition != definition


def test_unchanged_inputs_reproduce_both_keys_and_reuse(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    first = harness.analyze()

    again = harness.analyze()

    assert again.mix_key == first.mix_key
    assert again.record_key == first.record_key
    assert again.reused


def test_a_comment_only_edit_is_a_new_record_and_never_a_refusal(tmp_path: Path) -> None:
    """The song text is in the record's bytes and its key, so a comment-only edit addresses a new
    record and publishes it, where a narrower key would refuse the benign edit."""
    harness = Harness(tmp_path)
    plain = harness.analyze()

    commented = harness.analyze(writer=CommentingRecordWriter("a comment"))

    assert commented.mix_key == plain.mix_key
    assert commented.record_key != plain.record_key
    assert not commented.reused
    assert harness.store.record_path(commented.record_key).is_dir()


def test_a_renamed_song_file_is_a_new_record_and_never_a_refusal(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    plain = harness.analyze()

    renamed = harness.analyze(song_name="renamed")

    assert renamed.mix_key == plain.mix_key
    assert renamed.record_key != plain.record_key
    assert harness.store.record_path(renamed.record_key).is_dir()


def test_the_record_assembly_takes_its_keys() -> None:
    """A record without its keys cannot be constructed: the constructor takes them, required."""
    for report in (CompleteReport, IncompleteReport):
        parameter = inspect.signature(report).parameters["record_key"]
        assert parameter.default is inspect.Parameter.empty
    complete = inspect.signature(CompleteReport).parameters["mix_key"]
    assert complete.default is inspect.Parameter.empty
    write = inspect.signature(SongStore.write_record).parameters["record_key"]
    assert write.kind is inspect.Parameter.KEYWORD_ONLY
    assert write.default is inspect.Parameter.empty


def test_an_incomplete_report_has_no_mix_key() -> None:
    fields = {field.name for field in dataclasses.fields(IncompleteReport)}
    assert "mix_key" not in fields


# The render span: what a window pins.


def unit_keys_of(song: Song) -> dict[str, str]:
    graph = song.graph()
    return {
        node.name: unit_key(TrackInput(KEY_A, perform(graph, node)))
        for node in graph.instrument_nodes
    }


def two_tracks(last: float, window: Window | None, early: Note | None = None) -> Song:
    a_notes = (Note(at=0, pitch=60, length=1, velocity=100),)
    b_notes = (Note(at=last, pitch=64, length=1, velocity=100),)
    return Song(
        bpm=120,
        tracks=(
            Track("a", "fake", (early, *a_notes) if early else a_notes),
            Track("b", "fake", b_notes),
        ),
        window=window,
    )


def test_with_a_window_moving_the_last_note_leaves_the_other_track_cached() -> None:
    window = Window(0, 20)
    before, after = unit_keys_of(two_tracks(4, window)), unit_keys_of(two_tracks(8, window))
    assert before["a"] == after["a"]
    assert before["b"] != after["b"]


def test_without_a_window_moving_the_last_note_changes_the_other_track_key() -> None:
    before, after = unit_keys_of(two_tracks(4, None)), unit_keys_of(two_tracks(8, None))
    assert before["a"] != after["a"]


def test_moving_the_window_start_keeps_unit_keys_and_changes_the_mix_key() -> None:
    def song(start: str) -> Song:
        early = Note(at="-1s", pitch=62, length=1, velocity=100)
        return two_tracks(4, Window(start, "10s"), early)

    first, second = song("0s"), song("0.5s")
    assert unit_keys_of(first) == unit_keys_of(second)
    keys = {NodeName("a"): KEY_A, NodeName("b"): "b" * 64}
    assert mix_key_of(first.graph(), keys) != mix_key_of(second.graph(), keys)


# Gain lanes: a wire's lane keys the effect it feeds, by the samples the lane resolves to.


def bus_keys(send: Lane | float, markers: Markers) -> dict[str, str]:
    """The unit keys of a lead, a kick, and the bus they feed, the kick through `send`."""
    nodes = (
        InstrumentNode("lead", sound="fake", notes=BAR),
        InstrumentNode("kick", sound="fake", notes=BAR),
        EffectNode("bus", effect="sum"),
    )
    wires = (Wire("lead", "bus", "audio"), Wire("kick", "bus", "audio", gain=send))
    graph = Graph(120, nodes, wires, markers=markers)
    instrument = FakeInstrument("fake", {None: FakeSound(amplitude=0.5)})
    resolutions = resolve_all(
        graph,
        {instrument.name: instrument},
        {Identifier("sum"): FakeEffect("sum", identity="sum")},
        decoders=(),
        song_dir=Path(),
    )
    keys: dict[str, str] = {}
    for name in ("lead", "kick", "bus"):
        unit, _ = plan(graph, resolutions).place(name)
        assert not isinstance(unit, Unplanned)
        keys[name] = unit.key
    return keys


def duck(start: str) -> Lane:
    return Lane((Point(start, 0.0, "linear"), Point("catch + 1", -12.0)))


def test_moving_a_marker_a_wire_lane_hangs_on_changes_the_downstream_key_only() -> None:
    before = bus_keys(duck("catch"), Markers({"catch": 1}))
    after = bus_keys(duck("catch"), Markers({"catch": 2}))

    assert before["lead"] == after["lead"]
    assert before["kick"] == after["kick"]
    assert before["bus"] != after["bus"]


def test_a_lane_in_marker_terms_and_in_absolute_time_key_alike() -> None:
    markers = Markers({"catch": 1})
    relative = Lane((Point("catch - 69ms", 0.0, "linear"), Point("catch + 1", -12.0)))
    absolute = Lane((Point("0.431s", 0.0, "linear"), Point("1.0s", -12.0)))

    assert bus_keys(relative, markers) == bus_keys(absolute, markers)


def test_a_static_wire_gain_keeps_one_key_and_a_lane_does_not_share_it() -> None:
    markers = Markers({"catch": 1})
    # The shapes a static gain hashed to before lanes existed.
    assert StemRef(KEY_A, 0, -3.0).to_data() == [KEY_A, 0, -3.0]
    song = Song(120, (Track("lead", "fake", BAR, gain=-3.0), Track("bass", "fake", BAR)))
    timeline = song.graph().timeline
    assert _mix_definition(song.graph()) == {
        "faders": [-3.0, 0.0],
        "window_offset": timeline.window_offset,
        "window_frames": timeline.window_frames,
    }
    assert bus_keys(-3.0, markers)["bus"] != bus_keys(duck("catch"), markers)["bus"]
