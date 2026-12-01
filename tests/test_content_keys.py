"""The content-key properties: a key covers exactly what its artifact holds, so each input moves
its key, unchanged inputs reproduce it, and a record cannot exist without its keys.

The dimensions are the ones an edit can touch: a note event, a preset byte, a plugin version, the
analysis definition, a comment in the song text, and the song file's name.
"""

import dataclasses
import inspect
from pathlib import Path
from typing import cast, override

import pytest
from fakes import (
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

from poser.core import analysis
from poser.core.analysis import ANALYSIS_DEFINITION, AnalysisTools, analyze_song
from poser.core.cache import mix_key, record_key
from poser.core.jsonvalue import JsonValue
from poser.core.loading import LoadedSong
from poser.core.names import Identifier, SongId
from poser.core.ports import SongStore
from poser.core.rendering import Rendered, render_song
from poser.core.report import CompleteReport, IncompleteReport
from poser.core.song import Graph, Note, Song, Track

SONG_ID = SongId("songs/demo.yaml")
BAR = (Note(beat=0, pitch=60, length=4, velocity=100),)
KEY_A = "a" * 64


def make_song(*, pitch: int = 60, pad: str = "pad") -> Song:
    return Song(
        bpm=120,
        tracks=(
            Track("lead", "fake", BAR),
            Track("bass", f"fake:{pad}", (Note(beat=0, pitch=pitch, length=4, velocity=100),)),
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
        )
        assert isinstance(report, CompleteReport), report
        return report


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
    # The caller normalizes, as the analysis does with `float(gain_db)`.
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

    with pytest.MonkeyPatch.context() as patched:
        definition = dict(cast("dict[str, JsonValue]", ANALYSIS_DEFINITION), changed=True)
        patched.setattr(analysis, "ANALYSIS_DEFINITION", definition)
        definition_moved = baseline.analyze()
    # The analysis definition is not a mix input: the mix key survives it.
    assert definition_moved.record_key != version_moved.record_key
    assert definition_moved.mix_key == version_moved.mix_key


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
