"""Tests for the render store on the filesystem."""

import json
import os
import sys
from collections.abc import Callable, Collection, Generator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import cast, override

import pytest
from contracts import check_render_store_contract
from fakes import (
    FakeInstrument,
    FakeMeasurer,
    FakeMixer,
    FakeRecordWriter,
    FakeSound,
    FakeVisualizer,
    NpyAudioFiles,
    TempScratch,
)
from interpreter import start_python
from links import LINK_KINDS, make_link

from poser.adapters.filestore import (
    DEEPEST_DIRECTORY,
    DRAFT_PREFIX,
    LOCK_NAME,
    RECORD_DRAFT_PREFIX,
    SONGS_LOCK_NAME,
    FileRenderStore,
    FileSongStore,
    FileUnitDraft,
)
from poser.adapters.filesystem import FileSystem, native
from poser.cli.workspace import Workspace
from poser.core.analysis import AnalysisTools, analyze_song
from poser.core.loading import LoadedSong
from poser.core.names import Identifier, SongId, Suffix
from poser.core.paths import PathLimit, PathUnit, is_link
from poser.core.planning import Unplanned, plan, resolve_all
from poser.core.ports import Instrument, SongBusyError, StemMeta
from poser.core.rendering import Rendered, SongResult, render_song
from poser.core.report import CompleteReport, Report
from poser.core.song import Note, Song, Track
from poser.core.statuses import StemStatus

WAV, PNG, NPY, YAML = Suffix(".wav"), Suffix(".png"), Suffix(".npy"), Suffix(".yaml")
KEY_A, KEY_B, KEY_C = "a" * 64, "b" * 64, "c" * 64
RECORD_A, RECORD_B, RECORD_C = "d" * 64, "e" * 64, "f" * 64
SONG_ID = SongId("songs/demo.yaml")
BAR = (Note(at=0, pitch=60, length=4, velocity=100),)
LONG_BAR = (Note(at=0, pitch=60, length=8, velocity=100),)


class WriteInterruptedError(Exception):
    """Stands in for a failure while a unit or record is written."""


def publish(song: FileSongStore, key: str, *stems: bytes) -> None:
    """Publish a unit holding `stems`, each rendered at -6 dBFS."""
    with song.write_unit(key) as draft:
        for index, data in enumerate(stems):
            draft.stem_path(index).write_bytes(data)
            draft.describe(index, StemStatus.RENDERED, -6.0)


def interrupt_unit(song: FileSongStore, key: str) -> None:
    with song.write_unit(key) as draft:
        draft.stem_path(0).write_bytes(b"partial")
        draft.describe(0, StemStatus.RENDERED, -6.0)
        raise WriteInterruptedError


def interrupt_record(song: FileSongStore, key: str) -> None:
    with song.write_record("song", YAML, record_key=key, latest=True) as record:
        record.path("report.json").write_text("partial", encoding="utf-8", newline="\n")
        raise WriteInterruptedError


def describe_second_stem_only(song: FileSongStore) -> None:
    with song.write_unit(KEY_A) as draft:
        draft.stem_path(1).write_bytes(b"stem")
        draft.describe(1, StemStatus.RENDERED, -6.0)


def drafts(directory: Path) -> list[Path]:
    return [path for path in directory.rglob("*") if path.name.startswith((".tmp-", "latest.tmp-"))]


def renders(tmp_path: Path) -> FileRenderStore:
    return FileRenderStore(tmp_path / "renders", WAV, native())


def files_under(directory: Path) -> set[str]:
    """Return the files under `directory` by relative path, without following links."""
    found: set[str] = set()
    for path in directory.iterdir():
        if is_link(path):
            continue
        if path.is_dir():
            found |= {f"{path.name}/{inner}" for inner in files_under(path)}
        elif path.is_file():
            found.add(path.name)
    return found


def leads_to(link: Path, record: Path) -> bool:
    """Whether `link` is a link that leads to the record directory `record`."""
    return is_link(link) and link.resolve() == record.resolve()


def run(store: FileSongStore) -> None:
    """Take and release the song's lock, as every run does."""
    with store.lock():
        pass


def test_file_render_store_meets_the_render_store_contract(tmp_path: Path) -> None:
    check_render_store_contract(lambda root: FileRenderStore(root, WAV, native()), tmp_path)


def test_file_render_store_keeps_the_documented_layout(tmp_path: Path) -> None:
    store = renders(tmp_path)
    song = store.song(SongId("songs/demo.yaml"))
    with song.lock():
        publish(song, KEY_A, b"lead", b"bass")
        with song.write_record("song text", YAML, record_key=RECORD_A, latest=True) as record:
            for relative in ("images/node-0.png", "images/mix.png", "audio/mix.wav"):
                record.path(relative).write_bytes(b"file")
            record.path("report.json").write_text("report", encoding="utf-8", newline="\n")
    preview = store.preview_path(Identifier("serum"), Identifier("pad"))
    preview.write_bytes(b"preview")

    song_dir = tmp_path / "renders" / "songs" / "demo.yaml"
    assert song.record_path(RECORD_A) == song_dir / "records" / RECORD_A
    assert files_under(tmp_path / "renders") == {
        ".songs.lock",
        "songs/demo.yaml/.lock",
        f"songs/demo.yaml/objects/{KEY_A}/meta.json",
        f"songs/demo.yaml/objects/{KEY_A}/0.wav",
        f"songs/demo.yaml/objects/{KEY_A}/1.wav",
        f"songs/demo.yaml/records/{RECORD_A}/song.yaml",
        f"songs/demo.yaml/records/{RECORD_A}/report.json",
        f"songs/demo.yaml/records/{RECORD_A}/audio/mix.wav",
        f"songs/demo.yaml/records/{RECORD_A}/images/node-0.png",
        f"songs/demo.yaml/records/{RECORD_A}/images/mix.png",
        ".sound-previews/serum/pad.wav",
    }
    assert leads_to(song_dir / "latest", song.record_path(RECORD_A))
    assert (song_dir / "latest" / "report.json").read_text(encoding="utf-8") == "report"
    assert (song_dir / "objects" / KEY_A / "meta.json").read_text(encoding="utf-8") == (
        '{"stems": [{"status": "rendered", "peak_dbfs": -6.0}, '
        '{"status": "rendered", "peak_dbfs": -6.0}]}\n'
    )
    assert store.protected_roots() == ((tmp_path / "renders").resolve(),)


def test_a_unit_is_found_only_once_published(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    assert song.find(KEY_A) is None
    with song.write_unit(KEY_A) as draft:
        draft.stem_path(0).write_bytes(b"stem")
        draft.describe(0, StemStatus.SILENT, -90.0)
        assert song.find(KEY_A) is None
    unit = song.find(KEY_A)
    assert unit is not None
    assert unit.stems() == (StemMeta(StemStatus.SILENT, -90.0),)
    assert unit.stem_path(0).read_bytes() == b"stem"


def test_an_exception_leaves_no_unit_and_no_draft(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    with pytest.raises(WriteInterruptedError):
        interrupt_unit(song, KEY_A)
    assert song.find(KEY_A) is None
    assert not drafts(tmp_path)
    assert not (tmp_path / "renders" / "songs" / "a.yaml" / "objects" / KEY_A).exists()


def test_a_unit_that_does_not_describe_every_stem_is_refused(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    with pytest.raises(ValueError, match="from 0 up"):
        describe_second_stem_only(song)
    with pytest.raises(ValueError, match="no stem"), song.write_unit(KEY_A) as draft:
        draft.describe(0, StemStatus.RENDERED, -6.0)
    assert song.find(KEY_A) is None
    assert not drafts(tmp_path)


@pytest.mark.parametrize("damage", ["no meta", "bad meta", "extra stem", "missing stem"], ids=str)
def test_a_damaged_unit_is_not_found(tmp_path: Path, damage: str) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    publish(song, KEY_A, b"one", b"two")
    unit = tmp_path / "renders" / "songs" / "a.yaml" / "objects" / KEY_A
    match damage:
        case "no meta":
            (unit / "meta.json").unlink()
        case "bad meta":
            (unit / "meta.json").write_text(
                '{"stems": [{"status": "lost", "peak_dbfs": 0}]}', encoding="utf-8", newline="\n"
            )
        case "extra stem":
            (unit / "2.wav").write_bytes(b"three")
        case _:
            (unit / "1.wav").unlink()
    assert song.find(KEY_A) is None
    # A render publishes over the damaged unit.
    publish(song, KEY_A, b"fresh")
    found = song.find(KEY_A)
    assert found is not None
    assert found.stem_path(0).read_bytes() == b"fresh"


def test_a_unit_that_records_its_timing_publishes_it(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    with song.write_unit(KEY_A) as draft:
        draft.stem_path(0).write_bytes(b"stem")
        draft.describe(0, StemStatus.RENDERED, -6.0)
        draft.time(0.25, 2.5)
    unit = song.find(KEY_A)
    assert unit is not None
    published = tmp_path / "renders" / "songs" / "a.yaml" / "objects" / KEY_A / "meta.json"
    meta = json.loads(published.read_text(encoding="utf-8"))
    assert meta == {
        "stems": [{"status": "rendered", "peak_dbfs": -6.0}],
        "timing": {"seconds": 0.25, "audio_seconds": 2.5},
    }


def test_a_meta_carrying_the_timing_object_is_still_found(tmp_path: Path) -> None:
    """The regression: `_parse_meta` once refused anything but bare `stems`, so a timing-bearing
    unit was never found and rendered again forever."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    publish(song, KEY_A, b"stem")
    meta = tmp_path / "renders" / "songs" / "a.yaml" / "objects" / KEY_A / "meta.json"
    meta.write_text(
        json.dumps(
            {
                "stems": [{"status": "rendered", "peak_dbfs": -6.0}],
                "timing": {"seconds": 0.5, "audio_seconds": 2.5},
            },
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    assert song.find(KEY_A) is not None


@pytest.mark.parametrize(
    "timing",
    [
        '{"seconds": 0.5}',
        '{"audio_seconds": 2.5}',
        '{"seconds": 0.5, "audio_seconds": 2.5, "frames": 120000}',
        '{"seconds": "0.5", "audio_seconds": 2.5}',
        '{"seconds": 0.5, "audio_seconds": null}',
        "0.5",
    ],
    ids=str,
)
def test_a_meta_with_a_broken_timing_object_is_not_found(tmp_path: Path, timing: str) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    publish(song, KEY_A, b"stem")
    meta = tmp_path / "renders" / "songs" / "a.yaml" / "objects" / KEY_A / "meta.json"
    meta.write_text(
        json.dumps({"stems": [{"status": "rendered", "peak_dbfs": -6.0}]})[:-1]
        + f', "timing": {timing}}}'
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    assert song.find(KEY_A) is None


def time_with(song: FileSongStore, audio_seconds: object) -> None:
    """Publish a unit whose timing records `audio_seconds` as its audio's duration."""
    with song.write_unit(KEY_A) as draft:
        draft.stem_path(0).write_bytes(b"stem")
        draft.describe(0, StemStatus.RENDERED, -6.0)
        draft.time(0.25, cast("float", audio_seconds))


@pytest.mark.parametrize("audio_seconds", [-2.5, float("nan"), float("inf"), "2.5"])
def test_a_unit_timing_refuses_a_value_that_is_not_finite_seconds(
    tmp_path: Path, audio_seconds: object
) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    with pytest.raises(ValueError, match="finite number of seconds"):
        time_with(song, audio_seconds)
    assert song.find(KEY_A) is None
    assert not drafts(tmp_path)


def test_find_refuses_a_key_that_is_not_a_digest(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    with pytest.raises(ValueError, match="64 lowercase hex"):
        song.find("../../escape")


def test_drafts_are_never_found_and_sweep_deletes_them(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    song_dir = tmp_path / "renders" / "songs" / "a.yaml"
    unit_draft = song_dir / "objects" / ".tmp-left"
    unit_draft.mkdir(parents=True)
    (unit_draft / "meta.json").write_text(
        '{"stems": [{"status": "rendered", "peak_dbfs": 0}]}', encoding="utf-8", newline="\n"
    )
    (unit_draft / "0.wav").write_bytes(b"stem")
    record_draft = song_dir / "records" / ".tmp-left"
    record_draft.mkdir(parents=True)
    (record_draft / "song.yaml").write_text("song", encoding="utf-8", newline="\n")
    legacy_draft = song_dir / "history" / ".tmp-left"
    legacy_draft.mkdir(parents=True)
    native().make_link(song_dir / "latest.tmp-left", "records/.tmp-left")
    with song.lock():
        with song.write_record("song", YAML, record_key=RECORD_A, latest=True):
            pass
        song.sweep()
    assert not drafts(tmp_path)
    assert song.record_path(RECORD_A).is_dir()


def test_publishing_identical_stem_bytes_is_a_no_op(tmp_path: Path) -> None:
    """Bytes under a key never change: identical stems keep the object, untouched."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    publish(song, KEY_A, b"one", b"two")
    directory = tmp_path / "renders" / "songs" / "a.yaml" / "objects" / KEY_A
    before = directory.stat().st_mtime_ns
    publish(song, KEY_A, b"one", b"two")
    assert directory.stat().st_mtime_ns == before, "a no-op touched the published object"
    unit = song.find(KEY_A)
    assert unit is not None
    assert [unit.stem_path(index).read_bytes() for index in range(2)] == [b"one", b"two"]
    assert not drafts(tmp_path)


def test_publishing_different_stem_bytes_under_a_key_is_refused(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    publish(song, KEY_A, b"one", b"two")
    with pytest.raises(ValueError, match=f"unit {KEY_A}.*0.wav disagrees"):
        publish(song, KEY_A, b"other", b"two")
    unit = song.find(KEY_A)
    assert unit is not None
    assert [unit.stem_path(index).read_bytes() for index in range(2)] == [b"one", b"two"]
    assert not drafts(tmp_path)


def test_a_damaged_unit_is_swapped_out_when_published_again(tmp_path: Path) -> None:
    """A directory that is not a complete unit holds no bytes to protect: publishing the key
    again replaces it, so a damaged object heals."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    publish(song, KEY_A, b"one", b"two")
    unit = tmp_path / "renders" / "songs" / "a.yaml" / "objects" / KEY_A
    (unit / "meta.json").unlink()
    assert song.find(KEY_A) is None
    publish(song, KEY_A, b"fresh")
    found = song.find(KEY_A)
    assert found is not None
    assert found.stem_path(0).read_bytes() == b"fresh"
    assert not drafts(tmp_path)


def test_publishing_a_record_refuses_different_report_bytes(tmp_path: Path) -> None:
    """A published record reads, parses, and names its own key: its report and mix bytes are
    compared, and different ones are refused, naming the key and the file."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    report = json.dumps({"record_key": RECORD_A})

    def publish_record(text: str, mix: bytes, *, latest: bool) -> None:
        with song.write_record("song", YAML, record_key=RECORD_A, latest=latest) as record:
            record.path("report.json").write_text(text, encoding="utf-8", newline="\n")
            record.path("audio/mix.wav").write_bytes(mix)

    publish_record(report, b"mix", latest=True)
    record_dir = song.record_path(RECORD_A)
    with pytest.raises(ValueError, match=f"record {RECORD_A}.*report.json disagrees"):
        publish_record(json.dumps({"record_key": RECORD_A, "changed": True}), b"mix", latest=True)
    assert (record_dir / "report.json").read_text(encoding="utf-8") == report
    assert not drafts(tmp_path)


def test_publishing_a_record_refuses_different_mix_bytes(tmp_path: Path) -> None:
    """Both compared files are checked: a differing mix under an identical report is refused."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    report = json.dumps({"record_key": RECORD_A})

    def publish_record(text: str, mix: bytes, *, latest: bool) -> None:
        with song.write_record("song", YAML, record_key=RECORD_A, latest=latest) as record:
            record.path("report.json").write_text(text, encoding="utf-8", newline="\n")
            record.path("audio/mix.wav").write_bytes(mix)

    publish_record(report, b"mix", latest=True)
    record_dir = song.record_path(RECORD_A)
    with pytest.raises(ValueError, match=f"record {RECORD_A}.*audio/mix.wav disagrees"):
        publish_record(report, b"changed mix", latest=True)
    assert (record_dir / "audio" / "mix.wav").read_bytes() == b"mix"


def test_a_record_whose_report_is_not_json_is_swapped_out_when_published_again(
    tmp_path: Path,
) -> None:
    """A report that cannot be read as JSON is no record's bytes: nothing there is protected,
    so the next publish swaps the damage out and the address heals."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    report = json.dumps({"record_key": RECORD_A})
    with song.write_record("song", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text("{ truncated", encoding="utf-8", newline="\n")
    with song.write_record("song", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text(report, encoding="utf-8", newline="\n")
    assert (song.record_path(RECORD_A) / "report.json").read_text(encoding="utf-8") == report
    assert not drafts(tmp_path)


def test_a_record_that_names_another_key_is_swapped_out_when_published_again(
    tmp_path: Path,
) -> None:
    """A report that names another key than its address is damaged, not a different analysis:
    the next publish at the address swaps it out."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    report = json.dumps({"record_key": RECORD_A})
    with song.write_record("song", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text(
            json.dumps({"record_key": "b" * 64}), encoding="utf-8", newline="\n"
        )
    with song.write_record("song", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text(report, encoding="utf-8", newline="\n")
    assert (song.record_path(RECORD_A) / "report.json").read_text(encoding="utf-8") == report
    assert not drafts(tmp_path)


def test_publishing_identical_record_bytes_is_a_no_op_and_skips_the_images(tmp_path: Path) -> None:
    """A record's report and mix are compared; the images are not, so a deterministic renderer's
    identical analysis republishes as a no-op however its images compare."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    report = json.dumps({"record_key": RECORD_A})
    with song.write_record("song", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text(report, encoding="utf-8", newline="\n")
        record.path("audio/mix.wav").write_bytes(b"mix")
        record.path("images/node-0.png").write_bytes(b"image")
    record_dir = song.record_path(RECORD_A)
    before = record_dir.stat().st_mtime_ns
    with song.write_record("song", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text(report, encoding="utf-8", newline="\n")
        record.path("audio/mix.wav").write_bytes(b"mix")
        record.path("images/node-0.png").write_bytes(b"a different image, never compared")
    assert record_dir.stat().st_mtime_ns == before
    assert (record_dir / "images" / "node-0.png").read_bytes() == b"image"
    assert leads_to(tmp_path / "renders" / "songs" / "a.yaml" / "latest", record_dir)
    assert not drafts(tmp_path)


def test_a_damaged_record_directory_is_swapped_out_when_published_again(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    with song.write_record("song", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text("first", encoding="utf-8", newline="\n")
    (song.record_path(RECORD_A) / "report.json").unlink()
    with song.write_record("song", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text("report", encoding="utf-8", newline="\n")
    assert (song.record_path(RECORD_A) / "report.json").is_file()
    assert not drafts(tmp_path)


def test_a_record_key_refuses_bytes_that_are_not_a_digest(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    with pytest.raises(ValueError, match="64 lowercase hex"):
        song.record_path("../../escape")
    with pytest.raises(ValueError, match="64 lowercase hex"):
        song.point_latest("nope")


def report_naming(*keys: str) -> str:
    """A record report's JSON text naming `keys` as its nodes' unit keys."""
    nodes = [
        {"name": f"node-{index}", "status": "analyzed", "node_key": key}
        for index, key in enumerate(keys)
    ]
    return json.dumps({"status": "complete", "nodes": nodes}) + "\n"


class CountedSongStore(FileSongStore):
    """A file song store that counts the cleanup walks a restat run must skip."""

    def __init__(
        self, renders_dir: Path, song_id: SongId, stem_suffix: Suffix, fs: FileSystem
    ) -> None:
        super().__init__(renders_dir, song_id, stem_suffix, fs)
        self.cleared_latest = 0
        self.pruned = 0

    @override
    def clear_latest(self) -> None:
        self.cleared_latest += 1
        super().clear_latest()

    @override
    def sweep(self, plan_keys: Collection[str] | None = None) -> None:
        if plan_keys is not None:
            self.pruned += 1
        super().sweep(plan_keys)


def counting_stores(monkeypatch: pytest.MonkeyPatch) -> Callable[[], tuple[int, int]]:
    """Patch in song stores that count their cleanup walks, and return how to read the totals."""
    made: list[CountedSongStore] = []

    def make(renders_dir: Path, song_id: SongId, stem_suffix: Suffix, fs: FileSystem) -> object:
        store = CountedSongStore(renders_dir, song_id, stem_suffix, fs)
        made.append(store)
        return store

    monkeypatch.setattr("poser.adapters.filestore.FileSongStore", make)

    def totals() -> tuple[int, int]:
        return (
            sum(store.cleared_latest for store in made),
            sum(store.pruned for store in made),
        )

    return totals


class SongRunner:
    """Renders and analyzes one song id on the file store, on fakes."""

    def __init__(self, tmp_path: Path) -> None:
        self.instrument = FakeInstrument(
            "fake", {None: FakeSound(amplitude=0.5), "pad": FakeSound("a pad", "pad", 0.2)}
        )
        self.renders = FileRenderStore(tmp_path / "renders", NPY, native())
        self.audio_files = NpyAudioFiles()
        self.tools = AnalysisTools(FakeMixer(), FakeMeasurer(), FakeVisualizer())
        self.song_dir = tmp_path / "renders" / "songs" / "demo.yaml"

    @property
    def instruments(self) -> dict[Identifier, Instrument]:
        return {self.instrument.name: self.instrument}

    def render(self, song: Song, *, force: bool = False) -> list[SongResult]:
        return render_song(
            LoadedSong(song),
            self.renders,
            SONG_ID,
            self.instruments,
            self.audio_files,
            scratch=TempScratch(),
            force=force,
            decoders=(),
            song_dir=Path(),
        )

    def analyze(self, song: Song) -> Report:
        return analyze_song(
            LoadedSong(song),
            "demo",
            self.renders,
            SONG_ID,
            self.instruments,
            self.audio_files,
            FakeRecordWriter(),
            self.tools,
            decoders=(),
            song_dir=Path(),
        ).report

    def key(self, song: Song, name: str) -> str:
        """The key of the named node's unit in the song's plan."""
        graph = LoadedSong(song).graph
        unit, _ = plan(
            graph, resolve_all(graph, self.instruments, {}, decoders=(), song_dir=Path())
        ).place(name)
        assert not isinstance(unit, Unplanned)
        return unit.key

    def object_names(self) -> set[str]:
        return {path.name for path in (self.song_dir / "objects").iterdir()}


def two_track_song(pitch: int = 60, bass_bar: tuple[Note, ...] | None = None) -> Song:
    """A lead and a pad bass; `bass_bar` replaces the bass's notes, as a different length."""
    bar = bass_bar if bass_bar is not None else (Note(at=0, pitch=pitch, length=4, velocity=100),)
    return Song(bpm=120, tracks=(Track("lead", "fake", BAR), Track("bass", "fake:pad", bar)))


def one_track_song() -> Song:
    return Song(bpm=120, tracks=(Track("lead", "fake", BAR),))


def test_a_no_change_render_skips_the_cleanup_walks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restat: a run whose every planned unit the store holds whole publishes nothing and
    cleans nothing — no `clear_latest`, no prune sweep, and no object touched."""
    totals = counting_stores(monkeypatch)
    runner = SongRunner(tmp_path)
    song = two_track_song()

    first = runner.render(song)
    cleared, pruned = totals()
    assert all(isinstance(result, Rendered) and not result.cached for result in first)
    assert (cleared, pruned) == (1, 1)

    objects = runner.song_dir / "objects"
    mtimes = {path.name: path.stat().st_mtime_ns for path in objects.iterdir()}

    second = runner.render(song)

    assert all(isinstance(result, Rendered) and result.cached for result in second)
    assert len(runner.instrument.renders) == 2
    assert totals() == (cleared, pruned)
    assert {path.name: path.stat().st_mtime_ns for path in objects.iterdir()} == mtimes


def test_a_no_change_render_still_sweeps_stray_drafts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A publish-free run's sweep is the drafts check, and it still deletes drafts: a stray
    `.tmp-` directory in `objects/` or `records/` never survives a run."""
    totals = counting_stores(monkeypatch)
    runner = SongRunner(tmp_path)
    song = two_track_song()
    runner.render(song)
    (runner.song_dir / "objects" / ".tmp-junk").mkdir()
    (runner.song_dir / "objects" / ".tmp-junk" / "0.npy").write_bytes(b"junk")
    (runner.song_dir / "records" / ".tmp-junk").mkdir(parents=True)
    (runner.song_dir / "records" / ".tmp-junk" / "report.json").write_text(
        "junk", encoding="utf-8", newline="\n"
    )
    before = totals()

    results = runner.render(song)

    assert all(isinstance(result, Rendered) and result.cached for result in results)
    assert not (runner.song_dir / "objects" / ".tmp-junk").exists()
    assert not (runner.song_dir / "records" / ".tmp-junk").exists()
    assert totals() == before


def test_gc_keeps_every_stem_a_record_names_and_collects_the_rest(tmp_path: Path) -> None:
    """The dangling-free proof: after GC, every unit key a keyed record names resolves, and
    only the keys neither the records nor the plan name are gone."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    publish(song, KEY_A, b"kept")
    publish(song, KEY_B, b"collected")
    with song.write_record("song", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text(report_naming(KEY_A), encoding="utf-8", newline="\n")

    song.sweep()  # Drafts only: without plan keys, nothing published is collected.
    assert song.find(KEY_B) is not None

    song.sweep(set())

    assert song.find(KEY_A) is not None
    assert song.find(KEY_B) is None
    song_dir = tmp_path / "renders" / "songs" / "a.yaml"
    for path in sorted((song_dir / "records").iterdir()):
        if not path.name.startswith(DRAFT_PREFIX) and (path / "report.json").is_file():
            report = json.loads((path / "report.json").read_text(encoding="utf-8"))
            for node in report["nodes"]:
                assert (song_dir / "objects" / node["node_key"] / "meta.json").is_file()


def test_a_record_whose_report_cannot_be_read_pins_every_object(tmp_path: Path) -> None:
    """What an unreadable record names is unknowable, so a sweep with plan keys collects
    nothing rather than risk deleting a stem a record names."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    publish(song, KEY_A, b"kept")
    publish(song, KEY_B, b"pinned by the broken record")
    with song.write_record("song", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text("not json", encoding="utf-8", newline="\n")

    song.sweep(set())

    assert song.find(KEY_A) is not None
    assert song.find(KEY_B) is not None


def test_remove_unit_refuses_a_key_a_record_pins(tmp_path: Path) -> None:
    """The store upholds the liveness law itself: after a render and the analysis that pins
    its stems, removing a pinned key raises, naming the key, and the stem survives, while an
    unpinned key still removes."""
    runner = SongRunner(tmp_path)
    song = two_track_song()
    runner.render(song)
    report = runner.analyze(song)
    assert isinstance(report, CompleteReport)
    lead = runner.key(song, "lead")
    store = runner.renders.song(SONG_ID)
    publish(store, KEY_C, b"unpinned")

    with pytest.raises(ValueError, match=lead):
        store.remove_unit(lead)
    assert store.find(lead) is not None, "a refusal removed a pinned unit"
    store.remove_unit(KEY_C)
    assert store.find(KEY_C) is None, "an unpinned unit was not removed"
    assert store.find(lead) is not None, "a removal removed a pinned unit"


def test_remove_unit_refuses_every_key_while_a_report_is_unreadable(tmp_path: Path) -> None:
    """An unreadable report pins every object for the sweep, so remove_unit refuses too: the
    store cannot know what a record names."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    publish(song, KEY_A, b"kept")
    with song.write_record("song", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text("not json", encoding="utf-8", newline="\n")

    with pytest.raises(ValueError, match=KEY_A):
        song.remove_unit(KEY_A)
    assert song.find(KEY_A) is not None, "an unreadable report unpinned a unit"


def test_a_record_draft_pins_nothing(tmp_path: Path) -> None:
    """An incomplete analysis's draft holds no published report and names no key address, so
    it pins nothing: the store removes a unit the draft's report would otherwise name."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    publish(song, KEY_A, b"kept")
    with song.write_record("song", YAML, record_key=RECORD_A, latest=False) as record:
        record.path("report.json").write_text(report_naming(KEY_A), encoding="utf-8", newline="\n")

    song.remove_unit(KEY_A)

    assert song.find(KEY_A) is None


def test_gc_collects_a_removed_tracks_key_on_the_next_publishing_render(tmp_path: Path) -> None:
    """GC liveness is the records together with the plan: the removed track's key, which no
    record names and no plan holds, goes in the run that publishes. The bass is the song's
    longest track, so removing it changes the remaining keys, and that run publishes."""
    runner = SongRunner(tmp_path)
    full = two_track_song(bass_bar=LONG_BAR)
    runner.render(full)
    removed_key = runner.key(full, "bass")

    results = runner.render(one_track_song())

    assert all(isinstance(result, Rendered) and not result.cached for result in results)
    names = runner.object_names()
    assert removed_key not in names
    assert runner.key(one_track_song(), "lead") in names


def test_analysis_after_an_edit_keeps_the_fresh_stems_and_publishes_the_record(
    tmp_path: Path,
) -> None:
    """The edit→render→analyze loop: analysis's drafts-only sweep never deletes the fresh
    stems, and the GC after the record publishes leaves everything the records name."""
    runner = SongRunner(tmp_path)
    runner.render(two_track_song())
    second = two_track_song(pitch=62)
    fresh = runner.key(second, "bass")
    runner.render(second)
    assert fresh in runner.object_names()

    report = runner.analyze(second)

    assert isinstance(report, CompleteReport), report
    assert fresh in runner.object_names()
    assert runner.renders.song(SONG_ID).record_path(report.record_key).is_dir()
    named: set[str] = set()
    for path in (runner.song_dir / "records").iterdir():
        report_file = path / "report.json"
        if report_file.is_file():
            stored = json.loads(report_file.read_text(encoding="utf-8"))
            named |= {node["node_key"] for node in stored["nodes"]}
    assert named <= runner.object_names()


def test_gc_is_scoped_to_its_song_and_never_touches_history(tmp_path: Path) -> None:
    """Sweeping one song collects only its own objects, and the frozen `history/` records are
    never consulted: a stem only a legacy record used is collected while the record keeps its
    own mix audio — the named legacy gap."""
    store = renders(tmp_path)
    a = store.song(SongId("songs/a.yaml"))
    b = store.song(SongId("songs/b.yaml"))
    publish(a, KEY_A, b"a's stem")
    publish(a, KEY_B, b"only a's history used this")
    publish(b, KEY_B, b"b's stem")
    history = tmp_path / "renders" / "songs" / "a.yaml" / "history" / "7"
    history.mkdir(parents=True)
    (history / "mix.wav").write_bytes(b"the mix audio a legacy record keeps inside itself")
    with a.write_record("song", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text(report_naming(KEY_A), encoding="utf-8", newline="\n")
    before = files_under(tmp_path / "renders" / "songs" / "b.yaml")

    a.sweep(set())

    assert a.find(KEY_A) is not None
    assert a.find(KEY_B) is None  # The legacy record's stem may dangle; its audio is inside it.
    assert b.find(KEY_B) is not None
    assert files_under(tmp_path / "renders" / "songs" / "b.yaml") == before
    assert (history / "mix.wav").is_file()


def test_latest_follows_the_newest_complete_record(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    latest = tmp_path / "renders" / "songs" / "a.yaml" / "latest"
    with song.write_record("first", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text("1", encoding="utf-8", newline="\n")
    assert leads_to(latest, song.record_path(RECORD_A))
    with song.write_record("second", YAML, record_key=RECORD_B, latest=True) as record:
        record.path("report.json").write_text("2", encoding="utf-8", newline="\n")
    assert leads_to(latest, song.record_path(RECORD_B))
    assert (latest / "report.json").read_text(encoding="utf-8") == "2"
    with song.write_record("third", YAML, record_key=RECORD_C, latest=False):
        pass
    assert not latest.exists()
    assert not is_link(latest)
    assert (song.record_path(RECORD_B) / "report.json").read_text(encoding="utf-8") == "2"
    # An incomplete analysis addresses no record: its report stays a swept draft.
    assert not song.record_path(RECORD_C).exists()
    assert (
        song.record_path(RECORD_C).parent / f"{RECORD_DRAFT_PREFIX}{RECORD_C}" / "song.yaml"
    ).is_file()
    song.sweep()
    assert not drafts(tmp_path)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows links are junctions, which hold absolute targets, so `latest` does not "
    "survive moving the studio",
)
def test_latest_holds_a_relative_target_that_survives_moving_the_studio(tmp_path: Path) -> None:
    song = renders(tmp_path / "before").song(SongId("songs/a.yaml"))
    with song.write_record("first", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text("1", encoding="utf-8", newline="\n")
    (tmp_path / "before").rename(tmp_path / "after")
    latest = tmp_path / "after" / "renders" / "songs" / "a.yaml" / "latest"
    assert latest.readlink() == Path("records") / RECORD_A
    assert (latest / "report.json").read_text(encoding="utf-8") == "1"


def test_a_moved_studio_s_latest_leads_inside_a_protected_root(tmp_path: Path) -> None:
    """On Windows, `latest` still leads to the old location, which is protected; elsewhere it
    moved with the studio."""
    song = renders(tmp_path / "before").song(SongId("songs/a.yaml"))
    with song.write_record("first", YAML, record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text("1", encoding="utf-8", newline="\n")
    (tmp_path / "before").rename(tmp_path / "after")
    roots = renders(tmp_path / "after").protected_roots()
    latest = tmp_path / "after" / "renders" / "songs" / "a.yaml" / "latest"
    assert roots[0] == (tmp_path / "after" / "renders").resolve()
    assert any(latest.resolve().is_relative_to(root) for root in roots)
    assert all(root.is_absolute() and root == root.resolve() for root in roots)


@pytest.mark.parametrize("kind", LINK_KINDS)
def test_protected_roots_name_every_place_a_link_leads(tmp_path: Path, kind: str) -> None:
    root = tmp_path / "renders"
    (root / "songs" / "inner").mkdir(parents=True)
    make_link(kind, root / "songs" / "alias", root / "songs" / "inner")
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    make_link(kind, root / "songs" / "escape", first)
    make_link(kind, first / "further", second)
    make_link(kind, second / "back", first)
    roots = renders(tmp_path).protected_roots()
    assert roots == (root.resolve(), first.resolve(), second.resolve())
    assert all(path == path.resolve() for path in roots)


@pytest.mark.parametrize("complete", [False, True])
def test_latest_is_cleared_before_a_record_is_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, complete: bool
) -> None:
    """A crash between publishing a record and pointing `latest` must not leave `latest`
    naming an older record."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    latest = tmp_path / "renders" / "songs" / "a.yaml" / "latest"
    with song.write_record("first", YAML, record_key=RECORD_A, latest=True):
        pass
    rename = Path.rename

    def crash_on_publish(self: Path, target: Path) -> Path:
        if Path(target) in (
            song.record_path(RECORD_B),
            song.record_path(RECORD_B).parent / f"{RECORD_DRAFT_PREFIX}{RECORD_B}",
        ):
            assert not is_link(latest)
            raise WriteInterruptedError
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", crash_on_publish)
    with (
        pytest.raises(WriteInterruptedError),
        song.write_record("second", YAML, record_key=RECORD_B, latest=complete),
    ):
        pass
    assert not is_link(latest)
    assert song.record_path(RECORD_A).is_dir()


def test_an_exception_leaves_no_record_and_latest_as_it_was(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    latest = tmp_path / "renders" / "songs" / "a.yaml" / "latest"
    with song.write_record("first", YAML, record_key=RECORD_A, latest=True):
        pass
    with pytest.raises(WriteInterruptedError):
        interrupt_record(song, RECORD_B)
    assert not song.record_path(RECORD_B).exists()
    assert leads_to(latest, song.record_path(RECORD_A))
    assert not drafts(tmp_path)
    with song.write_record("second", YAML, record_key=RECORD_C, latest=True):
        pass
    assert leads_to(latest, song.record_path(RECORD_C))


def test_clear_latest_removes_only_the_link(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    song_dir = tmp_path / "renders" / "songs" / "a.yaml"
    with song.write_record("first", YAML, record_key=RECORD_A, latest=True):
        pass
    song.clear_latest()
    assert not is_link(song_dir / "latest")
    assert (song.record_path(RECORD_A) / "song.yaml").read_text(encoding="utf-8") == "first"
    song.clear_latest()


def test_a_latest_directory_from_an_older_layout_is_replaced(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    old = tmp_path / "renders" / "songs" / "a.yaml" / "latest"
    old.mkdir(parents=True)
    (old / "mix.wav").write_bytes(b"old mix")
    with song.write_record("first", YAML, record_key=RECORD_A, latest=True):
        pass
    assert leads_to(old, song.record_path(RECORD_A))


def test_song_refuses_the_store_s_own_names(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"starting with '\.'"):
        renders(tmp_path).song(SongId(".x/y.yaml"))


def test_song_refuses_a_directory_inside_another_song_s(tmp_path: Path) -> None:
    store = renders(tmp_path)
    run(store.song(SongId("songs/a.yaml")))
    with pytest.raises(ValueError, match=r"inside the directory of the song 'songs/a\.yaml'"):
        store.song(SongId("songs/a.yaml/latest/b.py"))


def test_song_refuses_a_directory_holding_another_song_s(tmp_path: Path) -> None:
    store = renders(tmp_path)
    run(store.song(SongId("songs/a.yaml/latest/b.py")))
    with pytest.raises(ValueError, match="would hold other songs' directories"):
        store.song(SongId("songs/a.yaml"))


def test_lock_refuses_a_song_nested_after_its_handle_was_taken(tmp_path: Path) -> None:
    store = renders(tmp_path)
    outer, inner = store.song(SongId("songs/a.yaml")), store.song(SongId("songs/a.yaml/x/b.py"))
    run(outer)
    with pytest.raises(ValueError, match=r"inside the directory of the song 'songs/a\.yaml'"):
        run(inner)
    assert not (tmp_path / "renders" / "songs" / "a.yaml" / "x").exists()

    store = renders(tmp_path / "reversed")
    outer, inner = store.song(SongId("songs/a.yaml")), store.song(SongId("songs/a.yaml/x/b.py"))
    run(inner)
    with pytest.raises(ValueError, match="would hold other songs' directories"):
        run(outer)
    assert not (tmp_path / "reversed" / "renders" / "songs" / "a.yaml" / ".lock").exists()


SONG = SongId("songs/a.yaml")
LIFT = "turn on long paths"
UNITS = PathUnit.UTF16_UNITS  # The temporary paths are ASCII, so either unit counts the same.


def limited(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, limit: PathLimit, suffix: Suffix = WAV
) -> FileRenderStore:
    """A store on the native file system that reports `limit` as its path limit."""
    fs = native()
    monkeypatch.setattr(fs, "path_limit", lambda: limit)
    return FileRenderStore(tmp_path / "renders", suffix, fs)


def deepest(tmp_path: Path, key: str = "0" * 64) -> Path:
    """The store's deepest directory: an incomplete analysis's record draft."""
    return (tmp_path / "renders" / SONG / "records" / f"{RECORD_DRAFT_PREFIX}{key}").absolute()


def test_a_song_whose_results_fit_the_path_limit_exactly_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deepest_directory = deepest(tmp_path)
    store = limited(
        monkeypatch,
        tmp_path,
        PathLimit(len(str(deepest_directory)), len(str(deepest_directory / "meta.json")), UNITS),
    )
    publish(store.song(SONG), KEY_A, b"stem")
    assert (tmp_path / "renders" / SONG / "objects" / KEY_A / "meta.json").is_file()
    assert (tmp_path / "renders" / SONG / "objects" / KEY_A / "0.wav").is_file()


@pytest.mark.parametrize("kind", ["directory", "file"])
def test_a_song_whose_results_would_pass_the_path_limit_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    unit = deepest(tmp_path)
    path = unit if kind == "directory" else unit / "meta.json"
    limit = (
        PathLimit(len(str(unit)) - 1, len(str(unit / "meta.json")), UNITS)
        if kind == "directory"
        else PathLimit(len(str(unit)), len(str(unit / "meta.json")) - 1, UNITS, LIFT)
    )
    remedy = "move the studio or the song to a shorter path"
    with pytest.raises(ValueError, match="cannot keep its results") as refused:
        limited(monkeypatch, tmp_path, limit).song(SONG)
    assert str(refused.value) == (
        f"song 'songs/a.yaml' cannot keep its results: its {kind} {path} would be "
        f"{len(str(path))} characters, past the {len(str(path)) - 1} this system allows; to fix "
        f"it, {remedy if kind == 'directory' else f'{LIFT}, or {remedy}'}"
    )
    assert not (tmp_path / "renders").exists()


def test_a_stem_name_longer_than_meta_json_sets_the_song_s_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unit = deepest(tmp_path)
    limit = PathLimit(len(str(unit)), len(str(unit / "meta.json")), UNITS)
    store = limited(monkeypatch, tmp_path, limit, Suffix(".longsuffix"))
    with pytest.raises(ValueError, match="cannot keep its results") as refused:
        store.song(SONG)
    assert f"its file {unit / '0.longsuffix'} would be" in str(refused.value)


def test_a_stem_past_the_path_limit_is_refused_by_its_published_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`meta.json` and `99999.wav` are the same length; `100000.wav` is one more. The draft is
    checked against its published path, the longer of the two, so the published name binds."""
    published = (tmp_path / "renders" / SONG / "objects" / KEY_A).absolute()
    published.parent.mkdir(parents=True)
    limit = PathLimit(len(str(published)), len(str(published / "meta.json")), UNITS)
    fs = native()
    monkeypatch.setattr(fs, "path_limit", lambda: limit)
    draft_directory = published.parent / ".tmp-draft"
    draft_directory.mkdir()
    draft = FileUnitDraft(draft_directory, WAV, published, limit)
    assert draft.stem_path(99999).name == "99999.wav"
    with pytest.raises(ValueError, match="cannot be kept") as refused:
        draft.stem_path(100000)
    assert str(refused.value).startswith(f"stem 100000 cannot be kept: its file {published}")


def test_a_record_file_past_the_path_limit_is_refused_by_its_longer_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record's published path, `records/<64 hex>`, is longer than its live draft's, so the
    published path sets the limit; every path a record names is checked in both."""
    unit = deepest(tmp_path)
    limit = PathLimit(len(str(unit)), len(str(unit / "meta.json")), UNITS)
    song = limited(monkeypatch, tmp_path, limit).song(SONG)
    with song.write_record("song", YAML, record_key=RECORD_A, latest=False) as record:
        images = song.record_path(RECORD_A).absolute() / "images"
        room = limit.file - len(str(images)) - 1
        assert record.path(f"images/{'x' * room}").name == "x" * room
        with pytest.raises(ValueError, match="cannot be kept") as refused:
            record.path(f"images/{'x' * (room + 1)}")
    assert str(refused.value).startswith(
        f"the record's images/{'x' * (room + 1)} cannot be kept: its file "
        f"{images / ('x' * (room + 1))} would be"
    )


def test_a_preview_past_the_path_limit_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = (tmp_path / "renders" / ".sound-previews" / "serum").absolute()
    file = directory / "pad.wav"
    tight = limited(
        monkeypatch, tmp_path, PathLimit(len(str(directory)), len(str(file)) - 1, UNITS)
    )
    with pytest.raises(ValueError, match="cannot be kept") as refused:
        tight.preview_path(Identifier("serum"), Identifier("pad"))
    assert str(refused.value) == (
        f"the preview of serum:pad cannot be kept: its file {file} would be {len(str(file))} "
        f"characters, past the {len(str(file)) - 1} this system allows; to fix it, move the "
        "studio to a shorter path"
    )
    assert not (tmp_path / "renders").exists()
    exact = limited(monkeypatch, tmp_path, PathLimit(len(str(directory)), len(str(file)), UNITS))
    assert exact.preview_path(Identifier("serum"), Identifier("pad")) == file
    assert directory.is_dir()


def test_the_setup_guide_states_the_windows_budget_for_a_song() -> None:
    """Windows' directory limit without long paths, MAX_PATH less room for an 8.3 name and the
    null, less the store's path below the studio: its renders folder, the song's path, and the
    deepest directory under it."""
    below = f"/{Workspace(Path('studio')).renders_dir.name}/"
    budget = 260 - 12 - 1 - len(below) - len(f"/{DEEPEST_DIRECTORY.as_posix()}")
    guide = (Path(__file__).parents[1] / "docs" / "setup.md").read_text(encoding="utf-8")
    assert f"together hold at most {budget} characters" in " ".join(guide.split())


class LockRecorder:
    """The native file system, recording which locks are held whenever one is taken."""

    def __init__(self) -> None:
        self._native = native()
        self.held: list[str] = []
        self.taken: list[tuple[str, tuple[str, ...]]] = []

    def lock(self, path: Path, *, wait: bool) -> AbstractContextManager[None]:
        return self._recorded(path, wait=wait)

    @contextmanager
    def _recorded(self, path: Path, *, wait: bool) -> Generator[None]:
        with self._native.lock(path, wait=wait):
            self.taken.append((path.name, tuple(self.held)))
            self.held.append(path.name)
            try:
                yield
            finally:
                self.held.remove(path.name)

    def sync(self, path: Path) -> None:
        self._native.sync(path)

    def make_link(self, link: Path, target: str) -> None:
        self._native.make_link(link, target)

    def remove_link(self, path: Path) -> None:
        self._native.remove_link(path)

    def publish_directory(self, source: Path, destination: Path) -> None:
        self._native.publish_directory(source, destination)

    def rename_directory(self, source: Path, destination: Path) -> None:
        self._native.rename_directory(source, destination)

    def replace_file(self, source: Path, destination: Path) -> None:
        self._native.replace_file(source, destination)

    def remove_file(self, path: Path) -> None:
        self._native.remove_file(path)

    def remove_tree(self, path: Path) -> None:
        self._native.remove_tree(path)

    def path_limit(self) -> PathLimit:
        return self._native.path_limit()


def test_lock_takes_the_song_s_lock_under_the_songs_lock_and_holds_only_it(
    tmp_path: Path,
) -> None:
    # `_check_nesting` relies on every locked song directory holding `.lock`, so `.lock` must be
    # created while `.songs.lock` is held; a run must not keep other songs waiting.
    fs = LockRecorder()
    song = FileRenderStore(tmp_path / "renders", WAV, fs).song(SongId("songs/a.yaml"))
    with song.lock():
        assert fs.held == [LOCK_NAME]
    assert fs.taken == [(SONGS_LOCK_NAME, ()), (LOCK_NAME, (SONGS_LOCK_NAME,))]
    assert fs.held == []


def test_lock_accepts_a_song_holding_its_own_files(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    publish(song, KEY_A, b"stem")
    run(song)
    run(song)


def test_song_accepts_an_empty_directory_or_its_own(tmp_path: Path) -> None:
    store = renders(tmp_path)
    (tmp_path / "renders" / "songs" / "empty.yaml").mkdir(parents=True)
    run(store.song(SongId("songs/empty.yaml")))
    song = store.song(SongId("songs/a.yaml"))
    run(song)
    publish(song, KEY_A, b"stem")
    run(store.song(SongId("songs/a.yaml")))


def test_sibling_songs_keep_their_files(tmp_path: Path) -> None:
    store = renders(tmp_path)
    a, b = store.song(SongId("songs/a.yaml")), store.song(SongId("songs/b.yaml"))
    for song in (a, b):
        with song.lock():
            publish(song, KEY_A, b"stem")
            with song.write_record("song", YAML, record_key=RECORD_A, latest=True) as record:
                record.path("report.json").write_text(
                    report_naming("0" * 64), encoding="utf-8", newline="\n"
                )
    before = files_under(tmp_path / "renders" / "songs" / "b.yaml")
    a.clear_latest()
    a.sweep(set())
    assert files_under(tmp_path / "renders" / "songs" / "b.yaml") == before
    assert b.find(KEY_A) is not None
    assert files_under(tmp_path / "renders" / "songs" / "a.yaml") == {
        ".lock",
        f"records/{RECORD_A}/song.yaml",
        f"records/{RECORD_A}/report.json",
    }


def test_finding_a_unit_creates_nothing(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    assert song.find(KEY_A) is None
    song.sweep()
    song.sweep(set())
    song.clear_latest()
    assert not (tmp_path / "renders").exists()


def test_legacy_history_records_are_kept_and_sweep_takes_only_their_drafts(tmp_path: Path) -> None:
    """Records of poser versions before records were keyed stay as they are: sweep deletes the
    drafts an interrupted old run left and never prunes a numbered record."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    history = tmp_path / "renders" / "songs" / "a.yaml" / "history"
    (history / "7").mkdir(parents=True)
    (history / "7" / "song.yaml").write_text("song", encoding="utf-8", newline="\n")
    (history / ".tmp-interrupted").mkdir()
    with song.lock():
        song.sweep()
    assert (history / "7" / "song.yaml").is_file()
    assert not (history / ".tmp-interrupted").exists()
    assert not drafts(tmp_path)


def test_a_record_path_cannot_leave_the_record(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    with song.write_record("song", YAML, record_key=RECORD_A, latest=False) as record:
        outer = ["../escape", "/abs", ""]
        if sys.platform == "win32":
            outer += ["a\\..\\..\\escape", "C:escape", "\\abs"]
        for relative in outer:
            with pytest.raises(ValueError, match="inside the record"):
                record.path(relative)


def test_publish_answers_a_find_that_missed_it(tmp_path: Path) -> None:
    """The find-publish-find sequence a render does: a miss asked before the publish must not
    survive it."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    assert song.find(KEY_A) is None
    publish(song, KEY_A, b"stem")
    assert song.find(KEY_A) is not None


LOCK_HOLDER = """
import sys, time
from pathlib import Path
from poser.adapters.filestore import FileRenderStore
from poser.adapters.filesystem import native
from poser.core.names import SongId, Suffix

song = FileRenderStore(Path(sys.argv[1]), Suffix(".wav"), native()).song(SongId(sys.argv[2]))
with song.lock():
    print("locked", flush=True)
    time.sleep(60)
"""


def test_a_second_process_finds_the_song_busy(tmp_path: Path) -> None:
    store = renders(tmp_path)
    with start_python("-c", LOCK_HOLDER, str(tmp_path / "renders"), "songs/a.yaml") as holder:
        try:
            assert holder.stdout is not None
            assert holder.stdout.readline() == "locked\n"
            message = "another render-song or analyze-song is running on a.yaml"
            with pytest.raises(SongBusyError, match=message):
                run(store.song(SongId("songs/a.yaml")))
            run(store.song(SongId("songs/b.yaml")))
        finally:
            holder.kill()
            holder.wait()
    run(store.song(SongId("songs/a.yaml")))


def test_guide_names_each_kept_directory(tmp_path: Path) -> None:
    guide = renders(tmp_path).guide
    assert guide.startswith("## ")
    for directory in ("objects/", "`latest`", "records/", "history/"):
        assert directory in guide
    assert "latest/audio/mix.wav" in guide


PRUNE_KEYS = sorted(("1" * 64, "2" * 64, "3" * 64, "4" * 64))


def publish_record(song: FileSongStore, key: str, text: str) -> None:
    """Publish a keyed record holding one `song.yaml` and a report naming itself."""
    with song.write_record(text, YAML, record_key=key, latest=True) as record:
        record.path("report.json").write_text(
            json.dumps({"record_key": key}), encoding="utf-8", newline="\n"
        )


def age_records(song: FileSongStore, keys: list[str], start: int = 1_000_000_000) -> None:
    """Give the keyed records fixed mtimes, ascending in `keys`' order, so prune's order is
    deterministic however fast the publishes were."""
    for index, key in enumerate(keys):
        os.utime(song.record_path(key), (start + index, start + index))


def test_prune_keeps_the_newest_and_the_order_is_stable(tmp_path: Path) -> None:
    """Prune deletes all but the newest `keep` keyed records, oldest first, and deletes
    nothing the second time: a keyed record's directory is written once, so rewriting a file
    inside it moves no directory mtime and the order is stable."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    for key in PRUNE_KEYS:
        publish_record(song, key, "song")
    age_records(song, PRUNE_KEYS)

    with song.lock():
        assert song.prune_records(2) == PRUNE_KEYS[:2]
    assert not song.record_path(PRUNE_KEYS[0]).exists()
    assert not song.record_path(PRUNE_KEYS[1]).exists()
    assert song.record_path(PRUNE_KEYS[2]).is_dir()
    assert song.record_path(PRUNE_KEYS[3]).is_dir()
    (song.record_path(PRUNE_KEYS[3]) / "song.yaml").write_text(
        "rewritten", encoding="utf-8", newline="\n"
    )
    with song.lock():
        assert song.prune_records(2) == []
    assert song.record_path(PRUNE_KEYS[2]).is_dir()


def test_prune_never_deletes_the_protected_drafts_or_history(tmp_path: Path) -> None:
    """The `latest` target survives even when oldest and is not counted in `keep`; a draft and
    the frozen `history/` are out of bounds, and so is anything that is not a keyed record."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    song_dir = tmp_path / "renders" / "songs" / "a.yaml"
    for key in PRUNE_KEYS:
        publish_record(song, key, "song")
    age_records(song, PRUNE_KEYS)
    draft = song_dir / "records" / f".tmp-records-{PRUNE_KEYS[0]}"
    draft.mkdir()
    (song_dir / "history" / "1").mkdir(parents=True)
    (song_dir / "history" / "1" / "old.wav").write_bytes(b"old")
    (song_dir / "records" / "not-a-record").mkdir()
    song.point_latest(PRUNE_KEYS[0])
    age_records(song, PRUNE_KEYS)  # Pointing `latest` made the record newest; make it oldest again.

    with song.lock():
        assert song.prune_records(2, song.latest_key()) == [PRUNE_KEYS[1]]
    assert song.record_path(PRUNE_KEYS[0]).is_dir(), "prune deleted the protected record"
    assert song.record_path(PRUNE_KEYS[2]).is_dir()
    assert song.record_path(PRUNE_KEYS[3]).is_dir()
    assert draft.is_dir(), "prune deleted a draft"
    assert (song_dir / "history" / "1" / "old.wav").is_file(), "prune entered history"
    assert (song_dir / "records" / "not-a-record").is_dir()
    with pytest.raises(ValueError, match="keep must be a whole number"):
        song.prune_records(0)
    with pytest.raises(ValueError, match="64 lowercase hex"):
        song.prune_records(1, "not-a-key")


def test_a_pruned_record_s_stems_are_collected_by_the_next_walk(tmp_path: Path) -> None:
    """Prune deletes whole records, so the dangling-free law holds: the stems a pruned record
    pinned are collected by the next store-changing walk, and the kept records' stems still
    resolve."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    publish(song, KEY_A, b"pruned stem")
    publish(song, KEY_B, b"kept stem")
    for key, record_key in ((KEY_A, RECORD_A), (KEY_B, RECORD_B)):
        with song.write_record("song", YAML, record_key=record_key, latest=True) as record:
            record.path("report.json").write_text(
                report_naming(key), encoding="utf-8", newline="\n"
            )
    age_records(song, [RECORD_A, RECORD_B])

    with song.lock():
        song.clear_latest()
        assert song.prune_records(1) == [RECORD_A]
        song.sweep(set())
    assert song.find(KEY_A) is None, "a pruned record's stems survived the walk"
    kept = song.find(KEY_B)
    assert kept is not None
    assert kept.stem_path(0).read_bytes() == b"kept stem"


def test_latest_key_reads_the_link_the_store_made(tmp_path: Path) -> None:
    """`latest_key` answers the key the store's own link names, and None when there is no
    `latest`; the core never parses a link itself."""
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    assert song.latest_key() is None
    publish_record(song, RECORD_A, "song")
    assert song.latest_key() == RECORD_A
    song.clear_latest()
    assert song.latest_key() is None
    song.point_latest(RECORD_A)
    assert song.latest_key() == RECORD_A


def test_records_and_unit_metadata_are_utf_8_with_lf(tmp_path: Path) -> None:
    song = renders(tmp_path).song(SongId("songs/a.yaml"))
    text = "bpm: 120\nregions:\n  parts:\n    - {start: 0, end: 4, text: café 한글}\n"
    with song.write_record(text, YAML, record_key=RECORD_A, latest=True):
        pass
    publish(song, KEY_A, b"stem")

    # The analysis digests the song text as UTF-8, so the record's bytes must be exactly that.
    assert (song.record_path(RECORD_A) / "song.yaml").read_bytes() == text.encode("utf-8")
    (meta,) = (tmp_path / "renders").rglob("meta.json")
    assert meta.read_bytes().endswith(b"}\n")
    assert b"\r" not in meta.read_bytes()
