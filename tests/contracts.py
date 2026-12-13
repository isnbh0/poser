"""Contract checks that every adapter of a port must pass.

Measurers and visualizers take any audio of at least one frame; the contracts pass audio from a
single frame to TAIL_S long.
"""

import dataclasses
import inspect
import json
import os
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from helpers import tracks_of

from poser.adapters.pedalboard.formats import PresetError, PresetFormat
from poser.core.audio import (
    FLOOR_DBFS,
    NUM_CHANNELS,
    SAMPLE_RATE,
    Audio,
    read_raw_audio,
)
from poser.core.graph import Graph
from poser.core.names import Identifier, SongId, Suffix, TrackName
from poser.core.performance import PitchSupport, perform
from poser.core.ports import (
    AudioFileError,
    AudioFiles,
    Captured,
    Instrument,
    Measurer,
    Mixer,
    MixInput,
    RecordWriter,
    RenderRequest,
    RenderStore,
    ResolvedSound,
    SongBusyError,
    SongFormat,
    SongStore,
    SoundCapture,
    SoundFailure,
    SoundListing,
    StemMeta,
    Visualizer,
)
from poser.core.report import BANDS, Levels, SpanLevels
from poser.core.song import Note, Song, SongError, Track
from poser.core.sounds import SoundRef
from poser.core.statuses import SoundFailureStatus, StemStatus
from poser.core.timeline import TAIL_S

CONTRACT_FRAMES = int(TAIL_S * SAMPLE_RATE)


def check_song_format_contract(fmt: object, sample_song: Song, tmp_path: Path) -> None:
    """Check a SongFormat: its suffixes, its failures, and, if it writes songs, a round trip."""
    assert isinstance(fmt, SongFormat)
    assert fmt.suffixes
    for suffix in fmt.suffixes:
        assert suffix == suffix.lower()
    unreadable = tmp_path / f"unreadable{fmt.suffixes[0]}"
    unreadable.write_text("this is not a song: [\n", encoding="utf-8", newline="\n")
    with pytest.raises(SongError):
        fmt.load(unreadable)
    with pytest.raises(SongError):
        fmt.load(tmp_path / f"missing{fmt.suffixes[0]}")
    if isinstance(fmt, RecordWriter):
        written = tmp_path / f"written{fmt.suffix}"
        written.write_text(fmt.dump(sample_song), encoding="utf-8", newline="\n")
        assert fmt.load(written) == sample_song


def check_audio_files_contract(files: object, tmp_path: Path) -> None:
    """Check an AudioFiles adapter: round trips, temporary files, and read failures."""
    assert isinstance(files, AudioFiles)
    frames = 1000
    ramp = np.linspace(-1.5, 1.5, NUM_CHANNELS * frames, dtype=np.float32)
    audio = Audio(ramp.reshape(NUM_CHANNELS, frames))

    directory = tmp_path / "stems"
    directory.mkdir()
    path = directory / f"track{files.suffix}"
    files.write(path, audio)
    assert sorted(directory.iterdir()) == [path]
    read = files.read(path, frames)
    assert np.array_equal(read.samples, audio.samples)
    assert float(np.max(np.abs(read.samples))) > 1.0

    files.write(path, audio)  # Replacing an existing file also leaves nothing else behind.
    assert sorted(directory.iterdir()) == [path]

    absent = tmp_path / "absent"
    with pytest.raises(OSError):  # noqa: PT011 -- any OSError is the contract.
        files.write(absent / f"track{files.suffix}", audio)
    assert not absent.exists()

    with pytest.raises(AudioFileError):
        files.read(directory / f"missing{files.suffix}", frames)
    with pytest.raises(AudioFileError):
        files.read(path, frames + 1)


def constant_audio(amplitude: float, frames: int = CONTRACT_FRAMES) -> Audio:
    return Audio(np.full((NUM_CHANNELS, frames), amplitude, dtype=np.float32))


def check_instrument_contract(instrument: object, ref: SoundRef, tmp_path: Path) -> None:
    """Check an Instrument: its listing resolves, identities repeat, and a render is usable.

    `render` takes the request alone and sets its own time limits, scaled by the
    `AdapterContext.patience` its factory received. That a render returns in bounded time whatever
    the plugin does is part of the contract; each adapter's own tests check it with a worker that
    hangs, since this suite renders only a sound that works.
    """
    assert isinstance(instrument, Instrument)
    assert isinstance(instrument.adapter_id, Identifier)
    assert isinstance(instrument.adapter_version, str)
    assert instrument.adapter_version
    assert isinstance(instrument.pitches, PitchSupport)
    listing = instrument.sounds()
    assert isinstance(listing, SoundListing)
    for entry in listing.entries:
        resolved = instrument.resolve(entry.ref)
        unknown = (
            isinstance(resolved, SoundFailure)
            and resolved.status is SoundFailureStatus.UNKNOWN_SOUND
        )
        assert not unknown, f"listed {entry.ref} does not resolve: {resolved}"

    first = instrument.resolve(ref)
    second = instrument.resolve(ref)
    assert isinstance(first, ResolvedSound), first
    assert isinstance(second, ResolvedSound), second
    assert first.identity == second.identity

    notes = (Note(at=0, pitch=60, length=1, velocity=100), Note(1, 64, 1, 100))
    song = Song(bpm=120, tracks=(Track("contract", str(ref), notes),))
    performance = perform(song.graph(), tracks_of(song)[0])
    path = tmp_path / "contract-render.npy"
    parameters = inspect.signature(instrument.render).parameters
    assert len(parameters) == 1, f"render takes {list(parameters)}, not the request alone"
    failure = instrument.render(RenderRequest(first, performance, path))
    assert failure is None, failure
    audio = read_raw_audio(path, performance.samples)
    assert isinstance(audio, Audio), audio


def check_sound_capture_contract(
    make: Callable[[Path], object],
    make_captured: Callable[[object], Captured],
    tmp_path: Path,
) -> None:
    """Check SoundCapture.store on instruments from `make(directory)`.

    `make` is called with an empty directory, and sometimes again with one it was given before:
    instances on one directory share their saved sounds, as two processes on one workspace do.
    `make_captured(instrument)` supplies data `store` accepts, since a real `capture` needs the
    owner.
    """
    made = iter(range(1000))

    def new_directory() -> Path:
        directory = tmp_path / f"instrument-{next(made)}"
        directory.mkdir(parents=True)
        return directory

    def build(directory: Path) -> SoundCapture:
        instrument = make(directory)
        assert isinstance(instrument, Instrument)
        assert isinstance(instrument, SoundCapture)
        return instrument

    def resolve(instrument: SoundCapture, ref: SoundRef) -> object:
        assert isinstance(instrument, Instrument)
        return instrument.resolve(ref)

    def store(instrument: SoundCapture, *, replace: bool = False) -> SoundRef | str:
        captured = make_captured(instrument)
        return instrument.store(name, "a contract sound", captured, replace=replace)

    def race(instruments: list[SoundCapture]) -> None:
        barrier = threading.Barrier(len(instruments))
        results: list[SoundRef | str] = []

        def save(instrument: SoundCapture) -> None:
            barrier.wait()
            results.append(store(instrument))

        threads = [threading.Thread(target=save, args=(each,)) for each in instruments]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        kinds = sorted(type(result).__name__ for result in results)
        assert kinds == ["SoundRef", "str"], f"two racing saves of one name gave {results}"

    name = Identifier("contract-sound")

    instrument = build(new_directory())
    assert instrument.check_name(name, replace=False) is None
    ref = store(instrument)
    assert isinstance(ref, SoundRef), ref
    assert isinstance(resolve(instrument, ref), ResolvedSound)

    # An instrument that already read its sources still finds the new sound.
    instrument = build(new_directory())
    assert isinstance(instrument, Instrument)
    instrument.sounds()
    ref = store(instrument)
    assert isinstance(ref, SoundRef), ref
    assert isinstance(resolve(instrument, ref), ResolvedSound)
    assert ref in [entry.ref for entry in instrument.sounds().entries]

    # check_name passing earlier does not let store overwrite a sound saved since.
    instrument = build(new_directory())
    assert instrument.check_name(name, replace=False) is None
    assert isinstance(store(instrument), SoundRef)
    second = store(instrument)
    assert isinstance(second, str), f"store saved over an existing sound without replace: {second}"
    assert isinstance(store(instrument, replace=True), SoundRef)

    # The same holds when another instance on the same directory saved the sound.
    directory = new_directory()
    first, other = build(directory), build(directory)
    assert first.check_name(name, replace=False) is None
    assert isinstance(store(other), SoundRef)
    late = store(first)
    assert isinstance(late, str), f"store saved over another instance's sound: {late}"
    later = build(directory)
    assert later.check_name(name, replace=False) is not None, "check_name missed a saved sound"
    assert isinstance(store(later), str), "store saved over a sound saved before it was built"

    instrument = build(new_directory())
    race([instrument, instrument])
    directory = new_directory()
    race([build(directory), build(directory)])


def check_preset_format_contract(fmt: object, sample_path: Path, tmp_path: Path) -> None:
    """Check a Pedalboard PresetFormat: its suffix, a state from a sample, and its failures.

    Every failure must be a PresetError, so a broken file never escapes as another exception.
    """
    assert isinstance(fmt, PresetFormat)
    assert isinstance(fmt.suffix, Suffix)
    state = fmt.read_state(sample_path)
    assert isinstance(state, bytes), f"read_state returned a {type(state).__name__}"
    assert state, "read_state returned an empty state"
    description = fmt.describe(sample_path)
    assert description is None or (isinstance(description, str) and description)

    empty = tmp_path / f"empty{fmt.suffix}"
    empty.write_bytes(b"")
    garbage = tmp_path / f"garbage{fmt.suffix}"
    garbage.write_bytes(b"\x00\xffnot a preset of any kind\n" * 4)
    for path in (tmp_path / f"missing{fmt.suffix}", empty, garbage):
        try:
            fmt.read_state(path)
        except PresetError:
            continue
        except Exception as error:
            message = f"read_state of {path.name} raised {type(error).__name__}: {error}"
            raise AssertionError(message) from error
        raise AssertionError(f"read_state of {path.name} raised nothing")


def check_record_writer_contract(writer: object, sample_song: Song | Graph) -> None:
    """Check a RecordWriter: its suffix, and one non-empty text for equal songs or graphs."""
    assert isinstance(writer, RecordWriter)
    assert isinstance(writer.suffix, Suffix)
    text = writer.dump(sample_song)
    assert isinstance(text, str)
    assert text
    assert writer.dump(sample_song) == text, "dump gave two texts for one song"
    assert writer.dump(dataclasses.replace(sample_song)) == text, (
        "dump gave two texts for equal songs"
    )


class _InterruptedError(Exception):
    """Raised inside a store's context to stand in for a failure mid-write."""


KEY_A, KEY_B, KEY_C = ("a" * 64, "b" * 64, "c" * 64)
RECORD_A, RECORD_B, RECORD_C = ("d" * 64, "e" * 64, "f" * 64)
RECORD_SUFFIX = Suffix(".yaml")


def _interrupt_unit(store: SongStore, key: str) -> None:
    with store.write_unit(key) as draft:
        draft.stem_path(0).write_bytes(b"partial")
        draft.describe(0, StemStatus.RENDERED, -6.0)
        raise _InterruptedError


def _interrupt_record(store: SongStore, suffix: Suffix) -> None:
    with store.write_record("interrupted", suffix, record_key=RECORD_B, latest=True) as record:
        record.path("report.json").write_text("partial", encoding="utf-8", newline="\n")
        raise _InterruptedError


def check_render_store_contract(make: Callable[[Path], object], tmp_path: Path) -> None:
    """Check a RenderStore built by `make(root)` and its song stores."""
    renders = make(tmp_path / "renders")
    assert isinstance(renders, RenderStore)
    suffix = renders.stem_suffix
    assert isinstance(suffix, Suffix)
    store = renders.song(SongId("songs/contract.yaml"))
    assert isinstance(store, SongStore)

    # A unit is found only once it publishes, with its stems in order.
    assert store.find(KEY_A) is None
    with store.write_unit(KEY_A) as draft:
        for index, data in enumerate((b"first stem", b"second stem")):
            path = draft.stem_path(index)
            assert path.parent.is_dir()
            path.write_bytes(data)
            draft.describe(index, StemStatus.RENDERED if index == 0 else StemStatus.SILENT, -6.0)
        assert store.find(KEY_A) is None, "a unit was found before it published"
    unit = store.find(KEY_A)
    assert unit is not None, "a published unit was not found"
    assert unit.stems() == (
        StemMeta(StemStatus.RENDERED, -6.0),
        StemMeta(StemStatus.SILENT, -6.0),
    )
    assert unit.stem_path(0).read_bytes() == b"first stem"
    assert unit.stem_path(1).read_bytes() == b"second stem"

    # An exception publishes nothing.
    with pytest.raises(_InterruptedError):
        _interrupt_unit(store, KEY_B)
    assert store.find(KEY_B) is None, "an exception left a unit"
    store.sweep()

    # Identical bytes under a key are a no-op, and different bytes are refused, naming the key
    # and the stem that disagrees.
    with store.write_unit(KEY_A) as draft:
        draft.stem_path(0).write_bytes(b"first stem")
        draft.describe(0, StemStatus.RENDERED, -1.0)
        draft.stem_path(1).write_bytes(b"second stem")
        draft.describe(1, StemStatus.SILENT, -1.0)
    kept = store.find(KEY_A)
    assert kept is not None
    assert kept.stem_path(0).read_bytes() == b"first stem", "a no-op replaced a unit"

    def publish_unit(first_stem: bytes) -> None:
        with store.write_unit(KEY_A) as draft:
            draft.stem_path(0).write_bytes(first_stem)
            draft.describe(0, StemStatus.RENDERED, -1.0)
            draft.stem_path(1).write_bytes(b"second stem")
            draft.describe(1, StemStatus.SILENT, -1.0)

    with pytest.raises(ValueError, match=KEY_A):
        publish_unit(b"other")
    kept = store.find(KEY_A)
    assert kept is not None
    assert kept.stem_path(0).read_bytes() == b"first stem", "a refusal changed a unit"

    # A sweep without plan keys is a drafts check that deletes no published unit; with them,
    # it collects every unit outside the keyed records' and the plan's keys.
    for key in (KEY_B, KEY_C):
        with store.write_unit(key) as draft:
            draft.stem_path(0).write_bytes(key.encode())
            draft.describe(0, StemStatus.RENDERED, -3.0)
    with store.write_record("song", RECORD_SUFFIX, record_key=RECORD_B, latest=True) as record:
        record.path("report.json").write_text(
            json.dumps({"status": "complete", "nodes": [{"node_key": KEY_A}]}),
            encoding="utf-8",
            newline="\n",
        )
    store.sweep()
    assert store.find(KEY_B) is not None, "a drafts sweep deleted a published unit"
    store.sweep(set())
    assert store.find(KEY_A) is not None, "sweep deleted a unit a keyed record names"
    assert store.find(KEY_B) is None, "sweep kept a unit outside the records and the plan"
    store.clear_latest()

    # remove_unit upholds the store's liveness law itself: a unit a keyed record pins is
    # refused, naming the key, and its stems survive; an unpinned unit still removes, and
    # removing an absent unit does nothing.
    with pytest.raises(ValueError, match=KEY_A):
        store.remove_unit(KEY_A)
    assert store.find(KEY_A) is not None, "a refusal removed a pinned unit"
    with store.write_unit(KEY_C) as draft:
        draft.stem_path(0).write_bytes(b"unpinned")
        draft.describe(0, StemStatus.RENDERED, -3.0)
    store.remove_unit(KEY_C)
    assert store.find(KEY_C) is None, "remove_unit kept the unit"
    assert store.find(KEY_A) is not None, "remove_unit deleted another unit"
    store.remove_unit(KEY_C)

    # A report that cannot be read pins every unit, as it does for the sweep: the store
    # refuses every removal until the record is repaired.
    with store.write_record("broken", RECORD_SUFFIX, record_key=RECORD_C, latest=True) as record:
        record.path("report.json").write_text("not json", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match=KEY_A):
        store.remove_unit(KEY_A)
    assert store.find(KEY_A) is not None, "an unreadable report unpinned a unit"

    # A record is written at its key address, holds the song text and what the draft wrote, and
    # an exception publishes no record. `latest` names it only when it is complete.
    records = renders.song(SongId("songs/records.yaml"))
    report_1 = json.dumps({"record_key": RECORD_A, "song": 1})
    report_2 = json.dumps({"record_key": RECORD_A, "song": 2})
    with records.write_record("song 1", RECORD_SUFFIX, record_key=RECORD_A, latest=True) as record:
        image = record.path("images/node-0.png")
        assert image.parent.is_dir()
        image.write_bytes(b"image")
        assert record.relative(image) == "images/node-0.png"
        record.path("report.json").write_text(report_1, encoding="utf-8", newline="\n")
        record.path("audio/mix.bin").write_bytes(b"mix 1")
    first = records.record_path(RECORD_A)
    assert (first / "song.yaml").read_text(encoding="utf-8") == "song 1"
    assert (first / "images" / "node-0.png").read_bytes() == b"image"
    assert (first / "report.json").read_text(encoding="utf-8") == report_1
    assert (first / "audio" / "mix.bin").read_bytes() == b"mix 1"
    with pytest.raises(_InterruptedError):
        _interrupt_record(records, RECORD_SUFFIX)
    assert not records.record_path(RECORD_B).exists(), "an exception left a record"
    records.sweep()

    # Identical bytes under a record key are a no-op, even when the images differ, which are not
    # compared; different report or mix bytes are refused, naming the key and the file. A
    # published report reads, parses, and names its own key: a record that does not is damaged,
    # and a publish swaps it out instead of comparing.
    with records.write_record("song 1", RECORD_SUFFIX, record_key=RECORD_A, latest=True) as record:
        record.path("images/node-0.png").write_bytes(b"a different image")
        record.path("report.json").write_text(report_1, encoding="utf-8", newline="\n")
        record.path("audio/mix.bin").write_bytes(b"mix 1")
    assert (first / "report.json").read_text(encoding="utf-8") == report_1
    assert (first / "images" / "node-0.png").read_bytes() == b"image"

    def publish_record(image: bytes, file: str, bytes_: bytes) -> None:
        with records.write_record(
            "song 1", RECORD_SUFFIX, record_key=RECORD_A, latest=True
        ) as record:
            record.path("images/node-0.png").write_bytes(image)
            record.path("audio/mix.bin").write_bytes(b"mix 1")
            record.path(file).write_bytes(bytes_)

    for file, bytes_ in (("report.json", report_2.encode()), ("audio/mix.bin", b"mix 2")):
        with pytest.raises(ValueError, match=RECORD_A):
            publish_record(b"image", file, bytes_)
    assert (first / "report.json").read_text(encoding="utf-8") == report_1

    # An incomplete analysis publishes nothing: its report is a swept draft, and no key address
    # or `latest` exists.
    with records.write_record("draft", RECORD_SUFFIX, record_key=RECORD_C, latest=False) as record:
        record.path("report.json").write_text("draft report", encoding="utf-8", newline="\n")
    assert not records.record_path(RECORD_C).exists(), "an incomplete record took a key address"
    draft = records.record_path(RECORD_C).parent / f".tmp-records-{RECORD_C}"
    assert (draft / "report.json").read_text(encoding="utf-8") == "draft report"
    records.sweep()
    assert not draft.exists(), "sweep left an incomplete record's draft"
    records.clear_latest()

    # `latest_key` reads the store's own link, and `prune_records` deletes all but the newest
    # `keep` keyed records, oldest first by mtime with the key as the tie-break, never the
    # protected key, a draft, or anything that is not a keyed record; the deleted keys are the
    # return value, the kept ones `record_keys`.
    assert records.latest_key() is None, "`latest` named a record after it was cleared"
    prune_keys = sorted(("1" * 64, "2" * 64, "3" * 64))
    for index, key in enumerate(prune_keys):
        with records.write_record("song", RECORD_SUFFIX, record_key=key, latest=True) as record:
            record.path("report.json").write_text(
                json.dumps({"record_key": key}), encoding="utf-8", newline="\n"
            )
        os.utime(records.record_path(key), (1_000_000_000 + index, 1_000_000_000 + index))
    assert records.latest_key() == prune_keys[-1]
    records.clear_latest()
    assert sorted(records.record_keys()) == sorted([RECORD_A, *prune_keys])
    # `newest_record_key` names the record `prune_records` would keep last, whatever `latest` says.
    assert records.latest_key() is None
    assert records.newest_record_key() == RECORD_A, "the newest record is the one written last"
    assert records.prune_records(1) == prune_keys, "prune kept more than the newest record"
    assert not any(records.record_path(key).is_dir() for key in prune_keys)
    assert records.record_path(RECORD_A).is_dir(), "prune deleted the newest record"
    with pytest.raises(ValueError, match="keep"):
        records.prune_records(0)
    # The protected key survives even when oldest, and is not counted in `keep`; a draft and
    # everything that is not a keyed record are untouched.
    with records.write_record("song", RECORD_SUFFIX, record_key=prune_keys[0], latest=True) as r:
        r.path("report.json").write_text(
            json.dumps({"record_key": prune_keys[0]}), encoding="utf-8", newline="\n"
        )
    os.utime(records.record_path(prune_keys[0]), (999_999_999, 999_999_999))
    (records.record_path(RECORD_A).parent / f".tmp-records-{prune_keys[1]}").mkdir()
    assert records.prune_records(1, prune_keys[0]) == []
    assert records.record_path(prune_keys[0]).is_dir(), "prune deleted the protected record"
    assert (records.record_path(RECORD_A).parent / f".tmp-records-{prune_keys[1]}").is_dir(), (
        "prune deleted a draft"
    )
    # Pointing `latest` at a record makes it the newest, so the order never leaves the record
    # `latest` names behind a record the prune would then keep instead.
    os.utime(records.record_path(RECORD_A), (1_000_000_000, 1_000_000_000))
    assert records.newest_record_key() == RECORD_A
    records.point_latest(prune_keys[0])
    assert records.newest_record_key() == prune_keys[0], "point_latest left the record behind"
    records.clear_latest()
    records.sweep()

    with store.lock():
        with pytest.raises(SongBusyError), renders.song(SongId("songs/contract.yaml")).lock():
            pass
        with renders.song(SongId("songs/other.yaml")).lock():
            pass
    with store.lock():
        pass

    # No two songs' units or records, and no preview, share a path.
    paths = [unit.stem_path(0), first / "song.yaml", first / "report.json"]
    other = renders.song(SongId("songs/other.yaml"))
    with other.write_unit(KEY_A) as draft:
        draft.stem_path(0).write_bytes(b"other song")
        draft.describe(0, StemStatus.RENDERED, -6.0)
    with other.write_record("song", Suffix(".yaml"), record_key=RECORD_A, latest=True) as record:
        record.path("report.json").write_text("report", encoding="utf-8", newline="\n")
    other_unit = other.find(KEY_A)
    assert other_unit is not None
    paths += [other_unit.stem_path(0), other.record_path(RECORD_A) / "song.yaml"]
    preview = renders.preview_path(Identifier("lead"), Identifier("song"))
    assert preview.parent.is_dir()
    paths.append(preview)
    shared = sorted({str(path) for path in paths if paths.count(path) > 1})
    assert not shared, f"two files share a path: {shared}"
    assert unit.stem_path(0).read_bytes() == b"first stem", "another song's unit changed this one's"


def check_mixer_contract(mixer: object) -> None:
    """Check a Mixer: the mix of one stem and of three has the stems' length."""
    assert isinstance(mixer, Mixer)
    for count in (1, 3):
        stems = [
            MixInput(TrackName(f"track{index}"), constant_audio(0.1), -3.0)
            for index in range(count)
        ]
        mixed = mixer.mix(stems, CONTRACT_FRAMES)
        assert isinstance(mixed, Audio)
        assert mixed.frames == CONTRACT_FRAMES, f"a mix of {count} has {mixed.frames} frames"


def check_measurer_contract(measurer: object) -> None:
    """Check a Measurer: levels for every band, a true peak, one SpanLevels per span, and no
    loudness for silence, for mono and stereo audio."""
    assert isinstance(measurer, Measurer)
    tone = (np.sin(2 * np.pi * 440 * np.arange(CONTRACT_FRAMES) / SAMPLE_RATE) * 0.5).astype(
        np.float32
    )
    middle = CONTRACT_FRAMES // 2
    spans = ((0, middle), (middle, CONTRACT_FRAMES), (100, 101))
    silence = np.zeros((2, CONTRACT_FRAMES), np.float32)
    for samples in (np.stack([tone, tone]), tone[np.newaxis, :], silence):
        levels = measurer.measure(samples, SAMPLE_RATE, spans)
        assert isinstance(levels, Levels), f"measure returned a {type(levels).__name__}"
        assert set(levels.bands_db) == set(BANDS), f"measured bands {sorted(levels.bands_db)}"
        assert isinstance(levels.true_peak_dbtp, float)
        assert len(levels.spans) == len(spans), f"{len(levels.spans)} span levels for 3 spans"
        assert all(isinstance(level, SpanLevels) for level in levels.spans)
        assert measurer.measure(samples, SAMPLE_RATE, ()).spans == ()
    quiet = measurer.measure(silence, SAMPLE_RATE, spans)
    assert quiet.integrated_lufs is None
    assert [level.integrated_lufs for level in quiet.spans] == [None] * len(spans)
    assert quiet.true_peak_dbtp == FLOOR_DBFS
    # A span shorter than 400 ms has no loudness, and the whole tone has some.
    loud = measurer.measure(np.stack([tone, tone]), SAMPLE_RATE, spans)
    assert loud.integrated_lufs is not None
    assert loud.spans[2].integrated_lufs is None
    assert loud.true_peak_dbtp > FLOOR_DBFS
    # The precondition is one frame: a short audio measures, and loudness may read None.
    for frames in (1, 100, SAMPLE_RATE // 10, 19_199):
        short = np.full((NUM_CHANNELS, frames), 0.1, dtype=np.float32)
        levels = measurer.measure(short, SAMPLE_RATE, ((0, frames),))
        assert set(levels.bands_db) == set(BANDS), (
            f"{frames} frames measured {sorted(levels.bands_db)}"
        )
        assert len(levels.spans) == 1
        # Under 400 ms there is no integrated loudness to read.
        assert levels.integrated_lufs is None, f"{frames} frames read a loudness"


def check_visualizer_contract(visualizer: object, tmp_path: Path) -> None:
    """Check a Visualizer: it writes a non-empty file at the path."""
    assert isinstance(visualizer, Visualizer)
    assert isinstance(visualizer.suffix, Suffix)
    path = tmp_path / f"image{visualizer.suffix}"
    visualizer.draw(constant_audio(0.1), path, "contract")
    assert path.is_file(), "draw wrote no file"
    assert path.stat().st_size > 0, "draw wrote an empty file"
    # The precondition is one frame, fewer than a transform window.
    for frames in (1, 100, 19_199):
        short = tmp_path / f"short-{frames}{visualizer.suffix}"
        visualizer.draw(constant_audio(0.1, frames), short, "contract")
        assert short.stat().st_size > 0, f"draw wrote an empty file for {frames} frames"
