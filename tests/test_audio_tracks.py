"""Audio tracks: clips planned, keyed, and rendered into stems, on real WAV files and fakes."""

from pathlib import Path
from typing import override

import numpy as np
import pytest
from fakes import (
    FakeEffect,
    FakeMeasurer,
    FakeMixer,
    FakeRecordWriter,
    FakeRenderStore,
    FakeVisualizer,
    NpyAudioFiles,
    TempScratch,
)
from pedalboard.io import WriteableAudioFile

from poser.adapters.wav import WavDecoder
from poser.core.analysis import AnalysisTools, analyze_song
from poser.core.audio import SAMPLE_RATE
from poser.core.automation import Lane, Point
from poser.core.graph import AudioNode, Clip, EffectNode, Graph, Wire
from poser.core.jsonvalue import JsonValue
from poser.core.loading import LoadedSong
from poser.core.names import Identifier, NodeName, SongId
from poser.core.planning import (
    ClipUnit,
    Plan,
    ResolvedAudio,
    Unplanned,
    plan,
    resolve_all,
)
from poser.core.ports import AudioDecoder, AudioFileError, AudioInfo, DecodedAudio
from poser.core.rendering import NotRendered, Rendered, SongResult, render_song
from poser.core.report import CompleteReport, gain_record
from poser.core.song import AudioTrack, Note, Song, Track
from poser.core.statuses import RenderFailureStatus, SkipStatus, StemStatus
from poser.core.timeline import Seconds, Window

SONG_ID = SongId("songs/demo.yaml")
LOOPS = NodeName("loops")


def write_wav(path: Path, audio: np.ndarray, rate: int = SAMPLE_RATE) -> Path:
    with WriteableAudioFile(  # ty: ignore[no-matching-overload]
        str(path), samplerate=rate, num_channels=audio.shape[0], bit_depth=32
    ) as output:
        output.write(audio.astype(np.float32))
    return path


def ramp(frames: int = SAMPLE_RATE, channels: int = 2) -> np.ndarray:
    """A float32 ramp, 0 up toward 1 across the file, the same in every channel."""
    line = (np.arange(frames, dtype=np.float64) / frames).astype(np.float32)
    return np.tile(line, (channels, 1))


class Studio:
    """A song directory and a store, and a way to plan and render a song on them."""

    def __init__(self, tmp_path: Path, decoders: tuple[AudioDecoder, ...] | None = None) -> None:
        self.dir = tmp_path / "song"
        self.dir.mkdir(parents=True)
        self.renders = FakeRenderStore(tmp_path / "renders")
        self.store = self.renders.song(SONG_ID)
        self.audio_files = NpyAudioFiles()
        self.decoders = (WavDecoder(),) if decoders is None else decoders
        self.effects: dict[Identifier, FakeEffect] = {}

    def wav(self, name: str, audio: np.ndarray, rate: int = SAMPLE_RATE) -> str:
        write_wav(self.dir / name, audio, rate)
        return name

    def plan(self, song: Song | Graph) -> Plan:
        graph = LoadedSong(song).graph
        resolved = resolve_all(graph, {}, self.effects, decoders=self.decoders, song_dir=self.dir)
        return plan(graph, resolved)

    def render(self, song: Song | Graph) -> dict[NodeName, SongResult]:
        results = render_song(
            LoadedSong(song),
            self.renders,
            SONG_ID,
            {},
            self.audio_files,
            effects=self.effects,
            decoders=self.decoders,
            song_dir=self.dir,
            scratch=TempScratch(),
            force=False,
            print_summary=False,
        )
        return {result.node: result for result in results}

    def stem(self, song: Song | Graph, name: str) -> np.ndarray:
        """The named node's stored stem, as float32 (2, frames)."""
        unit, index = self.plan(song).place(name)
        assert not isinstance(unit, Unplanned)
        found = self.store.find(unit.key)
        assert found is not None
        frames = LoadedSong(song).graph.timeline.frames
        return self.audio_files.read(found.stem_path(index), frames).samples

    def key(self, song: Song | Graph, name: str = "loops") -> str:
        unit, _ = self.plan(song).place(name)
        assert not isinstance(unit, Unplanned)
        return unit.key


def one_clip_song(clip: Clip, **song: object) -> Song:
    return Song(bpm=120, tracks=(AudioTrack("loops", [clip]),), **song)  # ty: ignore[invalid-argument-type]


def skipped(studio: Studio, song: Song) -> Unplanned:
    unit, _ = studio.plan(song).place("loops")
    assert isinstance(unit, Unplanned)
    assert unit.status is SkipStatus.UNUSABLE_CLIP
    return unit


# Planning


def test_a_usable_clip_plans_as_a_clip_unit(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    song = one_clip_song(Clip(studio.wav("a.wav", ramp()), 0, "100ms"))

    unit, _ = studio.plan(song).place("loops")

    assert isinstance(unit, ClipUnit)
    assert isinstance(unit.resolved, ResolvedAudio)
    assert unit.input.frames == LoadedSong(song).graph.timeline.frames


def test_a_missing_file_is_an_unusable_clip(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    unit = skipped(studio, one_clip_song(Clip("gone.wav", 0, 1)))
    assert "gone.wav" in unit.detail
    assert "clip 0" in unit.detail


def test_a_suffix_no_decoder_claims_is_an_unusable_clip(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    (studio.dir / "a.flac").write_bytes(b"x")
    unit = skipped(studio, one_clip_song(Clip("a.flac", 0, 1)))
    assert "a.flac" in unit.detail
    assert ".flac" in unit.detail


def test_a_44k_file_is_an_unusable_clip_naming_its_rate(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    name = studio.wav("a.wav", ramp(44100), rate=44100)
    unit = skipped(studio, one_clip_song(Clip(name, 0, "100ms")))
    assert "44100" in unit.detail


def test_three_channels_are_an_unusable_clip(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    name = studio.wav("a.wav", ramp(SAMPLE_RATE, channels=3))
    unit = skipped(studio, one_clip_song(Clip(name, 0, "100ms")))
    assert "3 channels" in unit.detail


def test_a_decoder_whose_definition_fails_makes_an_unusable_clip(tmp_path: Path) -> None:
    class Undefined(WavDecoder):
        @property
        @override
        def definition(self) -> JsonValue:
            raise AudioFileError("the decoder library is missing")

    studio = Studio(tmp_path, decoders=(Undefined(),))
    unit = skipped(studio, one_clip_song(Clip(studio.wav("a.wav", ramp()), 0, "100ms")))
    assert "the decoder library is missing" in unit.detail
    assert "clip 0" in unit.detail


def test_a_truncated_file_is_an_unusable_clip(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    path = studio.dir / studio.wav("a.wav", ramp())
    path.write_bytes(path.read_bytes()[: int(path.stat().st_size * 0.6)])
    unit = skipped(studio, one_clip_song(Clip("a.wav", 0, "100ms")))
    assert "a.wav" in unit.detail
    assert "shorter than its audio data" in unit.detail


def test_a_clip_past_the_end_of_its_file_is_unusable(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    name = studio.wav("a.wav", ramp(SAMPLE_RATE // 2))
    unit = skipped(studio, one_clip_song(Clip(name, 0, "400ms", offset="200ms")))
    assert "a.wav" in unit.detail


def test_an_unusable_clip_skips_its_downstream_and_renders_the_rest(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    good = studio.wav("good.wav", ramp())
    song = Song(
        bpm=120,
        tracks=(
            AudioTrack("bad", [Clip("gone.wav", 0, 1)]),
            AudioTrack("good", [Clip(good, 0, "100ms")]),
        ),
    )
    results = studio.render(song)
    bad = results[NodeName("bad")]
    assert isinstance(bad, NotRendered)
    assert bad.status is SkipStatus.UNUSABLE_CLIP
    assert isinstance(results[NodeName("good")], Rendered)


# Rendering


def test_a_clip_before_the_render_start_moves_the_start_back(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    audio = ramp()
    song = one_clip_song(Clip(studio.wav("a.wav", audio), "-10ms", "100ms"))
    timeline = LoadedSong(song).graph.timeline

    results = studio.render(song)

    assert isinstance(results[LOOPS], Rendered)
    assert timeline.window_offset == 480
    stem = studio.stem(song, "loops")
    assert np.array_equal(stem[:, :480], audio[:, :480])


def test_offset_length_gain_and_fades_match_a_numpy_reference(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    audio = ramp()
    name = studio.wav("a.wav", audio)
    clip = Clip(name, 0, "50ms", offset="100ms", gain=-6.0, fade_in="10ms", fade_out="10ms")
    song = one_clip_song(clip)

    studio.render(song)

    length, offset, fade = 2400, 4800, 480
    expected = audio[:, offset : offset + length].astype(np.float64)
    envelope = np.full(length, 10 ** (-6.0 / 20))
    envelope[:fade] *= np.arange(fade) / fade
    envelope[length - fade :] *= np.arange(fade - 1, -1, -1) / fade
    expected = (expected * envelope).astype(np.float32)
    stem = studio.stem(song, "loops")
    assert np.array_equal(stem[:, :length], expected)
    assert not stem[:, length:].any()


def test_a_clip_before_a_zero_preroll_window_is_trimmed_with_its_whole_fades(
    tmp_path: Path,
) -> None:
    studio = Studio(tmp_path)
    audio = ramp()
    name = studio.wav("a.wav", audio)
    clip = Clip(name, "-10ms", "20ms", fade_in="10ms", fade_out="10ms")
    song = one_clip_song(clip, window=Window(0, 1), preroll=Seconds(0.0))

    studio.render(song)

    length = 960
    envelope = np.ones(length)
    envelope[:480] *= np.arange(480) / 480
    envelope[480:] *= np.arange(479, -1, -1) / 480
    whole = (audio[:, :length].astype(np.float64) * envelope).astype(np.float32)
    stem = studio.stem(song, "loops")
    assert np.array_equal(stem[:, :480], whole[:, 480:])
    assert not stem[:, 480:].any()


def test_a_clip_past_the_window_end_is_cut_at_the_stem_end(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    audio = ramp()
    name = studio.wav("a.wav", audio)
    song = one_clip_song(Clip(name, "900ms", "500ms"), window=Window(0, 2))

    studio.render(song)

    stem = studio.stem(song, "loops")
    frames = LoadedSong(song).graph.timeline.frames
    assert stem.shape == (2, frames)
    start = int(0.9 * SAMPLE_RATE)
    assert np.array_equal(stem[:, start:], audio[:, : frames - start])


def test_mono_appears_identically_on_both_channels(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    audio = ramp(channels=1)
    song = one_clip_song(Clip(studio.wav("a.wav", audio), 0, "100ms"))

    studio.render(song)

    stem = studio.stem(song, "loops")
    assert np.array_equal(stem[0], stem[1])
    assert np.array_equal(stem[0, :4800], audio[0, :4800])


def test_overlapping_clips_sum(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    name = studio.wav("a.wav", np.full((2, SAMPLE_RATE), 0.25, dtype=np.float32))
    song = Song(
        bpm=120,
        tracks=(AudioTrack("loops", [Clip(name, 0, "100ms"), Clip(name, "50ms", "100ms")]),),
    )

    studio.render(song)

    stem = studio.stem(song, "loops")
    assert np.allclose(stem[:, :2400], 0.25)
    assert np.allclose(stem[:, 2400:4800], 0.5)
    assert np.allclose(stem[:, 4800:7200], 0.25)


def test_a_file_that_changes_after_the_plan_reports_clip_changed(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    name = studio.wav("a.wav", ramp())
    song = one_clip_song(Clip(name, 0, "100ms"))

    class Rewriting(WavDecoder):
        """Rewrites the file the first time it decodes, as an editor might between the two."""

        @override
        def decode(self, path: Path) -> DecodedAudio:
            write_wav(path, ramp() * 0.5)
            return super().decode(path)

    studio.decoders = (Rewriting(),)
    results = studio.render(song)

    failure = results[LOOPS]
    assert isinstance(failure, NotRendered)
    assert failure.status is RenderFailureStatus.CLIP_CHANGED


def test_a_file_rewritten_for_the_decode_and_restored_reports_clip_changed(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    name = studio.wav("a.wav", ramp())
    original = (studio.dir / name).read_bytes()
    song = one_clip_song(Clip(name, 0, "100ms"))

    class Swapping(WavDecoder):
        """Rewrites the file once planning has probed it, and restores it after the decode."""

        @override
        def probe(self, path: Path) -> AudioInfo:
            info = super().probe(path)
            write_wav(path, ramp() * 0.5)
            return info

        @override
        def decode(self, path: Path) -> DecodedAudio:
            decoded = super().decode(path)
            path.write_bytes(original)
            return decoded

    studio.decoders = (Swapping(),)
    failure = studio.render(song)[LOOPS]

    assert isinstance(failure, NotRendered)
    assert failure.status is RenderFailureStatus.CLIP_CHANGED


def test_a_decode_of_another_length_than_the_probe_reports_clip_changed(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    name = studio.wav("a.wav", ramp())
    song = one_clip_song(Clip(name, 0, "100ms"))

    class Short(WavDecoder):
        @override
        def decode(self, path: Path) -> DecodedAudio:
            decoded = super().decode(path)
            return DecodedAudio(decoded.samples[:, :-1], decoded.sample_rate)

    studio.decoders = (Short(),)
    failure = studio.render(song)[LOOPS]

    assert isinstance(failure, NotRendered)
    assert failure.status is RenderFailureStatus.CLIP_CHANGED
    assert "changed between planning and rendering" in failure.detail


def test_an_audio_node_feeds_an_effect_the_clip_audio(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    drive = FakeEffect("drive", amount=2.0)
    studio.effects = {drive.name: drive}
    name = studio.wav("a.wav", np.full((2, SAMPLE_RATE), 0.25, dtype=np.float32))
    graph = Graph(
        120,
        (AudioNode("loops", [Clip(name, 0, "100ms")]), EffectNode("loud", effect="drive")),
        (Wire("loops", "loud", "audio"),),
    )

    results = studio.render(graph)

    assert isinstance(results[NodeName("loud")], Rendered)
    assert results[NodeName("loud")].status is StemStatus.RENDERED
    (request,) = drive.renders
    assert np.allclose(request.audio.samples[:, :4800], 0.25)
    assert not request.audio.samples[:, 4800:].any()
    assert np.allclose(studio.stem(graph, "loud")[:, :4800], 0.5)


def test_an_audio_tracks_fader_lane_scales_the_mix_and_keeps_the_stem(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    name = studio.wav("a.wav", np.full((2, SAMPLE_RATE), 0.25, dtype=np.float32))
    lane = Lane((Point(0, 0.0), Point(1, -6.0)))

    def song(gain: Lane | float) -> Song:
        track = AudioTrack("loops", [Clip(name, 0, "1s")], gain=gain)
        return Song(bpm=120, tracks=(track,), window=Window(0, 2))

    studio.render(song(0.0))
    assert all(
        isinstance(result, Rendered) and result.cached
        for result in studio.render(song(lane)).values()
    )
    report = analyze_song(
        LoadedSong(song(lane)),
        "demo",
        studio.renders,
        SONG_ID,
        {},
        studio.audio_files,
        FakeRecordWriter(),
        AnalysisTools(FakeMixer(), FakeMeasurer(), FakeVisualizer()),
        effects=studio.effects,
        decoders=studio.decoders,
        song_dir=studio.dir,
    ).report

    assert isinstance(report, CompleteReport)
    assert report.nodes[0].gain == gain_record(lane)
    latest = studio.store.latest()
    assert latest is not None
    mix = studio.audio_files.read(latest / f"audio/mix{studio.renders.stem_suffix}", SAMPLE_RATE)
    n = np.arange(SAMPLE_RATE)
    expected = 0.25 * np.where(n < 24000, 1.0, 10 ** (-6 / 20))
    assert np.allclose(mix.samples, expected, atol=1e-6)


# Keys


def test_one_changed_byte_changes_the_key(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    audio = ramp()
    name = studio.wav("a.wav", audio)
    song = one_clip_song(Clip(name, 0, "100ms"))
    before = studio.key(song)

    audio[0, 0] = 0.5
    studio.wav("a.wav", audio)

    assert studio.key(song) != before


def test_moving_the_song_directory_keeps_the_key(tmp_path: Path) -> None:
    first = Studio(tmp_path / "one")
    second = Studio(tmp_path / "two")
    audio = ramp()
    clip = Clip(first.wav("a.wav", audio), 0, "100ms")
    second.wav("a.wav", audio)
    song = one_clip_song(clip)

    assert first.key(song) == second.key(song)


def test_moving_the_clip_one_sample_changes_the_key(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    name = studio.wav("a.wav", ramp())
    here = one_clip_song(Clip(name, Seconds(0.0), "100ms"), window=Window(0, 1))
    moved = one_clip_song(Clip(name, Seconds(1 / SAMPLE_RATE), "100ms"), window=Window(0, 1))

    assert studio.key(here) != studio.key(moved)


def test_an_unchanged_clip_track_keeps_its_key_when_another_track_changes(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    clip = Clip(studio.wav("a.wav", ramp()), 0, "100ms")

    def song(pitch: int) -> Song:
        lead = Track("lead", "synth", (Note(at=0, pitch=pitch, length=1, velocity=100),))
        return Song(bpm=120, tracks=(AudioTrack("loops", [clip]), lead), window=Window(0, 2))

    assert studio.key(song(60)) == studio.key(song(62))


@pytest.mark.parametrize("field", ["gain", "fade_in", "offset"])
def test_a_clip_field_change_changes_the_key(tmp_path: Path, field: str) -> None:
    studio = Studio(tmp_path)
    name = studio.wav("a.wav", ramp())
    base = {"gain": 0.0, "fade_in": "0ms", "offset": "0ms"}
    changed = {**base, field: -3.0 if field == "gain" else "5ms"}

    one = one_clip_song(Clip(name, 0, "100ms", **base))
    two = one_clip_song(Clip(name, 0, "100ms", **changed))  # ty: ignore[invalid-argument-type]

    assert studio.key(one) != studio.key(two)
