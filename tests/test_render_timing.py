"""Render timing: each rendered unit's `meta.json` records its timing, and the run prints one
summary line, `rendered N units (X.Xs audio) in Y.Ys (Z.Zx realtime)`."""

import json
import re
from pathlib import Path
from typing import cast

import pytest
from fakes import FakeInstrument, FakeSound, NpyAudioFiles, TempScratch

from poser.adapters.filestore import FileRenderStore
from poser.adapters.filesystem import native
from poser.core.loading import LoadedSong
from poser.core.names import SongId, Suffix
from poser.core.rendering import render_song
from poser.core.song import Note, Song, Track

DELAY_S = 0.05
SONG_ID = SongId("songs/demo.yaml")
NOTE = (Note(at=0, pitch=60, length=1, velocity=100),)
# One beat at 120 BPM (0.5 s) plus the fixed 2 s tail, per unit.
UNIT_AUDIO_SECONDS = 2.5
SUMMARY = r"rendered 2 units \(5\.0s audio\) in \d+\.\ds \(\d+\.\dx realtime\)"
SONG = Song(bpm=120, tracks=(Track("lead", "fake", NOTE), Track("bass", "fake:pad", NOTE)))


def instrument() -> FakeInstrument:
    delayed = FakeSound(delay_s=DELAY_S)
    return FakeInstrument(
        "fake", {None: delayed, "pad": FakeSound("a pad", "pad", 0.2, delay_s=DELAY_S)}
    )


def render(tmp_path: Path, fake: FakeInstrument, *, force: bool) -> None:
    renders = FileRenderStore(tmp_path / "renders", Suffix(".npy"), native())
    render_song(
        LoadedSong(SONG),
        renders,
        SONG_ID,
        {fake.name: fake},
        NpyAudioFiles(),
        scratch=TempScratch(),
        force=force,
        decoders=(),
        song_dir=Path(),
    )


def unit_metas(tmp_path: Path) -> list[dict[str, object]]:
    objects = tmp_path / "renders" / "songs" / "demo.yaml" / "objects"
    directories = sorted(objects.iterdir())
    assert len(directories) == 2
    return [
        json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        for directory in directories
    ]


def test_a_render_prints_one_summary_line_and_records_each_unit_s_timing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    render(tmp_path, instrument(), force=False)

    assert re.search(SUMMARY, capsys.readouterr().out)
    for meta in unit_metas(tmp_path):
        assert set(meta) == {"stems", "timing"}
        timing = cast("dict[str, float]", meta["timing"])
        assert timing["seconds"] > 0.0
        assert timing["audio_seconds"] == UNIT_AUDIO_SECONDS


def test_a_forced_rerender_records_timing_again_with_the_same_audio_seconds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    render(tmp_path, instrument(), force=False)
    capsys.readouterr()

    render(tmp_path, instrument(), force=True)

    # The timing object is data: only `seconds` varies, so the test asserts its presence and
    # positivity, never its value, and `audio_seconds` stays the unit's own duration.
    assert re.search(SUMMARY, capsys.readouterr().out)
    for meta in unit_metas(tmp_path):
        timing = cast("dict[str, float]", meta["timing"])
        assert timing["seconds"] > 0.0
        assert timing["audio_seconds"] == UNIT_AUDIO_SECONDS


def test_a_run_that_renders_nothing_publishes_no_timing_and_counts_zero_units(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = instrument()
    render(tmp_path, fake, force=False)
    capsys.readouterr()

    render(tmp_path, fake, force=False)

    assert "rendered 0 units (0.0s audio)" in capsys.readouterr().out
    for meta in unit_metas(tmp_path):
        timing = cast("dict[str, float]", meta["timing"])
        assert timing["audio_seconds"] == UNIT_AUDIO_SECONDS
