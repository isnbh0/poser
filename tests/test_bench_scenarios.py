"""Unit tests for the benchmark scenarios in `benchmarks/run.py`: no subprocess, no plugin.

The runner module is loaded from its path, because `benchmarks/` is tooling, not a package.
"""

import importlib.util
import runpy
from pathlib import Path
from types import ModuleType

import pytest
from beats import end_of, length_of

from poser.compose import parse_config
from poser.core.ports import default_concurrency
from poser.core.timeline import Beats

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_SCRIPT = REPO_ROOT / "benchmarks" / "run.py"
MINIMAL_CONFIG = """\
[instruments.test]
adapter = "pedalboard"
path = "/nonexistent/plugin.vst3"
"""


def load_runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("poser_benchmarks_run", RUN_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {RUN_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load_runner()


def test_scenario_catalog_matches_its_names() -> None:
    for item in bench.SCENARIOS:
        density, count, noun, length = item.name.split("-")
        assert item.density == density
        assert noun == "track"
        assert item.tracks == int(count)
        assert item.length == length
    names = {item.name for item in bench.SCENARIOS}
    assert len(names) == len(bench.SCENARIOS)
    assert bench.scenario("dense-4-track-long").tracks == 4


def test_same_scenario_builds_identical_songs() -> None:
    item = bench.scenario("dense-4-track-short")
    first = bench.build_scenario_song(item, "synth")
    second = bench.build_scenario_song(item, "synth")
    assert first == second
    assert first.tracks == second.tracks


def test_track_and_note_counts_match_the_definitions() -> None:
    for item in bench.SCENARIOS:
        song = bench.build_scenario_song(item, "synth")
        assert len(song.tracks) == item.tracks
        for track in song.tracks:
            if item.density == "sparse":
                assert len(track.notes) <= item.beats // 6
            else:
                assert len(track.notes) >= item.beats // 2


def test_sparse_and_dense_differ() -> None:
    sparse = bench.build_scenario_song(bench.scenario("sparse-1-track-short"), "synth")
    dense = bench.build_scenario_song(bench.scenario("dense-1-track-short"), "synth")
    sparse_notes = sparse.tracks[0].notes
    dense_notes = dense.tracks[0].notes
    assert len(sparse_notes) < len(dense_notes)
    assert min(length_of(note) for note in sparse_notes) >= 4.0
    assert max(length_of(note) for note in dense_notes) <= 1.0


def test_durations_match_the_short_and_long_contracts() -> None:
    for item in bench.SCENARIOS:
        song = bench.build_scenario_song(item, "synth")
        last_beat = max(end_of(note) for track in song.tracks for note in track.notes)
        duration = song.graph().timeline.seconds(Beats(last_beat))
        expected = 30.0 if item.length == "short" else 180.0
        assert duration == pytest.approx(expected, rel=0.01), item.name


def test_generated_script_rebuilds_the_same_song(tmp_path: Path) -> None:
    # The four-track scenario also exercises the non-zero per-track gain in the emitter.
    song = bench.build_scenario_song(bench.scenario("sparse-4-track-short"), "synth")
    path = tmp_path / "scenario.py"
    path.write_text(bench.scenario_script_text(song), encoding="utf-8", newline="\n")
    build = runpy.run_path(str(path))["build"]
    assert build() == song


def test_edit_changes_exactly_one_track() -> None:
    song = bench.build_scenario_song(bench.scenario("sparse-4-track-short"), "synth")
    edited = bench.edited_song(song)
    assert len(edited.tracks) == len(song.tracks)
    for before, after in list(zip(song.tracks, edited.tracks, strict=True))[1:]:
        assert after == before
    for before, after in zip(song.tracks[0].notes, edited.tracks[0].notes, strict=True):
        assert after.pitch == before.pitch + 12.0
        assert (after.at, after.length, after.velocity) == (
            before.at,
            before.length,
            before.velocity,
        )


def test_variant_config_text_rewrites_the_render_table(tmp_path: Path) -> None:
    path = tmp_path / "poser.toml"
    for variant in bench.QUICK_VARIANTS + bench.FULL_VARIANTS:
        text = bench.config_text_with_variant(MINIMAL_CONFIG, variant)
        path.write_text(text, encoding="utf-8", newline="\n")
        config = parse_config(text, path)
        assert config.pool == (variant.pool if variant.pool is not None else True), variant.name
        expected = variant.concurrency if variant.concurrency is not None else default_concurrency()
        assert config.concurrency == expected, variant.name
    # A config that already had a `[render]` table has it replaced, not duplicated.
    with_render = MINIMAL_CONFIG + "[render]\npool = false\npatience = 2.0\n"
    stripped = bench.config_text_with_variant(with_render, bench.Variant("default", True, None))
    assert stripped.count("[render]") == 1
    replaced = parse_config(stripped, path)
    assert replaced.pool is True
    assert replaced.patience == 1.0
