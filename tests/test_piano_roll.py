"""Authored-note projection and headless drawing contracts."""

import math
import os
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from lanes import Change, lanes
from matplotlib import image
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from poser.adapters import piano_roll
from poser.core.graph import DelayNode, EffectNode, Graph, Wire
from poser.core.meter import Meter, MeterSpan
from poser.core.piano_roll import PianoRoll, PianoRollPanel, project_piano_roll
from poser.core.rules import BeatNote, Note
from poser.core.song import Song, Track


def song() -> Song:
    notes = (Note(0.25, 0, 1.5, 1), Note(0.5, 127, 2.25, 127), Note(0.25, 0, 1.5, 1))
    return Song(
        123.5,
        (
            Track("lead", "synth", notes, effects=("echo",)),
            Track("bass", "bass", (Note(3.125, 36, 0.5, 64),)),
        ),
    )


def test_projection_preserves_authored_events_without_compiling() -> None:
    source = song()
    before = repr(source)
    roll = project_piano_roll(source.graph())
    assert roll.tempo == 123.5
    assert tuple(panel.name for panel in roll.panels) == ("lead", "bass")
    assert roll.panels[0].notes == (
        BeatNote(0.25, 1.75, 0, 1),
        BeatNote(0.5, 2.75, 127, 127),
        BeatNote(0.25, 1.75, 0, 1),
    )
    assert roll.panels[1].notes == (BeatNote(3.125, 3.625, 36, 64),)
    assert repr(source) == before
    changed = replace(
        source,
        tracks=tuple(
            replace(t, sound="different", gain=-12, automation=lanes(Change(0, 1, 100)), effects=())
            for t in source.tracks
        ),
    )
    assert project_piano_roll(changed.graph()) == roll


def test_graph_filtering_order_and_routing_independence() -> None:
    tracks = song().graph().nodes
    graph = Graph(
        123.5,
        (tracks[2], DelayNode("delay", delay_samples=512), tracks[1], tracks[0]),
        (Wire("lead", "delay", "audio"),),
    )
    roll = project_piano_roll(graph)
    assert tuple(p.name for p in roll.panels) == ("bass", "lead")
    assert roll == project_piano_roll(replace(graph, wires=()))
    assert project_piano_roll(Graph(120, (EffectNode("fx", effect="unknown"),))).panels == ()


@pytest.mark.parametrize("tempo", [0, -1, float("nan"), float("inf"), -float("inf"), True, "120"])
def test_invalid_tempo(tempo: object) -> None:
    with pytest.raises(ValueError, match="positive number"):
        PianoRoll(cast("float", tempo), ())


@pytest.mark.parametrize("name", ["", "bad name", "../bad", 123])
def test_invalid_panel_name(name: object) -> None:
    with pytest.raises(ValueError, match="panel name must contain only"):
        PianoRollPanel(cast("str", name), ())


def test_a_panel_name_windows_reserves_says_why() -> None:
    with pytest.raises(ValueError, match="panel name must not be 'aux': Windows reserves it"):
        PianoRollPanel("aux", ())


def test_invalid_collections_and_duplicate_names() -> None:
    for notes in (None, (1,), ({"pitch": 60},)):
        with pytest.raises(ValueError, match="Panel notes"):
            PianoRollPanel("valid", cast("tuple[BeatNote, ...]", notes))
    for panels in (None, (1,), (PianoRollPanel("a", ()), PianoRollPanel("A", ()))):
        with pytest.raises(ValueError, match=r"Panels|duplicate"):
            PianoRoll(120, cast("tuple[PianoRollPanel, ...]", panels))
    with pytest.raises(ValueError, match="finite"):
        PianoRollPanel("a", (BeatNote(1e308, math.inf, 60, 100),))
    with pytest.raises(ValueError, match="finite"):
        PianoRollPanel("a", (BeatNote(2, 1, 60, 100),))


def test_normalization_and_immutability() -> None:
    notes = [BeatNote(0, 1, 60, 100)]
    panel = PianoRollPanel("track.name", cast("tuple[BeatNote, ...]", notes))
    panels = [panel]
    roll = PianoRoll(120, cast("tuple[PianoRollPanel, ...]", panels))
    notes.clear()
    panels.clear()
    assert roll.panels == (panel,)
    assert panel.notes == (BeatNote(0, 1, 60, 100),)
    for target, field, value in (
        (roll, "tempo", 99),
        (panel, "notes", ()),
        (panel.notes[0], "start", 99),
    ):
        with pytest.raises(FrozenInstanceError):
            setattr(target, field, value)


def test_figure_geometry_and_labels() -> None:
    roll = project_piano_roll(song().graph())
    figure = piano_roll.build_figure(roll)
    try:
        assert len(figure.axes) == 2
        assert any("123.5 BPM" in text.get_text() for text in figure.texts)
        assert any("Velocity" in text.get_text() for text in figure.texts)
        colors = []
        for axes, panel in zip(figure.axes, roll.panels, strict=True):
            assert axes.get_title(loc="left") == panel.name
            assert axes.get_ylabel() == "MIDI pitch"
            assert axes.get_xlim() == (0, 3.625)
            assert len(axes.patches) == len(panel.notes)
            for patch, note in zip(axes.patches, panel.notes, strict=True):
                assert isinstance(patch, Rectangle)
                assert (patch.get_x(), patch.get_y()) == (note.start, note.pitch - 0.5)
                assert (patch.get_width(), patch.get_height()) == (note.end - note.start, 1)
                assert patch.get_alpha() == pytest.approx(0.25 + 0.75 * note.velocity / 127)
                assert axes.get_ylim()[0] <= note.pitch - 0.5
                assert axes.get_ylim()[1] >= note.pitch + 0.5
            colors.append(axes.patches[0].get_facecolor()[:3])
        assert colors[0] != colors[1]
        assert figure.axes[-1].get_xlabel() == "Beats"
        assert figure.axes[0].get_shared_x_axes().joined(*figure.axes)
        figure.canvas.draw()
    finally:
        figure.clear()


@pytest.mark.parametrize("panels", [(), (PianoRollPanel("empty", ()),)])
def test_empty_views(panels: tuple[PianoRollPanel, ...], tmp_path: Path) -> None:
    roll = PianoRoll(120, panels)
    figure = piano_roll.build_figure(roll)
    try:
        axes = figure.axes[0]
        assert axes.get_xlim() == (0, 1)
        assert axes.get_xlabel() == "Beats"
        if not panels:
            assert any(t.get_text() == "No authored notes" for t in axes.texts)
        else:
            assert axes.get_title(loc="left") == "empty"
    finally:
        figure.clear()
    path = tmp_path / "empty.png"
    piano_roll.write_png(roll, path)
    assert image.imread(path).size > 0


def test_png_and_io_failure(tmp_path: Path) -> None:
    roll = project_piano_roll(song().graph())
    path = tmp_path / "notes.png"
    piano_roll.write_png(roll, path)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert image.imread(path).size > 0
    with pytest.raises(FileNotFoundError):
        piano_roll.write_png(roll, tmp_path / "missing" / "notes.png")
    assert not (tmp_path / "missing").exists()


def test_writer_clears_on_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    roll = PianoRoll(120, ())
    figure = piano_roll.build_figure(roll)
    monkeypatch.setattr(piano_roll, "build_figure", lambda _: figure)
    with pytest.raises(FileNotFoundError):
        piano_roll.write_png(roll, tmp_path / "absent" / "notes.png")
    assert not figure.axes


def test_builder_clears_partial_figure(monkeypatch: pytest.MonkeyPatch) -> None:
    figure = Figure()
    monkeypatch.setattr("matplotlib.figure.Figure", lambda **kwargs: figure)

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("construction failed")

    monkeypatch.setattr(figure, "tight_layout", fail)
    with pytest.raises(RuntimeError, match="construction failed"):
        piano_roll.build_figure(PianoRoll(120, ()))
    assert not figure.axes
    assert not figure.texts


def test_headless_without_plugins(tmp_path: Path) -> None:
    code = """
import sys
from pathlib import Path
from poser.core.piano_roll import PianoRoll
from poser.adapters.piano_roll import build_figure, write_png
roll = PianoRoll(120, ())
figure = build_figure(roll)
assert figure.axes
figure.clear()
write_png(roll, Path(sys.argv[1]))
assert "matplotlib.pyplot" not in sys.modules
assert "pedalboard" not in sys.modules
assert not any(name.startswith("poser.adapters.pedalboard") for name in sys.modules)
"""
    env = {key: value for key, value in os.environ.items() if key != "DISPLAY"}
    env["MPLBACKEND"] = "Agg"
    subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "headless.png")],
        check=True,
        env=env,
        timeout=30,
    )


def test_a_fractional_pitch_draws_at_its_exact_height(tmp_path: Path) -> None:
    source = Song(100, (Track("lead", "synth", (Note(0, 60.5, 1, 100), Note(1, 64, 1, 90))),))
    roll = project_piano_roll(source.graph())

    assert [note.pitch for note in roll.panels[0].notes] == [60.5, 64]
    path = tmp_path / "quarter.png"
    piano_roll.write_png(roll, path)
    assert image.imread(path).size > 0


def metered_song() -> Song:
    tracks = (
        Track("lead", "synth", (Note(0, 60, 21, 100),)),
        Track("bass", "bass", (Note(7, 36, 1, 64),)),
    )
    return Song(120, tracks, meter=Meter((MeterSpan(0, 7),)))


def bar_lines(figure: Figure) -> list[list[float]]:
    """Return the beats of the vertical lines on each panel."""
    panels = []
    for axes in figure.axes:
        assert all(isinstance(line, Line2D) for line in axes.lines)
        panels.append([float(np.asarray(line.get_xdata())[0]) for line in axes.lines])
    return panels


def test_projection_gives_the_declared_bar_starts() -> None:
    assert project_piano_roll(metered_song().graph()).bars == (0, 7, 14)
    assert project_piano_roll(song().graph()).bars == ()


@pytest.mark.parametrize(
    "bars", [(-1, 4), (0, float("inf")), (0, float("nan")), (4, 0), (0, 4, 4), ("0",), 4, None]
)
def test_piano_roll_refuses_bad_bars(bars: object) -> None:
    with pytest.raises(ValueError, match="Bars"):
        PianoRoll(120, (), cast("tuple[float, ...]", bars))


def test_piano_roll_copies_bars() -> None:
    assert PianoRoll(120, (), cast("tuple[float, ...]", [0, 3.5])).bars == (0, 3.5)


def test_figure_draws_a_line_at_each_bar_start_on_every_panel() -> None:
    figure = piano_roll.build_figure(project_piano_roll(metered_song().graph()))
    try:
        assert bar_lines(figure) == [[0, 7, 14], [0, 7, 14]]
        for axes in figure.axes:
            assert all(line.get_zorder() < axes.patches[0].get_zorder() for line in axes.lines)
            assert axes.get_xlim() == (0, 21)
    finally:
        figure.clear()


def test_figure_draws_no_lines_without_bars() -> None:
    figure = piano_roll.build_figure(project_piano_roll(song().graph()))
    try:
        assert bar_lines(figure) == [[], []]
    finally:
        figure.clear()


def test_a_seconds_and_a_negative_note_project_in_beats() -> None:
    notes = (Note("500ms", 60, "1s", 90), Note(-1, 62, 1, 80))
    roll = project_piano_roll(Song(120, (Track("lead", "synth", notes),)).graph())
    assert roll.panels[0].notes == (BeatNote(1.0, 3.0, 60, 90), BeatNote(-1.0, 0.0, 62, 80))
