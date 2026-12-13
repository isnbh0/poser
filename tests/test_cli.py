"""The commands, run through `main` in workspaces whose `poser.toml` selects test adapters."""

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import pytest
import yaml
from fakes import FakeInstrument, FakeSound
from helpers import assert_mode, fxp_bytes, set_instrument_guide
from workspaces import CommandWorkspace, make_workspace, write_script_song, write_song

from poser.adapters.song_formats import SONG_FORMATS
from poser.adapters.wav import WavAudioFiles
from poser.cli import analyze, check, guide, init_workspace, prune_records, render, sounds
from poser.cli.common import (
    EXIT_ALL_PASS,
    EXIT_BAD_CONFIG,
    EXIT_SOME_FAILED,
    EXIT_SONG_BUSY,
    align_rows,
)
from poser.compose import load
from poser.core.audio import SILENCE_DBFS
from poser.core.checking import CheckResult
from poser.core.checks import CheckAnalysis, CheckFailure, CheckFailureStatus, MeasuredStatus
from poser.core.guide import GENERATED
from poser.core.loading import load_song
from poser.core.names import Identifier, NodeName, SongId
from poser.core.planning import Unplanned, plan, resolve_all
from poser.core.ports import CaptureFailure

SONG = "songs/tune.yaml"


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CommandWorkspace:
    return make_workspace(tmp_path, monkeypatch)


def stem(workspace: CommandWorkspace, track: str, song: str = SONG) -> Path:
    """Where the store keeps the track's stem: its unit's object, at the track's position."""
    composition = load(workspace.config, workspace.root / "sounds", workspace.renders)
    graph = load_song(workspace.root / song, SONG_FORMATS).graph
    resolved = resolve_all(
        graph, composition.instruments(), composition.effects(), decoders=(), song_dir=Path()
    )
    unit, index = plan(graph, resolved).place(NodeName(track))
    assert not isinstance(unit, Unplanned)
    return workspace.renders / song / "objects" / unit.key / f"{index}.wav"


def out(capsys: pytest.CaptureFixture[str]) -> str:
    return capsys.readouterr().out


# render-song


def test_render_prints_the_table(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_song(workspace.root / SONG, ("lead", "synth:lead"), ("bass", "synth"))

    assert render.main([SONG]) == EXIT_ALL_PASS

    rows = [
        ("NODE", "STATUS", "CHANGES", "PEAK DBFS", "STEM"),
        ("bass", "rendered", "?", "-6.0", str(stem(workspace, "bass"))),
        ("lead", "rendered", "?", "-6.0", str(stem(workspace, "lead"))),
    ]
    lines = out(capsys).splitlines()
    assert re.fullmatch(
        r"rendered 2 units \(5\.0s audio\) in \d+\.\ds \(\d+\.\dx realtime\)", lines[0]
    )
    assert lines[1 : 1 + len(rows)] == align_rows(rows)
    assert stem(workspace, "lead").is_file()


def test_render_json_holds_rendered_cached_and_failed_tracks(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    song = workspace.root / SONG
    write_song(song, ("lead", "synth:lead"))
    render.main([SONG])
    capsys.readouterr()
    write_song(song, ("lead", "synth:lead"), ("pad", "synth:pad"), ("odd", "synth:nope"))

    assert render.main([SONG, "--json"]) == EXIT_SOME_FAILED

    assert json.loads(out(capsys)) == [
        {
            "node": "lead",
            "status": "rendered",
            "peak_dbfs": pytest.approx(-6.0, abs=0.1),
            "stem": str(stem(workspace, "lead")),
            "detail": None,
            "cached": True,
            "changes": "no_baseline",
            "truncations": [],
        },
        {
            "node": "odd",
            "status": "unknown_sound",
            "peak_dbfs": None,
            "stem": None,
            "detail": "no sound named 'nope'",
            "cached": False,
            "changes": None,
            "truncations": [],
        },
        {
            "node": "pad",
            "status": "rendered",
            "peak_dbfs": pytest.approx(-6.0, abs=0.1),
            "stem": str(stem(workspace, "pad")),
            "detail": None,
            "cached": False,
            "changes": "no_baseline",
            "truncations": [],
        },
    ]


def test_result_data_has_exactly_the_documented_keys(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_song(workspace.root / SONG, ("lead", "synth:lead"))

    render.main([SONG, "--json"])

    (data,) = json.loads(out(capsys))
    assert list(data) == [
        "node",
        "status",
        "peak_dbfs",
        "stem",
        "detail",
        "cached",
        "changes",
        "truncations",
    ]


def test_render_caches_then_force_renders_again(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_song(workspace.root / SONG, ("lead", "synth:lead"))
    render.main([SONG])
    capsys.readouterr()

    assert render.main([SONG]) == EXIT_ALL_PASS
    assert out(capsys).splitlines()[2].split()[:3] == ["lead", "rendered", "?"]
    render.main([SONG, "--json"])
    assert [result["cached"] for result in json.loads(out(capsys))] == [True]
    render.main([SONG, "--json", "--force"])
    assert [result["cached"] for result in json.loads(out(capsys))] == [False]
    assert len(workspace.module.BUILT["synth"][-1].renders) == 1


def test_render_names_an_unknown_instrument(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_song(workspace.root / SONG, ("lead", "keys:piano"))

    assert render.main([SONG]) == EXIT_SOME_FAILED

    assert out(capsys).splitlines()[-1] == "lead: no instrument 'keys' in poser.toml"


def test_render_failure_exits_one_with_its_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    instruments = '[instruments.synth]\nadapter = "{module}:instrument"\nfail = "crashed"\n'
    make_workspace(tmp_path, monkeypatch, instruments)
    write_song(tmp_path / SONG, ("lead", "synth"))

    assert render.main([SONG]) == EXIT_SOME_FAILED

    lines = out(capsys).splitlines()
    assert lines[2].split() == ["lead", "crashed", "?", "-", "-"]
    assert lines[3] == "lead: it crashed"


def test_render_prints_a_line_for_each_retry_of_a_late_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    instruments = '[instruments.synth]\nadapter = "{module}:instrument"\nlate_attempts = 1\n'
    make_workspace(tmp_path, monkeypatch, instruments)
    write_song(tmp_path / SONG, ("lead", "synth"))

    assert render.main([SONG]) == EXIT_ALL_PASS

    assert capsys.readouterr().err == (
        "render-song: lead: sound began 0.50 s after its first note; rendering again "
        "(attempt 2 of 3)\n"
    )


def test_song_outside_the_workspace_exits_2_before_its_script_runs(
    workspace: CommandWorkspace, tmp_path_factory: pytest.TempPathFactory
) -> None:
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    marker = elsewhere / "ran"
    song = write_script_song(elsewhere / "x.py", "synth", marker)

    for main in (render.main, analyze.main):
        assert main([str(song)]) == EXIT_BAD_CONFIG
    assert not marker.exists()


def test_song_overlapping_another_exits_2_before_its_script_runs(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_song(workspace.root / "songs" / "a.yaml", ("lead", "synth"))
    render.main(["songs/a.yaml"])
    (workspace.root / "songs" / "a.yaml").unlink()
    marker = workspace.root / "ran"
    write_script_song(workspace.root / "songs" / "a.yaml" / "b.py", "synth", marker)
    capsys.readouterr()

    assert render.main(["songs/a.yaml/b.py"]) == EXIT_BAD_CONFIG

    assert "would be inside the directory of the song 'songs/a.yaml'" in capsys.readouterr().err
    assert not marker.exists()


@pytest.mark.parametrize("prog", ["render-song", "analyze-song"])
def test_busy_song_exits_3(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str], prog: str
) -> None:
    write_song(workspace.root / SONG, ("lead", "synth"))
    store = load(workspace.config, workspace.root / "sounds", workspace.renders).render_store()
    main = render.main if prog == "render-song" else analyze.main

    with store.song(SongId(SONG)).lock():
        assert main([SONG]) == EXIT_SONG_BUSY

    assert capsys.readouterr().err.startswith(f"{prog}: ")
    assert not stem(workspace, "lead").exists()


def test_missing_song_exits_2(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    for main, prog in ((render.main, "render-song"), (analyze.main, "analyze-song")):
        assert main(["songs/missing.yaml"]) == EXIT_BAD_CONFIG
        assert capsys.readouterr().err.startswith(f"{prog}: ")
    assert not workspace.renders.exists()


def test_unreadable_song_exits_2(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    song = workspace.root / SONG
    song.parent.mkdir()
    song.write_text("bpm: [", encoding="utf-8", newline="\n")

    for main, prog in ((render.main, "render-song"), (analyze.main, "analyze-song")):
        assert main([SONG]) == EXIT_BAD_CONFIG
        assert capsys.readouterr().err.startswith(f"{prog}: ")


def test_bad_config_exits_2_before_any_work(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    marker = workspace.root / "ran"
    write_script_song(workspace.root / "songs" / "x.py", "synth", marker)
    workspace.write_config('[instruments.synth]\nadapter = "{module}:instrument"\nloud = true\n')

    assert render.main(["songs/x.py"]) == EXIT_BAD_CONFIG

    assert capsys.readouterr().err == (
        f"render-song: {workspace.config}: instruments.synth: unknown option 'loud'\n"
    )
    assert not marker.exists()


def test_an_unsupported_platform_exits_2_naming_it(
    workspace: CommandWorkspace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_song(workspace.root / SONG, ("lead", "synth"))
    monkeypatch.setattr(sys, "platform", "freebsd14")

    assert render.main([SONG]) == EXIT_BAD_CONFIG

    diagnostic = capsys.readouterr().err
    assert diagnostic.startswith("render-song: ")
    assert "freebsd14" in diagnostic
    assert "docs/setup.md#prerequisites" in diagnostic
    assert "poser.toml:" not in diagnostic
    assert not workspace.renders.exists()


# analyze-song


def test_analyze_prints_the_report_and_keeps_a_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace = make_workspace(tmp_path, monkeypatch)
    write_song(tmp_path / SONG, ("lead", "synth:lead"))
    render.main([SONG])
    capsys.readouterr()

    assert analyze.main([SONG, "--json"]) == EXIT_ALL_PASS

    report = json.loads(out(capsys))
    assert report["song"] == "tune"
    assert len(report["record_key"]) == 64
    assert report["record_key"] != report["mix_key"]
    assert "run" not in report
    (node,) = report["nodes"]
    assert node["status"] == "analyzed"
    assert report["mix"] is not None
    record = workspace.renders / SONG / "records" / report["record_key"]
    song_bytes = (record / "song.yaml").read_bytes()
    assert b"\r" not in song_bytes
    assert hashlib.sha256(song_bytes).hexdigest() == report["song_sha256"]


def test_analyze_table_has_a_mix_row(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_song(workspace.root / SONG, ("lead", "synth:lead"))
    render.main([SONG])
    capsys.readouterr()

    assert analyze.main([SONG]) == EXIT_ALL_PASS

    lines = out(capsys).splitlines()
    assert lines[0].split() == [
        "NAME",
        "STATUS",
        "GAIN",
        "DB",
        "PEAK",
        "DBFS",
        "LUFS",
        "CLIPPED",
        "DEFECTS",
    ]
    assert lines[1].split()[:3] == ["lead", "analyzed", "0.0"]
    assert lines[2].split()[:3] == ["[mix]", "written", "-"]
    (record,) = (workspace.renders / SONG / "records").iterdir()
    assert lines[3] == "mix changes: ?"
    assert lines[4] == f"record: {record}"
    assert len(lines) == 5


def test_analyze_table_shows_a_fader_lane_by_its_range(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    song = write_song(workspace.root / SONG, ("lead", "synth:lead"), ("pad", "synth:lead"))
    data = yaml.safe_load(song.read_text(encoding="utf-8"))
    data["tracks"][0]["gain"] = [
        {"at": 0, "value": -9, "shape": "linear"},
        {"at": 1, "value": 0},
    ]
    data["tracks"][1]["gain"] = [{"at": 0, "value": "off"}]
    song.write_text(yaml.safe_dump(data), encoding="utf-8", newline="\n")
    render.main([SONG])
    capsys.readouterr()

    assert analyze.main([SONG]) == EXIT_ALL_PASS

    rows = {line.split()[0]: line.split() for line in out(capsys).splitlines()[1:3]}
    assert rows["lead"][2:4] == ["lane", "-9..0"]
    assert rows["pad"][2:4] == ["lane", "off..off"]


def test_an_unchanged_song_prints_the_stored_report_unchanged(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_song(workspace.root / SONG, ("lead", "synth:lead"))
    render.main([SONG])
    assert analyze.main([SONG, "--json"]) == EXIT_ALL_PASS
    capsys.readouterr()

    assert analyze.main([SONG]) == EXIT_ALL_PASS

    lines = out(capsys).splitlines()
    (record,) = (workspace.renders / SONG / "records").iterdir()
    assert lines[-2] == f"record: {record}"
    assert lines[-1] == f"analysis unchanged (record {record.name[:8]})"
    assert len(lines) == 6


def test_an_unrendered_node_fails_the_analysis(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_song(workspace.root / SONG, ("lead", "synth:lead"))

    assert analyze.main([SONG]) == EXIT_SOME_FAILED
    lines = out(capsys).splitlines()
    assert lines[1].split() == ["lead", "not_rendered", "0.0", "-", "-", "-", "-"]
    assert lines[2].split() == ["[mix]", "not_written", "-", "-", "-", "-", "-"]
    assert lines[3] == "lead: render-song has not rendered this node's current inputs"
    (draft,) = (workspace.renders / SONG / "records").glob(".tmp-records-*")
    assert lines[4] == f"record: draft {draft.name[13:21]} (swept by the next analysis)"
    assert len(lines) == 5


def test_an_unplannable_node_reports_render_songs_status(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_song(workspace.root / SONG, ("lead", "synth:lead"), ("pad", "nowhere:pad"))
    render.main([SONG])
    capsys.readouterr()

    assert analyze.main([SONG]) == EXIT_SOME_FAILED

    lines = out(capsys).splitlines()
    assert lines[1].split()[:2] == ["lead", "measured"]
    assert lines[2].split() == ["pad", "unknown_sound", "0.0", "-", "-", "-", "-"]
    assert lines[3].split()[:2] == ["[mix]", "not_written"]
    assert lines[4] == "pad: no instrument 'nowhere' in poser.toml"


# prune-records


def published_records(workspace: CommandWorkspace) -> list[Path]:
    """The song's published record directories, not the drafts."""
    return sorted(
        path
        for path in (workspace.renders / SONG / "records").iterdir()
        if not path.name.startswith(".")
    )


def make_records(workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]) -> list[str]:
    """Render and analyze three song variants, giving the store three complete records, and
    fix their mtimes ascending in publish order so prune's order is deterministic."""
    keys = []
    for index, velocity in enumerate((100, 90, 80)):
        write_song(workspace.root / SONG, ("lead", "synth:lead"), velocity=velocity)
        assert render.main([SONG]) == EXIT_ALL_PASS
        capsys.readouterr()
        assert analyze.main([SONG, "--json"]) == EXIT_ALL_PASS
        key = json.loads(out(capsys))["record_key"]
        keys.append(key)
        os.utime(records_of(workspace) / key, (1_000_000_000 + index, 1_000_000_000 + index))
    capsys.readouterr()
    return keys


def records_of(workspace: CommandWorkspace) -> Path:
    return workspace.renders / SONG / "records"


def test_prune_records_keeps_the_newest_and_names_what_it_kept_and_pruned(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    keys = make_records(workspace, capsys)

    assert prune_records.main([SONG, "--keep", "1"]) == EXIT_ALL_PASS

    lines = out(capsys).splitlines()
    # `--keep 1` keeps the newest record alone, and it is the one `latest` names; the other
    # two are pruned, oldest first.
    assert lines == [f"kept {keys[2]}", f"pruned {keys[0]}", f"pruned {keys[1]}"]
    assert not (records_of(workspace) / keys[0]).is_dir()
    assert not (records_of(workspace) / keys[1]).is_dir()
    assert (records_of(workspace) / keys[2]).is_dir()


def test_prune_records_defaults_to_the_config_s_keep_records(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    keys = make_records(workspace, capsys)
    workspace.write_config(
        """
        [instruments.synth]
        adapter = "{module}:instrument"
        presets = ["lead", "pad"]

        [store]
        keep_records = 2
        """
    )

    assert prune_records.main([SONG]) == EXIT_ALL_PASS

    lines = out(capsys).splitlines()
    assert sum(line.startswith("kept ") for line in lines) == 2
    assert sum(line.startswith("pruned ") for line in lines) == 1
    assert len(published_records(workspace)) == 2
    assert f"pruned {keys[0]}" in lines


def test_prune_records_refuses_a_keep_below_one(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    make_records(workspace, capsys)

    assert prune_records.main([SONG, "--keep", "0"]) == EXIT_BAD_CONFIG

    assert "--keep must be a whole number of at least one" in capsys.readouterr().err
    assert len(published_records(workspace)) == 3


def test_prune_records_says_when_a_song_holds_no_records(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    write_song(workspace.root / SONG, ("lead", "synth:lead"))
    assert render.main([SONG]) == EXIT_ALL_PASS
    capsys.readouterr()

    assert prune_records.main([SONG]) == EXIT_ALL_PASS

    assert out(capsys).splitlines() == ["nothing to prune: the song holds no records"]


def test_prune_records_errors_cleanly_for_a_song_outside_the_workspace(
    workspace: CommandWorkspace,
    tmp_path_factory: pytest.TempPathFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    song = write_song(elsewhere / "tune.yaml", ("lead", "synth:lead"))

    assert prune_records.main([str(song)]) == EXIT_BAD_CONFIG

    assert capsys.readouterr().err.startswith("prune-records: ")


# check-instruments


def test_check_prints_the_table_and_exits_1_when_one_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    instruments = """
[instruments.synth]
adapter = "{module}:instrument"

[instruments.broken]
adapter = "{module}:instrument"
fail = "timed_out"
"""
    make_workspace(tmp_path, monkeypatch, instruments)

    assert check.main([]) == EXIT_SOME_FAILED

    rows = [
        ("INSTRUMENT", "ADAPTER", "STATUS", "PEAK DBFS", "REPEATABLE"),
        ("synth", "fake", "pass", "-6.0", "yes"),
        ("broken", "fake", "timed_out", "-", "-"),
    ]
    assert out(capsys) == "\n".join([*align_rows(rows), "broken: it timed_out"]) + "\n"


def test_check_json_and_a_pass(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check.main(["--json"]) == EXIT_ALL_PASS

    (result,) = json.loads(out(capsys))
    assert result["name"] == "synth"
    assert result["adapter"] == "fake"
    assert result["status"] == "pass"
    assert result["repeatable"] is True
    assert set(result) == {
        "name",
        "adapter",
        "status",
        "peak_dbfs",
        "note_peaks_dbfs",
        "clipped",
        "repeatable",
        "max_difference_dbfs",
        "detail",
    }


@pytest.mark.parametrize("json_mode", [False, True], ids=["table", "json"])
def test_check_differing_renders_pass(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str], json_mode: bool
) -> None:
    def drifting(instrument: FakeInstrument) -> None:
        instrument._sounds[None] = FakeSound(amplitude=0.5, drift=0.01)

    workspace.module.SETUP["synth"] = drifting

    assert check.main(["--json"] if json_mode else []) == EXIT_ALL_PASS

    text = out(capsys)
    if not json_mode:
        assert text.splitlines()[1].split() == ["synth", "fake", "pass", "-6.0", "no"]
        return
    (result,) = json.loads(text)
    assert result["status"] == "pass"
    assert result["repeatable"] is False
    assert math.isfinite(result["max_difference_dbfs"])
    assert result["max_difference_dbfs"] == pytest.approx(-40, abs=0.01)
    assert set(result) == {
        "name",
        "adapter",
        "status",
        "peak_dbfs",
        "note_peaks_dbfs",
        "clipped",
        "repeatable",
        "max_difference_dbfs",
        "detail",
    }


def analysis(status: MeasuredStatus) -> CheckAnalysis:
    return CheckAnalysis(
        status, -6.0, (-6.0,) * 4, clipped=False, repeatable=True, max_difference_dbfs=-120.0
    )


@pytest.mark.parametrize(
    "outcome",
    [
        *(CheckFailure(status, "it failed") for status in CheckFailureStatus),
        analysis(MeasuredStatus.SILENT),
        analysis(MeasuredStatus.MISSING_NOTES),
    ],
    ids=str,
)
def test_check_each_failure_exits_one_alongside_a_pass(
    outcome: CheckAnalysis | CheckFailure,
) -> None:
    passing = CheckResult(Identifier("good"), Identifier("fake"), analysis(MeasuredStatus.PASS))
    failing = CheckResult(Identifier("bad"), Identifier("fake"), outcome)
    assert check.exit_code([passing]) == EXIT_ALL_PASS
    assert check.exit_code([passing, failing]) == EXIT_SOME_FAILED


@pytest.mark.parametrize("config", ["[instruments", "[instruments]\n"])
def test_check_bad_config_exits_two(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str], config: str
) -> None:
    workspace.config.write_text(config, encoding="utf-8", newline="\n")
    assert check.main([]) == EXIT_BAD_CONFIG
    assert capsys.readouterr().err.startswith("check-instruments: ")
    assert not workspace.module.BUILT


def test_check_help_calls_repeatability_informational(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        check.main(["--help"])
    assert error.value.code == 0
    help_text = " ".join(out(capsys).split())
    assert "Repeatability is informational" in help_text
    assert "not a pass requirement" in help_text


# list-sounds


def test_list_prints_each_instrument_s_sounds(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    assert sounds.list_main([]) == EXIT_ALL_PASS

    rows = [
        ("SOUND", "DESCRIPTION"),
        ("synth", "default sound"),
        ("synth:lead", "lead preset"),
        ("synth:pad", "pad preset"),
    ]
    assert out(capsys) == "\n".join(align_rows(rows)) + "\n"


def test_list_json(workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]) -> None:
    assert sounds.list_main(["--json"]) == EXIT_ALL_PASS

    assert json.loads(out(capsys)) == [
        {"sound": "synth", "description": "default sound"},
        {"sound": "synth:lead", "description": "lead preset"},
        {"sound": "synth:pad", "description": "pad preset"},
    ]


PEDALBOARD_CONFIG = """
[instruments.serum]
adapter = "pedalboard"
path = "/Library/Audio/Plug-Ins/VST3/Serum.vst3"

[instruments.serum.sources]
presets = "presets"
"""


def pedalboard_workspace(tmp_path: Path) -> None:
    """A workspace on the pedalboard adapter, whose sounds scan needs no plugin."""
    (tmp_path / "presets").mkdir()
    (tmp_path / "poser.toml").write_text(PEDALBOARD_CONFIG.lstrip(), encoding="utf-8", newline="\n")


def test_list_notes_unclaimed_source_files_without_failing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pedalboard_workspace(tmp_path)
    (tmp_path / "presets" / "One.fxp").write_bytes(fxp_bytes(b"x"))
    (tmp_path / "presets" / "Notes.txt").write_bytes(b"stray")

    assert sounds.list_main([]) == EXIT_ALL_PASS

    rows = [
        ("SOUND", "DESCRIPTION"),
        ("serum", "default patch"),
        ("serum:presets/One", "preset"),
    ]
    note = "list-sounds: note: serum: source 'presets' holds 1 .txt poser cannot read"
    captured = capsys.readouterr()
    assert captured.out == "\n".join(align_rows(rows)) + "\n"
    assert note in captured.err

    assert sounds.list_main(["--json"]) == EXIT_ALL_PASS

    captured = capsys.readouterr()
    assert json.loads(captured.out) == [
        {"sound": "serum", "description": "default patch"},
        {"sound": "serum:presets/One", "description": "preset"},
    ]
    assert note in captured.err


def test_list_notes_do_not_hide_a_problem(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pedalboard_workspace(tmp_path)
    (tmp_path / "presets" / "One.fxp").write_bytes(fxp_bytes(b"x"))
    (tmp_path / "presets" / "Notes.txt").write_bytes(b"stray")
    (tmp_path / "sounds" / "serum").mkdir(parents=True)
    (tmp_path / "sounds" / "serum" / "bad.json").write_bytes(b'{"description": "x"}')

    assert sounds.list_main([]) == EXIT_SOME_FAILED

    captured = capsys.readouterr()
    assert "SOUND" in captured.out
    assert (
        "list-sounds: serum: saved/bad: must hold exactly the keys ['description', 'state']"
        in captured.err
    )
    assert (
        "list-sounds: note: serum: source 'presets' holds 1 .txt poser cannot read" in captured.err
    )


def test_list_reports_one_instrument_s_problem_and_the_old_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    instruments = """
[instruments.synth]
adapter = "{module}:instrument"

[instruments.keys]
adapter = "{module}:instrument"
problems = ["presets: cannot read"]
"""
    make_workspace(tmp_path, monkeypatch, instruments)
    (tmp_path / "sounds").mkdir()
    (tmp_path / "sounds" / "warm.json").write_text("{}", encoding="utf-8", newline="\n")

    assert sounds.list_main([]) == EXIT_SOME_FAILED

    captured = capsys.readouterr()
    assert [line.split()[0] for line in captured.out.splitlines()] == ["SOUND", "synth", "keys"]
    old = tmp_path.resolve() / "sounds" / "warm.json"
    assert captured.err.splitlines() == [
        "list-sounds: keys: presets: cannot read",
        (
            f"list-sounds: {old}: saved sounds now live in sounds/<instrument>/; move it to "
            'sounds/<instrument>/<name>.json and delete its "plugin" key'
        ),
    ]


# save-sound


OPENING = "Opening synth. Choose the sound, then close the window to save it.\n"


def save(*args: str) -> int:
    return sounds.save_main(list(args))


@pytest.mark.parametrize(
    "args",
    [
        ["synth", "bad name", "--description", "x"],
        ["synth", "_pad", "--description", "x"],
        ["synth", "new", "--description", " "],
        ["synth", "new", "--description", "x", "--from", "synth:"],
        ["keys", "new", "--description", "x"],
        ["synth", "lead", "--description", "x"],
        ["synth", "new", "--description", "x", "--from", "other:lead"],
        ["synth", "new", "--description", "x", "--from", "synth:nope"],
    ],
    ids=[
        "invalid-name",
        "leading-underscore",
        "blank-description",
        "bad-from",
        "unknown-instrument",
        "built-in-name",
        "from-another-instrument",
        "unknown-from",
    ],
)
def test_save_refusals_exit_2_before_capturing(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str], args: list[str]
) -> None:
    assert save(*args) == EXIT_BAD_CONFIG

    assert capsys.readouterr().err.startswith("save-sound: ")
    assert not [i for i in workspace.module.BUILT.get("synth", []) if i.captures]
    assert not (workspace.renders / ".sound-previews").exists()


def test_save_refuses_an_unknown_instrument_by_name(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    save("keys", "new", "--description", "x")

    assert capsys.readouterr().err == "save-sound: no instrument 'keys' in poser.toml\n"


@pytest.mark.parametrize(
    ("args", "problem"),
    [
        (["bad synth", "new"], "instrument: Identifier must start with"),
        (["synth", "bad name"], "name: Identifier must start with"),
        (["synth", "con"], "name: Identifier must not be 'con': Windows reserves"),
        (["synth", "new", "--from", "synth:"], "--from: "),
    ],
    ids=["instrument", "name", "reserved-name", "from"],
)
def test_save_names_the_argument_it_cannot_parse(
    workspace: CommandWorkspace,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    problem: str,
) -> None:
    assert save(*args, "--description", "x") == EXIT_BAD_CONFIG

    captured = capsys.readouterr()
    assert captured.err.startswith(f"save-sound: {problem}")
    assert captured.out == ""


def test_save_prints_the_sound_and_its_preview(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    assert save("synth", "warm", "--description", "warm pad", "--from", "synth:pad") == 0

    preview = workspace.renders / ".sound-previews" / "synth" / "warm.wav"
    captured = capsys.readouterr()
    assert captured.out == (f"{OPENING}sound: synth:warm\npreview: {preview} (peak -12.0 dBFS)\n")
    assert captured.err == ""
    assert preview.is_file()
    assert sounds.list_main(["--json"]) == EXIT_ALL_PASS
    assert {"sound": "synth:warm", "description": "warm pad"} in json.loads(out(capsys))


def test_replace_saves_over_an_existing_sound(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    save("synth", "warm", "--description", "first")
    assert save("synth", "warm", "--description", "x") == EXIT_BAD_CONFIG
    capsys.readouterr()

    assert save("synth", "warm", "--description", "second", "--replace") == EXIT_ALL_PASS
    assert out(capsys).startswith(f"{OPENING}sound: synth:warm\n")

    sounds.list_main(["--json"])
    assert {"sound": "synth:warm", "description": "second"} in json.loads(out(capsys))


def test_quiet_preview_saves_with_a_warning(
    workspace: CommandWorkspace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def quiet(instrument: object) -> None:
        monkeypatch.setattr(instrument, "capture_bad_output", None)

    workspace.module.SETUP["synth"] = quiet
    monkeypatch.setattr("poser.core.capturing.measure_peak_dbfs", lambda _samples: -80.0)

    assert save("synth", "hush", "--description", "x") == EXIT_ALL_PASS

    assert capsys.readouterr().err == (
        f"save-sound: warning: the preview is below {SILENCE_DBFS:g} dBFS; "
        "the sound is saved, but check it\n"
    )


def test_failed_capture_is_not_saved(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing(instrument: object) -> None:
        instrument.capture_failure = CaptureFailure("the window crashed")  # ty: ignore[unresolved-attribute]

    workspace.module.SETUP["synth"] = failing

    assert save("synth", "warm", "--description", "x") == EXIT_SOME_FAILED

    captured = capsys.readouterr()
    assert captured.out == OPENING
    assert captured.err == "save-sound: not saved: the window crashed\n"


def test_interrupt_during_capture_is_not_saved(
    workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupting(instrument: object) -> None:
        instrument.capture_raises = KeyboardInterrupt()  # ty: ignore[unresolved-attribute]

    workspace.module.SETUP["synth"] = interrupting

    assert save("synth", "warm", "--description", "x") == EXIT_SOME_FAILED

    assert capsys.readouterr().err == "save-sound: interrupted, not saved\n"
    sounds.list_main(["--json"])
    assert "synth:warm" not in out(capsys)


@pytest.mark.parametrize(
    ("raised", "error"), [(KeyboardInterrupt(), "interrupted"), (OSError("disk full"), "disk full")]
)
def test_preview_failure_after_saving(
    workspace: CommandWorkspace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    raised: BaseException,
    error: str,
) -> None:
    def write(*_args: object) -> None:
        raise raised

    monkeypatch.setattr(WavAudioFiles, "write", write)

    assert save("synth", "warm", "--description", "x") == EXIT_SOME_FAILED

    assert capsys.readouterr().err == (
        f"save-sound: saved synth:warm, but its preview could not be written: {error}\n"
    )


# update-guide


@pytest.fixture
def initialized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    surge = tmp_path / "surge.vst3"
    surge.mkdir()
    assert (
        init_workspace.main([str(tmp_path), "--setup", "surge", "--plugin-path", str(surge)]) == 0
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_update_guide_check_follows_poser_toml(
    initialized: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    guide_file = initialized / "POSER.md"
    assert guide.main(["--check"]) == EXIT_ALL_PASS
    config = initialized / "poser.toml"
    set_instrument_guide(config, "surge", "SENTINEL-NOTE")
    before = guide_file.read_text(encoding="utf-8")
    capsys.readouterr()

    assert guide.main(["--check"]) == EXIT_SOME_FAILED
    assert capsys.readouterr().err == (
        "update-guide: POSER.md is out of date; run uv run update-guide\n"
    )
    assert guide_file.read_text(encoding="utf-8") == before

    assert guide.main([]) == EXIT_ALL_PASS
    assert out(capsys) == f"{guide_file}\n"
    assert "SENTINEL-NOTE" in guide_file.read_text(encoding="utf-8")
    assert guide.main(["--check"]) == EXIT_ALL_PASS
    assert sorted(path.name for path in initialized.iterdir() if path.name.startswith(".")) == [
        ".gitignore"
    ]


def test_update_guide_preserves_personal_files_and_handles_missing_reference(
    initialized: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    agents = initialized / "AGENTS.md"
    claude = initialized / "CLAUDE.md"
    reference = initialized / "POSER.md"
    agents.write_bytes(b"My composing preferences\n")
    claude.write_bytes(b"@AGENTS.md\nPersonal note\n")
    config = initialized / "poser.toml"
    set_instrument_guide(config, "surge", "personal patches")
    before = {p: p.read_bytes() for p in (agents, claude, reference, config)}
    assert guide.main(["--check"]) == EXIT_SOME_FAILED
    assert "POSER.md" in capsys.readouterr().err
    assert {p: p.read_bytes() for p in before} == before
    assert guide.main([]) == EXIT_ALL_PASS
    assert agents.read_bytes() == before[agents]
    assert claude.read_bytes() == before[claude]
    assert b"personal patches" in reference.read_bytes()
    assert guide.main(["--check"]) == EXIT_ALL_PASS
    assert agents.read_bytes() == before[agents]
    reference.unlink()
    before = {p: p.read_bytes() for p in (agents, claude, config)}
    assert guide.main(["--check"]) == EXIT_SOME_FAILED
    assert "run uv run update-guide" in capsys.readouterr().err
    assert not reference.exists()
    assert {p: p.read_bytes() for p in before} == before
    agents.unlink()
    assert guide.main([]) == EXIT_ALL_PASS
    assert not agents.exists()
    assert guide.main(["--check"]) == EXIT_ALL_PASS


def test_update_guide_replace_failure_preserves_reference_and_cleans_temp(
    initialized: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reference = initialized / "POSER.md"
    before = reference.read_bytes()
    config = initialized / "poser.toml"
    config.write_text(
        config.read_text(encoding="utf-8").replace("factory patches", "changed patches"),
        encoding="utf-8",
        newline="\n",
    )

    def fail_replace(_path: Path, _target: Path) -> Path:
        raise OSError("injected replace failure")

    monkeypatch.setattr(Path, "replace", fail_replace)
    assert guide.main([]) == EXIT_SOME_FAILED
    assert "injected replace failure" in capsys.readouterr().err
    assert reference.read_bytes() == before
    assert not list(initialized.glob(".POSER.md.*"))


def test_update_guide_unreadable_reference(
    initialized: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unreadable(_path: Path) -> bool:
        raise PermissionError("denied")

    monkeypatch.setattr(guide, "written_by_update_guide", unreadable)
    for args in ([], ["--check"]):
        assert guide.main(args) == EXIT_SOME_FAILED
        assert "cannot read" in capsys.readouterr().err


def test_update_guide_without_a_workspace_or_with_a_bad_config_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert guide.main([]) == EXIT_BAD_CONFIG
    assert capsys.readouterr().err.startswith("update-guide: no poser.toml in ")

    (tmp_path / "poser.toml").write_text("[instruments]\n", encoding="utf-8", newline="\n")
    assert guide.main(["--check"]) == EXIT_BAD_CONFIG
    assert capsys.readouterr().err == (
        f"update-guide: {tmp_path.resolve() / 'poser.toml'}: instruments: "
        "must name at least one instrument\n"
    )


@pytest.mark.parametrize("inside", [True, False], ids=["inside-a-workspace", "outside"])
def test_update_guide_config_writes_beside_that_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inside: bool
) -> None:
    plugin = tmp_path / "surge.vst3"
    plugin.mkdir()
    args = ["--setup", "surge", "--plugin-path", str(plugin)]
    other = tmp_path / "other"
    assert init_workspace.main([str(other), *args]) == 0
    (other / "POSER.md").write_text(f"{GENERATED}\nold body\n", encoding="utf-8", newline="\n")
    here = tmp_path / "here"
    here.mkdir()
    if inside:
        assert init_workspace.main([str(here), *args]) == 0
    monkeypatch.chdir(here)
    mine = here / "POSER.md"
    before = mine.read_text(encoding="utf-8") if inside else None
    config = ["--config", str(other / "poser.toml")]

    assert guide.main([*config, "--check"]) == EXIT_SOME_FAILED
    assert guide.main(config) == EXIT_ALL_PASS
    assert guide.main([*config, "--check"]) == EXIT_ALL_PASS

    assert (other / "POSER.md").read_text(encoding="utf-8").startswith("<!-- ")
    assert (mine.read_text(encoding="utf-8") if inside else None) == before
    assert inside or not mine.exists()


@pytest.mark.parametrize(
    "text", ["# Developing poser\n", "", f"stale\n{GENERATED}\n"], ids=["prose", "empty", "later"]
)
def test_update_guide_refuses_to_replace_a_guide_it_did_not_write(
    initialized: Path, capsys: pytest.CaptureFixture[str], text: str
) -> None:
    guide_file = initialized / "POSER.md"
    guide_file.write_text(text, encoding="utf-8", newline="\n")
    problem = (
        f"update-guide: {guide_file} was not written by update-guide; move it away to replace it\n"
    )

    assert guide.main([]) == EXIT_BAD_CONFIG
    assert capsys.readouterr().err == problem
    assert guide.main(["--check"]) == EXIT_SOME_FAILED
    assert capsys.readouterr().err == problem

    assert guide_file.read_text(encoding="utf-8") == text
    guide_file.unlink()
    assert guide.main([]) == EXIT_ALL_PASS
    assert guide_file.read_text(encoding="utf-8").startswith(f"{GENERATED}\n")


def test_update_guide_writes_through_a_symlink_and_keeps_the_mode(
    initialized: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    link = initialized / "POSER.md"
    target = initialized / "docs" / "guide.md"
    target.parent.mkdir()
    target.write_text(f"{GENERATED}\nold body\n", encoding="utf-8", newline="\n")
    target.chmod(0o600)
    link.unlink()
    link.symlink_to(Path("docs") / "guide.md")

    assert guide.main([]) == EXIT_ALL_PASS

    assert link.is_symlink()
    assert target.read_text(encoding="utf-8") == link.read_text(encoding="utf-8")
    assert "old body" not in target.read_text(encoding="utf-8")
    assert_mode(target, 0o600)
    assert sorted(path.name for path in target.parent.iterdir()) == ["guide.md"]
    assert guide.main(["--check"]) == EXIT_ALL_PASS


def test_update_guide_keeps_an_existing_guide_s_mode(initialized: Path) -> None:
    guide_file = initialized / "POSER.md"
    guide_file.chmod(0o640)
    guide_file.write_text(f"{GENERATED}\nold body\n", encoding="utf-8", newline="\n")

    assert guide.main([]) == EXIT_ALL_PASS

    assert_mode(guide_file, 0o640)
    assert "old body" not in guide_file.read_text(encoding="utf-8")
