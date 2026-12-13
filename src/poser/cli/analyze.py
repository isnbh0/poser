"""`analyze-song`: mix a song's rendered stems and report defects an agent can read.

A complete analysis keeps one record, addressed by a digest of what it holds, so re-analyzing
unchanged inputs relinks `latest` and prints the stored report unchanged; an incomplete one leaves
a draft the next analysis sweeps. Paths in a report are relative to its record's directory. Each
stem is found by a digest of its inputs, so a stem rendered from other inputs cannot enter the
mix.
"""

import argparse
from pathlib import Path

from poser.cli.common import (
    EXIT_ALL_PASS,
    EXIT_BAD_CONFIG,
    EXIT_SOME_FAILED,
    EXIT_SONG_BUSY,
    align_rows,
    command,
    fail,
    load_composition,
    progress,
)
from poser.cli.workspace import WorkspaceError, fill_path_options, song_id
from poser.core.analysis import Analysis, analysis_json, analyze_song
from poser.core.automation import OFF
from poser.core.loading import load_song
from poser.core.ports import ConfigError, SongBusyError
from poser.core.report import (
    AnalyzedNode,
    CompleteReport,
    Defect,
    GainLane,
    IncompleteReport,
    MeasuredNode,
    Measurements,
    Report,
    UnplannedNode,
    UnrenderedNode,
    report_failed,
    truncation_text,
)
from poser.core.revisions import changes_text
from poser.core.song import SongError

PROG = "analyze-song"


def exit_code(report: Report) -> int:
    return EXIT_SOME_FAILED if report_failed(report) else EXIT_ALL_PASS


def format_table(analysis: Analysis, record: str) -> str:
    report = analysis.report

    def number(value: float | None) -> str:
        return "-" if value is None else f"{value:.1f}"

    def measured(
        name: str, status: str, gain: str, values: Measurements, defects: tuple[Defect, ...]
    ) -> tuple[str, str, str, str, str, str, str]:
        return (
            name,
            status,
            gain,
            number(values.peak_dbfs),
            number(values.integrated_lufs),
            str(values.clipped_samples),
            ", ".join(defects) or "-",
        )

    def lane_range(lane: GainLane) -> str:
        levels = [point.value for point in lane.points if point.value != OFF]
        low = OFF if len(levels) < len(lane.points) else f"{min(levels):g}"
        return f"lane {low}..{max(levels):g}" if levels else f"lane {OFF}..{OFF}"

    rows = [("NAME", "STATUS", "GAIN DB", "PEAK DBFS", "LUFS", "CLIPPED", "DEFECTS")]
    details: list[str] = []
    for node in report.nodes:
        gain = lane_range(node.gain) if isinstance(node.gain, GainLane) else number(node.gain)
        match node:
            case AnalyzedNode() | MeasuredNode():
                rows.append(measured(node.name, node.status, gain, node.measurements, node.defects))
            case UnrenderedNode() | UnplannedNode():
                rows.append((node.name, str(node.status), gain, "-", "-", "-", "-"))
                details.append(f"{node.name}: {node.detail}")
    details.extend(truncation_text(finding) for finding in report.truncations)
    # Brackets cannot appear in a node name, so this row cannot be mistaken for a node.
    summary: list[str] = []
    match report:
        case CompleteReport(mix=mix):
            rows.append(measured("[mix]", "written", "-", mix.measurements, mix.defects))
            summary.append(f"mix changes: {changes_text(analysis.mix_changes)}")
        case IncompleteReport():
            rows.append(("[mix]", "not_written", "-", "-", "-", "-", "-"))
    return "\n".join([*align_rows(rows), *details, *summary, f"record: {record}"])


@command
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__)
    parser.add_argument("song", type=Path, help="song file (YAML, or a script defining build())")
    parser.add_argument("--config", type=Path, help="workspace config (default: poser.toml)")
    parser.add_argument("--output-dir", type=Path, help="where results are")
    parser.add_argument("--sounds-dir", type=Path, help="saved sound files")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)

    try:
        base = fill_path_options(args)
        # Before loading, so a refused song's script never runs.
        song = song_id(base, args.song)
        composition = load_composition(args)
        formats = composition.song_formats()
        instruments = composition.instruments()
        effects = composition.effects()
        decoders = composition.decoders()
        audio_files = composition.audio_files()
        renders = composition.render_store()
        record_writer = composition.record_writer()
        tools = composition.analysis_tools()
    except (WorkspaceError, ConfigError) as error:
        fail(PROG, error)
        return EXIT_BAD_CONFIG
    try:
        store = renders.song(song)  # Before loading, for the same reason.
    except ValueError as error:
        fail(PROG, error)
        return EXIT_BAD_CONFIG

    try:
        loaded = load_song(args.song, formats)
        analysis = analyze_song(
            loaded,
            Path(args.song).stem,
            renders,
            song,
            instruments,
            audio_files,
            record_writer,
            tools,
            decoders=decoders,
            song_dir=Path(args.song).parent,
            effects=effects,
            notify=progress(PROG),
        )
    except SongError as error:
        fail(PROG, error)
        return EXIT_BAD_CONFIG
    except SongBusyError as error:
        fail(PROG, error)
        return EXIT_SONG_BUSY
    report = analysis.report
    if args.json:
        print(analysis_json(analysis), end="")
    else:
        match report:
            case CompleteReport():
                record = str(store.record_path(report.record_key))
            case IncompleteReport():
                record = f"draft {report.record_key[:8]} (swept by the next analysis)"
        print(format_table(analysis, record))
        if isinstance(report, CompleteReport) and report.reused:
            print(f"analysis unchanged (record {report.record_key[:8]})")
    return exit_code(report)
