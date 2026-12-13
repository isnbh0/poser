"""`render-song`: render a song to one stem per track.

A stem whose inputs are unchanged since it was rendered is reused, unless `--force` is given.
"""

import argparse
import json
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
from poser.core.jsonvalue import JsonValue
from poser.core.loading import load_song
from poser.core.ports import ConfigError, SongBusyError
from poser.core.rendering import NotRendered, Removed, Rendered, SongResult, render_song
from poser.core.report import (
    TruncationFinding,
    truncation_finding,
    truncation_text,
    truncation_to_data,
)
from poser.core.revisions import changes_text, changes_to_data
from poser.core.song import SongError
from poser.core.statuses import StemStatus

PROG = "render-song"


def result_to_data(result: SongResult) -> dict[str, JsonValue]:
    findings: list[JsonValue] = []
    changes: JsonValue = "removed"
    match result:
        case Rendered():
            peak, stem, detail, cached = result.peak_dbfs, str(result.stem), None, result.cached
            findings = [truncation_to_data(finding) for finding in _findings(result)]
            changes = changes_to_data(result.changes)
        case NotRendered():
            peak, stem, detail, cached = None, None, result.detail, False
            changes = changes_to_data(result.changes)
        case Removed():
            peak, stem, detail, cached = None, None, None, False
    return {
        "node": str(result.node),
        "status": None if result.status is None else str(result.status),
        "peak_dbfs": peak,
        "stem": stem,
        "detail": detail,
        "cached": cached,
        "changes": changes,
        "truncations": findings,
    }


def _findings(result: Rendered) -> list[TruncationFinding]:
    return [truncation_finding(str(result.node), cut) for cut in result.truncations]


def exit_code(results: list[SongResult]) -> int:
    """A removed node is a record's, not the graph's, so it never fails a run."""
    all_rendered = all(
        isinstance(result, Rendered) and result.status is StemStatus.RENDERED
        for result in results
        if not isinstance(result, Removed)
    )
    return EXIT_ALL_PASS if all_rendered else EXIT_SOME_FAILED


def format_table(results: list[SongResult]) -> str:
    rows = [("NODE", "STATUS", "CHANGES", "PEAK DBFS", "STEM")]
    details = []
    for result in results:
        match result:
            case Rendered():
                rows.append(
                    (
                        result.node,
                        str(result.status),
                        changes_text(result.changes),
                        f"{result.peak_dbfs:.1f}",
                        str(result.stem),
                    )
                )
                details.extend(truncation_text(finding) for finding in _findings(result))
            case NotRendered():
                rows.append(
                    (result.node, str(result.status), changes_text(result.changes), "-", "-")
                )
                details.append(f"{result.node}: {result.detail}")
            case Removed():
                rows.append((result.node, "-", "removed", "-", "-"))
    return "\n".join([*align_rows(rows), *details])


@command
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__)
    parser.add_argument("song", type=Path, help="song file (YAML, or a script defining build())")
    parser.add_argument("--config", type=Path, help="workspace config (default: poser.toml)")
    parser.add_argument("--output-dir", type=Path, help="where results go")
    parser.add_argument("--sounds-dir", type=Path, help="saved sound files")
    parser.add_argument("--json", action="store_true", help="print the results as JSON")
    parser.add_argument(
        "--force", action="store_true", help="render every track, even one whose stem is current"
    )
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
    except (WorkspaceError, ConfigError) as error:
        fail(PROG, error)
        return EXIT_BAD_CONFIG
    try:
        renders.song(song)  # Before loading, for the same reason.
    except ValueError as error:
        fail(PROG, error)
        return EXIT_BAD_CONFIG

    try:
        loaded = load_song(args.song, formats)
        results = render_song(
            loaded,
            renders,
            song,
            instruments,
            audio_files,
            decoders=decoders,
            song_dir=args.song.parent,
            effects=effects,
            scratch=composition.context.scratch,
            concurrency=composition.context.concurrency,
            workers_factory=composition.workers_factory(),
            force=args.force,
            notify=progress(PROG),
            # `--json` keeps stdout machine-readable, so it prints no summary line.
            print_summary=not args.json,
        )
    except SongError as error:
        fail(PROG, error)
        return EXIT_BAD_CONFIG
    except SongBusyError as error:
        fail(PROG, error)
        return EXIT_SONG_BUSY
    if args.json:
        print(json.dumps([result_to_data(result) for result in results], indent=2))
    else:
        print(format_table(results))
    return exit_code(results)
