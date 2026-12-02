"""`prune-records`: keep a song's newest keyed records and delete the rest, oldest first.

A record is content-addressed and re-publishable, so a pruned record is measured and written
again by the next analysis of the inputs that address it. The record `latest` links to, a
draft, and the frozen `history/` records are never deleted.
"""

import argparse
from pathlib import Path

from poser.cli.common import (
    EXIT_ALL_PASS,
    EXIT_BAD_CONFIG,
    EXIT_SONG_BUSY,
    command,
    fail,
    load_composition,
)
from poser.cli.workspace import WorkspaceError, fill_path_options, song_id
from poser.core.ports import ConfigError, SongBusyError
from poser.core.session import song_session

PROG = "prune-records"


@command
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__)
    parser.add_argument("song", type=Path, help="song file whose records to prune")
    parser.add_argument("--config", type=Path, help="workspace config (default: poser.toml)")
    parser.add_argument("--output-dir", type=Path, help="where results are")
    parser.add_argument(
        "--keep",
        type=int,
        default=None,
        help="how many records to keep (default: [store] keep_records in poser.toml, 3)",
    )
    args = parser.parse_args(argv)

    try:
        base = fill_path_options(args)
        # Before loading, so a refused song's script never runs.
        song = song_id(base, args.song)
        composition = load_composition(args)
        renders = composition.render_store()
    except (WorkspaceError, ConfigError) as error:
        fail(PROG, error)
        return EXIT_BAD_CONFIG
    keep = composition.config.keep_records if args.keep is None else args.keep
    if keep < 1:
        fail(PROG, f"--keep must be a whole number of at least one, got {keep!r}")
        return EXIT_BAD_CONFIG
    try:
        renders.song(song)  # Before any work, for the same reason.
    except ValueError as error:
        fail(PROG, error)
        return EXIT_BAD_CONFIG

    try:
        with song_session(renders, song) as store:
            pruned = store.prune_records(keep, store.latest_key())
            kept = store.record_keys()
    except SongBusyError as error:
        fail(PROG, error)
        return EXIT_SONG_BUSY
    for key in kept:
        print(f"kept {key}")
    for key in pruned:
        print(f"pruned {key}")
    if not kept:
        print("nothing to prune: the song holds no records")
    return EXIT_ALL_PASS
