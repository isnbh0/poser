"""`bounce-node`: render a song, and write one node's audio as a WAV file with a sidecar.

The sidecar `<file>.json` names the node's unit key, the song file's SHA-256, and where the audio
begins and how long it runs, so a clip placed at that time plays it back exactly.
"""

import argparse
import json
from pathlib import Path

from poser.cli.common import (
    EXIT_ALL_PASS,
    EXIT_BAD_CONFIG,
    EXIT_SOME_FAILED,
    EXIT_SONG_BUSY,
    command,
    fail,
    load_composition,
    progress,
)
from poser.cli.workspace import WorkspaceError, fill_path_options, song_id
from poser.compose import file_writer
from poser.core.bouncing import (
    SPANS,
    UnknownNodeError,
    bounce_node,
    refuse_output,
    song_inputs,
    write_bounce,
)
from poser.core.delivery import DestinationError
from poser.core.loading import load_song
from poser.core.ports import ConfigError, SongBusyError
from poser.core.rendering import NotRendered
from poser.core.song import SongError

PROG = "bounce-node"


@command
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__)
    parser.add_argument("song", type=Path, help="song file (YAML, or a script defining build())")
    parser.add_argument("node", help="the node to bounce")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="the WAV file to write; it must not exist yet, and <file>.json is written beside it",
    )
    parser.add_argument(
        "--span",
        choices=SPANS,
        default="window",
        help="the window (default), or the whole render span",
    )
    parser.add_argument("--config", type=Path, help="workspace config (default: poser.toml)")
    parser.add_argument("--output-dir", type=Path, help="where results go")
    parser.add_argument("--sounds-dir", type=Path, help="saved sound files")
    parser.add_argument("--json", action="store_true", help="print the sidecar as JSON")
    args = parser.parse_args(argv)

    if args.output.suffix != ".wav":
        fail(PROG, f"the output must be a .wav file, got {args.output}")
        return EXIT_BAD_CONFIG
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
        renders.song(song)
        refuse_output(args.output, renders, (args.song,))
    except (WorkspaceError, ConfigError, DestinationError, ValueError) as error:
        fail(PROG, error)
        return EXIT_BAD_CONFIG

    try:
        loaded = load_song(args.song, formats)
        refuse_output(args.output, renders, song_inputs(loaded, args.song))
        bounced = bounce_node(
            loaded,
            renders,
            song,
            instruments,
            effects,
            audio_files,
            node=args.node,
            span=args.span,
            decoders=decoders,
            song_path=args.song,
            scratch=composition.context.scratch,
            concurrency=composition.context.concurrency,
            workers_factory=composition.workers_factory(),
            notify=progress(PROG),
        )
        if isinstance(bounced, NotRendered):
            fail(PROG, f"{bounced.node}: {bounced.status}: {bounced.detail}")
            return EXIT_SOME_FAILED
        sidecar = write_bounce(audio_files, file_writer(), bounced, args.output)
    except (SongError, UnknownNodeError, DestinationError, FileExistsError, OSError) as error:
        fail(PROG, error)
        return EXIT_BAD_CONFIG
    except SongBusyError as error:
        fail(PROG, error)
        return EXIT_SONG_BUSY
    if args.json:
        print(json.dumps(sidecar, indent=2))
    else:
        print(args.output)
    return EXIT_ALL_PASS
