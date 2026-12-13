"""`upgrade-song`: rewrite YAML songs from the format before markers and automation.

Note `beat` becomes `at`, a track's `cc` list becomes `automation` lanes, and `marks` become
`regions`. Comments and key order stay. A song already in the current format is left as it is.
With `--check`, nothing is written, and the exit status says whether any song needs upgrading.
Every file is tried; the exit status is 2 if any file failed, else 1 if `--check` found a song to
upgrade, else 0.
"""

import argparse
from pathlib import Path

from poser.cli.common import EXIT_ALL_PASS, EXIT_BAD_CONFIG, EXIT_SOME_FAILED, command, fail
from poser.compose import file_writer, song_text_editor
from poser.core.errors import SongError
from poser.core.ports import FileWriter, SongTextEditor
from poser.core.song import OLD_FORMAT_GUIDE_URL, parse_song
from poser.core.upgrading import upgrade_song_data

PROG = "upgrade-song"
YAML_SUFFIXES = (".yaml", ".yml")


@command
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__)
    parser.add_argument("songs", nargs="+", type=Path, metavar="song", help="YAML song files")
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; exit 1 if any song needs upgrading, 0 if none does",
    )
    args = parser.parse_args(argv)
    editor = song_text_editor()
    writer = file_writer()

    needing: list[Path] = []
    errored = False
    for path in args.songs:
        if path.suffix.lower() not in YAML_SUFFIXES:
            fail(PROG, f"{path}: Python songs are upgraded by hand; follow {OLD_FORMAT_GUIDE_URL}")
            errored = True
            continue
        try:
            needs = _upgrade(path, editor, writer, write=not args.check)
        except (OSError, UnicodeDecodeError, ValueError, SongError) as error:
            fail(PROG, f"{path}: {_message(error)}")
            errored = True
            continue
        if needs:
            needing.append(path)
            print(f"{path}: needs upgrading" if args.check else f"{path}: upgraded")
        else:
            print(f"{path}: already current")
    if errored:
        return EXIT_BAD_CONFIG
    return EXIT_SOME_FAILED if args.check and needing else EXIT_ALL_PASS


def _message(error: Exception) -> str:
    if isinstance(error, SongError):
        return "; ".join(error.problems)
    return str(error)


def _upgrade(path: Path, editor: SongTextEditor, writer: FileWriter, *, write: bool) -> bool:
    """Upgrade one song file, and return whether it needed it. The file is written only when the
    upgraded text parses as a song, and only when `write`."""
    text = path.read_bytes().decode("utf-8")
    data = editor.load(text)
    if not upgrade_song_data(data):
        parse_song(editor.plain(text))  # A file that is no song is an error, not "current".
        return False
    upgraded = editor.dump(data)
    parse_song(editor.plain(upgraded))
    if write:
        writer.write(
            path,
            lambda temp: temp.write_text(upgraded, encoding="utf-8", newline="\n"),
            replace=True,
        )
    return True
