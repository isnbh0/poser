"""Bouncing: one node's audio, rendered through the song and written as a file that can be placed
back on the timeline as a clip, with a sidecar that names where it came from."""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from poser.core.audio import SAMPLE_RATE, Audio
from poser.core.delivery import (
    DestinationError,
    check_destination,
    clip_files,
    refuse_inputs_under,
)
from poser.core.jsonvalue import JsonValue
from poser.core.loading import LoadedSong
from poser.core.names import Identifier, SongId
from poser.core.planning import Unplanned
from poser.core.ports import (
    AudioDecoder,
    AudioFiles,
    Effect,
    FileWriter,
    Instrument,
    RenderStore,
    Scratch,
    WorkerPool,
)
from poser.core.rendering import NotRendered, Rendered, ignore_progress, render_in_session
from poser.core.session import song_session
from poser.core.timeline import abs_seconds

type Span = Literal["window", "render"]

SPANS: tuple[Span, ...] = ("window", "render")
SIDECAR_SUFFIX = ".json"


class UnknownNodeError(ValueError):
    """The song has no node of the requested name."""


def sidecar_path(output: Path) -> Path:
    """Return the sidecar's path for a bounced file: the file's name and `.json`."""
    return output.with_name(output.name + SIDECAR_SUFFIX)


def refuse_output(output: Path, renders: RenderStore, inputs: Sequence[Path] = ()) -> None:
    """Raise DestinationError unless the bounced file and its sidecar can be created: neither
    exists, and each passes `export-song`'s destination checks and is none of the song's
    `inputs`."""
    for target in (output, sidecar_path(output)):
        refuse_existing(target)
        check_destination(target, renders, noun="output")
        refuse_inputs_under(target, inputs, noun="output")


def refuse_existing(target: Path) -> None:
    """Raise DestinationError when `target` exists, even as a dangling link."""
    if target.exists(follow_symlinks=False):
        raise DestinationError(f"output already exists: {target}; remove it first")


@dataclass(frozen=True)
class Bounced:
    """A node's audio over a span, and where on the timeline it begins."""

    node: str
    unit_key: str
    song_file_sha256: str
    span: Span
    start_sample: int
    audio: Audio


def bounce_node(
    loaded: LoadedSong,
    renders: RenderStore,
    song_id: SongId,
    instruments: Mapping[Identifier, Instrument],
    effects: Mapping[Identifier, Effect],
    audio_files: AudioFiles,
    *,
    node: str,
    span: Span,
    decoders: Sequence[AudioDecoder],
    song_path: Path,
    scratch: Scratch,
    concurrency: int | None = None,
    workers_factory: Callable[[], WorkerPool] | None = None,
    notify: Callable[[str], None] = ignore_progress,
) -> Bounced | NotRendered:
    """Render the song, reusing stored units, and return the node's audio over `span`, or why the
    node has none.

    The window span is the stem's window, and the render span is the whole stem. The unit key and
    the song file's hash come from the run itself: the key is the render's plan's, and the file is
    hashed before rendering. Raises UnknownNodeError for a name the song lacks, SongError for an
    unknown effect recipe, and SongBusyError when another run holds the song's lock.
    """
    graph = loaded.graph
    names = [item.name for item in graph.nodes]
    if node not in names:
        raise UnknownNodeError(f"no node {node!r}; the song's nodes are {', '.join(names)}")
    timeline = graph.timeline
    song_file_sha256 = hashlib.sha256(song_path.read_bytes()).hexdigest()
    with song_session(renders, song_id) as store:
        results, _, planned = render_in_session(
            loaded,
            store,
            instruments,
            audio_files,
            effects,
            decoders=decoders,
            song_dir=song_path.parent,
            scratch=scratch,
            force=False,
            notify=notify,
            concurrency=concurrency,
            workers_factory=workers_factory,
        )
        result = next(item for item in results if item.node == node)
        match result:
            case NotRendered():
                return result
            case Rendered():
                stem_path = result.stem
        unit, _ = planned.place(node)
        if isinstance(unit, Unplanned):  # The render just placed a stem, so the plan has a key.
            raise ValueError(f"node {node!r} has a stem but its plan is unplanned")
        stem = audio_files.read(stem_path, timeline.frames)
    if span == "render":
        return Bounced(node, unit.key, song_file_sha256, span, timeline.render_start, stem)
    first = timeline.window_offset
    window = Audio(stem.samples[:, first : first + timeline.window_frames])
    return Bounced(node, unit.key, song_file_sha256, span, timeline.window_start, window)


def write_bounce(
    audio_files: AudioFiles, writer: FileWriter, bounced: Bounced, output: Path
) -> dict[str, JsonValue]:
    """Write the audio as a 32-bit float WAV at `output` and the sidecar beside it, and return
    the sidecar's data. Neither file may exist when writing begins, and a sidecar that cannot be
    written takes the WAV just written with it. Raises DestinationError for an existing file,
    FileExistsError for one that appears while writing, and OSError."""
    sidecar = sidecar_path(output)
    # The render took minutes, perhaps, since the first check.
    refuse_existing(output)
    refuse_existing(sidecar)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer.write(
        output, lambda temp: audio_files.write(temp, bounced.audio), replace=False, suffix=".wav"
    )
    data: dict[str, JsonValue] = {
        "node": bounced.node,
        "unit_key": bounced.unit_key,
        "song_file_sha256": bounced.song_file_sha256,
        "span": bounced.span,
        "start_sample": bounced.start_sample,
        "start_s": abs_seconds(bounced.start_sample),
        "length_s": abs_seconds(bounced.audio.frames),
        "sample_rate": SAMPLE_RATE,
        "frames": bounced.audio.frames,
        "wav_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    try:
        text = json.dumps(data, indent=2, allow_nan=False) + "\n"
        writer.write(
            sidecar,
            lambda temp: temp.write_text(text, encoding="utf-8", newline="\n"),
            replace=False,
        )
    except BaseException:
        writer.remove(output)
        raise
    return data


def song_inputs(loaded: LoadedSong, song_path: Path) -> tuple[Path, ...]:
    """Return the song's inputs a bounce must not overwrite: the song file and its clip files."""
    return (song_path, *clip_files(loaded.graph, song_path.parent))
