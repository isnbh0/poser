"""Upgrading a song written in the format before positions, markers, and automation.

`upgrade_song_data` changes a loaded song mapping in place: note `beat` becomes `at`, a track's
`cc` list becomes `automation` lanes, and the song's `marks` become `regions`. The mapping can
be a plain dict or a comment-keeping one, so the transform names no YAML library and only
renames and replaces keys.
"""

from collections.abc import Callable, MutableMapping, MutableSequence
from typing import cast

from poser.core.errors import SongError

type SongMapping = MutableMapping[str, object]


def upgrade_song_data(data: SongMapping) -> bool:
    """Rewrite the song mapping to the current format in place, and return whether it changed.

    A song already in the current format is untouched. Raises SongError when a `cc` list cannot
    be written as lanes without changing what plays, and `data` is then half-changed: discard it.
    """
    changed = False
    tracks = data.get("tracks")
    if isinstance(tracks, MutableSequence):
        for index, track in enumerate(cast("MutableSequence[object]", tracks)):
            if isinstance(track, MutableMapping):
                changed |= _upgrade_track(cast("SongMapping", track), index)
    if "marks" in data:
        _upgrade_marks(data)
        changed = True
    return changed


def _upgrade_track(track: SongMapping, index: int) -> bool:
    changed = False
    notes = track.get("notes")
    if isinstance(notes, MutableSequence):
        for note in cast("MutableSequence[object]", notes):
            if isinstance(note, MutableMapping) and "beat" in note:
                _rename(cast("SongMapping", note), "beat", "at")
                changed = True
    if "cc" in track:
        changes = track["cc"]
        if isinstance(changes, MutableSequence):
            name = track.get("name")
            label = f"tracks[{index}] {name!r}" if isinstance(name, str) else f"tracks[{index}]"
            lanes = _lanes(cast("list[object]", changes), label, track)
            _replace_key(track, "cc", "automation", lanes)
            changed = True
    return changed


def _upgrade_marks(data: SongMapping) -> None:
    layers = data["marks"]
    if isinstance(layers, MutableMapping):
        for regions in cast("SongMapping", layers).values():
            if isinstance(regions, MutableSequence):
                for region in cast("MutableSequence[object]", regions):
                    if isinstance(region, MutableMapping) and "beat" in region:
                        _rename(cast("SongMapping", region), "beat", "start")
    _rename(data, "marks", "regions")


def _lanes(changes: list[object], label: str, like: SongMapping) -> SongMapping:
    """Group a track's `cc` changes into lanes by controller, in order of first appearance.

    A comment on a change's `control:` line moves to its lane's key, the first one winning.

    Per controller, a run of changes at one beat collapses to its last, which is the one the old
    playback kept. A run that opens a controller above beat 0 and ends on another value also
    gets a step point at beat 0 with its first value, which the old playback held from the start.
    """
    entries: dict[object, list[tuple[int, SongMapping]]] = {}
    for position, change in enumerate(changes):
        if not isinstance(change, MutableMapping):
            raise SongError([f"{label}: cc[{position}] must be a mapping, got {change!r}"])
        entry = cast("SongMapping", change)
        entries.setdefault(entry.get("control"), []).append((position, entry))

    lanes: SongMapping = {}
    notes: dict[str, object] = {}
    for control, items in entries.items():
        points: list[object] = []
        kept: SongMapping | None = None
        run_start = 0
        for slot, (position, entry) in enumerate(items):
            last_of_run = slot + 1 == len(items) or items[slot + 1][1].get("beat") != entry.get(
                "beat"
            )
            if not last_of_run:
                continue
            run = items[run_start : slot + 1]
            first_value = run[0][1].get("value")
            if first_value != entry.get("value"):
                if kept is not None and kept.get("shape") == "linear":
                    ramp = items[run_start - 1][0]
                    message = (
                        f"{label}: cc[{ramp}] ramps linearly into cc[{position}], which sets "
                        f"controller {control!r} to different values at beat "
                        f"{entry.get('beat')!r}; rewrite that ramp by hand"
                    )
                    raise SongError([message])
                if run_start == 0 and _above_zero(entry.get("beat")):
                    points.append({"at": 0, "value": first_value})
            _rename(entry, "beat", "at")
            entry_comments = _comments(entry)
            if entry_comments is not None and "control" in entry_comments:
                notes.setdefault(f"cc:{control}", entry_comments["control"])
            entry.pop("control", None)
            if entry_comments is not None:
                entry_comments.pop("control", None)
            points.append(entry)
            kept = entry
            run_start = slot + 1
        lanes[f"cc:{control}"] = points
    return _with_comments(lanes, notes, like)


def _with_comments(lanes: SongMapping, notes: dict[str, object], like: SongMapping) -> SongMapping:
    """The lanes as a mapping of the same kind as `like`, each lane key carrying the comment its
    `control:` line held. A plain mapping keeps no comments, so the lanes stay as they are."""
    if not notes:
        return lanes
    made = type(like)()
    comments = _comments(made)
    if comments is None:
        return lanes
    made.update(lanes)
    comments.update(notes)
    return made


def _above_zero(beat: object) -> bool:
    return isinstance(beat, int | float) and not isinstance(beat, bool) and beat > 0


def _rename(mapping: SongMapping, old: str, new: str) -> None:
    """Rename a key, keeping its place in the mapping's order and whatever comments it holds."""
    if old not in mapping:
        return
    _replace_key(mapping, old, new, mapping[old])


def _comments(mapping: object) -> dict[object, object] | None:
    """A comment-keeping mapping's comments by key (ruamel's `ca.items`), or None for a plain
    one."""
    items = getattr(getattr(mapping, "ca", None), "items", None)
    return cast("dict[object, object]", items) if isinstance(items, dict) else None


def _replace_key(mapping: SongMapping, old: str, new: str, value: object) -> None:
    keys = list(mapping)
    position = keys.index(old)
    insert = getattr(mapping, "insert", None)
    if callable(insert):
        # A comment-keeping mapping (ruamel's) places a key at a position, keeping the rest. The
        # key's comments hang on the key, so they move to the new one.
        cast("Callable[[int, str, object], None]", insert)(position, new, value)
        del mapping[old]
        comments = _comments(mapping)
        if comments is not None and old in comments:
            comments[new] = comments.pop(old)
        return
    items = [(key, mapping[key]) for key in keys]
    mapping.clear()
    for key, item in items:
        if key == old:
            mapping[new] = value
        else:
            mapping[key] = item
