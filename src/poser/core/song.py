"""Songs: the composition as values, independent of how it is stored or rendered."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import NotRequired, TypedDict, cast

from poser.core.automation import (
    NO_AUTOMATION,
    Automation,
    AutomationLike,
    Lane,
    Point,
    PointData,
    Shape,
    Target,
    automation_problems,
    automation_to_data,
    is_shape,
    lane_value_problems,
    parse_target,
    point_problems,
    target_problem,
    timed_extents,
    timed_steps,
)
from poser.core.graph import EffectNode, Graph, GraphNode, InstrumentNode, Wire
from poser.core.meter import (
    NO_METER,
    Meter,
    MeterData,
    MeterSpan,
    meter_field_problems,
    meter_order_problems,
    meter_span_problems,
    meter_to_data,
)
from poser.core.names import TrackName
from poser.core.regions import (
    NO_REGIONS,
    Region,
    Regions,
    RegionsData,
    layer_list_problems,
    layer_name_problems,
    layer_order_problems,
    layers_to_data,
    region_layers,
    region_problems,
    regions_field_problems,
)
from poser.core.rules import (
    Note,
    NoteData,
    SongError,
    duplicate_name_problems,
    effects_problems,
    field_path,
    is_int,
    is_number,
    note_problems,
    note_to_data,
    notes_problems,
    plain_number,
    song_field_problems,
    track_field_problems,
    track_problems,
    unpitched_problems,
)
from poser.core.sounds import SoundRef, parse_sound_ref
from poser.core.timeline import (
    NO_MARKERS,
    Duration,
    Extent,
    Markers,
    Position,
    PositionLike,
    Timeline,
    Window,
    duration_to_data,
    markers_problems,
    markers_to_data,
    parse_duration,
    parse_position,
    position_to_data,
    timing_field_problems,
    timing_problems,
)

SONG_KEYS = {"bpm", "tracks"}
OPTIONAL_SONG_KEYS = {"regions", "meter", "markers", "window", "preroll"}
WINDOW_KEYS = {"start", "end"}
METER_KEYS = {"beat", "bar"}
OPTIONAL_METER_KEYS = {"end"}
REGION_KEYS = {"start", "end", "text"}
OPTIONAL_REGION_KEYS = {"deliberate"}
TRACK_KEYS = {"name", "sound", "notes"}
OPTIONAL_TRACK_KEYS = {"gain", "automation", "effects", "pitched"}
NOTE_KEYS = {"at", "pitch", "length", "velocity"}
POINT_KEYS = {"at", "value"}
OPTIONAL_POINT_KEYS = {"shape"}

# The last line of every error about a song written for the format before markers and
# automation, so the way to upgrade is found where the failure is.
OLD_FORMAT_GUIDE_URL = (
    "https://github.com/isnbh0/poser/blob/main/docs/upgrading.md"
    "#song-format-positions-markers-regions-automation"
)
OLD_FORMAT_LINE = (
    "This song uses the format before markers and automation. Run `uv run upgrade-song <file>` "
    f"for YAML songs; for Python songs, follow {OLD_FORMAT_GUIDE_URL}"
)


@dataclass(frozen=True, init=False)
class Track:
    name: str
    sound: str
    notes: tuple[Note, ...]
    gain: float
    # The track's automation lanes; the constructor reads a mapping such as
    # `{"cc:74": [Point(0, 20), Point(4, 100)]}` into one.
    automation: Automation
    effects: tuple[str, ...]
    # False when the track's pitches select keys of its sound, such as drums in a kit, rather
    # than frequencies; its pitches are then whole.
    pitched: bool

    def __init__(
        self,
        name: str,
        sound: str,
        notes: Sequence[Note],
        gain: float = 0.0,
        automation: AutomationLike = NO_AUTOMATION,
        effects: Sequence[str] = (),
        pitched: bool = True,  # noqa: FBT001, FBT002
    ) -> None:
        values = {
            "name": name,
            "sound": sound,
            "gain": gain,
            "notes": notes,
            "effects": effects,
            "pitched": pitched,
        }
        problems = track_problems(values, "Track")
        problems += automation_problems(automation, "Track.automation")
        if problems:
            raise SongError(problems)
        # A list becomes a tuple, so a track built from lists equals one loaded from YAML.
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "sound", sound)
        object.__setattr__(self, "notes", tuple(notes))
        object.__setattr__(self, "gain", float(gain))
        object.__setattr__(self, "automation", Automation(automation))
        object.__setattr__(self, "effects", tuple(effects))
        object.__setattr__(self, "pitched", pitched)

    @property
    def sound_ref(self) -> SoundRef:
        """The track's sound as a reference; the constructor checked that it parses."""
        return parse_sound_ref(self.sound)

    @property
    def track_name(self) -> TrackName:
        """The track's name as a name; the constructor checked that it is one."""
        return TrackName(self.name)


@dataclass(frozen=True)
class Song:
    bpm: float
    tracks: tuple[Track, ...]
    # The author's regions, which no render, key, or reading uses.
    regions: Regions = NO_REGIONS
    # The declared bars, which no render or key uses.
    meter: Meter = NO_METER
    # The timeline's named positions, delivered window, and lead-in before the window.
    markers: Markers = NO_MARKERS
    window: Window | None = None
    preroll: Duration | None = None

    def __post_init__(self) -> None:
        values = {
            "bpm": self.bpm,
            "tracks": self.tracks,
            "regions": self.regions,
            "meter": self.meter,
            "markers": self.markers,
            "window": self.window,
            "preroll": self.preroll,
        }
        if problems := _song_problems(values, "Song"):
            raise SongError(problems)
        object.__setattr__(self, "tracks", tuple(self.tracks))

    @cached_property
    def timeline(self) -> Timeline:
        """The song's tempo, markers, window, preroll, and events as the one converter of
        positions to time and samples."""
        return Timeline(
            self.bpm, self.markers, self.window, self.preroll, tuple(_song_extents(self.tracks))
        )

    def graph(self) -> Graph:
        """Compile the song to its graph: each track's node followed by its effect chain, wired
        in series, in song order, with the song's regions and meter.

        Chain nodes are named `<track>.<effect>`, and a recipe a track lists twice takes an
        ordinal: `<track>.drive.2`. The track's gain compiles onto the chain's leaf, so the fader
        survives chains; the leaf's gain is in no key, so a gain-only edit renders nothing. Effect
        recipes are not checked here; `check_effect_recipes` checks them against a composition.
        """
        authored = {track.name for track in self.tracks}
        generated: set[str] = set()
        nodes: list[GraphNode] = []
        wires: list[Wire] = []
        for track in self.tracks:
            nodes.append(
                InstrumentNode(
                    name=track.name,
                    gain=0.0 if track.effects else track.gain,
                    sound=track.sound,
                    notes=track.notes,
                    automation=track.automation,
                    pitched=track.pitched,
                )
            )
            previous = track.name
            counts: dict[str, int] = {}
            for last, recipe in _leaf_flags(track.effects):
                counts[recipe] = counts.get(recipe, 0) + 1
                name = _instance_name(f"{track.name}.{recipe}", counts[recipe], generated)
                if name in authored:
                    raise SongError(
                        [
                            (
                                f"tracks: effect instance {name!r} collides with the authored "
                                f"node named {name!r}"
                            )
                        ]
                    )
                generated.add(name)
                nodes.append(EffectNode(name=name, effect=recipe, gain=track.gain if last else 0.0))
                wires.append(Wire(previous, name, "audio"))
                previous = name
        return Graph(
            bpm=self.bpm,
            nodes=tuple(nodes),
            wires=tuple(wires),
            regions=self.regions,
            meter=self.meter,
            markers=self.markers,
            window=self.window,
            preroll=self.preroll,
        )


def _song_extents(tracks: Sequence[Track], where: str = "Song") -> list[Extent]:
    """Return the extents of the tracks' events, located at `<where>.tracks[<index>]`."""
    return timed_extents(_members(tracks, where))


def _members(tracks: Sequence[Track], where: str) -> list[tuple[str, Track]]:
    return [(field_path(where, f"tracks[{index}]"), track) for index, track in enumerate(tracks)]


def _leaf_flags(recipes: Sequence[str]) -> Sequence[tuple[bool, str]]:
    """Pair each of a chain's recipes with whether it is the chain's leaf."""
    return [(index == len(recipes) - 1, recipe) for index, recipe in enumerate(recipes)]


def _instance_name(base: str, ordinal: int, generated: set[str]) -> str:
    """Return a chain node's name: `<track>.<effect>`, a repeat taking the next ordinal.

    Ordinals keep instances distinct even from one recipe. A name an earlier chain already took
    also moves to the next ordinal, so compilation never emits two nodes with one name.
    """
    name = base if ordinal == 1 else f"{base}.{ordinal}"
    while name in generated:
        ordinal += 1
        name = f"{base}.{ordinal}"
    return name


class TrackData(TypedDict):
    name: str
    sound: str
    effects: NotRequired[list[str]]
    gain: NotRequired[float]
    notes: list[NoteData]
    automation: NotRequired[dict[str, list[PointData]]]
    pitched: NotRequired[bool]


class WindowData(TypedDict):
    start: float | str
    end: float | str


class SongData(TypedDict):
    bpm: float
    tracks: list[TrackData]
    regions: NotRequired[RegionsData]
    meter: NotRequired[MeterData]
    markers: NotRequired[dict[str, float | str]]
    window: NotRequired[WindowData]
    preroll: NotRequired[float | str]


def _song_problems(values: Mapping[str, object], where: str) -> list[str]:
    """Check every field of a song built in code, whose tracks are objects."""
    problems = song_field_problems(values, where)
    if "regions" in values:
        problems += regions_field_problems(values["regions"], where)
    if "meter" in values:
        problems += meter_field_problems(values["meter"], where)
    problems += timing_field_problems(values["markers"], values["window"], values["preroll"], where)
    tracks = values["tracks"]
    if isinstance(tracks, list | tuple):
        items = cast("Sequence[object]", tracks)
        problems += [
            f"{field_path(where, 'tracks')}[{index}]: must be a Track, got {track!r}"
            for index, track in enumerate(items)
            if not isinstance(track, Track)
        ]
        problems += duplicate_name_problems([t for t in items if isinstance(t, Track)], where)
        bpm = values["bpm"]
        if not problems and is_number(bpm):
            regions, window = cast("Regions", values["regions"]), values["window"]
            problems += timing_problems(
                bpm,
                cast("Markers", values["markers"]),
                cast("Window | None", window),
                cast("Duration | None", values["preroll"]),
                _song_extents(cast("Sequence[Track]", items), where),
                region_layers(regions, where),
                where,
                timed_steps(_members(cast("Sequence[Track]", items), where)),
            )
    return problems


def _mapping(value: object) -> Mapping[object, object] | None:
    """Return loaded YAML as a mapping of untyped keys and values, or None when it is not one."""
    return value if isinstance(value, dict) else None


def _present(data: Mapping[object, object], keys: set[str]) -> dict[str, object]:
    """Return the values of the song-format keys present in loaded data."""
    return {key: data[key] for key in keys if key in data}


def _check_keys(
    data: Mapping[object, object],
    required: set[str],
    where: str,
    problems: list[str],
    optional: frozenset[str] | set[str] = frozenset(),
) -> None:
    prefix = f"{where}: " if where else ""
    problems.extend(
        f"{prefix}unknown key {key!r}"
        for key in data
        if key not in required and key not in optional
    )
    problems.extend(f"{prefix}missing key {key!r}" for key in sorted(required - set(data)))


def _parse_note(value: object, where: str, problems: list[str]) -> Note | None:
    data = _mapping(value)
    if data is None:
        problems.append(f"{where}: must be a mapping, got {value!r}")
        return None
    _check_keys(data, NOTE_KEYS, where, problems)

    field_problems = note_problems(_present(data, NOTE_KEYS), where)
    problems += field_problems
    at, pitch = data.get("at"), data.get("pitch")
    length, velocity = data.get("length"), data.get("velocity")
    # These fail only when a problem was reported. A missing key reads as None.
    if field_problems or not (
        at is not None and is_number(pitch) and length is not None and is_int(velocity)
    ):
        return None
    return Note(
        at=parse_position(at, f"{where}.at"),
        pitch=pitch,
        length=parse_duration(length, f"{where}.length"),
        velocity=velocity,
    )


def _parse_point(value: object, where: str, problems: list[str]) -> Point | None:
    data = _mapping(value)
    if data is None:
        problems.append(f"{where}: must be a mapping, got {value!r}")
        return None
    _check_keys(data, POINT_KEYS, where, problems, OPTIONAL_POINT_KEYS)

    field_problems = point_problems(_present(data, POINT_KEYS | OPTIONAL_POINT_KEYS), where)
    problems += field_problems
    at, point_value, shape = data.get("at"), data.get("value"), data.get("shape", "step")
    # These fail only when a problem was reported. A missing key reads as None.
    if field_problems or at is None or not is_number(point_value) or not is_shape(shape):
        return None
    return Point(at=cast("PositionLike", at), value=point_value, shape=cast("Shape", shape))


def _parse_lane(value: object, where: str, problems: list[str]) -> Lane | None:
    if not isinstance(value, list) or not value:
        problems.append(f"{where}: must list at least one point, got {value!r}")
        return None
    items = cast("list[object]", value)
    points = [_parse_point(item, f"{where}[{index}]", problems) for index, item in enumerate(items)]
    if any(point is None for point in points):
        return None
    lane = Lane([point for point in points if point is not None])
    value_problems = lane_value_problems(lane, where)
    problems += value_problems
    return None if value_problems else lane


def _parse_automation(value: object, where: str, problems: list[str]) -> Automation:
    """Parse a track's automation, reporting every problem at its path, such as
    `tracks[0].automation.cc:74[1].value`."""
    data = _mapping(value)
    if data is None:
        problems.append(f"{where}: must be a mapping of targets to lists of points, got {value!r}")
        return NO_AUTOMATION
    before = len(problems)
    lanes: dict[Target, Lane] = {}
    for key, raw in data.items():
        location = f"{where}.{key}"
        if (problem := target_problem(key, location)) is not None:
            problems.append(problem)
            continue
        target = parse_target(key, location)
        if (lane := _parse_lane(raw, location, problems)) is not None:
            lanes[target] = lane
    return NO_AUTOMATION if len(problems) > before else Automation(lanes)


def _parse_track(value: object, where: str, problems: list[str]) -> Track | None:
    data = _mapping(value)
    if data is None:
        problems.append(f"{where}: must be a mapping, got {value!r}")
        return None
    _check_keys(data, TRACK_KEYS, where, problems, OPTIONAL_TRACK_KEYS)

    before = len(problems)
    problems += track_field_problems(_present(data, TRACK_KEYS | OPTIONAL_TRACK_KEYS), where)
    if "effects" in data:
        problems += effects_problems(data["effects"], where)

    raw_notes = data.get("notes")
    notes: list[Note | None] = []
    if "notes" in data:
        note_list_problems = notes_problems(raw_notes, where)
        problems += note_list_problems
        if not note_list_problems and isinstance(raw_notes, list):
            notes = [
                _parse_note(note, f"{where}.notes[{index}]", problems)
                for index, note in enumerate(raw_notes)
            ]

    automation = (
        _parse_automation(data["automation"], f"{where}.automation", problems)
        if "automation" in data
        else NO_AUTOMATION
    )

    pitched = data.get("pitched", True)
    if pitched is False:
        valid = [(index, note) for index, note in enumerate(notes) if note is not None]
        problems += unpitched_problems(valid, where)

    name, sound = data.get("name"), data.get("sound")
    gain = data.get("gain", 0.0)
    raw_effects = data.get("effects", [])
    effects = tuple(raw_effects) if isinstance(raw_effects, list) else ()
    # Each of these fails only when a problem was reported. A missing key reads as None.
    if len(problems) > before or not is_number(gain) or "notes" not in data:
        return None
    if not (isinstance(name, str) and isinstance(sound, str) and isinstance(pitched, bool)):
        return None
    return Track(
        name=name,
        sound=sound,
        notes=tuple(n for n in notes if n is not None),
        gain=gain,
        automation=automation,
        effects=effects,
        pitched=pitched,
    )


def _parse_region(value: object, where: str, problems: list[str]) -> Region | None:
    data = _mapping(value)
    if data is None:
        problems.append(f"{where}: must be a mapping, got {value!r}")
        return None
    _check_keys(data, REGION_KEYS, where, problems, OPTIONAL_REGION_KEYS)

    field_problems = region_problems(_present(data, REGION_KEYS | OPTIONAL_REGION_KEYS), where)
    problems += field_problems
    start, end, text = data.get("start"), data.get("end"), data.get("text")
    deliberate = data.get("deliberate", False)
    # These fail only when a problem was reported. A missing key reads as None.
    if field_problems or not (
        start is not None
        and end is not None
        and isinstance(text, str)
        and isinstance(deliberate, bool)
    ):
        return None
    return Region(
        start=parse_position(start, f"{where}.start"),
        end=parse_position(end, f"{where}.end"),
        text=text,
        deliberate=deliberate,
    )


def _parse_regions(value: object, problems: list[str]) -> Regions:
    """Parse a song's regions, reporting every problem at its path, such as `regions.chords[1]`."""
    data = _mapping(value)
    if data is None:
        problems.append(f"regions: must be a mapping of layer names to regions, got {value!r}")
        return Regions()
    before = len(problems)
    layers: dict[str, list[Region]] = {}
    for name, raw in data.items():
        where = f"regions.{name}"
        problems += layer_name_problems(name, "regions")
        list_problems = layer_list_problems(raw, where)
        problems += list_problems
        if list_problems or not isinstance(raw, list):
            continue
        parsed = [
            (index, _parse_region(item, f"{where}[{index}]", problems))
            for index, item in enumerate(raw)
        ]
        valid = [(index, region) for index, region in parsed if region is not None]
        problems += layer_order_problems(valid, where)
        if isinstance(name, str):
            layers[name] = [region for _, region in valid]
    # Regions are built only from a layer set without problems, which the constructor accepts.
    return Regions() if len(problems) > before else Regions(layers)


def _parse_meter_span(value: object, where: str, problems: list[str]) -> MeterSpan | None:
    data = _mapping(value)
    if data is None:
        problems.append(f"{where}: must be a mapping, got {value!r}")
        return None
    _check_keys(data, METER_KEYS, where, problems, OPTIONAL_METER_KEYS)

    field_problems = meter_span_problems(_present(data, METER_KEYS | OPTIONAL_METER_KEYS), where)
    problems += field_problems
    beat, bar, end = data.get("beat"), data.get("bar"), data.get("end")
    # These fail only when a problem was reported. A missing key reads as None.
    if field_problems or not (is_number(beat) and is_number(bar)):
        return None
    if end is not None and not is_number(end):
        return None
    return MeterSpan(beat=beat, bar=bar, end=end)


def _parse_meter(value: object, problems: list[str]) -> Meter:
    """Parse a song's meter, reporting every problem at its path, such as `meter[1].bar`."""
    if not isinstance(value, list):
        problems.append(f"meter: must be a list of meter spans, got {value!r}")
        return NO_METER
    before = len(problems)
    items = cast("list[object]", value)
    parsed = [
        (index, _parse_meter_span(item, f"meter[{index}]", problems))
        for index, item in enumerate(items)
    ]
    valid = [(index, span) for index, span in parsed if span is not None]
    problems += meter_order_problems(valid, "meter")
    # A meter is built only from spans without problems, which the constructor accepts.
    return NO_METER if len(problems) > before else Meter([span for _, span in valid])


def _parse_markers(value: object, problems: list[str]) -> Markers:
    """Parse a song's markers, reporting every problem at its path, such as `markers.slam`."""
    if problems_found := markers_problems(value, "markers"):
        problems += problems_found
        return NO_MARKERS
    return Markers(cast("Mapping[str, object]", value))


def _parse_window(value: object, problems: list[str]) -> Window | None:
    """Parse a song's window, reporting every problem at its path, such as `window.end`."""
    data = _mapping(value)
    if data is None:
        problems.append(f"window: must be a mapping with start and end, got {value!r}")
        return None
    before = len(problems)
    _check_keys(data, WINDOW_KEYS, "window", problems)
    start, end = data.get("start"), data.get("end")
    first = _parse_position(start, "window.start", problems) if "start" in data else None
    last = _parse_position(end, "window.end", problems) if "end" in data else None
    if len(problems) > before or first is None or last is None:
        return None
    return Window(start=first, end=last)


def _parse_position(value: object, where: str, problems: list[str]) -> Position | None:
    try:
        return parse_position(value, where)
    except SongError as error:
        problems += error.problems
        return None


def _parse_preroll(value: object, problems: list[str]) -> Duration | None:
    try:
        return parse_duration(value, "preroll")
    except SongError as error:
        problems += error.problems
        return None


def _old_format_problems(data: Mapping[object, object]) -> list[str]:
    """Return one problem per old-format key in loaded song data, then the upgrade line; none
    when the song uses no old key. Keys: `marks` on the song, `cc` on a track, `beat`
    on a note, and `beat` on a region."""
    problems: list[str] = []
    if "marks" in data:
        problems.append("marks: a key of the old format; the song format has regions")
    tracks = data.get("tracks")
    for index, track in enumerate(tracks if isinstance(tracks, list) else []):
        fields = _mapping(track)
        if fields is None:
            continue
        where = f"tracks[{index}]"
        if "cc" in fields:
            problems.append(f"{where}.cc: a key of the old format")
        notes = fields.get("notes")
        old = [
            note_index
            for note_index, note in enumerate(notes if isinstance(notes, list) else [])
            if (fields_of_note := _mapping(note)) is not None and "beat" in fields_of_note
        ]
        if old:
            more = f" and {len(old) - 1} more" if len(old) > 1 else ""
            problems.append(f"{where}.notes[{old[0]}].beat{more}: a key of the old format")
    regions = data.get("regions")
    for layer, entries in (_mapping(regions) or {}).items():
        old = [
            region_index
            for region_index, region in enumerate(entries if isinstance(entries, list) else [])
            if (fields_of_region := _mapping(region)) is not None and "beat" in fields_of_region
        ]
        if old:
            more = f" and {len(old) - 1} more" if len(old) > 1 else ""
            problems.append(f"regions.{layer}[{old[0]}].beat{more}: a key of the old format")
    return [*problems, OLD_FORMAT_LINE] if problems else []


def parse_song(value: object) -> Song:
    """Validate loaded song data, reporting every problem found rather than only the first.

    A song with a key of the old format fails with `OLD_FORMAT_LINE` as its last problem.
    """
    data = _mapping(value)
    if data is None:
        raise SongError([f"song must be a mapping, got {value!r}"])
    if old_format := _old_format_problems(data):
        raise SongError(old_format)

    problems: list[str] = []
    _check_keys(data, SONG_KEYS, "", problems, OPTIONAL_SONG_KEYS)
    problems += song_field_problems(_present(data, SONG_KEYS), "")

    raw_tracks = data.get("tracks")
    tracks: list[Track] = []
    if isinstance(raw_tracks, list):
        parsed = [
            _parse_track(track, f"tracks[{index}]", problems)
            for index, track in enumerate(raw_tracks)
        ]
        tracks = [track for track in parsed if track is not None]
    problems += duplicate_name_problems(tracks, "")
    regions = _parse_regions(data["regions"], problems) if "regions" in data else Regions()
    meter = _parse_meter(data["meter"], problems) if "meter" in data else NO_METER
    markers = _parse_markers(data["markers"], problems) if "markers" in data else NO_MARKERS
    window = _parse_window(data["window"], problems) if "window" in data else None
    preroll = _parse_preroll(data["preroll"], problems) if "preroll" in data else None

    bpm = data.get("bpm")
    # `bpm` fails `is_number` only when a problem was reported.
    if problems or not is_number(bpm):
        raise SongError(problems)
    if problems := timing_problems(
        bpm,
        markers,
        window,
        preroll,
        _song_extents(tracks, ""),
        region_layers(regions, ""),
        "",
        timed_steps(_members(tracks, "")),
    ):
        raise SongError(problems)
    return Song(
        bpm=bpm,
        tracks=tuple(tracks),
        regions=regions,
        meter=meter,
        markers=markers,
        window=window,
        preroll=preroll,
    )


def _track_to_data(track: Track) -> TrackData:
    data: TrackData = {
        "name": track.name,
        "sound": track.sound,
        "effects": list(track.effects),
        "gain": track.gain,
        "notes": [note_to_data(note) for note in track.notes],
        "automation": automation_to_data(track.automation),
        "pitched": track.pitched,
    }
    # Defaults are left out, so a song without gains or automation keeps its record text.
    if not track.effects:
        del data["effects"]
    if track.gain == 0:
        del data["gain"]
    if not track.automation:
        del data["automation"]
    if track.pitched:
        del data["pitched"]
    return data


def song_to_data(song: Song) -> SongData:
    """Return a song as plain data in the song format's key order, the inverse of `parse_song`.

    Numbers are written in one spelling, so equal songs give equal data.
    """
    data: SongData = {
        "bpm": plain_number(song.bpm),
        "tracks": [_track_to_data(track) for track in song.tracks],
    }
    # A song without regions keeps the record text it had before regions existed.
    if song.regions:
        data["regions"] = layers_to_data(song.regions)
    # A song without a meter keeps the record text it had before meter existed.
    if song.meter:
        data["meter"] = meter_to_data(song.meter)
    if song.markers:
        data["markers"] = markers_to_data(song.markers)
    if song.window is not None:
        data["window"] = {
            "start": position_to_data(song.window.start),
            "end": position_to_data(song.window.end),
        }
    if song.preroll is not None:
        data["preroll"] = duration_to_data(song.preroll)
    return data
