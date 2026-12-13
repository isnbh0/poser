"""The signal graph: nodes and wires as one value, its laws enforced in its only constructor."""

import heapq
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import PurePosixPath, PureWindowsPath
from typing import ClassVar, Literal, NotRequired, TypedDict, cast

from poser.core.automation import (
    NO_AUTOMATION,
    Automation,
    AutomationLike,
    Gain,
    Lane,
    PointData,
    automation_problems,
    automation_to_data,
    expression_placement_problems,
    gain_problems,
    gain_steps,
    gain_to_data,
    gain_value,
    timed_extents,
    timed_steps,
)
from poser.core.errors import SongError
from poser.core.meter import NO_METER, Meter, MeterData, meter_field_problems, meter_to_data
from poser.core.names import NodeName
from poser.core.regions import (
    NO_REGIONS,
    Regions,
    RegionsData,
    layers_to_data,
    region_layers,
    regions_field_problems,
)
from poser.core.rules import (
    Note,
    NoteData,
    duplicate_name_problems,
    gain_db_problems,
    is_int,
    is_number,
    note_to_data,
    plain_number,
    song_field_problems,
    track_problems,
)
from poser.core.timeline import (
    NO_MARKERS,
    Duration,
    DurationLike,
    Extent,
    Markers,
    Position,
    PositionLike,
    Step,
    Timeline,
    Window,
    duration_problem,
    duration_to_data,
    markers_to_data,
    parse_duration,
    parse_position,
    position_problem,
    position_to_data,
    read_preroll,
    timing_field_problems,
    timing_problems,
)

# A node is an instrument track, an audio track, an effect chain, or a delay line; a wire carries
# audio or control. The node kind "audio_track" is distinct from the wire kind "audio".
type NodeKind = Literal["instrument_track", "audio_track", "effect", "delay"]
type WireKind = Literal["audio", "control"]
type Mode = Literal["acyclic", "feedback"]

NODE_KINDS: tuple[NodeKind, ...] = ("instrument_track", "audio_track", "effect", "delay")
WIRE_KINDS: tuple[WireKind, ...] = ("audio", "control")
MODES: tuple[Mode, ...] = ("acyclic", "feedback")

# The render loop's processing block, in samples: a feedback cycle's granularity, because the
# effects a loop runs through consume blocks, so a delay on a cycle holds at least one block.
BUFFER_SIZE = 512

# Which incoming wires each kind of node accepts, per wire kind: the most wires of that kind the
# node takes, or None for any number. An effect node takes any number of audio wires, including
# none at all (it then renders the silence it is fed), and at most one control wire, which it
# takes only alongside an audio wire, since steering does nothing for a node that hears nothing;
# whether its recipe can use the control edge is a render-time fact its adapter checks. A track
# node takes no wires: sources are sources, so a cycle never holds one, and an audio track is a
# source too. A delay node sums any number of audio wires into its one delayed line, and takes no
# control edge: its equation has no steering input.
ACCEPTS_WIRES: dict[NodeKind, dict[WireKind, int | None]] = {
    "instrument_track": {"audio": 0, "control": 0},
    "audio_track": {"audio": 0, "control": 0},
    "effect": {"audio": None, "control": 1},
    "delay": {"audio": None, "control": 0},
}


class GraphError(Exception):
    """A graph could not be built. Holds one message per problem, like SongError."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems


# Every graph object is valid: its constructor raises `GraphError` listing every problem.


def _node_problems(name: object, gain: object) -> list[str]:
    """Check the name and fader every kind of node carries."""
    # Chain nodes carry their track's name and recipe with dots between, so dots are legal here
    # where a track's own name forbids them.
    problems: list[str] = []
    if (problem := NodeName.problem(name)) is not None:
        problems.append(f"Node.name: {problem}")
    return problems + gain_problems(gain, "Node.gain")


@dataclass(frozen=True, init=False)
class InstrumentNode:
    """A source node: an instrument's sound playing notes, steered by automation lanes."""

    kind: ClassVar[NodeKind] = "instrument_track"
    name: str
    sound: str
    notes: tuple[Note, ...]
    gain: Gain
    automation: Automation
    # Compiled from its track: False when the pitches select keys of the sound, such as drums.
    pitched: bool

    def __init__(
        self,
        name: str,
        sound: str,
        notes: Sequence[Note],
        gain: Gain = 0.0,
        automation: AutomationLike = NO_AUTOMATION,
        pitched: bool = True,  # noqa: FBT001, FBT002
    ) -> None:
        problems = _node_problems(name, gain)
        problems += track_problems(
            {"sound": sound, "notes": notes, "pitched": pitched},
            "Node",
        )
        problems += automation_problems(automation, "Node.automation")
        if problems:
            raise GraphError(problems)
        # A list becomes a tuple, so a node built from lists equals one compiled from a song.
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "sound", sound)
        object.__setattr__(self, "notes", tuple(notes))
        object.__setattr__(self, "gain", gain_value(gain))
        object.__setattr__(self, "automation", Automation(automation))
        object.__setattr__(self, "pitched", pitched)


def clip_file_problem(file: object) -> str | None:
    """Return why `file` is not a path relative to the song file that stays inside the song's
    directory, or None when it is one. Paths use `/` as their separator."""
    if not (isinstance(file, str) and file):
        return f"must be a non-empty path relative to the song file, got {file!r}"
    if "\\" in file:
        return f"must use / as its separator, got {file!r}"
    if PurePosixPath(file).is_absolute() or PureWindowsPath(file).drive:
        return f"must be relative to the song file, not absolute, got {file!r}"
    depth = 0
    for part in file.split("/"):
        if part == "..":
            depth -= 1
        elif part not in ("", "."):
            depth += 1
        if depth < 0:
            return f"must stay inside the song file's directory, got {file!r}"
    return None


CLIP_KEYS = {"file", "at", "length"}
OPTIONAL_CLIP_KEYS = {"offset", "gain", "fade_in", "fade_out"}
_CLIP_DURATIONS = ("offset", "fade_in", "fade_out")


def clip_field_problems(values: Mapping[str, object], where: str) -> list[str]:
    """Check each clip field present in `values`."""
    problems: list[str] = []
    if "file" in values and (problem := clip_file_problem(values["file"])) is not None:
        problems.append(f"{where}.file: {problem}")
    if "at" in values and (problem := position_problem(values["at"], f"{where}.at")):
        problems.append(problem)
    if "length" in values:
        length = values["length"]
        if problem := duration_problem(length, f"{where}.length"):
            problems.append(problem)
        elif parse_duration(length, f"{where}.length").value <= 0:
            problems.append(f"{where}.length: must be a positive duration, got {length!r}")
    problems += [
        problem
        for name in _CLIP_DURATIONS
        if name in values and (problem := duration_problem(values[name], f"{where}.{name}"))
    ]
    if "gain" in values:
        problems += gain_db_problems(values["gain"], f"{where}.gain")
    return problems


@dataclass(frozen=True, init=False)
class Clip:
    """A clip: a stretch of an audio file placed on the timeline.

    `file` is a path relative to the song file. `at` is where the clip starts; a clip that starts
    before the render start is trimmed there. `offset` is where in the file the clip starts, and
    `length` how much of the file plays. `gain` is in decibels, and the fades are linear in
    amplitude. Every duration is a number of beats or text such as `"250ms"`, read like a note's.
    """

    file: str
    at: Position
    length: Duration
    offset: Duration
    gain: float
    fade_in: Duration
    fade_out: Duration

    def __init__(
        self,
        file: str,
        at: PositionLike,
        length: DurationLike,
        offset: DurationLike = 0,
        gain: float = 0.0,
        fade_in: DurationLike = 0,
        fade_out: DurationLike = 0,
    ) -> None:
        values: dict[str, object] = {
            "file": file,
            "at": at,
            "length": length,
            "offset": offset,
            "gain": gain,
            "fade_in": fade_in,
            "fade_out": fade_out,
        }
        if problems := clip_field_problems(values, "Clip"):
            raise SongError(problems)
        object.__setattr__(self, "file", file)
        object.__setattr__(self, "at", parse_position(at, "Clip.at"))
        object.__setattr__(self, "length", parse_duration(length, "Clip.length"))
        object.__setattr__(self, "offset", parse_duration(offset, "Clip.offset"))
        object.__setattr__(self, "gain", float(gain))
        object.__setattr__(self, "fade_in", parse_duration(fade_in, "Clip.fade_in"))
        object.__setattr__(self, "fade_out", parse_duration(fade_out, "Clip.fade_out"))


class ClipData(TypedDict):
    """A clip's plain-data form, the song format's own shape for it."""

    file: str
    at: float | str
    length: float | str
    offset: NotRequired[float | str]
    gain: NotRequired[float]
    fade_in: NotRequired[float | str]
    fade_out: NotRequired[float | str]


def clip_to_data(clip: Clip) -> ClipData:
    """Return a clip as plain data, its defaults left out."""
    data: ClipData = {
        "file": clip.file,
        "at": position_to_data(clip.at),
        "length": duration_to_data(clip.length),
    }
    if clip.offset.value != 0:
        data["offset"] = duration_to_data(clip.offset)
    if clip.gain != 0:
        data["gain"] = plain_number(clip.gain)
    if clip.fade_in.value != 0:
        data["fade_in"] = duration_to_data(clip.fade_in)
    if clip.fade_out.value != 0:
        data["fade_out"] = duration_to_data(clip.fade_out)
    return data


def clips_problems(clips: object, where: str) -> list[str]:
    """Check that `clips` lists at least one Clip, each a Clip object."""
    if not (isinstance(clips, list | tuple) and clips):
        return [f"{where}.clips: must list at least one clip, got {clips!r}"]
    return [
        f"{where}.clips[{index}]: must be a Clip, got {clip!r}"
        for index, clip in enumerate(cast("Sequence[object]", clips))
        if not isinstance(clip, Clip)
    ]


def clip_extents(prefix: str, clips: Sequence[Clip]) -> list[Extent]:
    """Return the extents of a track's clips, located at `<prefix>.clips[<index>]`."""
    return [
        Extent(f"{prefix}.clips[{index}]", clip.at, clip.length, clip=True)
        for index, clip in enumerate(clips)
    ]


def clip_timing_problems(
    timeline: Timeline, members: Sequence[tuple[str, Sequence[Clip]]]
) -> list[str]:
    """Check what needs a built timeline: each clip spans at least a sample, and its fades
    together fit in its length. Members pair a track's location with its clips."""
    problems: list[str] = []
    for prefix, clips in members:
        for index, clip in enumerate(clips):
            where = f"{prefix}.clips[{index}]"
            length = timeline.samples(clip.at, clip.length)
            if length < 1:
                problems.append(f"{where}.length: must span at least one sample")
                continue
            fades = timeline.samples(clip.at, clip.fade_in) + timeline.samples(
                clip.at, clip.fade_out
            )
            if fades > length:
                problems.append(
                    f"{where}: fade_in and fade_out together, {fades} samples, are longer than "
                    f"the clip's length, {length} samples"
                )
    return problems


@dataclass(frozen=True, init=False)
class AudioNode:
    """A source node: audio files placed on the timeline as clips. Overlapping clips sum.

    A source that runs an author's generator command and re-renders when the generator's inputs
    change belongs beside this node kind. Its key would cover the command, the generator's
    declared inputs, and its version, instead of a file hash.
    """

    kind: ClassVar[NodeKind] = "audio_track"
    name: str
    clips: tuple[Clip, ...]
    gain: Gain

    def __init__(self, name: str, clips: Sequence[Clip], gain: Gain = 0.0) -> None:
        problems = _node_problems(name, gain) + clips_problems(clips, "Node")
        if problems:
            raise GraphError(problems)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "clips", tuple(clips))
        object.__setattr__(self, "gain", gain_value(gain))


@dataclass(frozen=True)
class EffectNode:
    """An effect node: a recipe processing the audio its wires carry in."""

    kind: ClassVar[NodeKind] = "effect"
    name: str
    effect: str
    gain: Gain = 0.0

    def __post_init__(self) -> None:
        problems = _node_problems(self.name, self.gain)
        # Recipes resolve at compose time, so an unknown reference cannot be checked here yet.
        if not (isinstance(self.effect, str) and self.effect):
            problems.append(f"Node.effect: must name a recipe, got {self.effect!r}")
        if problems:
            raise GraphError(problems)
        object.__setattr__(self, "gain", gain_value(self.gain))


@dataclass(frozen=True)
class DelayNode:
    """A delay node: its summed inputs, delayed by a declared number of samples."""

    kind: ClassVar[NodeKind] = "delay"
    name: str
    delay_samples: int
    gain: Gain = 0.0

    def __post_init__(self) -> None:
        problems = _node_problems(self.name, self.gain)
        if not (is_int(self.delay_samples) and self.delay_samples > 0):
            problems.append(
                "Node.delay_samples: must be a positive number of samples, "
                f"got {self.delay_samples!r}"
            )
        if problems:
            raise GraphError(problems)
        object.__setattr__(self, "gain", gain_value(self.gain))


type GraphNode = InstrumentNode | AudioNode | EffectNode | DelayNode
NODE_CLASSES = (InstrumentNode, AudioNode, EffectNode, DelayNode)


@dataclass(frozen=True)
class Wire:
    """One wire of the graph: from one node to another, carrying audio or control."""

    from_name: str
    to_name: str
    kind: WireKind
    gain: Gain = 0.0

    def __post_init__(self) -> None:
        problems: list[str] = []
        for field in ("from_name", "to_name"):
            value = getattr(self, field)
            if (problem := NodeName.problem(value)) is not None:
                problems.append(f"Wire.{field}: {problem}")
        if self.kind not in WIRE_KINDS:
            problems.append(f"Wire.kind: must be audio or control, got {self.kind!r}")
        problems += gain_problems(self.gain, "Wire.gain")
        # A control wire steers; the loudness law travels on audio wires alone. A graph rejects
        # a lane on one, naming the wire.
        if self.kind == "control" and not isinstance(self.gain, Lane) and self.gain != 0:
            problems.append(f"Wire.gain: a control wire takes no gain, got {self.gain!r}")
        if problems:
            raise GraphError(problems)
        object.__setattr__(self, "gain", gain_value(self.gain))


@dataclass(frozen=True)
class MemberWire:
    """A wire between two members of a cycle group, with its send gain in decibels.

    A wire inside a feedback cycle carries a number: the graph rejects a gain lane there.
    """

    from_name: str
    to_name: str
    kind: WireKind
    gain_db: float  # Finite.

    def __post_init__(self) -> None:
        for attribute in ("from_name", "to_name"):
            if not isinstance(getattr(self, attribute), str):
                raise ValueError(
                    f"MemberWire.{attribute} must be a name, got {getattr(self, attribute)!r}"
                )
        if self.kind not in WIRE_KINDS:
            raise ValueError(f"MemberWire.kind must be audio or control, got {self.kind!r}")
        if not is_number(self.gain_db):
            raise ValueError(f"MemberWire.gain_db must be a finite number, got {self.gain_db!r}")
        object.__setattr__(self, "gain_db", float(self.gain_db))


@dataclass(frozen=True)
class Graph:
    """A whole song as nodes and wires; the constructor enforces the graph's laws."""

    bpm: float
    nodes: tuple[GraphNode, ...]
    wires: tuple[Wire, ...] = ()
    mode: Mode = "acyclic"
    # The author's regions, which no render, key, or reading uses.
    regions: Regions = NO_REGIONS
    # The declared bars, which no render or key uses.
    meter: Meter = NO_METER
    # The timeline's named positions, delivered window, and lead-in before the window.
    markers: Markers = NO_MARKERS
    window: Window | None = None
    preroll: Duration | None = None

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "preroll", read_preroll(self.preroll, "Graph"))
        except SongError as error:
            raise GraphError(error.problems) from error
        if problems := _graph_problems(self):
            raise GraphError(problems)
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "wires", tuple(self.wires))

    @property
    def instrument_nodes(self) -> tuple[InstrumentNode, ...]:
        """The graph's track nodes, in node order."""
        return tuple(node for node in self.nodes if isinstance(node, InstrumentNode))

    def incoming(self, name: str) -> tuple[Wire, ...]:
        """Return the wires into the named node, in declaration order."""
        return tuple(wire for wire in self.wires if wire.to_name == name)

    @cached_property
    def timeline(self) -> Timeline:
        """The graph's tempo, markers, window, preroll, and events as the one converter of
        positions to time and samples."""
        return Timeline(
            self.bpm, self.markers, self.window, self.preroll, tuple(_graph_extents(self.nodes))
        )

    def to_data(self) -> "GraphData":
        """Return the graph as plain data: its tempo and mode, each node's kind payload, and every
        wire whole.

        This is the analysis record's song text for a graph song. Numbers are written in one
        spelling and the field order is fixed, so structurally equal graphs give equal data and
        two graphs that differ in any node, wire, gain, mode, region, or meter span give different
        data.
        """
        data: GraphData = {
            "bpm": plain_number(self.bpm),
            "mode": self.mode,
            "nodes": [_node_to_data(node) for node in self.nodes],
            "wires": [
                {
                    "from_name": wire.from_name,
                    "to_name": wire.to_name,
                    "kind": wire.kind,
                    "gain": gain_to_data(wire.gain),
                }
                for wire in self.wires
            ],
        }
        # A graph without regions keeps the record text it had before regions existed.
        if self.regions:
            data["regions"] = layers_to_data(self.regions)
        # A graph without a meter keeps the record text it had before meter existed.
        if self.meter:
            data["meter"] = meter_to_data(self.meter)
        if self.markers:
            data["markers"] = markers_to_data(self.markers)
        if self.window is not None:
            data["window"] = {
                "start": position_to_data(self.window.start),
                "end": position_to_data(self.window.end),
            }
        if self.preroll is not None:
            data["preroll"] = duration_to_data(self.preroll)
        return data

    def groups(self) -> tuple[tuple[GraphNode, ...], ...]:
        """Return the graph's strongly connected components, every upstream component first.

        The order is the condensation's, Kahn's algorithm always taking the ready component whose
        first name sorts first, so it is the same for every equal graph and equals `topological`
        while no component holds a cycle. Each component's members are ordered by name. Scheduling
        renders in this order, and a cycle group's cache digest names its members in it.
        """
        by_name = {node.name: node for node in self.nodes}
        components = _sccs(by_name, self.wires)
        component_of = {name: index for index, names in enumerate(components) for name in names}
        incoming: list[int] = [0] * len(components)
        outgoing: list[set[int]] = [set() for _ in components]
        for wire in self.wires:
            source, target = component_of[wire.from_name], component_of[wire.to_name]
            if source != target and target not in outgoing[source]:
                outgoing[source].add(target)
                incoming[target] += 1
        ready = [(components[index][0], index) for index, count in enumerate(incoming) if not count]
        heapq.heapify(ready)
        ordered: list[tuple[GraphNode, ...]] = []
        while ready:
            _, index = heapq.heappop(ready)
            ordered.append(tuple(by_name[name] for name in components[index]))
            for target in sorted(outgoing[index]):
                incoming[target] -= 1
                if incoming[target] == 0:
                    heapq.heappush(ready, (components[target][0], target))
        return tuple(ordered)

    def topological(self) -> tuple[GraphNode, ...]:
        """Return the nodes so each follows the nodes its wires come from, ties broken by name.

        Kahn's algorithm, always taking the ready node whose name sorts first, so the order is
        the same for every equal graph. A feedback cycle has no topological position, so its
        nodes follow the rest, by name.
        """
        by_name = {node.name: node for node in self.nodes}
        incoming: dict[str, int] = dict.fromkeys(by_name, 0)
        outgoing: dict[str, list[str]] = {name: [] for name in by_name}
        for wire in self.wires:
            incoming[wire.to_name] += 1
            outgoing[wire.from_name].append(wire.to_name)
        ready = [name for name, count in incoming.items() if count == 0]
        heapq.heapify(ready)
        ordered: list[GraphNode] = []
        while ready:
            name = heapq.heappop(ready)
            ordered.append(by_name[name])
            for target in outgoing[name]:
                incoming[target] -= 1
                if incoming[target] == 0:
                    heapq.heappush(ready, target)
        if len(ordered) < len(by_name):
            # Nodes the cycle holds have no topological position; they follow, by name.
            placed = {node.name for node in ordered}
            ordered += [by_name[name] for name in sorted(set(by_name) - placed)]
        return tuple(ordered)


def _listed(value: object) -> list[object]:
    """Return a list or tuple's items, or none of them when it is neither."""
    return list(value) if isinstance(value, list | tuple) else []


def _graph_problems(graph: Graph) -> list[str]:
    """Check every field of a graph built in code, whose nodes and wires are objects."""
    problems = song_field_problems(
        {"bpm": graph.bpm, "nodes": graph.nodes}, "Graph", group="nodes", noun="node"
    )
    if graph.mode not in MODES:
        problems.append(f"Graph.mode: must be acyclic or feedback, got {graph.mode!r}")
    problems += regions_field_problems(graph.regions, "Graph")
    problems += meter_field_problems(graph.meter, "Graph")
    problems += timing_field_problems(graph.markers, graph.window, graph.preroll, "Graph")
    node_items = _listed(graph.nodes)
    problems += [
        f"Graph.nodes[{index}]: must be a graph node, got {node!r}"
        for index, node in enumerate(node_items)
        if not isinstance(node, NODE_CLASSES)
    ]
    nodes = [node for node in node_items if isinstance(node, NODE_CLASSES)]
    problems += duplicate_name_problems(nodes, "Graph", group="nodes", noun="node")
    wire_items = _listed(graph.wires)
    wire_type_problems = [
        f"Graph.wires[{index}]: must be a Wire, got {wire!r}"
        for index, wire in enumerate(wire_items)
        if not isinstance(wire, Wire)
    ]
    wires = [wire for wire in wire_items if isinstance(wire, Wire)]
    # The timeline rule needs a valid bpm and valid nodes, so other problems are reported first.
    if not problems and is_number(graph.bpm):
        problems += timing_problems(
            graph.bpm,
            graph.markers,
            graph.window,
            graph.preroll,
            _graph_extents(nodes),
            region_layers(graph.regions, "Graph"),
            "Graph",
            timed_steps(_graph_members(nodes)),
            _gain_series(nodes, wire_items),
        )
        if not problems:
            timeline = Timeline(
                graph.bpm, graph.markers, graph.window, graph.preroll, tuple(_graph_extents(nodes))
            )
            problems += clip_timing_problems(timeline, _clip_members(nodes))
            problems += expression_placement_problems(timeline, _graph_members(nodes))
    problems += wire_type_problems
    endpoint_problems = _endpoint_problems(wires, nodes)
    problems += endpoint_problems
    problems += _lane_wire_problems(nodes, wires, endpoint_problems)
    problems += _acceptance_problems(nodes, wires)
    if graph.mode == "acyclic":
        problems += _cycle_problems(nodes, wires, "wires")
    else:
        delays = {node.name for node in nodes if isinstance(node, DelayNode)}
        instantaneous = [wire for wire in wires if wire.from_name not in delays]
        problems += _cycle_problems(nodes, instantaneous, "instantaneous wires")
        problems += _delay_bound_problems(nodes, wires)
    return problems


def _gain_series(nodes: Sequence[GraphNode], wire_items: Sequence[object]) -> list[list[Step]]:
    """Return the points of every gain lane, nodes' then wires', for the timeline's laws."""
    series = [
        gain_steps(f"Graph.nodes[{index}].gain", node.gain) for index, node in enumerate(nodes)
    ]
    series += [
        gain_steps(f"Graph.wires[{index}].gain", wire.gain)
        for index, wire in enumerate(wire_items)
        if isinstance(wire, Wire)
    ]
    return [steps for steps in series if steps]


def _lane_wire_problems(
    nodes: Sequence[GraphNode], wires: Sequence[Wire], endpoint_problems: Sequence[str]
) -> list[str]:
    """Return one problem per gain lane on a control wire, or on a wire inside a feedback cycle,
    whose render runs a scalar gain."""
    lanes = [(index, wire) for index, wire in enumerate(wires) if isinstance(wire.gain, Lane)]
    problems = [
        f"Graph.wires[{index}]: the control wire {wire.from_name!r} to {wire.to_name!r} takes "
        "no gain lane; put the lane on an audio wire or on the node's `gain`"
        for index, wire in lanes
        if wire.kind == "control"
    ]
    if lanes and not endpoint_problems:
        by_name = {node.name: node for node in nodes}
        component_of = {
            name: position for position, names in enumerate(_sccs(by_name, wires)) for name in names
        }
        problems += [
            f"Graph.wires[{index}]: the wire {wire.from_name!r} to {wire.to_name!r} lies in a "
            "feedback cycle, so its gain must be a number"
            for index, wire in lanes
            if wire.kind == "audio" and component_of[wire.from_name] == component_of[wire.to_name]
        ]
    return problems


def _graph_extents(nodes: Sequence[GraphNode]) -> list[Extent]:
    """Return the extents of the source nodes' events and clips, located at
    `Graph.nodes[<index>]`."""
    extents = timed_extents(_graph_members(nodes))
    for prefix, clips in _clip_members(nodes):
        extents += clip_extents(prefix, clips)
    return extents


def _clip_members(nodes: Sequence[GraphNode]) -> list[tuple[str, tuple[Clip, ...]]]:
    return [
        (f"Graph.nodes[{index}]", node.clips)
        for index, node in enumerate(nodes)
        if isinstance(node, AudioNode)
    ]


def _graph_members(nodes: Sequence[GraphNode]) -> list[tuple[str, InstrumentNode]]:
    return [
        (f"Graph.nodes[{index}]", node)
        for index, node in enumerate(nodes)
        if isinstance(node, InstrumentNode)
    ]


def _endpoint_problems(wires: Sequence[Wire], nodes: Sequence[GraphNode]) -> list[str]:
    """Return one problem per wire end that names no node in the graph."""
    names = {node.name for node in nodes}
    return [
        f"Graph.wires[{index}]: names unknown node {name!r}"
        for index, wire in enumerate(wires)
        for name in (wire.from_name, wire.to_name)
        if name not in names
    ]


def _acceptance_problems(nodes: Sequence[GraphNode], wires: Sequence[Wire]) -> list[str]:
    """Return one problem per wire whose target does not accept its kind of input.

    A control wire is also rejected on its own: steering does nothing for a node that hears no
    audio, so a control wire's target must receive at least one audio wire.
    """
    kinds = {node.name: node.kind for node in nodes}
    problems: list[str] = []
    received: dict[tuple[str, str], int] = {}
    audio: dict[str, int] = {}
    for index, wire in enumerate(wires):
        node_kind = kinds.get(wire.to_name)
        if node_kind is None:
            continue  # The endpoint problem already names the unknown node.
        received[wire.to_name, wire.kind] = received.get((wire.to_name, wire.kind), 0) + 1
        if wire.kind == "audio":
            audio[wire.to_name] = audio.get(wire.to_name, 0) + 1
        limit = ACCEPTS_WIRES[node_kind].get(wire.kind, 0)
        if limit == 0:
            problems.append(
                f"Graph.wires[{index}]: node {wire.to_name!r} of kind {node_kind!r} accepts no "
                f"{wire.kind} wires"
            )
        elif limit is not None and received[wire.to_name, wire.kind] > limit:
            plural = "" if limit == 1 else "s"
            problems.append(
                f"Graph.wires[{index}]: node {wire.to_name!r} of kind {node_kind!r} accepts at "
                f"most {limit} {wire.kind} wire{plural}"
            )
    for index, wire in enumerate(wires):
        node_kind = kinds.get(wire.to_name)
        if node_kind is None or wire.kind != "control":
            continue
        limit = ACCEPTS_WIRES[node_kind].get("control", 0)
        if limit is not None and limit > 0 and audio.get(wire.to_name, 0) == 0:
            problems.append(
                f"Graph.wires[{index}]: node {wire.to_name!r} of kind {node_kind!r} takes a "
                "control wire only with an audio wire"
            )
    return problems


def _node_to_data(node: GraphNode) -> "NodeData":
    """Return a node as plain data: its name, fader, and the payload its kind carries."""
    data: NodeData = {"name": node.name, "kind": node.kind, "gain": gain_to_data(node.gain)}
    match node:
        case InstrumentNode():
            data["sound"] = node.sound
            data["notes"] = [note_to_data(note) for note in node.notes]
            if node.automation:
                data["automation"] = automation_to_data(node.automation)
            if not node.pitched:
                data["pitched"] = False
        case AudioNode():
            data["clips"] = [clip_to_data(clip) for clip in node.clips]
        case EffectNode():
            data["effect"] = node.effect
        case DelayNode():
            data["delay_samples"] = node.delay_samples
    return data


class NodeData(TypedDict):
    """A node's plain-data form, its kind payload present only for its own kind."""

    name: str
    kind: str
    gain: float | list[PointData]
    sound: NotRequired[str]
    notes: NotRequired[list[NoteData]]
    automation: NotRequired[dict[str, list[PointData]]]
    pitched: NotRequired[bool]
    clips: NotRequired[list[ClipData]]
    effect: NotRequired[str]
    delay_samples: NotRequired[int]


class WireData(TypedDict):
    """A wire's plain-data form: its endpoints, its kind, and its send gain."""

    from_name: str
    to_name: str
    kind: str
    gain: float | list[PointData]


class WindowData(TypedDict):
    start: float | str
    end: float | str


class GraphData(TypedDict):
    """A graph's plain-data form, the analysis record's song text for a graph song."""

    bpm: float
    mode: str
    nodes: list[NodeData]
    wires: list[WireData]
    regions: NotRequired[RegionsData]
    meter: NotRequired[MeterData]
    markers: NotRequired[dict[str, float | str]]
    window: NotRequired["WindowData"]
    preroll: NotRequired[float | str]


def _cycle_problems(nodes: Sequence[GraphNode], wires: Sequence[Wire], what: str) -> list[str]:
    """Return one problem naming the first cycle the wires close among the nodes, or none.

    `what` names the wire set in the message: all wires, or the instantaneous ones a feedback
    graph is admitted by, which drop every wire leaving a delay node.
    """
    outgoing: dict[str, list[str]] = {node.name: [] for node in nodes}
    for wire in wires:
        if wire.from_name in outgoing and wire.to_name in outgoing:
            outgoing[wire.from_name].append(wire.to_name)
    unseen, on_path, done = 0, 1, 2
    state: dict[str, int] = {node.name: unseen for node in nodes}
    path: list[str] = []
    trail: list[tuple[str, Iterator[str]]] = []
    for start, targets in outgoing.items():
        if state[start] != unseen:
            continue
        state[start] = on_path
        path.append(start)
        trail.append((start, iter(targets)))
        while trail:
            node, following = trail[-1]
            for target in following:
                if state[target] == unseen:
                    state[target] = on_path
                    path.append(target)
                    trail.append((target, iter(outgoing[target])))
                    break
                if state[target] == on_path:
                    cycle = [*path[path.index(target) :], target]
                    return [f"Graph: {what} form a cycle {' -> '.join(cycle)}"]
            else:
                state[node] = done
                path.pop()
                trail.pop()
    return []


def _delay_bound_problems(nodes: Sequence[GraphNode], wires: Sequence[Wire]) -> list[str]:
    """Return one problem per delay node on a cycle declaring less than one render block.

    B3: a cycle's granularity is one block, because the effects a loop runs through consume
    blocks, so an in-cycle delay holds at least `BUFFER_SIZE` samples and reads only previous
    blocks. A standalone delay is a straight-line node and may declare one sample.
    """
    by_name = {node.name: node for node in nodes}
    on_cycle = {name for names in _sccs(by_name, wires) if len(names) > 1 for name in names} | {
        wire.from_name for wire in wires if wire.from_name == wire.to_name
    }
    return [
        (
            f"Graph: delay node {node.name!r} sits on a cycle, so its delay_samples must be at "
            f"least the block size {BUFFER_SIZE}, got {node.delay_samples}"
        )
        for node in nodes
        if isinstance(node, DelayNode)
        and node.name in on_cycle
        and node.delay_samples < BUFFER_SIZE
    ]


def _sccs(by_name: Mapping[str, GraphNode], wires: Sequence[Wire]) -> tuple[tuple[str, ...], ...]:
    """Return the nodes' strongly connected components, each component's members by name.

    Tarjan's algorithm, iterative, walking each node's targets in name order, so the components
    come out the same for every equal graph.
    """
    outgoing: dict[str, list[str]] = {name: [] for name in by_name}
    for wire in wires:
        if wire.from_name in outgoing and wire.to_name in outgoing:
            outgoing[wire.from_name].append(wire.to_name)
    for targets in outgoing.values():
        targets.sort()
    index_of: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []
    counter = 0
    for root in by_name:
        if root in index_of:
            continue
        index_of[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        trail: list[tuple[str, Iterator[str]]] = [(root, iter(outgoing[root]))]
        while trail:
            node, following = trail[-1]
            for target in following:
                if target not in index_of:
                    index_of[target] = low[target] = counter
                    counter += 1
                    stack.append(target)
                    on_stack.add(target)
                    trail.append((target, iter(outgoing[target])))
                    break
                if target in on_stack:
                    low[node] = min(low[node], index_of[target])
            else:
                trail.pop()
                if trail:
                    parent = trail[-1][0]
                    low[parent] = min(low[parent], low[node])
                if low[node] == index_of[node]:
                    component: list[str] = []
                    while True:
                        member = stack.pop()
                        on_stack.discard(member)
                        component.append(member)
                        if member == node:
                            break
                    components.append(sorted(component))
    return tuple(tuple(names) for names in components)


def instantaneous_order(
    names: Sequence[str], delayed: Sequence[str], edges: Sequence[tuple[str, str]]
) -> tuple[str, ...]:
    """Return the names so each follows the nodes its instantaneous wires come from, ties by name.

    The instantaneous dependency graph drops every edge leaving a `delayed` name, because a
    delay's output feeds the future: within a render block nothing waits for it, and a wire out of
    a delay member reads the previous block's output. The graph constructor admits a feedback graph
    only when its instantaneous graph is acyclic, so every name always lands in the order.
    """
    breaks = set(delayed)
    incoming: dict[str, int] = dict.fromkeys(names, 0)
    outgoing: dict[str, list[str]] = {name: [] for name in names}
    for source, target in edges:
        if source in breaks or source not in outgoing or target not in incoming:
            continue
        outgoing[source].append(target)
        incoming[target] += 1
    ready = [name for name, count in incoming.items() if count == 0]
    heapq.heapify(ready)
    ordered: list[str] = []
    while ready:
        name = heapq.heappop(ready)
        ordered.append(name)
        for target in outgoing[name]:
            incoming[target] -= 1
            if incoming[target] == 0:
                heapq.heappush(ready, target)
    if len(ordered) < len(names):
        held = sorted(set(names) - set(ordered))
        raise GraphError(
            [
                (
                    f"Graph: instantaneous wires form a cycle {' -> '.join(held)}: every loop "
                    "must pass a delay node"
                )
            ]
        )
    return tuple(ordered)
