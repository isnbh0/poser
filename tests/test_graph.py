"""Tests for the signal graph and its laws. No plugins, files, or rendering."""

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from itertools import combinations, permutations
from typing import cast

import pytest
import yaml
from helpers import SURGE_DIR, tracks_of
from lanes import Change, lanes

import poser
from poser.core.automation import Lane, Point
from poser.core.graph import (
    ACCEPTS_WIRES,
    BUFFER_SIZE,
    DelayNode,
    EffectNode,
    Graph,
    GraphError,
    GraphNode,
    InstrumentNode,
    Wire,
    instantaneous_order,
)
from poser.core.meter import NO_METER, Meter, MeterSpan
from poser.core.regions import Region, Regions
from poser.core.rules import ExpressionPoint
from poser.core.song import Note, Song, Track, parse_song
from poser.core.timeline import Beats, Markers


def construct[T](cls: type[T], **values: object) -> T:
    """Call a graph class with values of any type, as a script without a type checker may."""
    return cast("Callable[..., T]", cls)(**values)


NOTE: tuple[Note, ...] = (Note(0, 60, 1, 100),)


def make_node(**changes: object) -> InstrumentNode:
    """A track node like every song track compiles to, with the changes applied."""
    values: dict[str, object] = {
        "name": "lead",
        "gain": 0.0,
        "sound": "serum",
        "notes": NOTE,
        "automation": {},
    }
    return construct(InstrumentNode, **(values | changes))


def named_nodes(*names: str) -> tuple[GraphNode, ...]:
    return tuple(make_node(name=name) for name in names)


def effect_nodes(*names: str) -> tuple[GraphNode, ...]:
    """Effect nodes, which accept audio wires, for the wiring fixtures."""
    return tuple(EffectNode(name, effect="drive") for name in names)


def delay_node(name: str, delay_samples: int) -> DelayNode:
    """A delay node, whose one payload is the sample count its line delays by."""
    return DelayNode(name, delay_samples=delay_samples)


def make_graph(**changes: object) -> Graph:
    values: dict[str, object] = {"bpm": 120, "nodes": named_nodes("lead")}
    return construct(Graph, **(values | changes))


# The enumeration: every directed graph on three labeled nodes with exactly three wires, over all
# nine possible wires — the self-edges included, because a self-edge is a cycle of length one.


NAMES = ("a", "b", "c")
EDGES: tuple[tuple[str, str], ...] = tuple((x, y) for x in NAMES for y in NAMES)
THREE_WIRE_SETS = tuple(combinations(EDGES, 3))


def edge_id(edges: tuple[tuple[str, str], ...]) -> str:
    return ",".join(f"{x}>{y}" for x, y in edges)


def cycles_in(edges: Sequence[tuple[str, str]]) -> list[tuple[str, ...]]:
    """Return every closed walk of length three or less, found without the graph's own search."""
    present = set(edges)

    def walk(*steps: tuple[str, str]) -> tuple[str, ...]:
        return (steps[0][0], *(target for _, target in steps))

    return [
        *[(x, y) for x, y in EDGES if x == y and (x, y) in present],
        *[(x, y, x) for x, y in EDGES if x < y and (x, y) in present and (y, x) in present],
        *[
            walk(*triangle)
            for triangle in (
                (("a", "b"), ("b", "c"), ("c", "a")),
                (("a", "c"), ("c", "b"), ("b", "a")),
            )
            if all(step in present for step in triangle)
        ],
    ]


def normalized(cycle: tuple[str, ...]) -> tuple[str, ...]:
    """Rotate a closed walk to begin at its smallest name, so equal cycles compare equal."""
    stops = cycle[:-1]
    return min((*stops[turn:], *stops[:turn], stops[turn]) for turn in range(len(stops)))


CYCLE_MESSAGE = re.compile(r"^Graph: wires form a cycle (.+)$")


def cycle_in(problem: str) -> tuple[str, ...] | None:
    """Return the node names the problem's cycle walks through, or None when it names no cycle."""
    if match := CYCLE_MESSAGE.match(problem):
        return tuple(match.group(1).split(" -> "))
    return None


def table_accepts(wire: Wire, wires: tuple[Wire, ...], nodes: tuple[GraphNode, ...]) -> bool:
    """Whether the acceptance table lets the wire into its target."""
    kinds = {node.name: node.kind for node in nodes}
    limit = ACCEPTS_WIRES[kinds[wire.to_name]].get(wire.kind, 0)
    if limit is None:
        return True
    incoming = sum(
        1 for other in wires if other.to_name == wire.to_name and other.kind == wire.kind
    )
    return incoming <= limit


def test_the_three_wire_enumeration_is_complete() -> None:
    assert len(EDGES) == len(NAMES) ** 2  # All nine wires, self-edges included.
    assert len(THREE_WIRE_SETS) == math.comb(len(EDGES), 3)  # 84 sets, built by combination.
    acyclic = [edges for edges in THREE_WIRE_SETS if not cycles_in(edges)]
    # An acyclic set of three wires is exactly the forward wires of one total order of the nodes.
    forward = sorted(tuple(sorted(combinations(order, 2))) for order in permutations(NAMES))
    assert sorted(acyclic) == forward
    assert len(acyclic) == len(list(permutations(NAMES)))


@pytest.mark.parametrize(
    "edges", THREE_WIRE_SETS, ids=[edge_id(edges) for edges in THREE_WIRE_SETS]
)
def test_three_wire_sets_obey_the_laws(edges: tuple[tuple[str, str], ...]) -> None:
    nodes = effect_nodes(*NAMES)
    wires = tuple(Wire(x, y, "audio") for x, y in edges)
    closed = cycles_in(edges)
    accepted = all(table_accepts(wire, wires, nodes) for wire in wires)
    rejected = [wire for wire in wires if not table_accepts(wire, wires, nodes)]

    if accepted and not closed:
        assert Graph(120, nodes, wires).wires == wires
        return

    with pytest.raises(GraphError) as raised:
        Graph(120, nodes, wires)
    problems = raised.value.problems

    # Acceptance is diagnosed first, per rejected wire and in wire order; the cycle comes second.
    rejections = [problem for problem in problems if problem.startswith("Graph.wires[")]
    assert rejections == problems[: len(rejected)]
    assert len(rejections) == len(rejected)
    for problem, wire in zip(rejections, rejected, strict=True):
        assert wire.to_name in problem
        assert wire.kind in problem

    reported = [walk for problem in problems if (walk := cycle_in(problem)) is not None]
    assert len(reported) == (1 if closed else 0)
    assert len(problems) == len(rejected) + len(reported)
    expect = {normalized(cycle) for cycle in closed}
    assert all(normalized(walk) in expect for walk in reported)


def test_cycle_message_names_the_cycle() -> None:
    nodes = effect_nodes(*NAMES)
    wires = (Wire("a", "b", "audio"), Wire("b", "c", "audio"), Wire("c", "a", "audio"))
    with pytest.raises(GraphError) as raised:
        Graph(120, nodes, wires)
    walks = [walk for problem in raised.value.problems if (walk := cycle_in(problem))]
    assert len(walks) == 1
    assert set(walks[0]) == set(NAMES)  # All three names.
    assert walks[0][0] == walks[0][-1]  # The names close on the node they started at.


def test_self_edge_is_a_cycle_of_length_one() -> None:
    nodes = effect_nodes("a")
    with pytest.raises(GraphError) as raised:
        Graph(120, nodes, (Wire("a", "a", "audio"),))
    walks = [walk for problem in raised.value.problems if (walk := cycle_in(problem))]
    assert walks == [("a", "a")]


# Edge kinds and acceptance (L3): audio and control are distinct wires.


def test_wire_kinds_are_distinct() -> None:
    audio = Wire("a", "b", "audio")
    control = Wire("a", "b", "control")
    assert audio != control
    assert audio.kind == "audio"
    assert control.kind == "control"


def test_a_track_node_rejects_every_incoming_wire() -> None:
    for kind in ("audio", "control"):
        with pytest.raises(GraphError) as raised:
            Graph(120, named_nodes("lead", "wet"), (Wire("wet", "lead", kind),))
        assert raised.value.problems == [
            f"Graph.wires[0]: node 'lead' of kind 'instrument_track' accepts no {kind} wires"
        ]


def test_an_effect_node_accepts_many_audio_wires_and_one_control_wire() -> None:
    """C11 and C13: a bus's many sends, and the one control wire a sidechain recipe steers by."""
    nodes = (make_node(name="lead"), make_node(name="kick"), *effect_nodes("bus"))
    one = Graph(120, nodes, (Wire("lead", "bus", "audio"),))
    assert [wire.to_name for wire in one.wires] == ["bus"]
    two = Graph(120, nodes, (Wire("lead", "bus", "audio"), Wire("kick", "bus", "audio")))
    assert len(two.wires) == 2
    ducked = Graph(120, nodes, (Wire("lead", "bus", "audio"), Wire("kick", "bus", "control")))
    assert [wire.kind for wire in ducked.wires] == ["audio", "control"]


def test_a_second_control_wire_is_one_problem_naming_the_limit() -> None:
    nodes = (make_node(name="lead"), make_node(name="kick"), *effect_nodes("duck"))
    wires = (
        Wire("lead", "duck", "audio"),
        Wire("kick", "duck", "audio"),
        Wire("kick", "duck", "control"),
        Wire("lead", "duck", "control"),
    )

    with pytest.raises(GraphError) as raised:
        Graph(120, nodes, wires)

    assert raised.value.problems == [
        "Graph.wires[3]: node 'duck' of kind 'effect' accepts at most 1 control wire"
    ]


def test_a_control_wire_alone_on_an_effect_node_is_rejected() -> None:
    """Steering does nothing for a node that hears no audio, so a control wire needs company."""
    nodes = (make_node(name="kick"), *effect_nodes("duck"))

    with pytest.raises(GraphError) as raised:
        Graph(120, nodes, (Wire("kick", "duck", "control"),))

    assert raised.value.problems == [
        "Graph.wires[0]: node 'duck' of kind 'effect' takes a control wire only with an audio wire"
    ]


def test_a_zero_input_effect_node_is_accepted() -> None:
    """An effect with no wires renders from silence (C2's uniform audio law), so it constructs."""
    graph = Graph(120, effect_nodes("lead"))
    assert [node.name for node in graph.nodes] == ["lead"]
    wired = Graph(120, effect_nodes("lead", "wet"), (Wire("wet", "lead", "audio"),))
    assert [node.name for node in wired.topological()] == ["wet", "lead"]


@pytest.mark.parametrize(
    "wire", [Wire("ghost", "a", "audio"), Wire("a", "ghost", "audio")], ids=["source", "target"]
)
def test_wire_to_an_unknown_node_names_it(wire: Wire) -> None:
    nodes = (make_node(name="a"),)
    with pytest.raises(GraphError) as raised:
        Graph(120, nodes, (wire,))
    assert "Graph.wires[0]: names unknown node 'ghost'" in raised.value.problems


def test_control_wire_takes_no_gain() -> None:
    with pytest.raises(GraphError) as raised:
        Wire("a", "b", "control", gain=-3)
    assert raised.value.problems == ["Wire.gain: a control wire takes no gain, got -3"]
    assert Wire("a", "b", "audio", gain=-3).gain == -3.0


DUCK = Lane((Point("catch", 0.0, "linear"), Point("catch + 1", -12.0)))
CATCH = Markers({"catch": 1})


def test_a_gain_lane_on_a_control_wire_is_refused_naming_the_wire() -> None:
    nodes = (make_node(name="lead"), make_node(name="kick"), *effect_nodes("bus"))
    wires = (Wire("lead", "bus", "audio"), Wire("kick", "bus", "control", gain=DUCK))
    with pytest.raises(GraphError) as raised:
        Graph(120, nodes, wires, markers=CATCH)
    assert any(
        problem.startswith("Graph.wires[1]: the control wire 'kick' to 'bus' takes no gain lane;")
        for problem in raised.value.problems
    )


def test_a_gain_lane_on_a_wire_in_a_feedback_cycle_is_refused_naming_the_wire() -> None:
    nodes = (
        make_node(name="track"),
        EffectNode("loop", effect="sum"),
        delay_node("late", BUFFER_SIZE),
        EffectNode("loop.drive", effect="drive"),
    )

    def build(feed: Wire) -> Graph:
        wires = (
            Wire("track", "loop", "audio", gain=DUCK),
            Wire("loop", "late", "audio"),
            Wire("late", "loop.drive", "audio"),
            feed,
        )
        return Graph(120, nodes, wires, "feedback", markers=CATCH)

    assert build(Wire("loop.drive", "loop", "audio")).wires[0].gain == DUCK
    with pytest.raises(GraphError) as raised:
        build(Wire("loop.drive", "loop", "audio", gain=DUCK))
    problem = (
        "Graph.wires[3]: the wire 'loop.drive' to 'loop' lies in a feedback cycle, "
        "so its gain must be a number"
    )
    assert raised.value.problems == [problem]


def test_off_is_a_wire_gain_point() -> None:
    nodes = (make_node(name="lead"), *effect_nodes("bus"))
    lane = Lane((Point(0, "off"),))
    graph = Graph(120, nodes, (Wire("lead", "bus", "audio", gain=lane),))
    assert graph.wires[0].gain == lane


# The record (C17): to_data writes the graph as plain data, equal graphs alike.


def test_to_data_writes_the_record_of_a_wired_graph() -> None:
    wired = Graph(
        120,
        (make_node(name="lead", gain=-3), effect_nodes("drive")[0]),
        (Wire("lead", "drive", "audio", gain=-6),),
    )

    assert wired.to_data() == {
        "bpm": 120,
        "mode": "acyclic",
        "nodes": [
            {
                "name": "lead",
                "kind": "instrument_track",
                "gain": -3,
                "sound": "serum",
                "notes": [{"at": 0, "pitch": 60, "length": 1, "velocity": 100}],
            },
            {"name": "drive", "kind": "effect", "gain": 0, "effect": "drive"},
        ],
        "wires": [{"from_name": "lead", "to_name": "drive", "kind": "audio", "gain": -6}],
    }


def test_to_data_separates_graphs_that_differ_and_joins_equal_ones() -> None:
    wired = Graph(
        120,
        (make_node(name="lead"), effect_nodes("drive")[0]),
        (Wire("lead", "drive", "audio"),),
    )
    record = wired.to_data()

    # A changed send gain changes the record, as does a changed mode; equal graphs do not differ.
    assert Graph(120, wired.nodes, (Wire("lead", "drive", "audio", gain=-12),)).to_data() != (
        record
    )
    assert Graph(120, wired.nodes, wired.wires, "feedback").to_data() != record
    assert Graph(120, wired.nodes, wired.wires).to_data() == record
    assert (
        Graph(120, wired.nodes, wired.wires).to_data()
        == Graph(120, wired.nodes, wired.wires).to_data()
    )


@pytest.mark.parametrize(
    ("build", "location"),
    [
        (lambda: make_node(gain=13), "Node.gain:"),
        (lambda: make_node(gain="loud"), "Node.gain:"),
        (lambda: make_node(sound=None), "Node.sound:"),
        (lambda: make_node(sound="bad name"), "Node.sound:"),
        (lambda: make_node(notes=()), "Node.notes:"),
        (lambda: make_node(notes=("note",)), "Node.notes[0]:"),
        (lambda: make_node(automation=None), "Node.automation:"),
        (lambda: make_node(automation={"pan": [Point(0, 1)]}), "Node.automation.pan:"),
        (
            lambda: make_node(automation={"cc:1": [Point(0, 128)]}),
            "Node.automation.cc:1[0].value:",
        ),
        (lambda: construct(EffectNode, name="wet", effect=""), "Node.effect:"),
        (lambda: construct(EffectNode, name="wet", effect=None), "Node.effect:"),
        (lambda: construct(EffectNode, name="wet", effect="drive", gain=13), "Node.gain:"),
        (lambda: construct(DelayNode, name="late", delay_samples=0), "Node.delay_samples:"),
        (lambda: construct(DelayNode, name="late", delay_samples=-5), "Node.delay_samples:"),
        (
            lambda: construct(DelayNode, name="late", delay_samples=1.5),
            "Node.delay_samples:",
        ),
        (lambda: construct(DelayNode, name="a b", delay_samples=5), "Node.name:"),
        (lambda: Wire("a b", "b", "audio"), "Wire.from_name:"),
        (lambda: Wire("a", "b/c", "audio"), "Wire.to_name:"),
        (lambda: construct(Wire, from_name="a", to_name="b", kind="midi"), "Wire.kind:"),
        (lambda: Wire("a", "b", "audio", gain=13), "Wire.gain:"),
        (lambda: make_graph(bpm=0), "Graph.bpm:"),
        (lambda: make_graph(bpm="fast"), "Graph.bpm:"),
        (lambda: make_graph(bpm=True), "Graph.bpm:"),
        (lambda: make_graph(nodes=()), "Graph.nodes:"),
        (lambda: make_graph(nodes=("lead",)), "Graph.nodes[0]:"),
        (lambda: make_graph(wires=("wire",)), "Graph.wires[0]:"),
        (lambda: make_graph(mode="looped"), "Graph.mode:"),
    ],
)
def test_invalid_graph_object_raises_with_its_location(
    build: Callable[[], object], location: str
) -> None:
    with pytest.raises(GraphError) as error:
        build()

    assert len(error.value.problems) == 1, error.value.problems
    assert error.value.problems[0].startswith(location), error.value.problems


def test_effect_and_delay_nodes_carry_their_field() -> None:
    assert EffectNode("wet", effect="plate").effect == "plate"
    assert DelayNode("late", delay_samples=240).delay_samples == 240


# Node identity (L-names): names become file names.


def test_node_names_differing_only_in_case_are_one_problem() -> None:
    with pytest.raises(GraphError) as raised:
        Graph(120, (make_node(name="lead"), make_node(name="Lead")))
    assert raised.value.problems == ["Graph.nodes: duplicate node name 'Lead'"]


@pytest.mark.parametrize("name", ["a/b", "a[b]", "", "a b", "../escape", "line\n"])
def test_node_name_must_be_safe_as_a_file_name(name: str) -> None:
    # Names become file names, and `[mix]` is reserved for the mix's image.
    with pytest.raises(GraphError) as raised:
        make_node(name=name)
    assert raised.value.problems == [
        f"Node.name: must contain only letters, digits, '_', '-', and '.', got {name!r}"
    ]


def test_a_chain_instance_name_is_a_legal_node_name() -> None:
    assert EffectNode("lead.drive", effect="drive").name == "lead.drive"
    assert EffectNode("lead.drive.2", effect="drive").name == "lead.drive.2"
    assert Wire("lead", "lead.drive", "audio").to_name == "lead.drive"
    with pytest.raises(GraphError) as raised:
        make_node(name="lead..drive")
    assert raised.value.problems == [
        "Node.name: must contain only letters, digits, '_', '-', and '.', got 'lead..drive'"
    ]


# The timeline (L-timeline): node beats obey the song-length rule.


def test_graph_past_the_song_limit_is_refused_with_the_song_rule() -> None:
    node = make_node(name="lead", notes=(Note(3600, 60, 1, 100),))
    with pytest.raises(GraphError) as raised:
        Graph(60, (node,))
    (problem,) = raised.value.problems
    assert problem.startswith(
        "Graph: must render within 3600 seconds, but its render span is 3603.000 seconds"
    )


def test_graph_ending_at_the_song_limit_builds() -> None:
    node = make_node(name="lead", notes=(Note(3597, 60, 1, 100),))
    assert Graph(60, (node,)).bpm == 60


def test_graph_expression_placement_errors_name_the_node_note() -> None:
    bends = {
        "bend": [ExpressionPoint(0, 0), ExpressionPoint(1, 1), ExpressionPoint(0.5, 2)],
        "pressure": [ExpressionPoint(0, 0, "linear")],
    }
    node = make_node(name="lead", notes=(Note(0, 60, 1, 100, expressions=bends),))
    with pytest.raises(GraphError) as raised:
        Graph(120, (node,))
    note = "Graph.nodes[0].notes[0].expressions"
    late = f"{note}.bend[1].at: must fall before the end of the note at beat 0, got 1; "
    assert raised.value.problems == [
        late + "a point that rounds onto the note's end sample is too late",
        f"{note}.bend[2].at: must be after the previous point at 1, got 0.5",
        f"{note}.pressure[0].shape: linear needs a later point to ramp to",
    ]


# Compilation (RC7): the scaffold demo and a two-track song compile to isolated nodes.


def scaffold_demo() -> Song:
    """The demo song the scaffold ships, as a song value."""
    data = yaml.safe_load((SURGE_DIR / "demo.yaml").read_text(encoding="utf-8"))
    return parse_song(data)


def two_track_song() -> Song:
    note = Note(0, 60, 1, 100)
    return Song(
        120,
        (
            Track("lead", "serum", (note,), gain=-6, automation=lanes(Change(0, 1, 40))),
            Track("bass", "surge", (Note(2, 45, 2, 90),), gain=2.5),
        ),
    )


@pytest.mark.parametrize(
    "song", [scaffold_demo(), two_track_song()], ids=["scaffold demo", "two tracks"]
)
def test_song_graph_is_one_isolated_node_per_track(song: Song) -> None:
    graph = song.graph()
    assert graph.bpm == song.bpm
    assert graph.wires == ()
    assert graph.mode == "acyclic"
    assert graph.timeline.seconds(Beats(1)) == pytest.approx(60 / song.bpm)
    assert [node.name for node in graph.nodes] == [track.name for track in song.tracks]
    for node, track in zip(graph.nodes, tracks_of(song), strict=True):
        assert isinstance(node, InstrumentNode)
        assert node.gain == track.gain
        assert node.sound == track.sound
        assert node.notes == track.notes
        assert node.automation == track.automation


# The feedback regime (C19, C20, B3): a declared mode whose cycles pass a delay.

INSTANT_CYCLE_MESSAGE = re.compile(r"^Graph: instantaneous wires form a cycle (.+)$")


def instant_cycle_in(problem: str) -> tuple[str, ...] | None:
    """Return the names an instantaneous-cycle problem walks through, or None."""
    if match := INSTANT_CYCLE_MESSAGE.match(problem):
        return tuple(match.group(1).split(" -> "))
    return None


def loop_wires(*steps: tuple[str, str]) -> tuple[Wire, ...]:
    return tuple(Wire(source, target, "audio") for source, target in steps)


def test_a_feedback_loop_through_a_delay_is_admitted() -> None:
    """RC5's shape: track -> sum, sum -> delay -> drive -> sum. The track feeds the loop; the
    loop's instantaneous graph is the straight line drive -> sum -> delay."""
    nodes = (
        make_node(name="track"),
        EffectNode("loop", effect="sum"),
        delay_node("late", BUFFER_SIZE),
        EffectNode("loop.drive", effect="drive"),
    )
    wires = loop_wires(
        ("track", "loop"),
        ("loop", "late"),
        ("late", "loop.drive"),
        ("loop.drive", "loop"),
    )
    graph = Graph(120, nodes, wires, "feedback")

    assert graph.mode == "feedback"
    assert [[node.name for node in group] for group in graph.groups()] == [
        ["track"],
        ["late", "loop", "loop.drive"],
    ]


def test_an_scc_alone_never_admits_the_audit_counterexample() -> None:
    """C20's counterexample: a<->b beside a<->delay is one SCC, but the instantaneous graph still
    holds the delay-free cycle a -> b -> a, so the graph is refused, naming a and b."""
    nodes = (*effect_nodes("a", "b"), delay_node("d", BUFFER_SIZE))
    wires = loop_wires(("a", "b"), ("b", "a"), ("a", "d"), ("d", "a"))

    with pytest.raises(GraphError) as raised:
        Graph(120, nodes, wires, "feedback")

    walks = [walk for problem in raised.value.problems if (walk := instant_cycle_in(problem))]
    assert len(walks) == 1
    assert set(walks[0]) == {"a", "b"}  # The instantaneous cycle, not the delay's SCC.
    assert walks[0][0] == walks[0][-1]


def test_a_delay_self_loop_is_a_cycle_through_a_delay() -> None:
    """The self-loop leaves the delay, so the instantaneous graph drops it and the loop stands."""
    nodes = (delay_node("late", BUFFER_SIZE),)
    graph = Graph(120, nodes, loop_wires(("late", "late")), "feedback")

    assert [[node.name for node in group] for group in graph.groups()] == [["late"]]


def test_an_instantaneous_cycle_naming_no_delay_still_names_its_members() -> None:
    nodes = (*effect_nodes("a", "b"), delay_node("d", BUFFER_SIZE))
    wires = loop_wires(("a", "b"), ("b", "a"), ("a", "d"))

    with pytest.raises(GraphError) as raised:
        Graph(120, nodes, wires, "feedback")

    assert raised.value.problems == ["Graph: instantaneous wires form a cycle a -> b -> a"]


# The instantaneous enumeration: the same 84 three-wire sets, one node now a delay, admitted by
# the instantaneous graph alone — every wire leaving the delay dropped before the cycle check.


FEEDBACK_NODES = ("a", "b", "c")


def feedback_nodes() -> tuple[GraphNode, ...]:
    """One delay and two effects, so every wire set meets both kinds."""
    return (delay_node("a", BUFFER_SIZE), *effect_nodes("b", "c"))


@pytest.mark.parametrize(
    "edges", THREE_WIRE_SETS, ids=[edge_id(edges) for edges in THREE_WIRE_SETS]
)
def test_three_wire_sets_obey_the_instantaneous_law(edges: tuple[tuple[str, str], ...]) -> None:
    nodes = feedback_nodes()
    wires = tuple(Wire(x, y, "audio") for x, y in edges)
    # The instantaneous dependency graph: every wire leaving the delay node dropped.
    instant = [(x, y) for x, y in edges if x != "a"]
    closed = cycles_in(instant)

    if not closed:
        assert Graph(120, nodes, wires, "feedback").wires == wires
        return

    with pytest.raises(GraphError) as raised:
        Graph(120, nodes, wires, "feedback")
    problems = raised.value.problems

    reported = [walk for problem in problems if (walk := instant_cycle_in(problem)) is not None]
    assert len(reported) == 1
    expect = {normalized(cycle) for cycle in closed}
    assert normalized(reported[0]) in expect
    assert len(problems) == 1


def test_the_instantaneous_law_admits_more_than_the_acyclic_one() -> None:
    """Dropping the delay's wires admits sets the acyclic regime refuses: every set whose only
    cycles pass through the delay."""
    admitted = sum(
        not cycles_in([(x, y) for x, y in edges if x != "a"]) for edges in THREE_WIRE_SETS
    )

    assert 6 < admitted <= len(THREE_WIRE_SETS)


# B3: a delay on a cycle holds at least one block; a standalone delay holds at least one sample.


def test_an_in_cycle_delay_under_one_block_is_refused_naming_the_bound() -> None:
    nodes = (make_node(name="track"), EffectNode("loop", effect="sum"))
    wires = loop_wires(("track", "loop"), ("loop", "late"), ("late", "loop"))

    with pytest.raises(GraphError) as raised:
        Graph(120, (*nodes, delay_node("late", BUFFER_SIZE - 1)), wires, "feedback")

    assert raised.value.problems == [
        (
            "Graph: delay node 'late' sits on a cycle, so its delay_samples must be at least the "
            f"block size {BUFFER_SIZE}, got {BUFFER_SIZE - 1}"
        )
    ]


def test_an_in_cycle_delay_of_one_block_is_accepted() -> None:
    nodes = (
        make_node(name="track"),
        EffectNode("loop", effect="sum"),
        delay_node("late", BUFFER_SIZE),
    )
    wires = loop_wires(("track", "loop"), ("loop", "late"), ("late", "loop"))
    graph = Graph(120, nodes, wires, "feedback")

    assert graph.nodes[2] == DelayNode("late", BUFFER_SIZE)


def test_a_standalone_delay_may_declare_one_sample() -> None:
    nodes = (make_node(name="track"), delay_node("late", 1))
    graph = Graph(120, nodes, loop_wires(("track", "late")))

    assert graph.mode == "acyclic"
    assert graph.nodes[1] == DelayNode("late", 1)


def test_a_delay_node_takes_audio_wires_and_no_control_wire() -> None:
    nodes = (make_node(name="track"), delay_node("late", BUFFER_SIZE))
    wired = Graph(120, nodes, loop_wires(("track", "late")))

    assert ACCEPTS_WIRES["delay"] == {"audio": None, "control": 0}
    assert wired.wires[0].to_name == "late"
    with pytest.raises(GraphError) as raised:
        Graph(120, nodes, (Wire("track", "late", "control"),))
    assert raised.value.problems == [
        "Graph.wires[0]: node 'late' of kind 'delay' accepts no control wires"
    ]


# Mode isolation (C19): the same value flips acceptance with the mode; acyclic messages hold.


def loopish_nodes() -> tuple[GraphNode, ...]:
    return (
        make_node(name="track"),
        EffectNode("loop", effect="sum"),
        delay_node("late", BUFFER_SIZE),
    )


def loopish_wires() -> tuple[Wire, ...]:
    return loop_wires(("track", "loop"), ("loop", "late"), ("late", "loop"))


def test_flipping_the_mode_flips_the_acceptance_of_one_graph_value() -> None:
    assert Graph(120, loopish_nodes(), loopish_wires(), "feedback").mode == "feedback"
    with pytest.raises(GraphError) as raised:
        Graph(120, loopish_nodes(), loopish_wires())

    walks = [walk for problem in raised.value.problems if (walk := cycle_in(problem))]
    assert walks == [("loop", "late", "loop")]


def test_acyclic_rejection_messages_are_unchanged_by_the_new_mode() -> None:
    nodes = effect_nodes(*NAMES)
    wires = loop_wires(("a", "b"), ("b", "a"))
    with pytest.raises(GraphError) as raised:
        Graph(120, nodes, wires)
    assert raised.value.problems == ["Graph: wires form a cycle a -> b -> a"]
    with pytest.raises(GraphError) as raised:
        Graph(120, nodes, wires, "feedback")
    assert raised.value.problems == ["Graph: instantaneous wires form a cycle a -> b -> a"]


# Cycle groups (C-cycles): the components scheduling renders by and digests name.


def test_groups_order_acyclic_graphs_like_topological_order() -> None:
    nodes = (*effect_nodes("a", "b", "c"), make_node(name="lead"))
    wires = loop_wires(("c", "a"))
    graph = Graph(120, nodes, wires)

    assert [node.name for group in graph.groups() for node in group] == [
        node.name for node in graph.topological()
    ]


def test_groups_hold_cycle_members_together_upstream_first() -> None:
    nodes = (
        make_node(name="lead"),
        *effect_nodes("bus"),
        delay_node("late", BUFFER_SIZE),
        *effect_nodes("bus.drive"),
    )
    wires = loop_wires(
        ("lead", "bus"),
        ("bus", "late"),
        ("late", "bus.drive"),
        ("bus.drive", "bus"),
        ("bus", "out"),
    )[:-1]
    nodes = (*nodes, *effect_nodes("out"))
    wires = (*wires, Wire("bus", "out", "audio"))
    graph = Graph(120, nodes, wires, "feedback")

    groups = [tuple(node.name for node in group) for group in graph.groups()]
    assert groups == [("lead",), ("bus", "bus.drive", "late"), ("out",)]


def test_instantaneous_order_is_deterministic_and_ties_break_by_name() -> None:
    edges = [("sum", "late"), ("drive", "sum")]
    first = instantaneous_order(["late", "sum", "drive"], ["late"], edges)
    second = instantaneous_order(["drive", "sum", "late"], ["late"], edges)

    assert first == second == ("drive", "sum", "late")
    with pytest.raises(GraphError, match="instantaneous wires form a cycle"):
        instantaneous_order(["a", "b"], [], [("a", "b"), ("b", "a")])


# Regions: a graph holds the author's regions and writes them only when there are any.


def test_a_graph_accepts_regions_and_rejects_anything_else() -> None:
    regions = Regions({"parts": [Region(0, 4, "intro")]})
    assert Graph(120, (make_node(),), regions=regions).regions == regions
    assert Graph(120, (make_node(),)).regions == Regions()
    with pytest.raises(GraphError, match=r"Graph\.regions: must be Regions"):
        Graph(120, (make_node(),), regions={"parts": []})  # ty: ignore[invalid-argument-type]


def test_to_data_writes_regions_only_when_there_are_any() -> None:
    plain = Graph(120, (make_node(),))
    marked = Graph(120, (make_node(),), regions=Regions({"parts": [Region(0, 4.5, "intro")]}))

    assert "regions" not in plain.to_data()
    assert plain.to_data() == Graph(120, (make_node(),), regions=Regions()).to_data()
    assert list(marked.to_data()) == ["bpm", "mode", "nodes", "wires", "regions"]
    assert marked.to_data()["regions"] == {"parts": [{"start": 0, "end": 4.5, "text": "intro"}]}
    assert {k: v for k, v in marked.to_data().items() if k != "regions"} == plain.to_data()


# Typed nodes: one type per kind, so no node carries another kind's payload.


def test_a_graph_of_each_node_type_keeps_its_plain_data() -> None:
    """The record text the single all-optional node gave, recorded before the types split."""
    graph = Graph(
        120,
        (
            InstrumentNode(
                "lead",
                sound="synth",
                notes=(Note(0, 60.5, 1, 100),),
                automation={"cc:1": [Point(0, 64)]},
                gain=-3,
            ),
            InstrumentNode("kit", sound="kit", notes=(Note(0, 36, 1, 90),), pitched=False),
            EffectNode("wet", effect="reverb", gain=-6.0),
            DelayNode("late", delay_samples=240),
        ),
        (
            Wire("lead", "wet", "audio", -3),
            Wire("kit", "wet", "audio"),
            Wire("wet", "late", "audio"),
        ),
    )

    assert graph.to_data() == {
        "bpm": 120,
        "mode": "acyclic",
        "nodes": [
            {
                "name": "lead",
                "kind": "instrument_track",
                "gain": -3,
                "sound": "synth",
                "notes": [{"at": 0, "pitch": 60.5, "length": 1, "velocity": 100}],
                "automation": {"cc:1": [{"at": 0, "value": 64}]},
            },
            {
                "name": "kit",
                "kind": "instrument_track",
                "gain": 0,
                "sound": "kit",
                "notes": [{"at": 0, "pitch": 36, "length": 1, "velocity": 90}],
                "pitched": False,
            },
            {"name": "wet", "kind": "effect", "gain": -6, "effect": "reverb"},
            {"name": "late", "kind": "delay", "gain": 0, "delay_samples": 240},
        ],
        "wires": [
            {"from_name": "lead", "to_name": "wet", "kind": "audio", "gain": -3},
            {"from_name": "kit", "to_name": "wet", "kind": "audio", "gain": 0},
            {"from_name": "wet", "to_name": "late", "kind": "audio", "gain": 0},
        ],
    }


def test_a_node_type_takes_no_other_kinds_payload() -> None:
    with pytest.raises(TypeError):
        construct(EffectNode, name="wet", effect="reverb", sound="surge", notes=NOTE)
    with pytest.raises(TypeError):
        construct(DelayNode, name="late", delay_samples=5, effect="reverb")
    with pytest.raises(TypeError):
        construct(InstrumentNode, name="lead", sound="serum", notes=NOTE, delay_samples=5)
    assert (InstrumentNode.kind, EffectNode.kind, DelayNode.kind) == (
        "instrument_track",
        "effect",
        "delay",
    )


def test_a_graph_refuses_what_is_not_a_graph_node() -> None:
    with pytest.raises(GraphError) as raised:
        make_graph(nodes=(make_node(), Track("bass", "serum", NOTE)))
    assert raised.value.problems[0].startswith("Graph.nodes[1]: must be a graph node, got ")


def test_the_composer_api_has_no_untyped_node() -> None:
    assert not hasattr(poser, "Node")
    assert {"InstrumentNode", "EffectNode", "DelayNode", "GraphNode"} <= set(poser.__all__)


def test_incoming_returns_the_wires_into_a_node_in_declaration_order() -> None:
    nodes = (make_node(name="lead"), make_node(name="kick"), *effect_nodes("wet", "duck"))
    wires = (
        Wire("kick", "duck", "control"),
        Wire("kick", "wet", "audio", -6),
        Wire("lead", "duck", "audio"),
        Wire("lead", "wet", "audio"),
    )
    graph = Graph(120, nodes, wires)

    assert graph.incoming("wet") == (wires[1], wires[3])
    assert graph.incoming("duck") == (wires[0], wires[2])
    assert graph.incoming("lead") == ()


def test_graphs_equal_whatever_their_construction_history() -> None:
    nodes = (make_node(name="lead"), *effect_nodes("wet"))
    wires = (Wire("lead", "wet", "audio"),)
    queried = Graph(120, nodes, wires)
    queried.incoming("wet")
    rebuilt = replace(Graph(120, nodes), wires=list(wires))

    assert queried == rebuilt
    assert repr(queried) == repr(rebuilt)


# Meter: a graph holds the declared bars and writes them only when there are any.


def test_a_graph_accepts_a_meter_and_rejects_anything_else() -> None:
    meter = Meter([MeterSpan(0, 7)])
    assert Graph(120, (make_node(),), meter=meter).meter == meter
    assert Graph(120, (make_node(),)).meter == NO_METER
    with pytest.raises(GraphError, match=r"Graph\.meter: must be a Meter"):
        Graph(120, (make_node(),), meter=[MeterSpan(0, 7)])  # ty: ignore[invalid-argument-type]


def test_to_data_writes_a_meter_only_when_there_is_one() -> None:
    plain = Graph(120, (make_node(),))
    regions = Regions({"parts": [Region(0, 4.5, "intro")]})
    meter = Meter([MeterSpan(0, 7, 14), MeterSpan(14, 3.5)])
    metered = Graph(120, (make_node(),), meter=meter)
    assert "meter" not in plain.to_data()
    assert plain.to_data() == Graph(120, (make_node(),), meter=Meter()).to_data()
    assert list(metered.to_data()) == ["bpm", "mode", "nodes", "wires", "meter"]
    assert metered.to_data()["meter"] == [
        {"beat": 0, "end": 14, "bar": 7},
        {"beat": 14, "bar": 3.5},
    ]
    assert {k: v for k, v in metered.to_data().items() if k != "meter"} == plain.to_data()
    both = Graph(120, (make_node(),), regions=regions, meter=meter)
    assert list(both.to_data()) == ["bpm", "mode", "nodes", "wires", "regions", "meter"]
