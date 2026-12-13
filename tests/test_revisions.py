"""Revision accounting: every leaf of a render input or mix payload has one cause."""

import copy
import random

import pytest

from poser.core.automation import ResolvedLane
from poser.core.cache import (
    ClipEntry,
    ClipInput,
    DelayInput,
    DelayMemberInput,
    EffectInput,
    EffectMemberInput,
    GroupFeed,
    GroupInput,
    RenderInput,
    StemRef,
    TrackInput,
    mix_payload,
    sound_key,
    unit_key,
)
from poser.core.graph import MemberWire
from poser.core.jsonvalue import JsonValue, digest
from poser.core.names import NodeName
from poser.core.performance import (
    Control,
    Expression,
    NoteOff,
    NoteOn,
    Performance,
)
from poser.core.revisions import (
    Baseline,
    Cause,
    Changed,
    New,
    NoBaseline,
    Stored,
    Unchanged,
    changes,
    changes_text,
    changes_to_data,
    facets,
)
from poser.core.rules import ExpressionKind

type Path = tuple[str | int, ...]

KEY_A = digest("a")
KEY_B = digest("b")
SOUND = sound_key("fake", "1", "pad")
LANE = ResolvedLane((0, 480), (-6.0, 0.0), ("linear", "step"))


def track() -> TrackInput:
    events = (
        NoteOn(0, 0, 60, 100),
        Control(10, 7, 64),
        Expression(20, 0, ExpressionKind.BEND, 0.5),
        NoteOff(100, 0),
        NoteOn(200, 1, 62.5, 90),
    )
    return TrackInput(SOUND, Performance(48000, events))


def clips() -> ClipInput:
    entries = (
        ClipEntry({"adapter": "wav"}, KEY_A, -10, 0, 1000, -3.0, 10, 20),
        ClipEntry({"adapter": "wav"}, KEY_B, 1000, 50, 2000, 0.0, 0, 0),
    )
    return ClipInput(entries, 48000)


def effect() -> EffectInput:
    inputs = (StemRef(KEY_A, 0, LANE), StemRef(KEY_B, 1, -3.0))
    return EffectInput(SOUND, 48000, inputs, StemRef(KEY_A, 2, LANE))


def delay() -> DelayInput:
    return DelayInput(480, 48000, (StemRef(KEY_A, 0, -1.5), StemRef(KEY_B, 0, LANE)))


def group() -> GroupInput:
    members = (
        DelayMemberInput(NodeName("a_delay"), 480),
        EffectMemberInput(NodeName("b_fx"), SOUND),
    )
    wires = (
        MemberWire("a_delay", "b_fx", "audio", -2.0),
        MemberWire("b_fx", "a_delay", "audio", -6.0),
    )
    feeds = (
        GroupFeed(NodeName("b_fx"), StemRef(KEY_A, 0, LANE), "audio"),
        GroupFeed(NodeName("a_delay"), StemRef(KEY_B, 1, -3.0), "control"),
    )
    return GroupInput(48000, members, wires, feeds)


def mix() -> JsonValue:
    return mix_payload(
        {"faders": [-3.0, LANE.to_data()], "window_offset": 100, "window_frames": 48000},
        [KEY_A, KEY_B],
    )


def inputs() -> list[JsonValue]:
    kinds: list[RenderInput] = [track(), clips(), effect(), delay(), group()]
    return [*(item.to_data() for item in kinds), mix()]


def scalars(value: JsonValue, path: Path = ()) -> list[Path]:
    """The path of every number or string in the data, found by a walk of its own."""
    if isinstance(value, dict):
        return [leaf for key, item in value.items() for leaf in scalars(item, (*path, key))]
    if isinstance(value, list):
        return [leaf for index, item in enumerate(value) for leaf in scalars(item, (*path, index))]
    if value is None or isinstance(value, bool):
        return []
    return [path]


def perturbed(data: JsonValue, path: Path) -> JsonValue:
    """The data with the scalar at the path changed to another value of its type."""
    result = copy.deepcopy(data)
    holder = result
    for step in path[:-1]:
        if isinstance(holder, dict) and isinstance(step, str):
            holder = holder[step]
        else:
            assert isinstance(holder, list)
            assert isinstance(step, int)
            holder = holder[step]
    last = path[-1]
    old = holder[last] if isinstance(holder, list) and isinstance(last, int) else None
    if isinstance(holder, dict) and isinstance(last, str):
        old = holder[last]
    match old:
        case str():
            new: JsonValue = old + "x"
        case int():
            new = old + 1
        case float():
            new = old + 1.5
        case _:
            raise AssertionError(f"not a scalar: {path}")
    if isinstance(holder, list) and isinstance(last, int):
        holder[last] = new
    else:
        assert isinstance(holder, dict)
        assert isinstance(last, str)
        holder[last] = new
    return result


def expected(kind: str, path: Path) -> Cause:
    """The cause a leaf belongs to, written out by hand from the spec's table."""
    head = path[0]
    if head == "format":
        return Cause.FORMAT
    if kind == "mix":
        if head == "stems":
            return Cause.STEMS
        return Cause.FADER if path[1] == "faders" else Cause.SPAN
    if kind == "track":
        if head == "sound":
            return Cause.SOUND
        return Cause.SPAN if path[1] == "samples" else Cause.PERFORMANCE
    if kind == "clips":
        return Cause.CLIPS if head == "clips" else Cause.SPAN
    if head == "frames":
        return Cause.SPAN
    if kind == "delay" and head == "delay_samples":
        return Cause.DELAY
    if kind == "effect" and head == "recipe":
        return Cause.SOUND
    if head in ("inputs", "control") and kind != "group":
        # A ref is [unit key, index, gain].
        ref = path[1:] if head == "control" else path[2:]
        return Cause.WIRE_GAIN if ref[0] == 2 else Cause.UPSTREAM
    assert kind == "group"
    if head == "members":
        field = path[2]
        return {"recipe": Cause.SOUND, "delay_samples": Cause.DELAY}.get(field, Cause.ROUTING)
    if head == "wires":
        return Cause.WIRE_GAIN if path[2] == 3 else Cause.ROUTING
    # A feed is [member, [unit key, index, gain...], kind].
    if path[2] in (0, 2):
        return Cause.ROUTING
    return Cause.WIRE_GAIN if path[3] == 2 else Cause.UPSTREAM


def cases() -> list[tuple[str, JsonValue, Path]]:
    found = []
    for data in inputs():
        assert isinstance(data, dict)
        kind = data["kind"]
        assert isinstance(kind, str)
        found.extend((kind, data, path) for path in scalars(data) if path != ("kind",))
    return found


def check(kind: str, data: JsonValue, path: Path) -> None:
    other = perturbed(data, path)
    assert digest(other) != digest(data)
    assert changes(facets(other), facets(data)) == Changed(frozenset({expected(kind, path)})), path


def test_every_scalar_leaf_of_every_input_changes_exactly_its_cause() -> None:
    for kind, data, path in cases():
        check(kind, data, path)


def test_two_hundred_seeded_perturbations_name_exactly_the_leafs_cause() -> None:
    rng = random.Random(7)
    pool = cases()
    for _ in range(200):
        check(*rng.choice(pool))


def test_the_cases_reach_every_cause() -> None:
    reached = {expected(kind, path) for kind, _, path in cases()}
    assert reached == set(Cause)


def test_equal_inputs_have_equal_facets_and_a_key_change_always_changes_a_facet() -> None:
    first, second = inputs(), inputs()
    assert [facets(item) for item in first] == [facets(item) for item in second]
    changed = copy.deepcopy(first[0])
    assert isinstance(changed, dict)
    changed["sound"] = KEY_B
    assert digest(changed) != digest(first[0])
    assert changes(facets(changed), facets(first[0])) == Changed(frozenset({Cause.SOUND}))


def test_a_leaf_no_table_row_covers_raises() -> None:
    data = track().to_data()
    assert isinstance(data, dict)
    data["surprise"] = 1
    with pytest.raises(ValueError, match="no cause"):
        facets(data)


def test_a_kind_without_a_table_raises() -> None:
    with pytest.raises(ValueError, match="no causes"):
        facets({"kind": "mystery"})


def test_an_effect_member_becoming_a_delay_member_names_routing_sound_and_delay() -> None:
    name = NodeName("a")
    feed = (GroupFeed(name, StemRef(KEY_A, 0), "audio"),)
    effect_group = GroupInput(48000, (EffectMemberInput(name, SOUND),), (), feed)
    delay_group = GroupInput(48000, (DelayMemberInput(name, 480),), (), feed)

    result = changes(facets(delay_group.to_data()), facets(effect_group.to_data()))

    assert result == Changed(frozenset({Cause.ROUTING, Cause.SOUND, Cause.DELAY}))


def test_a_control_wire_appearing_names_upstream_and_wire_gain() -> None:
    plain = EffectInput(SOUND, 48000, (StemRef(KEY_A, 0),))
    ducked = EffectInput(SOUND, 48000, (StemRef(KEY_A, 0),), StemRef(KEY_B, 0))

    result = changes(facets(ducked.to_data()), facets(plain.to_data()))

    assert result == Changed(frozenset({Cause.UPSTREAM, Cause.WIRE_GAIN}))


def test_a_gain_number_becoming_a_lane_names_wire_gain() -> None:
    flat = EffectInput(SOUND, 48000, (StemRef(KEY_A, 0, 0.0),))
    lane = EffectInput(SOUND, 48000, (StemRef(KEY_A, 0, LANE),))

    assert changes(facets(lane.to_data()), facets(flat.to_data())) == Changed(
        frozenset({Cause.WIRE_GAIN})
    )


def test_baseline_compares_keys_first_and_names_new_and_missing_nodes() -> None:
    now = facets(track().to_data())
    key = unit_key(track())
    baseline = Baseline({"lead": Stored(key, now), "gone": Stored(KEY_A, now), "bare": None}, None)

    assert baseline.node("lead", key, now) == Unchanged()
    assert baseline.node("fresh", key, now) == New()
    assert baseline.node("bare", key, now) == NoBaseline()
    assert Baseline().node("lead", key, now) == NoBaseline()
    assert baseline.removed(["lead", "bare"]) == ("gone",)
    assert Baseline().removed(["lead"]) == ()
    assert baseline.of_mix(KEY_A, now) == NoBaseline()


def test_changes_have_a_data_and_a_text_form() -> None:
    values = [
        Unchanged(),
        New(),
        NoBaseline(),
        Changed(frozenset({Cause.SOUND, Cause.FADER})),
        None,
    ]
    assert [changes_to_data(value) for value in values] == [
        "unchanged",
        "new",
        "no_baseline",
        ["fader", "sound"],
        None,
    ]
    assert [changes_text(value) for value in values] == [
        "-",
        "new",
        "?",
        "fader+sound",
        "?",
    ]


def test_changed_needs_a_cause() -> None:
    with pytest.raises(ValueError, match="one or more causes"):
        Changed(frozenset())
