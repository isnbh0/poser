"""The scsynth adapter's machine-independent tests, proven against a stub scsynth binary.

The stub (`scsynth_stub.py`) validates what the real engine validates — the NRT record layout —
and answers every render, so this suite needs no SuperCollider. The score builder's records are
decoded here field by field, so the events a performance maps to are pinned exactly.
"""

import ast
import hashlib
import math
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import IO, TYPE_CHECKING

import numpy as np
import pytest
from contracts import check_instrument_contract
from distlib.scripts import ScriptMaker, enquote_executable
from fakes import TempScratch, adapter_context
from interpreter import BASE_PYTHON
from poser_scsynth.config import ScsynthLimits, from_options
from poser_scsynth.instrument import (
    ENGINE_PATH_LIMIT,
    OUTPUT_BYTES_PER_S,
    ScsynthInstrument,
    create,
    scratch,
    timed_out_failure,
)
from poser_scsynth.scores import build_score, hz

from poser.core.audio import NUM_CHANNELS, SAMPLE_RATE, Audio, read_raw_audio
from poser.core.jsonvalue import Json
from poser.core.names import Identifier
from poser.core.performance import (
    Control,
    Expression,
    ExpressionKind,
    NoteOff,
    NoteOn,
    Performance,
    PitchSupport,
)
from poser.core.ports import (
    RenderFailure,
    RenderRequest,
    ResolvedSound,
    SoundFailure,
)
from poser.core.sounds import SoundRef
from poser.core.statuses import RenderFailureStatus, SoundFailureStatus
from poser.core.watching import START, TimedOut, Watch, timed_out_detail

if TYPE_CHECKING:
    from poser.core.jsonvalue import JsonValue

from poser_scsynth.formats import SoundRecipe, synthdef_name
from poser_scsynth.synthdefs import VOICE_BYTES

STUB_SOURCE = Path(__file__).parent / "scsynth_stub.py"
SYNTH_NAME = "additive-voice"

# The stub never parses the synthdef bytes, but the score builder reads their declared name, so
# the fixture is the real emitted demo voice: the same builder the real engine accepts.
DEMO_SYNTHDEF = VOICE_BYTES
assert synthdef_name(DEMO_SYNTHDEF) == SYNTH_NAME


def make_source(directory: Path) -> Path:
    """Write one demo sound into `directory` and return its folder."""
    source = directory / "demo"
    source.mkdir(parents=True)
    (source / f"{SYNTH_NAME}.scsyndef").write_bytes(DEMO_SYNTHDEF)
    (source / f"{SYNTH_NAME}.json").write_text(
        '{"cc": {"1": "brightness"}}', encoding="utf-8", newline="\n"
    )
    return source


def make_stub(directory: Path) -> Path:
    """Write the stub engine into `directory`, a launcher .exe on Windows and an executable
    script elsewhere, and return its path."""
    maker = ScriptMaker(str(STUB_SOURCE.parent), str(directory))
    # The stub needs only the standard library, so it runs on the base interpreter, which is the
    # interpreter itself and not, as on Windows `sys.executable` can be, a launcher whose child
    # would outlive a kill. Set by hand, the executable is used as given; a path with a space
    # needs its quotes.
    maker.executable = enquote_executable(str(BASE_PYTHON))
    (written,) = maker.make(STUB_SOURCE.name)
    return Path(written)


def make_instrument(
    tmp_path: Path,
    scsynth: Path | None,
    sources: dict[str, Path] | None = None,
    scratch_port: TempScratch | None = None,
    limits: ScsynthLimits | None = None,
    patience: float = 1.0,
) -> ScsynthInstrument:
    """Build the instrument through its factory, or directly when a test names its limits."""
    options: dict[str, JsonValue] = {}
    if scsynth is not None:
        options["scsynth"] = str(scsynth)
    if sources:
        options["sources"] = {name: str(path) for name, path in sources.items()}
    context = adapter_context(tmp_path, tmp_path / "sounds", tmp_path / "renders", scratch_port)
    if limits is None:
        return create(Identifier("sc"), options, replace(context, patience=patience))
    config = from_options("sc", options, context.root)
    return ScsynthInstrument(
        config, context.sounds_dir, context.renders_dir, context.scratch, limits, patience
    )


@pytest.fixture
def instrument(tmp_path: Path) -> ScsynthInstrument:
    source = make_source(tmp_path)
    return make_instrument(tmp_path, make_stub(tmp_path), {"demo": source})


def performance_of(
    *events: Control | Expression | NoteOff | NoteOn, samples: int = SAMPLE_RATE
) -> Performance:
    return Performance(samples, events)


def resolve(instrument: ScsynthInstrument) -> ResolvedSound:
    resolved = instrument.resolve(SoundRef(Identifier("sc"), f"demo/{SYNTH_NAME}"))
    assert isinstance(resolved, ResolvedSound), resolved
    return resolved


def render_failure(instrument: ScsynthInstrument, tmp_path: Path) -> object:
    """Render one two-note song on the demo sound and return the failure, if any."""
    resolved = resolve(instrument)
    performance = performance_of(NoteOn(0, 0, 60, 100), NoteOff(SAMPLE_RATE // 4, 0))
    return instrument.render(RenderRequest(resolved, performance, tmp_path / "stem.npy"))


def render_ok(instrument: ScsynthInstrument, tmp_path: Path, path: str = "stem.npy") -> Audio:
    """Render the two-note song and return the exact stem."""
    resolved = resolve(instrument)
    performance = performance_of(NoteOn(0, 0, 60, 100), NoteOff(SAMPLE_RATE // 4, 0))
    assert instrument.render(RenderRequest(resolved, performance, tmp_path / path)) is None
    audio = read_raw_audio(tmp_path / path, performance.samples)
    assert isinstance(audio, Audio)
    return audio


# The instrument contract through the stub


def test_instrument_contract(instrument: ScsynthInstrument, tmp_path: Path) -> None:
    check_instrument_contract(
        instrument, SoundRef(Identifier("sc"), f"demo/{SYNTH_NAME}"), tmp_path
    )


def test_default_sound_is_the_builtin_voice(instrument: ScsynthInstrument) -> None:
    first = instrument.resolve(SoundRef(Identifier("sc"), None))
    assert isinstance(first, ResolvedSound)
    again = instrument.resolve(SoundRef(Identifier("sc"), None))
    assert isinstance(again, ResolvedSound)
    assert first.identity == again.identity
    named = instrument.resolve(SoundRef(Identifier("sc"), "builtin/additive-voice"))
    assert isinstance(named, ResolvedSound)
    assert named.identity == first.identity


def test_sounds_list_default_builtin_sources_and_saved(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    saved = tmp_path / "sounds" / "sc"
    saved.mkdir(parents=True)
    (saved / "kept.scsyndef").write_bytes(DEMO_SYNTHDEF)
    (saved / "kept.json").write_text("{}", encoding="utf-8", newline="\n")
    instrument = make_instrument(tmp_path, make_stub(tmp_path), {"demo": source})
    listing = instrument.sounds()
    assert [entry.ref.name for entry in listing.entries] == [
        None,
        "builtin/additive-voice",
        f"demo/{SYNTH_NAME}",
        "saved/kept",
    ]


def test_resolve_rejects_bad_sources(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    instrument = make_instrument(tmp_path, None, {"demo": source})
    missing = instrument.resolve(SoundRef(Identifier("sc"), "missing/voice"))
    assert isinstance(missing, SoundFailure)
    assert missing.status is SoundFailureStatus.UNKNOWN_SOUND
    gone = instrument.resolve(SoundRef(Identifier("sc"), "demo/gone"))
    assert isinstance(gone, SoundFailure)
    assert gone.status is SoundFailureStatus.UNKNOWN_SOUND
    (source / f"{SYNTH_NAME}.json").unlink()
    broken = instrument.resolve(SoundRef(Identifier("sc"), f"demo/{SYNTH_NAME}"))
    assert isinstance(broken, SoundFailure)
    assert broken.status is SoundFailureStatus.LOAD_FAILED


# The score builder


def score_events() -> tuple[Performance, dict[str, object]]:
    """Two same-pitch notes overlapping, a mapped CC, an unmapped CC, and a late CC."""
    return (
        performance_of(
            NoteOn(0, 0, 60, 100),
            Control(10, 1, 64),
            NoteOn(20, 1, 60, 90),
            Control(30, 7, 10),  # CC 7 has no entry in the demo meta.
            NoteOff(40, 1),
            NoteOff(50, 0),
            Control(60, 1, 100),  # No node is open any more.
        ),
        {"cc": {"1": "brightness"}},
    )


def decode_message(message: bytes) -> tuple[str, list[object]]:
    address, _, _ = message.partition(b"\0")
    cursor = len(address) + 1
    cursor += -cursor % 4
    tags_end = message.index(b"\0", cursor)
    tags = message[cursor:tags_end]
    base = tags_end + 1
    base += -base % 4
    args: list[object] = []
    index = base
    for tag in tags[1:].decode():
        if tag == "i":
            (value,) = struct.unpack(">i", message[index : index + 4])
            index += 4
            args.append(value)
        elif tag == "f":
            (value,) = struct.unpack(">f", message[index : index + 4])
            index += 4
            args.append(value)
        elif tag == "s":
            end = message.index(b"\0", index)
            args.append(message[index:end].decode())
            index = end + 1
            index += -index % 4
        elif tag == "b":
            (size,) = struct.unpack(">i", message[index : index + 4])
            index += 4
            args.append(message[index : index + size])
            index += size + -size % 4
        else:
            raise AssertionError(f"unhandled OSC tag {tag!r}")
    return address.decode(), args


def decode_score(score: bytes) -> list[tuple[float, list[tuple[str, list[object]]]]]:
    """Decode a whole command file into `(timetag seconds, messages)` records, in file order."""
    records = []
    position = 0
    while position < len(score):
        (length,) = struct.unpack(">i", score[position : position + 4])
        position += 4
        bundle = score[position : position + length]
        assert bundle[:8] == b"#bundle\0", bundle[:8]
        position += length
        seconds = struct.unpack(">II", bundle[8:16])
        time_s = (seconds[0] << 32 | seconds[1]) / 2**32
        messages: list[tuple[str, list[object]]] = []
        cursor = 16
        while cursor < length:
            (size,) = struct.unpack(">i", bundle[cursor : cursor + 4])
            cursor += 4
            messages.append(decode_message(bundle[cursor : cursor + size]))
            cursor += size
        records.append((time_s, messages))
    return records


def messages_of(
    score: list[tuple[float, list[tuple[str, list[object]]]]], address: str
) -> list[list[object]]:
    return [args for _, messages in score for found, args in messages if found == address]


def test_score_records() -> None:
    performance, meta = score_events()
    score = decode_score(build_score(DEMO_SYNTHDEF, meta, performance, SAMPLE_RATE))
    assert len(messages_of(score, "/d_recv")) == 1
    assert score[0][0] == 0.0
    recv_blob = messages_of(score, "/d_recv")[0][0]
    assert isinstance(recv_blob, bytes)
    assert recv_blob.startswith(b"SCgf")

    news = messages_of(score, "/s_new")
    assert len(news) == 2
    for position, args in enumerate(news):
        assert args[:4] == [SYNTH_NAME, 1000 + position, 0, 0]
        name, freq, _, amp, _, gate = args[4:10]
        assert (name, freq, amp, gate) == (
            "freq",
            pytest.approx(hz(60)),
            pytest.approx((100, 90)[position] / 127),
            1.0,
        )

    # Every mapped controller addresses the group, even between notes; only CC 7 drops.
    assert messages_of(score, "/n_set") == [
        [0, "brightness", pytest.approx(64 / 127)],
        [1001, "gate", 0.0],
        [1000, "gate", 0.0],
        [0, "brightness", pytest.approx(100 / 127)],
    ]
    assert news[1][-2:] == ["brightness", pytest.approx(64 / 127)]

    # Timestamps hold the sample each event falls on. The timetag quantizes to 32.32 fixed
    # point, about a 90,000th of one sample at this rate, so the comparison allows that much.
    times = [time_s for time_s, messages in score if all(a != "/d_recv" for a, _ in messages)]
    assert times == pytest.approx(
        [
            0.0,
            10 / SAMPLE_RATE,
            20 / SAMPLE_RATE,
            40 / SAMPLE_RATE,
            50 / SAMPLE_RATE,
            60 / SAMPLE_RATE,
            performance.samples / SAMPLE_RATE + 1,
        ],
        abs=0.5 / SAMPLE_RATE,
    )


def test_trailing_record_runs_past_the_end() -> None:
    performance = performance_of(NoteOn(0, 0, 60, 100), samples=SAMPLE_RATE // 2)
    score = decode_score(build_score(DEMO_SYNTHDEF, {}, performance, SAMPLE_RATE))
    last_time, last_messages = score[-1]
    assert last_time == pytest.approx(performance.samples / SAMPLE_RATE + 1)
    assert last_messages == [], "the trailing record is an empty bundle"


def test_a_voice_with_no_note_off_is_never_gated() -> None:
    performance = performance_of(NoteOn(0, 0, 60, 100))
    score = decode_score(build_score(DEMO_SYNTHDEF, {}, performance, SAMPLE_RATE))
    assert messages_of(score, "/n_set") == []


def test_score_bytes_are_deterministic() -> None:
    performance, meta = score_events()
    assert build_score(DEMO_SYNTHDEF, meta, performance, SAMPLE_RATE) == build_score(
        DEMO_SYNTHDEF, meta, performance, SAMPLE_RATE
    )


# The digest of a whole-pitch performance's command file, pinned so whole-pitch scores stay fixed.
PINNED_SCORE_SHA256 = "39b4db7df538e3a6dc031a9ce756d23269db0d09027da252722cf8285eefeb62"


def test_whole_pitch_score_bytes_are_pinned() -> None:
    performance, meta = score_events()
    score = build_score(DEMO_SYNTHDEF, meta, performance, SAMPLE_RATE)
    assert hashlib.sha256(score).hexdigest() == PINNED_SCORE_SHA256


def test_fractional_pitch_sounds_at_its_exact_frequency() -> None:
    score = decode_score(
        build_score(DEMO_SYNTHDEF, {}, performance_of(NoteOn(0, 0, 69.5, 100)), SAMPLE_RATE)
    )
    (args,) = messages_of(score, "/s_new")
    expected = 440.0 * 2.0 ** (0.5 / 12.0)
    assert args[4:6] == ["freq", struct.unpack(">f", struct.pack(">f", expected))[0]]
    assert expected == pytest.approx(452.893, abs=1e-3)


def test_note_off_releases_only_its_voice() -> None:
    performance = performance_of(
        NoteOn(0, 0, 69, 100), NoteOn(10, 1, 69.5, 100), NoteOff(20, 1), NoteOff(30, 0)
    )
    score = decode_score(build_score(DEMO_SYNTHDEF, {}, performance, SAMPLE_RATE))
    assert [args[1] for args in messages_of(score, "/s_new")] == [1000, 1001]
    assert messages_of(score, "/n_set") == [[1001, "gate", 0.0], [1000, "gate", 0.0]]


def test_a_bend_sets_the_voices_freq_to_its_pitch_plus_the_bend() -> None:
    performance = performance_of(
        NoteOn(0, 0, 69, 100),
        Expression(10, 0, ExpressionKind.BEND, 0.0),
        Expression(20, 0, ExpressionKind.BEND, 2.0),
        NoteOff(30, 0),
    )
    score = decode_score(build_score(DEMO_SYNTHDEF, {}, performance, SAMPLE_RATE))
    (node,) = [args[1] for args in messages_of(score, "/s_new")]
    sets = messages_of(score, "/n_set")
    assert sets == [
        [node, "freq", pytest.approx(hz(69))],
        [node, "freq", pytest.approx(hz(71))],
        [node, "gate", 0.0],
    ]
    assert hz(71) == pytest.approx(493.883, abs=1e-3)


def test_a_mapped_pressure_sets_its_parameter_on_the_voices_node() -> None:
    performance = performance_of(
        NoteOn(0, 0, 60, 100),
        Expression(5, 0, ExpressionKind.PRESSURE, 0.5),
        Expression(6, 0, ExpressionKind.TIMBRE, 0.25),
    )
    meta: dict[str, object] = {"expressions": {"pressure": "amp_mod"}}
    score = decode_score(build_score(DEMO_SYNTHDEF, meta, performance, SAMPLE_RATE))
    assert messages_of(score, "/n_set") == [[1000, "amp_mod", 0.5]]


@pytest.mark.parametrize(
    "expressions", [{"bend": "freq"}, {"pressure": ""}, {"timbre": 3}, ["pressure"], "pressure"]
)
def test_a_bad_expressions_mapping_is_rejected(expressions: object) -> None:
    with pytest.raises(ValueError, match="expressions must map pressure or timbre"):
        SoundRecipe(DEMO_SYNTHDEF, Json.of({"expressions": expressions}))


@pytest.mark.parametrize(
    ("meta", "message"),
    [
        ({"expressions": {"pressure": "freq"}}, "cannot map to freq"),
        ({"expressions": {"timbre": "gate"}}, "cannot map to gate"),
        (
            {"expressions": {"pressure": "bright", "timbre": "bright"}},
            "pressure and timbre to different parameters",
        ),
        (
            {"cc": {"74": "cutoff"}, "expressions": {"timbre": "cutoff"}},
            "expressions and cc must not map the same parameter, cutoff",
        ),
    ],
)
def test_an_expression_mapping_that_collides_is_rejected(
    meta: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        SoundRecipe(DEMO_SYNTHDEF, Json.of(meta))


def test_an_expression_may_map_to_amp() -> None:
    meta: dict[str, object] = {"cc": {"7": "level"}, "expressions": {"pressure": "amp"}}
    assert SoundRecipe(DEMO_SYNTHDEF, Json.of(meta)).expressions == (("pressure", "amp"),)


def test_a_sound_declares_bend_and_the_kinds_its_sidecar_maps(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    plain = make_instrument(tmp_path, None, {"demo": source})
    assert resolve(plain).expressions == frozenset({ExpressionKind.BEND})

    (source / f"{SYNTH_NAME}.json").write_text(
        '{"cc": {}, "expressions": {"timbre": "brightness"}}', encoding="utf-8", newline="\n"
    )
    mapped = make_instrument(tmp_path, None, {"demo": source})
    assert resolve(mapped).expressions == frozenset({ExpressionKind.BEND, ExpressionKind.TIMBRE})


def test_overlapping_same_pitch_notes_are_each_released_at_their_own_end() -> None:
    """Pitch 57 at 43.074 s to 44.710 s and 44.240 s to 44.802 s: each gate closes its own node,
    in the order the notes end."""
    first_on, second_on = round(43.074 * SAMPLE_RATE), round(44.240 * SAMPLE_RATE)
    first_off, second_off = round(44.710 * SAMPLE_RATE), round(44.802 * SAMPLE_RATE)
    performance = performance_of(
        NoteOn(first_on, 0, 57, 100),
        NoteOn(second_on, 1, 57, 100),
        NoteOff(first_off, 0),
        NoteOff(second_off, 1),
        samples=46 * SAMPLE_RATE,
    )
    score = decode_score(build_score(DEMO_SYNTHDEF, {}, performance, SAMPLE_RATE))
    first, second = [args[1] for args in messages_of(score, "/s_new")]
    assert messages_of(score, "/n_set") == [[first, "gate", 0.0], [second, "gate", 0.0]]
    gates = [
        (time_s, args[0])
        for time_s, messages in score
        for address, args in messages
        if address == "/n_set"
    ]
    assert gates == [
        (pytest.approx(first_off / SAMPLE_RATE, abs=0.5 / SAMPLE_RATE), first),
        (pytest.approx(second_off / SAMPLE_RATE, abs=0.5 / SAMPLE_RATE), second),
    ]


def test_instrument_plays_continuous_pitch(instrument: ScsynthInstrument) -> None:
    assert instrument.pitches is PitchSupport.CONTINUOUS


# Identities


def test_a_sidecar_with_a_byte_order_mark_resolves(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    sidecar = source / f"{SYNTH_NAME}.json"
    instrument = make_instrument(tmp_path, make_stub(tmp_path), {"demo": source})
    plain = resolve(instrument)
    sidecar.write_bytes(b"\xef\xbb\xbf" + sidecar.read_bytes())
    marked = resolve(instrument)
    assert marked.identity == plain.identity


def test_identity_repeats_and_tracks_bytes(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    instrument = make_instrument(tmp_path, make_stub(tmp_path), {"demo": source})
    first = resolve(instrument).identity
    assert resolve(instrument).identity == first

    from dataclasses import replace

    from poser_scsynth.synthdefs import additive_voice, emit

    voice = additive_voice()
    changed = emit(replace(voice, params=(440.0, 0.25, 1.0)))
    (source / f"{SYNTH_NAME}.scsyndef").write_bytes(changed)
    assert resolve(instrument).identity != first

    (source / f"{SYNTH_NAME}.scsyndef").write_bytes(DEMO_SYNTHDEF)
    (source / f"{SYNTH_NAME}.json").write_text(
        '{"cc": {"2": "brightness"}}', encoding="utf-8", newline="\n"
    )
    assert resolve(instrument).identity != first


def test_unrelated_source_change_leaves_identity(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    instrument = make_instrument(tmp_path, make_stub(tmp_path), {"demo": source, "more": other})
    first = resolve(instrument).identity
    (other / "late.scsyndef").write_bytes(DEMO_SYNTHDEF)
    (other / "late.json").write_text("{}", encoding="utf-8", newline="\n")
    assert resolve(instrument).identity == first, "the scan happened twice"


# Render statuses through the stub


def test_crashed_names_stderr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCSTUB_EXIT", "7")
    instrument = make_instrument(tmp_path, make_stub(tmp_path), {"demo": make_source(tmp_path)})
    failure = render_failure(instrument, tmp_path)
    assert isinstance(failure, RenderFailure)
    assert failure.status is RenderFailureStatus.CRASHED
    assert "stub was told to die this way" in failure.detail


# Render limits through the stub. The stub renders one second of audio past a one-second song.

STUB_AUDIO_BYTES = 2 * OUTPUT_BYTES_PER_S + 64 * 4 * NUM_CHANNELS
STUB_HEADER_BYTES = 44


def test_default_limits() -> None:
    assert ScsynthLimits().watch(3.0) == Watch(120.0, (("render", 60.0),), 120.0 + 360.0 + 60.0)


def test_an_engine_that_never_writes_is_stopped_while_starting_and_reaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    woke = tmp_path / "woke"
    monkeypatch.setenv("SCSTUB_SLEEP", "4")
    monkeypatch.setenv("SCSTUB_WOKE", str(woke))
    instrument = make_instrument(
        tmp_path,
        make_stub(tmp_path),
        {"demo": make_source(tmp_path)},
        limits=ScsynthLimits(start_s=1.0),
        patience=0.5,
    )
    started = time.monotonic()
    failure = render_failure(instrument, tmp_path)
    elapsed = time.monotonic() - started
    assert isinstance(failure, RenderFailure)
    assert failure.status is RenderFailureStatus.TIMED_OUT
    assert failure.detail == timed_out_detail(
        TimedOut("quiet", START, 0, None, 0.5), "starting scsynth", None, 0.5
    )
    assert elapsed < 3.0, "render returned before the stub's sleep ended: the child was killed"
    # Past the moment the stub would wake, it has written nothing: it died with the kill.
    time.sleep(max(0.0, started + 5.5 - time.monotonic()))
    assert not woke.exists()


def test_the_factory_scales_the_default_limits_by_the_context_s_patience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCSTUB_SLEEP", "4")
    instrument = make_instrument(
        tmp_path, make_stub(tmp_path), {"demo": make_source(tmp_path)}, patience=0.004
    )
    failure = render_failure(instrument, tmp_path)
    assert isinstance(failure, RenderFailure)
    assert failure.detail == timed_out_detail(
        TimedOut("quiet", START, 0, None, 120.0 * 0.004), "starting scsynth", None, 0.004
    )


def test_an_engine_whose_output_keeps_growing_outlasts_the_quiet_allowance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCSTUB_STAGES", "6")
    monkeypatch.setenv("SCSTUB_PAUSE", "0.2")
    instrument = make_instrument(
        tmp_path,
        make_stub(tmp_path),
        {"demo": make_source(tmp_path)},
        limits=ScsynthLimits(render_s=0.8, step_audio_s=0.25),
    )
    started = time.monotonic()
    audio = render_ok(instrument, tmp_path)
    assert time.monotonic() - started > 0.8, "the render was shorter than the quiet allowance"
    assert audio.frames == SAMPLE_RATE


def test_an_engine_that_stalls_mid_render_is_stopped_with_what_it_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCSTUB_STAGES", "4")
    monkeypatch.setenv("SCSTUB_STALL", "4")
    instrument = make_instrument(
        tmp_path,
        make_stub(tmp_path),
        {"demo": make_source(tmp_path)},
        limits=ScsynthLimits(render_s=0.5, step_audio_s=0.25),
    )
    started = time.monotonic()
    failure = render_failure(instrument, tmp_path)
    assert time.monotonic() - started < 3.0, "the stalled engine was killed"
    assert isinstance(failure, RenderFailure)
    assert failure.status is RenderFailureStatus.TIMED_OUT
    written = STUB_HEADER_BYTES + STUB_AUDIO_BYTES // 4
    assert failure.detail == timed_out_detail(
        TimedOut("quiet", "render", written, None, 0.5),
        "rendering",
        "about 0.5 of 1.0 s of audio",
        1.0,
    )
    assert not (tmp_path / "stem.npy").exists()


def test_growth_smaller_than_a_step_is_not_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Six pieces of a third of a second of audio, 0.4 seconds apart, gain a one-second step
    only every 1.2 seconds, which a 0.8-second allowance does not cover."""
    monkeypatch.setenv("SCSTUB_STAGES", "6")
    monkeypatch.setenv("SCSTUB_PAUSE", "0.4")
    instrument = make_instrument(
        tmp_path,
        make_stub(tmp_path),
        {"demo": make_source(tmp_path)},
        limits=ScsynthLimits(render_s=0.8),
    )
    failure = render_failure(instrument, tmp_path)
    assert isinstance(failure, RenderFailure)
    assert failure.status is RenderFailureStatus.TIMED_OUT
    assert failure.detail.startswith("timed out rendering: no progress for 0.8 s")


@pytest.mark.parametrize("audio_s", [0.01, 0.5, 1.0, 3.0, 215.0])
def test_the_total_is_never_tighter_than_steady_steps(audio_s: float) -> None:
    """An engine that takes its whole quiet allowance for every step, over the request and the
    second rendered past it, still finishes inside the total."""
    limits = ScsynthLimits()
    watch = limits.watch(audio_s)
    steps = math.ceil((audio_s + 1.0) / limits.step_audio_s) + 1
    assert watch.total_s >= watch.start_s + limits.render_s * steps


def test_a_timeout_past_the_total_names_the_total() -> None:
    failure = timed_out_failure(
        TimedOut("total", "render", 3 * OUTPUT_BYTES_PER_S, None, 900.0), 6.0, 2.0
    )
    assert failure.status is RenderFailureStatus.TIMED_OUT
    assert failure.detail == (
        "timed out rendering: ran past the 900 s allowed in total, after about 3.0 of 6.0 s of "
        "audio; if nothing is hung and this machine is slow, raise [render] patience in "
        "poser.toml (now 2)"
    )


def test_an_engine_that_prints_more_than_a_pipe_holds_does_not_stall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCSTUB_FLOOD", str(1 << 20))
    instrument = make_instrument(
        tmp_path,
        make_stub(tmp_path),
        {"demo": make_source(tmp_path)},
        limits=ScsynthLimits(start_s=10.0),
    )
    assert render_ok(instrument, tmp_path).frames == SAMPLE_RATE


def test_an_interrupt_while_waiting_kills_and_reaps_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    woke = tmp_path / "woke"
    monkeypatch.setenv("SCSTUB_SLEEP", "2")
    monkeypatch.setenv("SCSTUB_WOKE", str(woke))
    started: list[subprocess.Popen[bytes]] = []
    popen = subprocess.Popen

    def recording_popen(
        command: list[str], *, stdout: IO[bytes], stderr: IO[bytes], cwd: str
    ) -> subprocess.Popen[bytes]:
        started.append(popen(command, stdout=stdout, stderr=stderr, cwd=cwd))
        return started[-1]

    def interrupt(path: Path) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr("poser_scsynth.instrument.subprocess.Popen", recording_popen)
    monkeypatch.setattr("poser_scsynth.instrument.output_size", interrupt)
    instrument = make_instrument(tmp_path, make_stub(tmp_path), {"demo": make_source(tmp_path)})
    began = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        render_failure(instrument, tmp_path)
    (process,) = started
    assert process.returncode is not None, "the engine was reaped before the interrupt left"
    time.sleep(max(0.0, began + 3.5 - time.monotonic()))
    assert not woke.exists()


def test_missing_binary_fails_before_spawning(tmp_path: Path) -> None:
    instrument = make_instrument(
        tmp_path, tmp_path / "nowhere" / "scsynth", {"demo": make_source(tmp_path)}
    )
    failure = render_failure(instrument, tmp_path)
    assert isinstance(failure, RenderFailure)
    assert failure.status is RenderFailureStatus.LOAD_FAILED


def test_unset_binary_fails_before_spawning(tmp_path: Path) -> None:
    instrument = make_instrument(tmp_path, None, {"demo": make_source(tmp_path)})
    failure = render_failure(instrument, tmp_path)
    assert isinstance(failure, RenderFailure)
    assert failure.status is RenderFailureStatus.LOAD_FAILED


def test_short_output_is_padded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCSTUB_SHORT", "1")
    instrument = make_instrument(tmp_path, make_stub(tmp_path), {"demo": make_source(tmp_path)})
    audio = render_ok(instrument, tmp_path)
    assert audio.frames == SAMPLE_RATE


def test_a_render_runs_scsynth_in_its_scratch_directory_with_relative_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """scsynth opens its command file with a narrow `fopen` on Windows, so it runs in the
    render's directory and receives only relative file names; the stub still renders."""
    calls: list[tuple[list[str], str]] = []
    popen = subprocess.Popen

    def recording_popen(
        command: list[str], *, stdout: IO[bytes], stderr: IO[bytes], cwd: str
    ) -> subprocess.Popen[bytes]:
        assert (Path(cwd) / "score.osc").is_file()
        # The engine's output streams are files in its directory, never pipes.
        for stream in (stdout, stderr):
            assert Path(stream.name).is_file()
            assert Path(stream.name).parent == Path(cwd)
        calls.append((command, cwd))
        return popen(command, stdout=stdout, stderr=stderr, cwd=cwd)

    monkeypatch.setattr("poser_scsynth.instrument.subprocess.Popen", recording_popen)
    instrument = make_instrument(tmp_path, make_stub(tmp_path), {"demo": make_source(tmp_path)})
    assert render_ok(instrument, tmp_path).frames > 0

    ((command, cwd),) = calls
    assert command[command.index("-N") + 1] == "score.osc"
    assert command[command.index("-N") + 3] == "output.wav"
    assert Path(cwd).parent == scratch(tmp_path / "renders")
    assert Path(cwd).name.startswith(".scsynth-")
    assert not any(Path(argument).is_absolute() for argument in command[1:])


def test_a_render_s_directory_comes_from_the_context_s_scratch(tmp_path: Path) -> None:
    port = TempScratch()
    source = make_source(tmp_path)
    instrument = make_instrument(tmp_path, make_stub(tmp_path), {"demo": source}, port)

    render_ok(instrument, tmp_path)

    (made,) = port.made
    assert made.parent == scratch(tmp_path / "renders")
    assert made.name.startswith(".scsynth-")
    assert not made.exists()


def test_a_render_directory_left_behind_keeps_the_render(tmp_path: Path) -> None:
    port = TempScratch(fail_removal=True)
    source = make_source(tmp_path)
    instrument = make_instrument(tmp_path, make_stub(tmp_path), {"demo": source}, port)

    assert render_ok(instrument, tmp_path).frames == SAMPLE_RATE
    (made,) = port.made
    assert made.is_dir()


def test_the_engine_s_scratch_is_the_render_s_directory(tmp_path: Path) -> None:
    """While every path the engine reads or writes stays within `ENGINE_PATH_LIMIT`
    characters, the scratch is the render's directory."""
    renders = tmp_path / "renders"
    renders.mkdir()
    assert scratch(renders) is renders


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows moves the scratch past the engine's limit"
)
def test_the_engine_s_scratch_sits_deep_where_paths_have_no_limit(tmp_path: Path) -> None:
    """macOS and Linux keep the engine's command file and output sound in the render's
    directory, at any depth."""
    renders = tmp_path / ("d" * 200)
    renders.mkdir()
    assert scratch(renders) is renders


@pytest.mark.parametrize(("characters", "temp"), [(230, False), (231, True)])
def test_the_engine_s_scratch_follows_the_engine_s_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, characters: int, temp: bool
) -> None:
    """On Windows, scsynth opens no path past `ENGINE_PATH_LIMIT` characters, so when the
    render's directory plus the names inside would pass it, the scratch moves to the system's
    temporary directory. The macOS run here simulates Windows; CI's long-paths step renders
    through the real engine in a deep folder."""
    renders = tmp_path / ("d" * (characters - len(str(tmp_path)) - 1))
    renders.mkdir()
    monkeypatch.setattr(sys, "platform", "win32")
    chosen = scratch(renders)
    assert len(str(chosen)) + len("/.scsynth-xxxxxxxx/score.osc") <= ENGINE_PATH_LIMIT
    if temp:
        assert chosen == Path(tempfile.gettempdir())
    else:
        assert chosen is renders


def test_non_finite_output_is_a_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCSTUB_NAN", "1")
    instrument = make_instrument(tmp_path, make_stub(tmp_path), {"demo": make_source(tmp_path)})
    failure = render_failure(instrument, tmp_path)
    assert isinstance(failure, RenderFailure)
    assert failure.status is RenderFailureStatus.CRASHED
    assert failure.detail == "non-finite audio"
    assert not (tmp_path / "stem.npy").exists()


def test_a_crash_names_what_scsynth_prints_on_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A nonzero exit's diagnosis lands on stdout, as scsynth's does when it cannot open a
    sound file."""
    monkeypatch.setenv("SCSTUB_STDOUT", "*** ERROR: Cannot open sound file '/deep/output.wav'")
    instrument = make_instrument(tmp_path, make_stub(tmp_path), {"demo": make_source(tmp_path)})
    failure = render_failure(instrument, tmp_path)
    assert isinstance(failure, RenderFailure)
    assert failure.status is RenderFailureStatus.CRASHED
    assert "Cannot open sound file" in failure.detail


def test_stems_are_exact_stereo_float32(tmp_path: Path) -> None:
    instrument = make_instrument(tmp_path, make_stub(tmp_path), {"demo": make_source(tmp_path)})
    audio = render_ok(instrument, tmp_path)
    assert audio.samples.shape == (NUM_CHANNELS, SAMPLE_RATE)


def test_two_renders_are_identical(tmp_path: Path) -> None:
    instrument = make_instrument(tmp_path, make_stub(tmp_path), {"demo": make_source(tmp_path)})
    first = render_ok(instrument, tmp_path, "first.npy")
    second = render_ok(instrument, tmp_path, "second.npy")
    assert np.array_equal(first.samples, second.samples)


# The boundary: what poser_scsynth may import


def _source_paths() -> list[Path]:
    root = (
        Path(__file__).resolve().parents[1] / "packages" / "poser-scsynth" / "src" / "poser_scsynth"
    )
    return sorted(root.glob("*.py"))


def _imported_modules(path: Path) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            modules.add(node.module)
            modules.update(f"{node.module}.{alias.name}" for alias in node.names)
    return modules


def _boundary_violations(paths: list[Path]) -> list[str]:
    allowed_tops = set(sys.stdlib_module_names) | {"numpy", "scipy"}
    violations: list[str] = []
    for path in paths:
        for module in sorted(_imported_modules(path)):
            top = module.split(".", 1)[0]
            if (
                top in allowed_tops
                or module in {"poser.core", "poser_scsynth"}
                or module.startswith(("poser.core.", "poser_scsynth."))
            ):
                continue
            violations.append(f"{path.name}: {module}")
    return violations


def test_package_boundary() -> None:
    assert _boundary_violations(_source_paths()) == []


def test_boundary_catches_an_adapter_import(tmp_path: Path) -> None:
    """The adapter depends on poser core only: an adapter-library or poser.adapters import is a
    violation, whichever of the two it is."""
    smuggled = tmp_path / "smuggled.py"
    smuggled.write_text(
        "import pedalboard\n"
        "from poser.adapters import loading\n"
        "from poser.core.audio import SAMPLE_RATE\n",
        encoding="utf-8",
        newline="\n",
    )
    assert sorted(_boundary_violations([smuggled])) == [
        f"{smuggled.name}: pedalboard",
        f"{smuggled.name}: poser.adapters",
        f"{smuggled.name}: poser.adapters.loading",
    ]


# The shipped voice's bytes are part of every identity it feeds, so they are pinned.


def test_voice_bytes_are_golden() -> None:
    assert hashlib.sha256(VOICE_BYTES).hexdigest() == (
        "80cb883ae429dd065630a70c9f6efa5725e818f259dc7ed5ceb4428614692263"
    )
    from poser_scsynth.synthdefs import additive_voice, emit

    voice = additive_voice()
    assert emit(voice) == VOICE_BYTES
    for ugen in voice.ugens:
        assert all(rate == ugen.rate for rate in ugen.outputs), ugen


def test_boundary_catches_a_pedalboard_import(tmp_path: Path) -> None:
    smuggled = tmp_path / "smuggled.py"
    smuggled.write_text(
        "import pedalboard\nfrom poser.core.audio import SAMPLE_RATE\n",
        encoding="utf-8",
        newline="\n",
    )
    assert _boundary_violations([smuggled]) == [f"{smuggled.name}: pedalboard"]


# The guide composes into a workspace without the plugins, as the build law demands.


def test_guide_composes_into_a_scratch_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from poser.cli.guide import GUIDE_NAME
    from poser.cli.guide import main as guide_main
    from poser.cli.init_workspace import main as init_main

    monkeypatch.chdir(tmp_path)
    plugin = tmp_path / "Surge XT.vst3"
    plugin.mkdir()
    assert init_main(["--setup", "surge", "--plugin-path", str(plugin)]) == 0
    config = tmp_path / "poser.toml"
    config.write_text(
        "[instruments.sc]\n"
        'adapter = "poser_scsynth.instrument:create"\n'
        f"scsynth = '{tmp_path / 'missing-scsynth'}'\n"
        'guide = "The built-in sound is `sc:builtin/additive-voice`."\n',
        encoding="utf-8",
        newline="\n",
    )

    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("guide composition attempted external work")

    import socket

    import pedalboard
    import poser_scsynth

    package_guide = Path(poser_scsynth.__file__).with_name("guide.md").read_text(encoding="utf-8")
    monkeypatch.setattr(subprocess, "Popen", fail)
    monkeypatch.setattr(socket, "create_connection", fail)
    for name in ("load_plugin", "VST3Plugin", "AudioUnitPlugin"):
        monkeypatch.setattr(pedalboard, name, fail, raising=False)
    assert guide_main([]) == 0
    guide = (tmp_path / GUIDE_NAME).read_text(encoding="utf-8")
    assert package_guide.strip() in guide
    assert "sc:builtin/additive-voice" in guide
    assert "`sc` (poser_scsynth.instrument:create)" in guide
    assert 'sound="sc"' in guide
    assert "Surge XT" not in guide
