"""The Pedalboard instrument on the plugins installed on this machine. Deselected by default."""

import base64
import dataclasses
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import override

import numpy as np
import pytest
from contracts import check_instrument_contract
from helpers import (
    CAPTURE_STATE,
    NON_ASCII_DIR,
    REAL_FORMATS,
    HarmonicMetrics,
    assert_sine_saw_pair,
    fxp_bytes,
    harmonic_metrics,
    real_composition,
    real_pedalboard_instruments,
    render_without_restoring_state,
    require_instrument,
    strongest_hz,
    tracks_of,
)

from poser.adapters.filestore import FileRenderStore
from poser.adapters.filesystem import native
from poser.adapters.isolation import WorkerPool
from poser.adapters.pedalboard import instrument as instrument_module
from poser.adapters.pedalboard.config import (
    LOAD,
    MAX_CALL_SAMPLES,
    RENDER,
    RENDER_CHUNK_SAMPLES,
    PedalboardLimits,
    from_options,
)
from poser.adapters.pedalboard.formats import SavedFormat, SavedSound
from poser.adapters.pedalboard.instrument import (
    PedalboardInstrument,
    payload_state,
    plugin_version,
)
from poser.adapters.pedalboard.plugin_files import windows_binary
from poser.adapters.pedalboard.state import component_state
from poser.core.audio import SAMPLE_RATE, SILENCE_DBFS, Audio, measure_peak_dbfs, read_raw_audio
from poser.core.loading import LoadedSong
from poser.core.names import Identifier, SongId, Suffix
from poser.core.performance import (
    Control,
    NoteOff,
    NoteOn,
    Performance,
    perform,
    performance_to_data,
)
from poser.core.ports import EffectRenderRequest, RenderRequest, ResolvedEffect, ResolvedSound
from poser.core.rendering import late_start_s, render_song
from poser.core.song import Note, Song, Track
from poser.core.sounds import SoundRef
from poser.core.statuses import StemStatus
from poser.core.watching import Watcher
from poser.reference_setups.surge.showcase import build as showcase

pytestmark = pytest.mark.real_plugins

SHORT = Performance(27, (NoteOn(0, 0, 60, 100), NoteOff(20, 0)))


def render(
    instrument: PedalboardInstrument, ref: SoundRef, performance: Performance, path: Path
) -> Audio:
    sound = instrument.resolve(ref)
    assert isinstance(sound, ResolvedSound), sound
    failure = instrument.render(RenderRequest(sound, performance, path))
    assert failure is None, failure
    audio = read_raw_audio(path, performance.samples)
    assert isinstance(audio, Audio), audio
    return audio


def test_each_instrument_meets_the_instrument_contract(tmp_path: Path) -> None:
    for name, instrument in real_pedalboard_instruments(tmp_path).items():
        (tmp_path / name).mkdir()
        check_instrument_contract(instrument, SoundRef(Identifier(name)), tmp_path / name)


def test_a_render_has_exactly_the_performance_s_frames(tmp_path: Path) -> None:
    presets = 0
    for name, instrument in real_pedalboard_instruments(tmp_path).items():
        refs = [entry.ref for entry in instrument.sounds().entries][:2]
        presets += len(refs) - 1
        for index, ref in enumerate(refs):
            audio = render(instrument, ref, SHORT, tmp_path / f"{name}-{index}.npy")
            assert audio.frames == SHORT.samples
    assert presets, "no instrument lists a preset"


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows loads a VST3 from its x64 binary")
def test_a_windows_plugin_loads_from_its_binary_as_from_its_bundle(tmp_path: Path) -> None:
    composition = real_composition(tmp_path)
    pedalboard = {
        name
        for name, instrument in composition.instruments().items()
        if isinstance(instrument, PedalboardInstrument)
    }
    # Long enough for a plugin's latency to pass, unlike SHORT.
    performance = Performance(
        SAMPLE_RATE // 2, (NoteOn(0, 0, 60, 100), NoteOff(SAMPLE_RATE // 4, 0))
    )
    bundles = 0
    for item in composition.config.instruments:
        if item.name not in pedalboard:
            continue
        config = from_options(item.name, item.spec.options, composition.context.root)
        if not config.path.is_dir():
            continue
        bundles += 1
        binary = windows_binary(config.path)
        version = plugin_version(config.path)
        assert version is not None, f"{config.path} has no readable version"
        assert plugin_version(binary) == version
        for index, path in enumerate((config.path, binary)):
            instrument = PedalboardInstrument(
                dataclasses.replace(config, path=path),
                tmp_path / "sounds",
                REAL_FORMATS,
                native(),
                PedalboardLimits(),
                1.0,
            )
            ref = SoundRef(Identifier(item.name))
            audio = render(instrument, ref, performance, tmp_path / f"{item.name}-{index}.npy")
            assert audio.frames == performance.samples
            assert measure_peak_dbfs(audio.samples) > SILENCE_DBFS, path
    assert bundles, "no Pedalboard instrument names a bundle directory"


def test_a_plugin_loads_from_a_non_ascii_path(tmp_path: Path) -> None:
    """A copy of the `surge` bundle in a folder named in Hangul and a Latin accent loads and
    sounds. Only Surge is copied: a licensed or Audio Unit plugin may refuse to load from a copy."""
    composition = real_composition(tmp_path)
    item = require_instrument(composition, "surge")
    config = from_options(item.name, item.spec.options, composition.context.root)
    if not (config.path.is_dir() and config.path.suffix == ".vst3"):
        pytest.skip(f"the 'surge' instrument's path {config.path} is not a .vst3 bundle")
    # Windows loads the binary named after the bundle, so the copy keeps the bundle's name.
    copy = tmp_path / NON_ASCII_DIR / config.path.name
    shutil.copytree(config.path, copy, symlinks=True)
    instrument = PedalboardInstrument(
        dataclasses.replace(config, path=copy),
        tmp_path / "sounds",
        REAL_FORMATS,
        native(),
        PedalboardLimits(),
        1.0,
    )
    # Long enough for a plugin's latency to pass, unlike SHORT.
    performance = Performance(
        SAMPLE_RATE // 2, (NoteOn(0, 0, 60, 100), NoteOff(SAMPLE_RATE // 4, 0))
    )
    audio = render(instrument, SoundRef(Identifier("surge")), performance, tmp_path / "copy.npy")
    assert audio.frames == performance.samples
    assert measure_peak_dbfs(audio.samples) > SILENCE_DBFS


@pytest.mark.parametrize(
    "delay_samples", [0, SAMPLE_RATE // 2], ids=["first-note", "authored-silence"]
)
def test_surge_restored_preset_keeps_its_first_note(tmp_path: Path, delay_samples: int) -> None:
    instrument = real_pedalboard_instruments(tmp_path).get("surge")
    if instrument is None:
        pytest.skip("the root poser.toml has no Pedalboard Surge instrument named 'surge'")
    song = showcase()
    bass = next(track for track in tracks_of(song) if track.name == "bass")
    full = perform(song.graph(), bass)
    prefix = Performance(
        4 * SAMPLE_RATE, tuple(event for event in full.events if event.sample < 4 * SAMPLE_RATE)
    )
    performance = Performance(
        prefix.samples + delay_samples,
        tuple(
            dataclasses.replace(event, sample=event.sample + delay_samples)
            for event in prefix.events
        ),
    )
    first = next(event for event in performance.events if isinstance(event, NoteOn))
    off = next(
        event
        for event in performance.events
        if isinstance(event, NoteOff) and event.voice == first.voice and event.sample > first.sample
    )
    sound = instrument.resolve(bass.sound_ref)
    assert isinstance(sound, ResolvedSound), sound
    path = tmp_path / "first-note.npy"
    # Exercise the actual adapter once: core retries or a diagnostic wrapper must not hide a miss.
    failure = instrument.render(RenderRequest(sound, performance, path, attempt=1))
    assert failure is None, failure
    audio = read_raw_audio(path, performance.samples)
    assert isinstance(audio, Audio), audio
    assert audio.frames == performance.samples
    assert measure_peak_dbfs(audio.samples[:, first.sample : off.sample]) > SILENCE_DBFS
    assert late_start_s(audio.samples, performance) is None
    if delay_samples:
        assert measure_peak_dbfs(audio.samples[:, : first.sample]) < -100


def test_surge_factory_presets_take_effect_headlessly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instrument = real_pedalboard_instruments(tmp_path).get("surge")
    if instrument is None:
        pytest.skip("the root poser.toml has no Pedalboard Surge instrument named 'surge'")
    sine = instrument.resolve(SoundRef(Identifier("surge"), "presets/Templates/Init Sine"))
    saw = instrument.resolve(SoundRef(Identifier("surge"), "presets/Templates/Init Saw"))
    assert isinstance(sine, ResolvedSound), sine
    assert isinstance(saw, ResolvedSound), saw
    sine_state, saw_state = payload_state(sine.payload), payload_state(saw.payload)
    assert sine_state, "Init Sine must resolve to nonempty state"
    assert saw_state, "Init Saw must resolve to nonempty state"
    assert sine_state != saw_state
    assert sine.payload != saw.payload
    assert sine.identity != saw.identity

    composition = real_composition(tmp_path)
    spec = next(item for item in composition.config.instruments if item.name == "surge")
    config = from_options(spec.name, spec.spec.options, composition.context.root)
    versions = f"pedalboard {metadata.version('pedalboard')}, Surge {plugin_version(config.path)}"
    print(f"headless factory preset selection: {versions}")
    # A4 is held throughout the 0.2-1.2 s analysis window; every request is a fresh attempt 1.
    performance = Performance(
        2 * SAMPLE_RATE, (NoteOn(0, 0, 69, 100), NoteOff(3 * SAMPLE_RATE // 2, 0))
    )

    def measure(sound: ResolvedSound, label: str) -> HarmonicMetrics:
        path = tmp_path / f"{label}.npy"
        failure = instrument.render(RenderRequest(sound, performance, path, attempt=1))
        assert failure is None, f"{label}: {failure}"
        audio = read_raw_audio(path, performance.samples)
        assert isinstance(audio, Audio), f"{label}: {audio}"
        assert audio.frames == performance.samples, label
        assert np.isfinite(audio.samples).all(), label
        peak = measure_peak_dbfs(audio.samples)
        assert peak > SILENCE_DBFS, f"{label}: peak {peak:.2f} dBFS"
        metrics = harmonic_metrics(audio.samples)
        print(
            f"{label} {sound.ref}: frames={audio.frames}, peak={peak:.2f} dBFS, "
            f"window RMS={metrics.rms_dbfs:.2f} dBFS, f0={metrics.fundamental_hz:.2f} Hz, "
            f"P1/total={metrics.fundamental_fraction:.4f}, H2/P1={metrics.h2_db:.2f} dB"
        )
        return metrics

    first_sine = measure(sine, "sine-first")
    selected_saw = measure(saw, "saw")
    last_sine = measure(sine, "sine-again")
    assert_sine_saw_pair(first_sine, selected_saw)
    assert_sine_saw_pair(last_sine, selected_saw)

    # Route only these two requests to an importable CHILD target, never replace isolation.
    # The context restores both routing and the complete inherited PYTHONPATH on exit.
    pythonpath = str(Path(__file__).resolve().parent)
    inherited = os.environ.get("PYTHONPATH")
    if inherited is not None:
        pythonpath += os.pathsep + inherited
    with monkeypatch.context() as patch:
        patch.setenv("PYTHONPATH", pythonpath)
        patch.setattr(instrument_module, "render_job", render_without_restoring_state)
        ignored_sine = measure(sine, "ignored-sine")
        ignored_saw = measure(saw, "ignored-saw")
    # Both controls must render and pass ALL health checks before semantic rejection counts.
    with pytest.raises(AssertionError, match=r"^harmonic class:"):
        assert_sine_saw_pair(ignored_sine, ignored_saw)


# Runs in a subprocess, so plugin code stays out of the test process. Renders one performance on
# a new instance, prepared as `render_fresh` prepares it, and saves the audio with the number of
# plugin calls it made. "single" makes one plugin call over the whole performance; "unbatched"
# is `render_fresh` with batching off, one call per chunk, the renderer before this phase; and
# "batched" is `render_fresh` as production renders.
RENDER_ONCE = """
import json
import sys
import numpy as np
from poser.adapters.pedalboard.state import decode_state
from poser.adapters.pedalboard.worker import (
    BUFFER_SIZE,
    load,
    performance_messages,
    render_duration_s,
    render_fresh,
)
from poser.core.audio import SAMPLE_RATE
from poser.core.performance import performance_from_data

mode, out = sys.argv[1], sys.argv[2]
job = json.load(open(sys.argv[3], encoding="utf-8"))
state = decode_state(job["state"])
performance = performance_from_data(job["performance"])
if mode == "single":
    plugin = load(job["path"], None, state)
    shape = dict(sample_rate=SAMPLE_RATE, num_channels=2, buffer_size=BUFFER_SIZE, reset=False)
    plugin([], duration=render_duration_s(BUFFER_SIZE), **shape)
    # One call over the whole performance, which `render_fresh` never makes. This length is
    # short enough for Pedalboard's 32-bit duration to give the exact frame count.
    audio = plugin(
        performance_messages(performance.events, 0, {}),
        duration=(performance.samples + 0.5) / SAMPLE_RATE,
        **shape,
    )
    calls = 1
else:
    ends = []

    def report(phase, done=0, total=None):
        if phase == "render":
            ends.append(done)

    audio = render_fresh(
        job["path"],
        None,
        state,
        performance,
        report,
        batched=(mode == "batched"),
    )
    # One marker before the first call, then one after each call.
    calls = len(ends) - 1
assert isinstance(audio, np.ndarray), audio
np.save(out, audio)
print(json.dumps({"calls": calls}))
"""


def test_a_batched_render_equals_one_plugin_call_bit_for_bit(tmp_path: Path) -> None:
    """Surge XT's `Init Sine` renders the same samples in batched calls as in one plugin call.

    Two single calls are compared first: a patch that does not repeat cannot show that batching
    changes nothing, so that is a failure naming the cause, and another repeatable patch must
    take its place. A skip would leave the batching unchecked.
    """
    composition = real_composition(tmp_path)
    spec = require_instrument(composition, "surge")
    config = from_options(spec.name, spec.spec.options, composition.context.root)
    instrument = real_pedalboard_instruments(tmp_path)["surge"]
    sine = instrument.resolve(SoundRef(Identifier("surge"), "presets/Templates/Init Sine"))
    assert isinstance(sine, ResolvedSound), sine
    state = payload_state(sine.payload)
    assert state, "Init Sine must resolve to nonempty state"

    chunk = RENDER_CHUNK_SAMPLES
    samples = 6 * SAMPLE_RATE
    assert samples > 6 * chunk
    # Notes and controller changes on the last sample of a chunk and the first of the next, notes
    # held across one and across several boundaries, and a chord sounding over a boundary.
    performance = Performance(
        samples,
        (
            Control(0, 1, 0),
            NoteOn(0, 0, 57, 100),
            Control(chunk - 1, 1, 40),
            NoteOn(chunk - 1, 1, 64, 90),
            NoteOff(chunk, 0),
            Control(chunk, 1, 90),
            NoteOn(chunk + 20000, 2, 69, 110),
            NoteOff(2 * chunk - 1, 1),
            Control(2 * chunk - 1, 74, 20),
            Control(2 * chunk, 74, 110),
            NoteOn(2 * chunk, 3, 61, 80),
            Control(3 * chunk + 7, 1, 127),
            NoteOff(4 * chunk + 100, 2),
            NoteOff(5 * chunk - 1, 3),
            NoteOn(5 * chunk - 1, 4, 72, 100),
            Control(5 * chunk, 1, 0),
            NoteOff(6 * chunk, 4),
            NoteOn(6 * chunk, 5, 45, 100),
            NoteOff(samples - 1, 5),
        ),
    )
    job_path = tmp_path / "job.json"
    job_path.write_text(
        json.dumps(
            {
                "path": str(config.path),
                "state": state,
                "performance": performance_to_data(performance),
            }
        ),
        encoding="utf-8",
        newline="\n",
    )

    def rendered(mode: str, label: str) -> tuple[np.ndarray, int]:
        out = tmp_path / f"{label}.npy"
        run = subprocess.run(
            [sys.executable, "-c", RENDER_ONCE, mode, str(out), str(job_path)],
            check=True,
            timeout=300,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        audio = np.load(out)
        assert audio.shape == (2, samples), label
        assert audio.dtype == np.float32, label
        return audio, json.loads(run.stdout.strip().splitlines()[-1])["calls"]

    first, _ = rendered("single", "single-first")
    second, _ = rendered("single", "single-again")
    batched, calls = rendered("batched", "batched")

    versions = f"pedalboard {metadata.version('pedalboard')}, Surge {plugin_version(config.path)}"
    assert measure_peak_dbfs(first) > SILENCE_DBFS, "Init Sine is silent"
    # Every chunk sounds, so every chunk boundary is compared on audible samples.
    for start in range(0, samples, chunk):
        assert measure_peak_dbfs(first[:, start : start + chunk]) > SILENCE_DBFS, start
    assert np.array_equal(first, second), (
        f"Init Sine does not repeat between two single plugin calls ({versions}), so it cannot "
        "show whether batching changes the audio; name another repeatable patch for this test"
    )
    assert calls < samples // chunk, (
        f"the render made {calls} calls for {samples // chunk} chunks ({versions}), so batching "
        "did not engage"
    )
    differing = np.flatnonzero(np.any(batched != first, axis=0))
    assert differing.size == 0, (
        f"the batched render differs from one plugin call at {differing.size} samples, first at "
        f"sample {int(differing[0])} ({versions})"
    )


def test_a_batched_render_is_byte_identical_to_one_call_per_chunk(tmp_path: Path) -> None:
    """The phase gate: with a real stateful plugin, batching produces the phase's reference
    bytes exactly.

    A controller ramp runs through every chunk of the first capped call, so its last event sits
    more than 20 s into a 31.7 s call, where the float32 time truncation is the live risk; a
    note is held across the span cut; and the tail batches into one event-free fill. The
    unbatched path is the renderer before this phase, one call per chunk. A plugin whose sound
    is not continuous across call boundaries fails here, and that is a material finding, not a
    test to weaken.
    """
    composition = real_composition(tmp_path)
    spec = require_instrument(composition, "surge")
    config = from_options(spec.name, spec.spec.options, composition.context.root)
    instrument = real_pedalboard_instruments(tmp_path)["surge"]
    sine = instrument.resolve(SoundRef(Identifier("surge"), "presets/Templates/Init Sine"))
    assert isinstance(sine, ResolvedSound), sine
    state = payload_state(sine.payload)
    assert state, "Init Sine must resolve to nonempty state"

    chunk = RENDER_CHUNK_SAMPLES
    cap = MAX_CALL_SAMPLES
    chunks = cap // chunk
    samples = 2 * cap + 700
    late = (chunks - 1) * chunk + chunk // 2
    assert late > 20 * SAMPLE_RATE, "the fixture's late event must sit over 20 s into its call"
    performance = Performance(
        samples,
        (
            Control(0, 1, 0),
            NoteOn(0, 0, 57, 100),
            *(Control(k * chunk + chunk // 2, 74, 20 + k) for k in range(chunks)),
            NoteOn(cap, 1, 61, 80),
            NoteOff(cap + chunk + 5, 0),
            NoteOff(samples - 1, 1),
        ),
    )
    job_path = tmp_path / "job.json"
    job_path.write_text(
        json.dumps(
            {
                "path": str(config.path),
                "state": state,
                "performance": performance_to_data(performance),
            }
        ),
        encoding="utf-8",
        newline="\n",
    )

    def rendered(mode: str, label: str) -> tuple[np.ndarray, int]:
        out = tmp_path / f"{label}.npy"
        run = subprocess.run(
            [sys.executable, "-c", RENDER_ONCE, mode, str(out), str(job_path)],
            check=True,
            timeout=600,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        audio = np.load(out)
        assert audio.shape == (2, samples), label
        assert audio.dtype == np.float32, label
        return audio, json.loads(run.stdout.strip().splitlines()[-1])["calls"]

    unbatched, unbatched_calls = rendered("unbatched", "unbatched")
    batched, batched_calls = rendered("batched", "batched")
    batched_again, _ = rendered("batched", "batched-again")

    versions = f"pedalboard {metadata.version('pedalboard')}, Surge {plugin_version(config.path)}"
    # The batched structure: one capped cluster call with the late ramp event, one cluster for
    # the notes at the cut, then event-free fills. Per chunk, the reference made one call each.
    assert batched_calls == 4, f"the batched render made {batched_calls} calls ({versions})"
    assert unbatched_calls == (samples + chunk - 1) // chunk, (
        f"the unbatched reference made {unbatched_calls} calls ({versions})"
    )
    # Both paths sound in every call window, so the cuts compare on audible samples.
    for start, end in ((0, cap), (cap, cap + 2 * chunk), (cap + 2 * chunk, samples)):
        window = batched[:, start:end]
        assert measure_peak_dbfs(window) > SILENCE_DBFS, (start, end)
    assert np.array_equal(batched, batched_again), (
        f"the batched render does not repeat between two runs ({versions}), so it cannot show "
        "whether batching changed the audio"
    )
    differing = np.flatnonzero(np.any(batched != unbatched, axis=0))
    assert differing.size == 0, (
        f"the batched render differs from one call per chunk at {differing.size} samples, first "
        f"at sample {int(differing[0])} ({versions}): the plugin's sound is not continuous "
        "across batched call boundaries, which is a material finding, not a test to weaken"
    )


def captured_state(instrument_path: Path, tmp_path: Path) -> bytes:
    state_file = tmp_path / "state.b64"
    subprocess.run(
        [sys.executable, "-c", CAPTURE_STATE, str(instrument_path), str(state_file)],
        check=True,
        timeout=120,
    )
    return base64.b64decode(state_file.read_text(encoding="utf-8"))


def test_a_captured_state_reaches_the_render(tmp_path: Path) -> None:
    sounds_dir = tmp_path / "sounds"
    composition = real_composition(tmp_path)
    spec = require_instrument(composition, "surge")
    config = from_options(spec.name, spec.spec.options, composition.context.root)
    state = captured_state(config.path, tmp_path)

    # As save-sound stores it.
    (sounds_dir / config.name).mkdir(parents=True)
    saved = SavedFormat()
    sound = SavedSound("three octaves down", state)
    saved.write_sound(native(), sounds_dir / config.name / f"low{saved.suffix}", sound)
    # As an installed preset holds it.
    presets = tmp_path / "presets"
    (presets / "Test").mkdir(parents=True)
    (presets / "Test" / "low.fxp").write_bytes(fxp_bytes(component_state(state), name="low"))
    surge = PedalboardInstrument(
        dataclasses.replace(config, sources={Identifier("test"): presets}),
        sounds_dir,
        REAL_FORMATS,
        native(),
        PedalboardLimits(),
        1.0,
    )

    song = Song(bpm=60, tracks=(Track("lead", "surge", (Note(0, 60, 1.5, 100),)),))
    performance = perform(song.graph(), tracks_of(song)[0])
    default = render(surge, SoundRef(config.name), performance, tmp_path / "default.npy")
    low = render(surge, SoundRef(config.name, "saved/low"), performance, tmp_path / "saved.npy")
    preset_ref = SoundRef(config.name, "test/Test/low")
    preset = render(surge, preset_ref, performance, tmp_path / "preset.npy")

    assert strongest_hz(default.samples) == pytest.approx(262, abs=5)
    assert strongest_hz(low.samples) == pytest.approx(33, abs=3)
    assert strongest_hz(preset.samples) == pytest.approx(33, abs=3)


@pytest.mark.parametrize(
    "preset", ["presets/Bass/BA Ampology [CFA]", "presets/Leads/LD A Bit of Luck [SD]"]
)
def test_a_long_release_preset_is_silent_until_its_note(tmp_path: Path, preset: str) -> None:
    """A long-release preset stays silent until its first note.

    Surge never plays the stray note this test guards against, so only Serum reproduces it;
    `test_surge_restored_preset_keeps_its_first_note` covers Surge's silence before the note.
    """
    composition = real_composition(tmp_path)
    spec = require_instrument(composition, "serum")
    config = from_options(spec.name, spec.spec.options, composition.context.root)
    serum = PedalboardInstrument(
        config, tmp_path / "sounds", REAL_FORMATS, native(), PedalboardLimits(), 1.0
    )
    note_on = NoteOn(SAMPLE_RATE // 2, 0, 48, 100)
    performance = Performance(3 * SAMPLE_RATE // 2, (note_on, NoteOff(SAMPLE_RATE, 0)))
    first = note_on.sample

    audio = render(serum, SoundRef(config.name, preset), performance, tmp_path / "out.npy")

    versions = f"pedalboard {metadata.version('pedalboard')}, plugin {plugin_version(config.path)}"
    before = measure_peak_dbfs(audio.samples[:, :first])
    after = measure_peak_dbfs(audio.samples[:, first:])
    assert before < -100, f"{preset} sounds before its note at {before:.1f} dBFS ({versions})"
    assert after > SILENCE_DBFS, (
        f"{preset} is silent after its note at {after:.1f} dBFS ({versions})"
    )


def test_each_effect_renders_as_many_frames_as_it_is_given(tmp_path: Path) -> None:
    """A configured effect loads and returns exactly the frames it was given.

    Whether two renders agree is the plugin's, as for an instrument: Surge XT Effects differs in
    its last bits between renders on Windows. Poser's part, a fresh instance in a fresh worker
    given the same input each time, is checked with a native effect in `test_pedalboard.py`.
    """
    composition = real_composition(tmp_path)
    effects = composition.effects()
    if not effects:
        pytest.skip("the root poser.toml names no [effects] recipes")
    audio_in = Audio(np.full((2, SAMPLE_RATE), 0.5, dtype=np.float32))
    for name, effect in effects.items():
        resolved = effect.resolve(name)
        assert isinstance(resolved, ResolvedEffect), resolved
        output = tmp_path / f"{name}.npy"
        failure = effect.render(EffectRenderRequest(audio_in, resolved, output))
        assert failure is None, f"{name}: {failure}"
        rendered = read_raw_audio(output, SAMPLE_RATE)
        assert isinstance(rendered, Audio), f"{name}: {rendered}"


def _surge_instrument(tmp_path: Path) -> PedalboardInstrument:
    """The root poser.toml's Surge instrument, or a skip."""
    instrument = real_pedalboard_instruments(tmp_path).get("surge")
    if instrument is None:
        pytest.skip("the root poser.toml has no Pedalboard Surge instrument named 'surge'")
    return instrument


def _render_pooled(
    instrument: PedalboardInstrument,
    sound: ResolvedSound,
    performance: Performance,
    path: Path,
    pool: WorkerPool,
) -> None:
    failure = instrument.render(RenderRequest(sound, performance, path, workers=pool))
    assert failure is None, failure


def _render_fresh(
    instrument: PedalboardInstrument, sound: ResolvedSound, performance: Performance, path: Path
) -> None:
    # Outside a song session there is no owner to build a pool, so a request without one is
    # the fresh one-shot path.
    failure = instrument.render(RenderRequest(sound, performance, path))
    assert failure is None, failure


def test_three_renders_load_the_plugin_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The phase's amortization verdict for this machine's reference plugin.

    The gate: `keep = true` is what lets a worker serve later renders without loading, and
    the runtime probe must find restoring onto the kept instance byte-exact. Surge XT fails
    both -- its oscillators run on a per-instance phase, so a restored instance's bytes
    differ from a fresh load's -- so the verdict here is the fallback: every render loads
    fresh, in the pooled process, and still amortizes the interpreter and its imports. The
    probe and the load-once success path are exercised by the plugin-free worker tests.
    """
    instrument = _surge_instrument(tmp_path)
    sound = instrument.resolve(SoundRef(Identifier("surge"), "presets/Templates/Init Sine"))
    assert isinstance(sound, ResolvedSound), sound
    performance = Performance(SAMPLE_RATE, (NoteOn(0, 0, 60, 100), NoteOff(SAMPLE_RATE // 2, 0)))
    phases: list[str] = []
    watcher_mark = Watcher.mark

    def counting_mark(
        watcher: Watcher, phase: str, done: int, total: int | None, now: float
    ) -> None:
        phases.append(phase)
        watcher_mark(watcher, phase, done, total, now)

    monkeypatch.setattr(Watcher, "mark", counting_mark)
    pool = WorkerPool()
    try:
        for index in range(3):
            _render_pooled(instrument, sound, performance, tmp_path / f"{index}.npy", pool)
    finally:
        pool.close()
    assert phases.count(LOAD) == 3  # the fallback verdict: one fresh load per render
    assert phases.count(RENDER) >= 3  # every job still rendered


def test_a_pooled_render_is_byte_identical_to_the_fresh_path(tmp_path: Path) -> None:
    """Byte-identity, same preset: the gate every pooled render must pass.

    A preset, as the batching tests render: Surge's default patch starts its oscillators at a
    per-instance phase, so no two fresh instances of it repeat, and it cannot judge any path.
    """
    instrument = _surge_instrument(tmp_path)
    sound = instrument.resolve(SoundRef(Identifier("surge"), "presets/Templates/Init Sine"))
    assert isinstance(sound, ResolvedSound), sound
    performance = Performance(SAMPLE_RATE, (NoteOn(0, 0, 60, 100), NoteOff(SAMPLE_RATE // 2, 0)))
    pooled_path, fresh_path = tmp_path / "pooled.npy", tmp_path / "fresh.npy"
    pool = WorkerPool()
    try:
        _render_pooled(instrument, sound, performance, pooled_path, pool)
    finally:
        pool.close()
    _render_fresh(instrument, sound, performance, fresh_path)
    assert pooled_path.read_bytes() == fresh_path.read_bytes()


def test_a_warm_worker_serves_a_different_preset_byte_identically(tmp_path: Path) -> None:
    """Byte-identity, warm worker, different presets: the test that catches unsafe DSP-state
    and preset re-application. One warm worker serves both presets serially, and both stems
    are byte-identical to their fresh-path renders.

    Both presets repeat between fresh instances, as the batching tests require: Surge's Init
    Saw and the default patch start their oscillators at a per-instance phase, so no two
    fresh instances of them repeat and they cannot judge any path.
    """
    instrument = _surge_instrument(tmp_path)
    sine = instrument.resolve(SoundRef(Identifier("surge"), "presets/Templates/Init Sine"))
    saw = instrument.resolve(SoundRef(Identifier("surge"), "presets/Templates/Init FM2"))
    assert isinstance(sine, ResolvedSound), sine
    assert isinstance(saw, ResolvedSound), saw
    performance = Performance(SAMPLE_RATE, (NoteOn(0, 0, 69, 100), NoteOff(SAMPLE_RATE // 2, 0)))
    pooled = tmp_path / "pooled"
    pooled.mkdir()
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    pool = WorkerPool()
    try:
        _render_pooled(instrument, sine, performance, pooled / "sine.npy", pool)
        _render_pooled(instrument, saw, performance, pooled / "saw.npy", pool)
    finally:
        pool.close()
    _render_fresh(instrument, sine, performance, fresh / "sine.npy")
    _render_fresh(instrument, saw, performance, fresh / "saw.npy")
    assert (pooled / "sine.npy").read_bytes() == (fresh / "sine.npy").read_bytes()
    assert (pooled / "saw.npy").read_bytes() == (fresh / "saw.npy").read_bytes()


FOUR_TRACK_SINE = "presets/Templates/Init Sine"
SUMMARY_WALL = re.compile(r"rendered 4 units .* in (\d+\.\d)s ")


def _counting_pool() -> tuple[Callable[[], WorkerPool], dict[str, int]]:
    """A workers factory whose CountingPool records being built and closed, so the test proves
    its units went through the pool a run registers and that the session closed it."""
    seen = {"built": 0, "closed": 0}

    class CountingPool(WorkerPool):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # ty: ignore[invalid-argument-type]
            seen["built"] += 1

        @override
        def close(self) -> None:
            seen["closed"] += 1
            super().close()

    def factory() -> WorkerPool:
        return CountingPool()

    return factory, seen


def _four_track_song() -> Song:
    """Four units over four plugin-set keys -- one bundle and three copies of it, each a
    distinct pool key -- so a concurrent run serves one unit per worker; each track's pitch
    makes its unit distinct."""
    sine = FOUR_TRACK_SINE
    voices = (("lead", 57), ("bass", 60), ("alto", 62), ("tenor", 64))
    return Song(
        120,
        tuple(
            Track(name, f"voice{index}:{sine}", (Note(0, pitch, 2, 100),))
            for index, (name, pitch) in enumerate(voices)
        ),
    )


def test_four_tracks_render_concurrently_byte_identically_and_faster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The headline claim: a four-track real-plugin song renders through the pool under
    concurrency without deadlock or corruption, leaves stems byte-identical to a serial run's,
    and finishes in well under the serial wall time for the same units.

    The song's four units span four plugin-set keys -- the Surge bundle and three copies of
    it -- so the run's pool serves four workers at once, one per key, and the executor
    dispatches all four units together. The threshold is generous: parallelism quarters the
    per-worker queue here, and 0.85x fails only when the run has gone serial.
    """
    composition = real_composition(tmp_path)
    spec = require_instrument(composition, "surge")
    config = from_options(spec.name, spec.spec.options, composition.context.root)
    if not config.path.is_dir():
        pytest.skip(f"the 'surge' instrument's path {config.path} is not a plugin bundle")
    paths = [config.path]
    for index in range(1, 4):
        copy = tmp_path / f"surge-copy-{index}.vst3"
        shutil.copytree(config.path, copy, symlinks=True)
        paths.append(copy)
    voices = {
        Identifier(f"voice{index}"): PedalboardInstrument(
            dataclasses.replace(config, path=path),
            tmp_path / "sounds",
            REAL_FORMATS,
            native(),
            PedalboardLimits(),
            1.0,
        )
        for index, path in enumerate(paths)
    }
    keys = [instrument._pool_key() for instrument in voices.values()]
    assert len(set(keys)) == 4  # Four keys: four workers can serve at once.
    workers_factory, pool_seen = _counting_pool()
    song = _four_track_song()
    song_id = SongId("songs/four.yaml")

    def run(label: str, concurrency: int) -> tuple[float, Path]:
        """Render the song once, and return the summary line's wall seconds and the song's
        directory, so the two runs' stores can be compared."""
        renders = FileRenderStore(tmp_path / label, Suffix(".wav"), native())
        results = render_song(
            LoadedSong(song),
            renders,
            song_id,
            voices,
            composition.audio_files(),
            scratch=composition.context.scratch,
            force=False,
            concurrency=concurrency,
            workers_factory=workers_factory,
            decoders=(),
            song_dir=Path(),
        )
        # The wall time is the phase-1 summary line's own field, not a second stopwatch.
        found = SUMMARY_WALL.search(capsys.readouterr().out)
        assert found is not None, f"{label}: no summary line"
        assert all(result.status is StemStatus.RENDERED for result in results), (label, results)
        return float(found.group(1)), renders.song(song_id)._directory

    serial_wall, serial_dir = run("serial", 1)
    parallel_wall, parallel_dir = run("parallel", 4)
    print(
        f"four tracks, serial {serial_wall:.1f}s, parallel {parallel_wall:.1f}s "
        f"({parallel_wall / serial_wall:.2f}x serial)"
    )

    # Both runs rendered through the pool their factory built, and each session closed its
    # own registration.
    assert pool_seen["built"] == 2
    assert pool_seen["closed"] == 2
    # Byte-identity: every unit's stem the serial run kept, the parallel run kept identically.
    for key_directory in sorted((serial_dir / "objects").iterdir()):
        stems = sorted(path.name for path in key_directory.iterdir() if path.name != "meta.json")
        twin = parallel_dir / "objects" / key_directory.name
        assert twin.is_dir(), key_directory.name
        for stem in stems:
            assert (key_directory / stem).read_bytes() == (twin / stem).read_bytes(), stem
    # The headline: concurrent wall time is clearly under the serial wall time.
    assert parallel_wall < 0.85 * serial_wall, (serial_wall, parallel_wall)
