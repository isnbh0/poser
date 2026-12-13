"""Tests for the gain mixer, the standard measurer, and the spectrogram visualizer."""

import math
import warnings
from pathlib import Path

import numpy as np
import pyloudnorm
import pytest
from contracts import check_measurer_contract, check_mixer_contract, check_visualizer_contract
from scipy import signal

from poser.adapters.measuring import (
    _TRUE_PEAK_FILTER,
    TRUE_PEAK_CHUNK_FRAMES,
    StandardMeasurer,
    bands_db,
)
from poser.adapters.mixing import GainMixer
from poser.adapters.spectrogram import SPECGRAM_NFFT, SpectrogramVisualizer, spectrogram_figure
from poser.core.analysis import measure
from poser.core.audio import FLOOR_DBFS, NUM_CHANNELS, SAMPLE_RATE, Audio
from poser.core.names import TrackName
from poser.core.ports import MixInput
from poser.core.report import BANDS, Levels, level_spans
from poser.core.song import Note, Song, Track
from poser.core.timeline import Seconds

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def sine(frequency: float, seconds: float, amplitude: float = 1.0) -> np.ndarray:
    tone = amplitude * np.sin(
        2 * np.pi * frequency * np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    )
    return np.stack([tone, tone]).astype(np.float32)


def test_analysis_adapters_meet_their_contracts(tmp_path: Path) -> None:
    check_mixer_contract(GainMixer())
    check_measurer_contract(StandardMeasurer())
    check_visualizer_contract(SpectrogramVisualizer(), tmp_path)


def test_gain_mixer_sums_stems_after_their_gains() -> None:
    rng = np.random.default_rng(0)
    frames = 1000
    stems = [rng.uniform(-1, 1, (NUM_CHANNELS, frames)).astype(np.float32) for _ in range(3)]
    gains = [0.0, -6.0, 3.5]
    inputs = [
        MixInput(TrackName(f"t{index}"), Audio(stem), gain)
        for index, (stem, gain) in enumerate(zip(stems, gains, strict=True))
    ]
    expected = sum(
        stem.astype(np.float64) * 10 ** (gain / 20) for stem, gain in zip(stems, gains, strict=True)
    )
    mixed = GainMixer().mix(inputs, frames)
    assert mixed.samples.dtype == np.float32
    np.testing.assert_array_equal(mixed.samples, np.asarray(expected).astype(np.float32))


def test_gain_mixer_refuses_a_sum_beyond_float32() -> None:
    loud = Audio(np.full((NUM_CHANNELS, 10), 3e38, dtype=np.float32))
    inputs = [MixInput(TrackName("a"), loud, 12.0), MixInput(TrackName("b"), loud, 12.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="float32 range"):
            GainMixer().mix(inputs, 10)


@pytest.mark.parametrize(
    "stems",
    [
        [(7000.0, 0.5)],
        [(6100.0, 3e38)],
        [(6160.0, 1.0), (6160.0, 1.0)],
        [(6100.0, 3e38), (6100.0, -3e38)],
    ],
    ids=["gain overflows", "product overflows", "sum overflows", "infinities cancel"],
)
def test_gain_mixer_refuses_an_extreme_gain(stems: list[tuple[float, float]]) -> None:
    inputs = [
        MixInput(
            TrackName(f"t{index}"), Audio(np.full((NUM_CHANNELS, 10), value, np.float32)), gain
        )
        for index, (gain, value) in enumerate(stems)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="float32 range"):
            GainMixer().mix(inputs, 10)


@pytest.mark.parametrize(("frequency", "band"), [(100.0, "bass"), (3000.0, "high_mid")])
def test_sine_band_level_leads_every_other_band(frequency: float, band: str) -> None:
    levels = bands_db(sine(frequency, 2.0, 0.5), SAMPLE_RATE)

    assert list(levels) == list(BANDS)
    others = [level for name, level in levels.items() if name != band]
    assert levels[band] >= max(others) + 20


# The values below pin the measurements, so any change to what the measurer reports shows here.


def test_ebu_tech_3341_case_1_measures_minus_23_lufs() -> None:
    # Stereo 1000 Hz sine at -23.0 dBFS per channel, in phase, for 20 seconds.
    levels = measure_levels(sine(1000.0, 20.0, 10 ** (-23.0 / 20)))

    assert levels.integrated_lufs == pytest.approx(-23.0, abs=0.1)


def measure_levels(
    samples: np.ndarray, sample_rate: int = SAMPLE_RATE, spans: tuple[tuple[int, int], ...] = ()
) -> Levels:
    return StandardMeasurer().measure(samples, sample_rate, spans)


def ebu_true_peak_signal(
    divisor: int, amplitude: float, phase_degrees: float, seconds: float = 1.0
) -> np.ndarray:
    """Return a stereo EBU Tech 3341 true-peak test signal at 48 kHz: a sine at fs/divisor with
    a 10 ms raised-cosine fade-in and fade-out."""
    frames = round(seconds * SAMPLE_RATE)
    index = np.arange(frames)
    tone = amplitude * np.sin(2 * np.pi * index / divisor + np.radians(phase_degrees))
    fade = round(0.010 * SAMPLE_RATE)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    envelope = np.ones(frames)
    envelope[:fade] = ramp
    envelope[-fade:] = ramp[::-1]
    return np.stack([tone * envelope] * 2).astype(np.float32)


@pytest.mark.parametrize(
    ("number", "divisor", "amplitude", "phase", "expected"),
    [
        (15, 4, 0.50, 0.0, -6.0),
        (16, 4, 0.50, 45.0, -6.0),
        (17, 6, 0.50, 60.0, -6.0),
        (18, 8, 0.50, 67.5, -6.0),
        (19, 4, math.sqrt(2.0), 45.0, 3.01),
    ],
)
def test_ebu_tech_3341_true_peak_signals(
    number: int, divisor: int, amplitude: float, phase: float, expected: float
) -> None:
    samples = ebu_true_peak_signal(divisor, amplitude, phase)
    levels = measure_levels(samples)

    assert expected - 0.4 <= levels.true_peak_dbtp <= expected + 0.2, f"signal {number}"
    if number == 19:
        # The sample peak is 0 dBFS, so only oversampling finds the +3 dBTP.
        assert float(np.abs(samples).max()) == pytest.approx(1.0, abs=1e-3)
        assert levels.true_peak_dbtp == pytest.approx(3.01, abs=0.05)


def test_true_peak_filter_matches_the_standard_table() -> None:
    taps = _TRUE_PEAK_FILTER
    assert len(taps) == 48
    np.testing.assert_array_equal(taps, taps[::-1])
    # The published coefficients are quantized, so the DC gain is 4 less about 0.1 dB.
    assert float(taps.sum()) == pytest.approx(3.94921875, abs=1e-12)
    # The two center taps straddle 23.5, the group delay.
    assert taps[24] == 0.97216796875
    assert taps[23] == 0.97216796875


def test_digital_silence_has_the_floor_true_peak() -> None:
    levels = measure_levels(np.zeros((2, SAMPLE_RATE), np.float32), spans=((0, 1000),))

    assert levels.true_peak_dbtp == FLOOR_DBFS
    assert levels.spans[0].true_peak_dbtp == FLOOR_DBFS


def test_a_span_true_peak_comes_from_its_own_samples() -> None:
    rng = np.random.default_rng(7)
    samples = np.zeros((2, 6000), np.float32)
    samples[:, 1000:1200] = rng.uniform(-0.9, 0.9, (2, 200))
    samples[:, 3000:3200] = rng.uniform(-0.05, 0.05, (2, 200))
    quiet, loud = (2992, 3208), (992, 1208)

    levels = measure_levels(samples, spans=(quiet, loud))

    for span, level in zip((quiet, loud), levels.spans, strict=True):
        alone = measure_levels(np.ascontiguousarray(samples[:, span[0] : span[1]]))
        assert level.true_peak_dbtp == pytest.approx(alone.true_peak_dbtp, abs=0.1)
    assert levels.spans[0].true_peak_dbtp < levels.true_peak_dbtp - 20


def impulse_span_dbtp(amplitude: float, impulse: int, start: int, end: int) -> float:
    """Return what the standard filter and the sample-peak rule say about the span [start, end)
    of one impulse: output 4n + k of the impulse at j is amplitude * h[k], and the span reads
    outputs 4 * start + 24 through 4 * end + 23, which are k = 4 * (start - j) + 24 and up."""
    low = max(0, 4 * (start - impulse) + 24)
    high = min(len(_TRUE_PEAK_FILTER), 4 * (end - impulse) + 24)
    peak = float(np.abs(_TRUE_PEAK_FILTER[low:high]).max(initial=0.0)) * amplitude
    if start <= impulse < end:
        peak = max(peak, amplitude)
    return 20.0 * math.log10(peak) if peak > 0.0 else FLOOR_DBFS


@pytest.mark.parametrize("impulse", [0, 1000, 1999])
def test_a_span_reads_exactly_the_outputs_between_its_samples(impulse: int) -> None:
    frames = 2000
    samples = np.zeros((2, frames), np.float32)
    samples[:, impulse] = 0.5
    spans = tuple(
        (start, end)
        for start in range(max(0, impulse - 4), min(frames, impulse + 4))
        for end in range(start, min(frames, impulse + 5))
    )

    levels = measure_levels(samples, spans=spans)

    for span, level in zip(spans, levels.spans, strict=True):
        expected = impulse_span_dbtp(0.5, impulse, *span)
        assert level.true_peak_dbtp == pytest.approx(expected, abs=1e-9), span
    assert levels.true_peak_dbtp == pytest.approx(20.0 * math.log10(0.5), abs=1e-9)


def test_each_center_output_belongs_to_the_span_on_its_side() -> None:
    samples = np.zeros((1, 2000), np.float32)
    samples[:, 1000] = 0.5
    center = 0.5 * 0.97216796875

    before, at, after, further = measure_levels(
        samples, spans=((999, 1000), (1000, 1001), (1001, 1002), (998, 999))
    ).spans

    # The center output at time j - 0.125 is the previous span's, and j + 0.125 is the next one's.
    assert before.true_peak_dbtp == pytest.approx(20.0 * math.log10(center), abs=1e-9)
    assert at.true_peak_dbtp == pytest.approx(20.0 * math.log10(0.5), abs=1e-9)
    assert after.true_peak_dbtp < 20.0 * math.log10(center) - 6
    assert further.true_peak_dbtp < 20.0 * math.log10(center) - 6


def test_a_one_frame_signal_reads_its_sample_peak() -> None:
    samples = np.ones((2, 1), np.float32)

    levels = measure_levels(samples, spans=((0, 1),))

    assert levels.true_peak_dbtp == pytest.approx(0.0, abs=1e-9)
    assert levels.spans[0].true_peak_dbtp == pytest.approx(0.0, abs=1e-9)


def test_the_whole_audio_true_peak_is_chunked_without_changing_it() -> None:
    chunk = TRUE_PEAK_CHUNK_FRAMES
    frames = 2 * chunk + 5000
    rng = np.random.default_rng(11)
    samples = rng.uniform(-0.1, 0.1, (2, frames)).astype(np.float32)
    samples[:, chunk - 1 : chunk + 1] = 0.8  # An inter-sample peak across a chunk boundary.

    levels = measure_levels(samples)

    full = signal.upfirdn(_TRUE_PEAK_FILTER, samples.astype(np.float64), up=4, axis=1)
    oversampled = np.abs(full[:, 24 : 4 * frames + 24])
    reference = max(float(oversampled.max()), float(np.abs(samples).max()))
    assert int(oversampled.max(axis=0).argmax()) // 4 in (chunk - 1, chunk)
    assert reference > 0.8 * 1.1
    assert levels.true_peak_dbtp == 20.0 * math.log10(reference)


def test_a_span_has_its_own_loudness() -> None:
    quiet, loud = sine(1000.0, 1.0, 0.05), sine(1000.0, 1.0, 0.5)
    samples = np.concatenate([quiet, loud], axis=1)
    halves = ((0, SAMPLE_RATE), (SAMPLE_RATE, 2 * SAMPLE_RATE))
    first, second = measure_levels(samples, spans=halves).spans

    assert first.integrated_lufs == pytest.approx(measure_levels(quiet).integrated_lufs, abs=1e-9)
    assert second.integrated_lufs == pytest.approx(measure_levels(loud).integrated_lufs, abs=1e-9)
    assert measure_levels(samples, spans=((0, 100),)).spans[0].integrated_lufs is None


def test_a_mono_signal_is_one_channel_of_weight_one() -> None:
    stereo = sine(1000.0, 20.0, 10 ** (-23.0 / 20))
    mono = stereo[:1]

    reading = measure_levels(mono).integrated_lufs

    assert reading == pytest.approx(pyloudnorm.Meter(SAMPLE_RATE).integrated_loudness(mono[0]))
    assert reading == pytest.approx(-26.0, abs=0.1)
    assert reading is not None
    assert measure_levels(stereo).integrated_lufs == pytest.approx(reading + 3.01, abs=0.01)


def test_a_partial_gating_block_is_trimmed() -> None:
    tone = sine(1000.0, 1.0, 0.1)
    burst = sine(440.0, 0.070, 0.8)

    assert measure_levels(np.concatenate([tone, burst], axis=1)).integrated_lufs == (
        measure_levels(tone).integrated_lufs
    )


def test_loudness_is_measured_at_the_files_own_rate() -> None:
    rate = 44100
    frames = 20 * rate
    tone = 0.2 * np.sin(2 * np.pi * 10_000.0 * np.arange(frames) / rate)
    samples = np.stack([tone, tone]).astype(np.float32)

    reading = measure_levels(samples, rate).integrated_lufs

    meter = pyloudnorm.Meter
    assert reading == pytest.approx(meter(rate).integrated_loudness(samples.T.astype(float)))
    assert reading != pytest.approx(meter(SAMPLE_RATE).integrated_loudness(samples.T.astype(float)))


def test_standard_measurer_measures_a_sine() -> None:
    levels = measure_levels(sine(1000.0, 3.0, 0.5))
    # A 1 kHz sine at half scale in both channels is about -6 LUFS.
    assert levels.integrated_lufs == pytest.approx(-6.055315916234416, abs=1e-6)
    assert dict(levels.bands_db) == pytest.approx(
        {
            "sub": -120.0,
            "bass": -120.0,
            "low_mid": -120.0,
            "mid": -40.79,
            "high_mid": -120.0,
            "high": -120.0,
        },
        abs=0.011,
    )


MEASURED_SONG = Song(bpm=120, tracks=(Track("lead", "Serum", (Note(0, 60, 8, 100),)),))


def rising_chord() -> np.ndarray:
    """Return 100 Hz and 1 kHz on the left and 1 kHz and 5 kHz on the right, rising over 4 s."""
    t = np.arange(MEASURED_SONG.graph().timeline.frames) / SAMPLE_RATE
    rise = np.minimum(t / 4.0, 1.0)
    left = rise * (0.3 * np.sin(2 * np.pi * 100 * t) + 0.2 * np.sin(2 * np.pi * 1000 * t))
    right = rise * (0.2 * np.sin(2 * np.pi * 1000 * t) + 0.1 * np.sin(2 * np.pi * 5000 * t))
    return np.stack([left, right]).astype(np.float32)


def test_measure_with_the_standard_measurer_gives_the_old_measurements() -> None:
    graph = MEASURED_SONG.graph()
    measured = measure(Audio(rising_chord()), graph, StandardMeasurer(), level_spans(graph))
    assert measured.peak_dbfs == pytest.approx(-6.08500058477018, abs=1e-6)
    assert measured.integrated_lufs == pytest.approx(-12.88901437814406, abs=1e-6)
    assert measured.clipped_samples == 0
    assert dict(measured.bands_db) == pytest.approx(
        {
            "sub": -111.42,
            "bass": -44.78,
            "low_mid": -120.0,
            "mid": -51.31,
            "high_mid": -67.61,
            "high": -120.0,
        },
        abs=0.011,
    )
    assert measured.span_dbfs == pytest.approx((-25.67, -17.22, -14.88), abs=0.011)


def test_standard_measurer_gives_no_loudness_for_silence() -> None:
    levels = measure_levels(np.zeros((NUM_CHANNELS, SAMPLE_RATE), np.float32))
    assert levels.integrated_lufs is None
    assert set(levels.bands_db.values()) == {-120.0}


@pytest.mark.parametrize("bpm", [90, 100, 140])
@pytest.mark.parametrize("bars", [1, 3, 8])
def test_span_count_runs_to_the_window_end(bpm: float, bars: int) -> None:
    note = Note(at=0, pitch=60, length=4 * bars, velocity=100)
    song = Song(bpm=bpm, tracks=(Track("lead", "Serum", (note,)),))
    audio = Audio(np.full((2, song.graph().timeline.frames), 0.5, dtype=np.float32))

    graph = song.graph()
    measured = measure(audio, graph, StandardMeasurer(), level_spans(graph))
    spans = level_spans(graph)
    assert len(measured.span_dbfs) == len(spans)
    assert bars <= len(spans) <= bars + 2
    assert spans[-1].end == graph.timeline.beats(Seconds(graph.timeline.window_end_s))


def test_spectrogram_has_a_log_axis_from_20_hz_to_20_khz_and_a_db_scale() -> None:
    figure = spectrogram_figure(sine(1000.0, 1.0), "lead")

    axes, colorbar = figure.axes
    assert axes.get_yscale() == "log"
    assert axes.get_ylim() == (20.0, 20000.0)
    assert axes.get_title() == "lead"
    assert (axes.get_xlabel(), axes.get_ylabel()) == ("Time (s)", "Frequency (Hz)")
    assert colorbar.get_ylabel() == "dB"
    # Only the bins at or above 20 Hz are drawn.
    (mesh,) = axes.collections
    bins = np.fft.rfftfreq(SPECGRAM_NFFT, 1 / SAMPLE_RATE)
    assert np.asarray(mesh.get_array()).shape[0] == np.count_nonzero(bins >= 20.0)


@pytest.mark.parametrize("amplitude", [0.5, 0.0], ids=["audio", "silence"])
def test_spectrogram_visualizer_writes_a_png(tmp_path: Path, amplitude: float) -> None:
    path = tmp_path / "lead.png"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SpectrogramVisualizer().draw(Audio(sine(440.0, 1.0, amplitude)), path, "lead")
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_spectrogram_guide_is_a_section() -> None:
    assert SpectrogramVisualizer().guide.startswith("## ")


@pytest.mark.parametrize("frames", [1, 2047, 2048, 2049, 19199, 19200])
def test_the_adapters_take_audio_of_any_length(tmp_path: Path, frames: int) -> None:
    audio = Audio(np.full((2, frames), 0.25, dtype=np.float32))
    path = tmp_path / "short.png"

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        levels = measure_levels(audio.samples)
        SpectrogramVisualizer().draw(audio, path, "short")
        mixed = GainMixer().mix((MixInput(TrackName("lead"), audio, 0.0),), frames)

    assert path.read_bytes().startswith(PNG_MAGIC)
    assert mixed.frames == frames
    assert (levels.integrated_lufs is None) == (frames < 19200)
