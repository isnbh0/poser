"""The standard measurer: loudness and true peak per ITU-R BS.1770-5, and mean power in each band.

It relies on the port's precondition that audio holds at least one frame. Loudness needs one
BS.1770 gating block, 400 ms, and reads None for shorter audio.
"""

import math
from collections.abc import Mapping, Sequence
from importlib import metadata

import numpy as np
import pyloudnorm
from scipy import signal

from poser.adapters.loading import refuse_options
from poser.core.audio import FLOOR_DBFS
from poser.core.jsonvalue import JsonValue
from poser.core.ports import AdapterContext
from poser.core.report import BANDS, Levels, SpanLevels

POWER_FLOOR = 1e-12  # -120 dB, which keeps the logarithm finite for silence.
WELCH_NPERSEG = 8192
LOUDNESS_STEP_S = 0.1  # The gating blocks overlap by 75%, so audio measures in whole steps.
LOUDNESS_BLOCK_STEPS = 4  # One BS.1770 gating block, 400 ms, is four steps.

# Rec. ITU-R BS.1770-5 (11/2023), Annex 2, section 3: the 48-tap, 4-phase FIR interpolating
# filter, one 12-tap column per phase, read from the Annex's coefficient table.
TRUE_PEAK_OVERSAMPLING = 4
_TRUE_PEAK_PHASES = (
    (  # Phase 0
        0.0017089843750,
        0.0109863281250,
        -0.0196533203125,
        0.0332031250000,
        -0.0594482421875,
        0.1373291015625,
        0.9721679687500,
        -0.1022949218750,
        0.0476074218750,
        -0.0266113281250,
        0.0148925781250,
        -0.0083007812500,
    ),
    (  # Phase 1
        -0.0291748046875,
        0.0292968750000,
        -0.0517578125000,
        0.0891113281250,
        -0.1665039062500,
        0.4650878906250,
        0.7797851562500,
        -0.2003173828125,
        0.1015625000000,
        -0.0582275390625,
        0.0330810546875,
        -0.0189208984375,
    ),
    (  # Phase 2
        -0.0189208984375,
        0.0330810546875,
        -0.0582275390625,
        0.1015625000000,
        -0.2003173828125,
        0.7797851562500,
        0.4650878906250,
        -0.1665039062500,
        0.0891113281250,
        -0.0517578125000,
        0.0292968750000,
        -0.0291748046875,
    ),
    (  # Phase 3
        -0.0083007812500,
        0.0148925781250,
        -0.0266113281250,
        0.0476074218750,
        -0.1022949218750,
        0.9721679687500,
        0.1373291015625,
        -0.0594482421875,
        0.0332031250000,
        -0.0196533203125,
        0.0109863281250,
        0.0017089843750,
    ),
)
# Interleaved so `upfirdn(h, x, up=4)` takes output sample 4n + p from phase p: h[4k + p] is
# phase p's tap k.
_TRUE_PEAK_FILTER = np.array(_TRUE_PEAK_PHASES, dtype=np.float64).T.reshape(-1)
# The filter is symmetric about tap 23.5, so output n stands for input time (n - 23.5) / 4. A span
# [s, e) reads outputs 4s + 24 through 4e + 23, the times s + 0.125 to e - 0.125, all inside it.
_GROUP_DELAY = len(_TRUE_PEAK_FILTER) // 2  # 23.5 rounded up.
# Output m sums inputs (m - 47) / 4 through m / 4, so a span's outputs need these margins.
_MARGIN_BEFORE = 5
_MARGIN_AFTER = 6
TRUE_PEAK_CHUNK_FRAMES = 2**16  # Bounds the oversampled array to 4 x channels x this x 8 bytes.


def _chunk_peak(audio: np.ndarray, start: int, end: int) -> float:
    """Return the linear peak of the frames [start, end): the larger of their sample peak and the
    4x-oversampled outputs from 4 * start + 24 through 4 * end + 23, computed from the slice
    that those outputs depend on, in float64."""
    first = max(0, start - _MARGIN_BEFORE)
    last = min(audio.shape[1], end + _MARGIN_AFTER)
    oversampled = signal.upfirdn(
        _TRUE_PEAK_FILTER,
        audio[:, first:last].astype(np.float64),
        up=TRUE_PEAK_OVERSAMPLING,
        axis=1,
    )
    low = TRUE_PEAK_OVERSAMPLING * (start - first) + _GROUP_DELAY
    high = TRUE_PEAK_OVERSAMPLING * (end - first) + _GROUP_DELAY
    inside = np.abs(oversampled[:, low:high])
    return max(float(inside.max(initial=0.0)), float(np.abs(audio[:, start:end]).max(initial=0.0)))


def span_true_peak_dbtp(audio: np.ndarray, start: int, end: int) -> float:
    """Return the true peak in dBTP of the frames [start, end), per ITU-R BS.1770-5 Annex 2.

    It is a 4x-oversampled estimate over the span's own samples, taken in chunks so memory scales
    with the chunk, and it is never below the span's sample peak. libebur128's
    `ebur128_true_peak` does the same: `*out = EBUR128_MAX(st->d->true_peak[channel_number],
    st->d->sample_peak[channel_number])`. The peak is the largest absolute value across
    channels. Digital silence reads FLOOR_DBFS.

    The Annex's 12.04 dB attenuation stage only gives integer arithmetic headroom, so float input
    needs neither it nor the matching gain afterward.
    """
    peak = max(
        (
            _chunk_peak(audio, begin, min(begin + TRUE_PEAK_CHUNK_FRAMES, end))
            for begin in range(start, end, TRUE_PEAK_CHUNK_FRAMES)
        ),
        default=0.0,
    )
    return max(20.0 * math.log10(peak), FLOOR_DBFS) if peak > 0.0 else FLOOR_DBFS


def integrated_lufs(audio: np.ndarray, sample_rate: int) -> float | None:
    """Return loudness per ITU-R BS.1770 at the audio's own rate, or None for silence or audio
    shorter than one gating block, because JSON has no infinity.

    The audio is trimmed to whole 100 ms steps first, as EBU Tech 3341 discards an incomplete
    gating block, which pyloudnorm would otherwise keep. A mono signal is one channel of weight
    1.0.
    """
    step = round(sample_rate * LOUDNESS_STEP_S)
    trimmed = audio.shape[1] // step * step
    if trimmed < LOUDNESS_BLOCK_STEPS * step:
        return None
    # Pyloudnorm takes samples-first arrays, and stems are channels-first.
    data = audio[:, :trimmed].T.astype(np.float64)
    loudness = pyloudnorm.Meter(sample_rate).integrated_loudness(data)
    return float(loudness) if math.isfinite(loudness) else None


def bands_db(audio: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Return each band's mean power spectral density in dB, for comparing bands and versions.

    The values are relative, not calibrated to a loudness scale.
    """
    mono = audio.mean(axis=0, dtype=np.float64)
    freqs, density = signal.welch(mono, fs=sample_rate, nperseg=min(WELCH_NPERSEG, mono.size))
    levels = {}
    for name, (low, high) in BANDS.items():
        inside = density[(freqs >= low) & (freqs < high)]
        power = float(inside.mean()) if inside.size else 0.0
        levels[name] = round(10.0 * math.log10(max(power, POWER_FLOOR)), 2)
    return levels


class StandardMeasurer:
    """Measures integrated loudness with pyloudnorm, true peak per BS.1770-5 Annex 2, and band
    levels with Welch's method."""

    @property
    def definition(self) -> JsonValue:
        """The measurer's identity for the analysis definition: its fixed name, its true-peak
        method, and the versions of the libraries whose numbers a record keeps. An upgrade is
        a new identity, so no record measured by the old one is ever replayed."""
        return {
            "name": "standard",
            "true_peak": "bs1770-5-annex2-4x-with-sample-peak",
            "versions": {
                "numpy": metadata.version("numpy"),
                "pyloudnorm": metadata.version("pyloudnorm"),
                "scipy": metadata.version("scipy"),
            },
        }

    def measure(
        self, samples: np.ndarray, sample_rate: int, spans: Sequence[tuple[int, int]]
    ) -> Levels:
        span_levels = tuple(
            SpanLevels(
                span_true_peak_dbtp(samples, start, end),
                integrated_lufs(samples[:, start:end], sample_rate),
            )
            for start, end in spans
        )
        return Levels(
            integrated_lufs(samples, sample_rate),
            bands_db(samples, sample_rate),
            span_true_peak_dbtp(samples, 0, samples.shape[1]),
            span_levels,
        )


def create(options: Mapping[str, JsonValue], _context: AdapterContext) -> StandardMeasurer:
    """The factory for `standard`. Takes no options."""
    refuse_options(options)
    return StandardMeasurer()
