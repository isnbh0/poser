"""The standard measurer: loudness per ITU-R BS.1770, and mean power in each band.

It relies on the port's precondition that audio holds at least one frame. Loudness needs one
BS.1770 gating block, 400 ms, and reads None for shorter audio.
"""

import math
from collections.abc import Mapping
from importlib import metadata

import numpy as np
import pyloudnorm
from scipy import signal

from poser.adapters.loading import refuse_options
from poser.core.audio import SAMPLE_RATE, Audio
from poser.core.jsonvalue import JsonValue
from poser.core.ports import AdapterContext
from poser.core.report import BANDS, Levels

LOUDNESS_BLOCK_FRAMES = SAMPLE_RATE * 400 // 1000  # One BS.1770 gating block.
POWER_FLOOR = 1e-12  # -120 dB, which keeps the logarithm finite for silence.
WELCH_NPERSEG = 8192


def integrated_lufs(audio: np.ndarray) -> float | None:
    """Return loudness per ITU-R BS.1770, or None for silence or audio shorter than one gating
    block, because JSON has no infinity."""
    if audio.shape[1] < LOUDNESS_BLOCK_FRAMES:
        return None
    # Pyloudnorm takes samples-first arrays, and stems are channels-first.
    loudness = pyloudnorm.Meter(SAMPLE_RATE).integrated_loudness(audio.T.astype(np.float64))
    return float(loudness) if math.isfinite(loudness) else None


def bands_db(audio: np.ndarray) -> dict[str, float]:
    """Return each band's mean power spectral density in dB, for comparing bands and versions.

    The values are relative, not calibrated to a loudness scale.
    """
    mono = audio.mean(axis=0, dtype=np.float64)
    freqs, density = signal.welch(mono, fs=SAMPLE_RATE, nperseg=min(WELCH_NPERSEG, mono.size))
    levels = {}
    for name, (low, high) in BANDS.items():
        inside = density[(freqs >= low) & (freqs < high)]
        power = float(inside.mean()) if inside.size else 0.0
        levels[name] = round(10.0 * math.log10(max(power, POWER_FLOOR)), 2)
    return levels


class StandardMeasurer:
    """Measures integrated loudness with pyloudnorm and band levels with Welch's method."""

    @property
    def definition(self) -> JsonValue:
        """The measurer's identity for the analysis definition: its fixed name, and the
        versions of the libraries whose numbers a record keeps -- an upgrade is a new identity,
        so no record measured by the old one is ever replayed."""
        return {
            "name": "standard",
            "versions": {
                "numpy": metadata.version("numpy"),
                "pyloudnorm": metadata.version("pyloudnorm"),
                "scipy": metadata.version("scipy"),
            },
        }

    def measure(self, audio: Audio) -> Levels:
        samples = audio.samples
        return Levels(integrated_lufs(samples), bands_db(samples))


def create(options: Mapping[str, JsonValue], _context: AdapterContext) -> StandardMeasurer:
    """The factory for `standard`. Takes no options."""
    refuse_options(options)
    return StandardMeasurer()
