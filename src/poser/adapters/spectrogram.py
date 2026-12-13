"""The spectrogram visualizer: a PNG of each track's and the mix's spectrum over time.

It relies on the port's precondition that audio holds at least one frame; audio that does not
extend past one FFT window is zero-padded to just past it, so the image holds one segment.
"""

from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from poser.adapters.loading import refuse_options
from poser.core.audio import SAMPLE_RATE, Audio
from poser.core.jsonvalue import JsonValue
from poser.core.names import Suffix
from poser.core.ports import AdapterContext

if TYPE_CHECKING:
    from matplotlib.figure import Figure

SPECGRAM_NFFT = 2048
SPECGRAM_NOVERLAP = 512
POWER_FLOOR = 1e-12  # -120 dB, which keeps the spectrogram's logarithm finite for silence.
SPECTROGRAM_MIN_HZ, SPECTROGRAM_MAX_HZ = 20.0, 20000.0

GUIDE = """\
## Spectrograms

Each analyzed track and the mix get a spectrogram, a PNG image that you can open and view. Time
in seconds runs left to right, frequency runs up on a logarithmic axis from 20 Hz to 20 kHz, and
color shows power in dB, brighter for louder.
"""


def spectrogram_figure(audio: np.ndarray, title: str) -> "Figure":
    """Draw a spectrogram on a logarithmic frequency axis from 20 Hz to 20 kHz, with a dB scale."""
    from matplotlib import mlab
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 4))
    FigureCanvasAgg(figure)
    axes = figure.add_subplot()
    # This follows `Axes.specgram`, which takes the logarithm of the power directly, so silent
    # bins would give -inf and a warning. The floor goes on the power for that reason.
    mono = audio.sum(axis=0, dtype=np.float64)
    if mono.size <= SPECGRAM_NFFT:
        mono = np.pad(mono, (0, SPECGRAM_NFFT + 1 - mono.size))
    power, freqs, times = (
        np.asarray(result, dtype=np.float64)
        for result in mlab.specgram(
            mono,
            NFFT=SPECGRAM_NFFT,
            Fs=SAMPLE_RATE,
            noverlap=SPECGRAM_NOVERLAP,
        )
    )
    # A logarithmic axis cannot show the 0 Hz bin, and nothing below 20 Hz is audible.
    keep = freqs >= SPECTROGRAM_MIN_HZ
    mesh = axes.pcolormesh(
        times, freqs[keep], 10.0 * np.log10(power[keep] + POWER_FLOOR), shading="nearest"
    )
    axes.set_yscale("log")
    axes.set_ylim(SPECTROGRAM_MIN_HZ, SPECTROGRAM_MAX_HZ)
    figure.colorbar(mesh, ax=axes, label="dB")
    axes.set_xlabel("Time (s)")
    axes.set_ylabel("Frequency (Hz)")
    axes.set_title(title)
    return figure


def write_spectrogram(audio: np.ndarray, path: Path, title: str) -> None:
    spectrogram_figure(audio, title).savefig(path, format="png")


class SpectrogramVisualizer:
    """Draws spectrograms as PNG images."""

    @property
    def suffix(self) -> Suffix:
        return Suffix(".png")

    @property
    def definition(self) -> JsonValue:
        """The visualizer's identity for the analysis definition: its fixed name, and the
        versions of the libraries whose images a record keeps."""
        return {
            "name": "spectrogram",
            "versions": {
                "numpy": metadata.version("numpy"),
                "matplotlib": metadata.version("matplotlib"),
            },
        }

    @property
    def guide(self) -> str:
        return GUIDE

    @property
    def advice(self) -> str:
        return (
            "## Reading spectrograms\n\n"
            "Look for energy in the wrong band, notes that ring past their end, "
            "and parts that mask each other.\n"
        )

    def draw(self, audio: Audio, path: Path, title: str) -> None:
        write_spectrogram(audio.samples, path, title)


def create(options: Mapping[str, JsonValue], _context: AdapterContext) -> SpectrogramVisualizer:
    """The factory for `spectrogram`. Takes no options."""
    refuse_options(options)
    return SpectrogramVisualizer()
