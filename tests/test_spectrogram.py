"""The spectrogram's draw stride: `SPECGRAM_NOVERLAP` 512 gives the mesh three times fewer cells
than the old 1536, with the same `SPECGRAM_NFFT` window."""

from pathlib import Path

import numpy as np

from poser.adapters.spectrogram import (
    SPECGRAM_NFFT,
    SPECGRAM_NOVERLAP,
    SPECTROGRAM_MIN_HZ,
    SpectrogramVisualizer,
    spectrogram_figure,
    write_spectrogram,
)
from poser.core.audio import SAMPLE_RATE, Audio

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def sine(frequency: float, seconds: float, amplitude: float = 0.5) -> np.ndarray:
    tone = amplitude * np.sin(
        2 * np.pi * frequency * np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    )
    return np.stack([tone, tone]).astype(np.float32)


def test_stride_is_512_of_an_nfft_of_2048() -> None:
    assert SPECGRAM_NFFT == 2048
    assert SPECGRAM_NOVERLAP == 512


def test_mesh_holds_one_value_per_kept_bin_and_stride_frame() -> None:
    frames = int(1.0 * SAMPLE_RATE)
    figure = spectrogram_figure(sine(1000.0, 1.0), "lead")
    (mesh,) = figure.axes[0].collections
    stride_frames = 1 + (frames - SPECGRAM_NFFT) // (SPECGRAM_NFFT - SPECGRAM_NOVERLAP)
    bins = np.fft.rfftfreq(SPECGRAM_NFFT, 1 / SAMPLE_RATE)
    kept = np.count_nonzero(bins >= SPECTROGRAM_MIN_HZ)
    assert np.asarray(mesh.get_array()).shape == (kept, stride_frames)


def test_a_three_second_song_draws_93_frames_where_1536_overlap_drew_278() -> None:
    frames = int(3.0 * SAMPLE_RATE)
    stride_frames = 1 + (frames - SPECGRAM_NFFT) // (SPECGRAM_NFFT - SPECGRAM_NOVERLAP)
    old_stride_frames = 1 + (frames - SPECGRAM_NFFT) // (SPECGRAM_NFFT - 1536)
    assert stride_frames == 93
    assert old_stride_frames == 278


def test_write_spectrogram_writes_a_non_empty_png(tmp_path: Path) -> None:
    path = tmp_path / "mix.png"
    write_spectrogram(sine(440.0, 1.0), path, "mix")
    data = path.read_bytes()
    assert path.stat().st_size > 0
    assert data.startswith(PNG_MAGIC)


def test_the_visualizer_draws_to_the_path_it_is_given(tmp_path: Path) -> None:
    path = tmp_path / "lead.png"
    SpectrogramVisualizer().draw(Audio(sine(220.0, 1.0)), path, "lead")
    assert path.read_bytes().startswith(PNG_MAGIC)
