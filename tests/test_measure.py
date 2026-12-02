"""Peak measurement: `measure_peak_dbfs` measures every finite array as before, bit for bit, and
still measures arrays holding non-finite samples through the mask branch."""

import numpy as np

from poser.core.audio import FLOOR_DBFS, measure_peak_dbfs, to_dbfs


def old_measure_peak_dbfs(samples: np.ndarray) -> float:
    """The pre-change implementation, which masked non-finite samples on every call."""
    return to_dbfs(float(np.abs(samples[np.isfinite(samples)]).max(initial=0.0)))


def test_finite_samples_measure_bit_identically() -> None:
    rng = np.random.default_rng(20261201)
    for _ in range(25):
        scale = np.float32(rng.uniform(0.001, 4.0))
        samples = (rng.standard_normal((2, 1024)) * scale).astype(np.float32)
        assert measure_peak_dbfs(samples) == old_measure_peak_dbfs(samples)


def test_extreme_finite_samples_measure_bit_identically() -> None:
    largest = np.finfo(np.float32).max
    for samples in (
        np.array([[largest, 0.0], [0.0, -largest]], dtype=np.float32),
        np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        np.array([[1.0, 0.5], [0.25, 0.125]], dtype=np.float32),
    ):
        assert measure_peak_dbfs(samples) == old_measure_peak_dbfs(samples)


def test_non_finite_samples_take_the_mask_branch() -> None:
    samples = np.array(
        [[0.5, np.nan, 2.0], [np.inf, -3.0, 0.25]],
        dtype=np.float32,
    )
    assert measure_peak_dbfs(samples) == old_measure_peak_dbfs(samples)


def test_every_sample_non_finite_measures_as_digital_silence() -> None:
    samples = np.full((2, 4), np.nan, dtype=np.float32)
    assert measure_peak_dbfs(samples) == FLOOR_DBFS
    assert measure_peak_dbfs(samples) == old_measure_peak_dbfs(samples)


def test_an_empty_array_measures_as_digital_silence() -> None:
    samples = np.zeros((2, 0), dtype=np.float32)
    assert measure_peak_dbfs(samples) == FLOOR_DBFS
