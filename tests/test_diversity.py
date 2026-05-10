"""Unit tests for :mod:`model.diversity`."""

from __future__ import annotations

import numpy as np
import pytest

from model.diversity import (
    connectivity_rate,
    feature_covariance_trace,
    pairwise_hamming_mean,
)


def _identical_batch(n: int = 5, b: int = 4) -> np.ndarray:
    """A batch of identical complete graphs K_n (all-ones off-diagonal)."""
    g = np.ones((n, n), dtype=np.uint8) - np.eye(n, dtype=np.uint8)
    return np.broadcast_to(g, (b, n, n)).copy()


def test_pairwise_hamming_zero_for_identical_batch() -> None:
    """Identical samples have Hamming distance 0."""
    batch = _identical_batch()
    assert pairwise_hamming_mean(batch) == pytest.approx(0.0, abs=1e-12)


def test_pairwise_hamming_known_value() -> None:
    """Hand-checked: 2 graphs differing in exactly 1 edge slot.

    n=4 ⇒ 6 upper-triangle slots; 1 disagreement out of 6 = 1/6.
    With B=2, only one pair, so the mean = 1/6.
    """
    n = 4
    g0 = np.zeros((n, n), dtype=np.uint8)
    g1 = np.zeros((n, n), dtype=np.uint8)
    g1[0, 1] = g1[1, 0] = 1  # one edge added
    batch = np.stack([g0, g1], axis=0)
    expected = 1.0 / 6.0
    assert pairwise_hamming_mean(batch) == pytest.approx(expected, abs=1e-12)


def test_pairwise_hamming_single_sample_returns_zero() -> None:
    """One sample → no pairs → zero."""
    batch = _identical_batch(b=1)
    assert pairwise_hamming_mean(batch) == 0.0


def test_pairwise_hamming_random_bernoulli_around_half() -> None:
    """A batch of i.i.d. Bernoulli(0.5) edges has expected Hamming = 0.5.

    Statistical sanity: 64 graphs at n=20 gives ~6,000 disagreements
    expected per pair / 190 slots; the mean across 2,016 pairs
    concentrates tightly around 0.5.
    """
    n = 20
    rng = np.random.default_rng(0)
    batch = []
    for _ in range(64):
        u = rng.uniform(size=(n, n)) < 0.5
        u_sym = np.triu(u, k=1) | np.triu(u, k=1).T
        batch.append(u_sym.astype(np.uint8))
    arr = np.stack(batch, axis=0)
    h = pairwise_hamming_mean(arr)
    assert 0.45 <= h <= 0.55, f"expected ~0.5, got {h:.3f}"


def test_connectivity_rate_complete_graph_is_one() -> None:
    batch = _identical_batch(n=5, b=4)
    assert connectivity_rate(batch) == 1.0


def test_connectivity_rate_empty_graph_is_zero() -> None:
    n = 5
    batch = np.zeros((4, n, n), dtype=np.uint8)
    assert connectivity_rate(batch) == 0.0


def test_feature_covariance_trace_zero_when_identical() -> None:
    f = np.array([[1.0, 2.0, 3.0]] * 5, dtype=np.float32)
    assert feature_covariance_trace(f) == pytest.approx(0.0, abs=1e-12)


def test_feature_covariance_trace_known_value() -> None:
    """Two-row, two-feature input. Variance per feature is hand-checkable."""
    f = np.array(
        [
            [0.0, 0.0],
            [2.0, 4.0],
        ],
        dtype=np.float32,
    )
    # Each col mean is (a+b)/2, var (ddof=0) is ((a-mean)^2 + (b-mean)^2)/2.
    # Col 0: mean 1, var 1. Col 1: mean 2, var 4. Trace = 5.
    assert feature_covariance_trace(f) == pytest.approx(5.0, abs=1e-6)
