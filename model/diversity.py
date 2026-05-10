"""Diversity metrics for a batch of generated graphs (Phase 4 Experiment C).

Three metrics, all pure-numpy (no native code, no JAX):

* :func:`pairwise_hamming_mean` — mean Hamming distance over the upper-
  triangular off-diagonal entries, averaged over all C(B, 2) sample
  pairs. A Pareto-frontier diversity proxy.
* :func:`feature_covariance_trace` — trace of the covariance matrix of
  per-graph feature vectors (defined here as the same 6-d vector
  :mod:`model.family_classifier` extracts). A coarse "feature-space
  spread" proxy.
* :func:`connectivity_rate` — fraction of graphs in the batch that are
  connected (uses the verifier's BFS path under the hood).

All three accept ``(B, n, n) uint8`` adjacency tensors as produced by
:func:`model.sample.sample_batch` and return Python floats.

Phase 4 Experiment C uses these to plot the diversity-fidelity Pareto
frontier; Experiment A uses :func:`connectivity_rate` indirectly via
``samples_connected_pct`` in the existing evaluate harness.
"""

from __future__ import annotations

import graph_verifier as gv
import numpy as np


def pairwise_hamming_mean(adjacencies: np.ndarray) -> float:
    """Mean off-diagonal Hamming distance averaged over all sample pairs.

    The off-diagonal upper triangle has ``n*(n-1)/2`` edge slots; the
    Hamming distance between two graphs is the number of slots where
    their edge classes differ. We average over the ``C(B, 2)`` sample
    pairs and normalise by the slot count, so the result is a fraction
    in ``[0, 1]``.

    Args:
        adjacencies: ``(B, n, n) uint8`` symmetric, zero-diagonal,
            binary. ``B >= 2`` required for a non-trivial mean.

    Returns:
        Float in ``[0, 1]``: 0 means all samples identical, ~0.5 is
        i.i.d. Bernoulli(½) edges, larger values are unlikely
        (would imply anti-correlated samples).
    """
    if adjacencies.ndim != 3 or adjacencies.shape[1] != adjacencies.shape[2]:
        raise ValueError(f"expected (B, n, n) tensor, got shape {adjacencies.shape}")
    b, n, _ = adjacencies.shape
    if b < 2:
        return 0.0
    triu = np.triu_indices(n, k=1)
    # (B, n*(n-1)/2) bool: each row is one graph's upper-triangle edges.
    edges = adjacencies[:, triu[0], triu[1]].astype(bool)
    n_slots = edges.shape[1]
    # Hamming distance between rows i and j is sum(edges[i] != edges[j]).
    # We compute this efficiently as: for each slot k, count how many
    # pairs disagree, then divide by C(B, 2) and the slot count.
    counts = edges.sum(axis=0)  # (n_slots,) — how many graphs have edge k
    # Number of disagreeing pairs at slot k = counts[k] * (B - counts[k]).
    disagreements_per_slot = counts.astype(np.int64) * (b - counts.astype(np.int64))
    total_disagreements = float(disagreements_per_slot.sum())
    n_pairs = b * (b - 1) // 2
    return total_disagreements / (n_pairs * n_slots)


def connectivity_rate(adjacencies: np.ndarray) -> float:
    """Fraction of graphs in the batch that are connected (Fiedler λ₂ > 0).

    Uses the verifier's :func:`graph_verifier.batch_analyze`; raises if
    any graph fails validation (the Phase 3 100% validity invariant).

    Args:
        adjacencies: ``(B, n, n) uint8``.

    Returns:
        Float in ``[0, 1]``.
    """
    properties = gv.batch_analyze(adjacencies)
    return float(np.mean([bool(p["is_connected"]) for p in properties]))


def feature_covariance_trace(features: np.ndarray) -> float:
    """Trace of the per-feature covariance matrix.

    Args:
        features: ``(B, F) f32`` — per-graph feature vectors (e.g. the
            6-d vector :mod:`model.family_classifier` extracts).

    Returns:
        Float ≥ 0 — the sum of per-feature variances. Coarse
        feature-space spread; sensitive to the feature scaling, so
        useful only as a *relative* metric across cells of the same
        sweep (where all features come from the same extractor).
    """
    if features.ndim != 2:
        raise ValueError(f"expected (B, F) features, got shape {features.shape}")
    if features.shape[0] < 2:
        return 0.0
    # ddof=0 to match Phase 3 evaluate's std convention (``ddof=0``).
    return float(np.sum(np.var(features, axis=0, ddof=0)))


__all__ = [
    "connectivity_rate",
    "feature_covariance_trace",
    "pairwise_hamming_mean",
]
