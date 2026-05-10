"""Unit tests for :mod:`model.family_classifier`.

The integration test that trains on the corpus and meets the 70 %
CV-accuracy floor lives in commit 4 of the Phase 4 PR (it consumes
the corpus archive); these tests cover the feature extractor and the
classifier API on hand-built inputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from model.family_classifier import (
    FAMILY_NAMES,
    N_FAMILIES,
    N_FEATURES,
    UNRECOGNISED_LABEL,
    ClassifierBundle,
    extract_features,
    extract_features_batch,
    family_distribution,
    train_classifier,
)


def _k_n(n: int) -> np.ndarray:
    return (np.ones((n, n), dtype=np.uint8) - np.eye(n, dtype=np.uint8)).astype(np.uint8)


def _empty_n(n: int) -> np.ndarray:
    return np.zeros((n, n), dtype=np.uint8)


def _path_n(n: int) -> np.ndarray:
    g = np.zeros((n, n), dtype=np.uint8)
    for i in range(n - 1):
        g[i, i + 1] = g[i + 1, i] = 1
    return g


def _star_n(n: int) -> np.ndarray:
    g = np.zeros((n, n), dtype=np.uint8)
    for j in range(1, n):
        g[0, j] = g[j, 0] = 1
    return g


def test_extract_features_shape_dtype() -> None:
    f = extract_features(_k_n(5))
    assert f.shape == (N_FEATURES,)
    assert f.dtype == np.float32


def test_extract_features_complete_graph() -> None:
    """K_n: all degrees = n-1, λ₂ = n, density = 1, mpl = 1, clustering = 1."""
    n = 5
    f = extract_features(_k_n(n))
    deg_mean, deg_var, clust, lam2, density, mpl = f.tolist()
    assert deg_mean == 4.0  # n-1
    assert deg_var == 0.0
    assert clust == 1.0  # all triples close
    assert abs(lam2 - 5.0) < 1e-5  # K_n has λ₂ = n
    assert density == 1.0
    assert mpl == 1.0


def test_extract_features_empty_graph() -> None:
    """Empty graph: zeros across the board (mpl=0 by convention)."""
    f = extract_features(_empty_n(5))
    deg_mean, deg_var, clust, lam2, density, mpl = f.tolist()
    assert deg_mean == 0.0
    assert deg_var == 0.0
    assert clust == 0.0
    assert lam2 == 0.0
    assert density == 0.0
    assert mpl == 0.0


def test_extract_features_path_known_density() -> None:
    """P_n has n-1 edges, density = 2*(n-1)/(n*(n-1)) = 2/n."""
    n = 5
    f = extract_features(_path_n(n))
    density = float(f[4])
    assert abs(density - 2.0 / n) < 1e-6


def test_extract_features_batch_shape() -> None:
    batch = np.stack([_k_n(5), _empty_n(5), _path_n(5), _star_n(5)], axis=0)
    f = extract_features_batch(batch)
    assert f.shape == (4, N_FEATURES)


def test_train_classifier_separates_easy_classes(tmp_path: Path) -> None:
    """Synthetic classes that are *clearly* separable on raw features.

    100 K_n's (label 'er'), 100 empty graphs (label 'ba') — extreme
    classes that any sane classifier should learn at >>70 %.
    The point: the API works end-to-end (train / save / load / score)
    on real inputs.
    """
    n = 5
    rng = np.random.default_rng(0)
    feats = []
    labels: list[str] = []
    for _ in range(100):
        # K_n + tiny noise so features aren't perfectly degenerate.
        f = extract_features(_k_n(n))
        feats.append(f + rng.normal(scale=0.001, size=f.shape).astype(np.float32))
        labels.append("er")
    for _ in range(100):
        f = extract_features(_empty_n(n))
        feats.append(f + rng.normal(scale=0.001, size=f.shape).astype(np.float32))
        labels.append("ba")
    features = np.stack(feats, axis=0)

    bundle = train_classifier(features, labels, n_folds=5, seed=0)
    assert bundle.cv_accuracy_mean >= 0.95, (
        f"expected near-perfect CV on extreme separable classes, got {bundle.cv_accuracy_mean:.3f}"
    )
    # Save + reload round-trip.
    pkl = tmp_path / "clf.pkl"
    bundle.save(pkl)
    loaded = ClassifierBundle.load(pkl)
    assert loaded.cv_accuracy_mean == bundle.cv_accuracy_mean
    np.testing.assert_array_equal(loaded.coef, bundle.coef)
    # Score the held-out K_n: should predict 'er' confidently.
    probs, lab = loaded.score(extract_features(_k_n(n))[None, :])
    assert probs.shape == (1, N_FAMILIES)
    assert lab[0] == "er"


def test_family_distribution_includes_all_keys() -> None:
    labels = np.asarray(["er", "er", "ba", UNRECOGNISED_LABEL])
    out = family_distribution(labels)
    for name in FAMILY_NAMES:
        assert name in out
    assert UNRECOGNISED_LABEL in out
    assert out["er"] == 2
    assert out["ba"] == 1
    assert out[UNRECOGNISED_LABEL] == 1
    assert out["regular"] == 0  # unseen but still keyed


def test_train_classifier_rejects_unknown_label() -> None:
    feats = np.zeros((4, N_FEATURES), dtype=np.float32)
    labels = ["er", "ba", "not-a-family", "ws"]
    import pytest

    with pytest.raises(ValueError, match="unknown families"):
        train_classifier(feats, labels, n_folds=2, seed=0)
