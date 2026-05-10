"""Tests for :mod:`model.noise` — schedule and closed-form q(z^t | z^0).

`docs/DESIGN.md` §Denoiser architecture config and the technical note §5.1 are the
behavioural contract.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from model.config import DiffusionConfig
from model.noise import (
    cosine_alpha_bar,
    cumulative_transition_matrix,
    derive_betas,
    make_schedule,
    sample_q_zt_for_edges,
    sample_q_zt_given_z0,
    transition_matrix,
)

# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------


def test_cosine_alpha_bar_starts_at_one():
    ba = cosine_alpha_bar(500)
    assert float(ba[0]) == pytest.approx(1.0, abs=1e-6)


def test_cosine_alpha_bar_decreases_to_near_zero():
    ba = cosine_alpha_bar(500)
    assert float(ba[-1]) < 1e-3


def test_cosine_alpha_bar_strictly_decreasing():
    ba = cosine_alpha_bar(200)
    diffs = jnp.diff(ba)
    assert bool(jnp.all(diffs < 0))


def test_cosine_alpha_bar_rejects_zero_steps():
    with pytest.raises(ValueError, match="num_steps"):
        cosine_alpha_bar(0)


def test_derive_betas_clipped_to_eps():
    ba = cosine_alpha_bar(500)
    betas = derive_betas(ba, eps_clip=1e-5)
    assert float(jnp.min(betas)) >= 1e-5 - 1e-9
    assert float(jnp.max(betas)) <= 1.0 - 1e-5 + 1e-9


def test_derive_betas_increasing_then_clipped():
    ba = cosine_alpha_bar(500)
    betas = derive_betas(ba)
    # First few are tiny, last few near 1.
    assert float(betas[0]) < float(betas[-1])


def test_make_schedule_rejects_unknown_kind():
    cfg = DiffusionConfig(schedule="linear")
    with pytest.raises(ValueError, match="cosine"):
        make_schedule(cfg)


def test_make_schedule_returns_pair_with_correct_shapes():
    cfg = DiffusionConfig()
    ba, betas = make_schedule(cfg)
    assert ba.shape == (cfg.num_diffusion_steps + 1,)
    assert betas.shape == (cfg.num_diffusion_steps,)


# ---------------------------------------------------------------------------
# Transition matrices
# ---------------------------------------------------------------------------


def test_transition_matrix_c2_layout():
    q = transition_matrix(jnp.array(0.1), num_clean_classes=2)
    assert q.shape == (3, 3)
    # Stay-on-clean
    assert float(q[0, 0]) == pytest.approx(0.9, abs=1e-6)
    assert float(q[1, 1]) == pytest.approx(0.9, abs=1e-6)
    # Clean → MASK
    assert float(q[0, 2]) == pytest.approx(0.1, abs=1e-6)
    assert float(q[1, 2]) == pytest.approx(0.1, abs=1e-6)
    # MASK absorbing
    assert float(q[2, 2]) == pytest.approx(1.0, abs=1e-6)
    # No clean ↔ clean transitions
    assert float(q[0, 1]) == 0.0
    assert float(q[1, 0]) == 0.0


def test_transition_matrix_c3_layout():
    q = transition_matrix(jnp.array(0.2), num_clean_classes=3)
    assert q.shape == (4, 4)
    for i in range(3):
        assert float(q[i, i]) == pytest.approx(0.8, abs=1e-6)
        assert float(q[i, 3]) == pytest.approx(0.2, abs=1e-6)
    assert float(q[3, 3]) == pytest.approx(1.0, abs=1e-6)


def test_transition_matrix_rows_sum_to_one():
    for c in (2, 3, 5):
        q = transition_matrix(jnp.array(0.3), num_clean_classes=c)
        row_sums = jnp.sum(q, axis=1)
        np.testing.assert_allclose(np.asarray(row_sums), 1.0, atol=1e-6)


def test_cumulative_transition_matrix_layout():
    q_bar = cumulative_transition_matrix(jnp.array(0.7), num_clean_classes=2)
    assert q_bar.shape == (3, 3)
    assert float(q_bar[0, 0]) == pytest.approx(0.7, abs=1e-6)
    assert float(q_bar[0, 2]) == pytest.approx(0.3, abs=1e-6)
    assert float(q_bar[2, 2]) == pytest.approx(1.0, abs=1e-6)


def test_cumulative_matches_iterated_product_at_small_t():
    """Verify Q^bar[t] == Q^1 @ Q^2 @ ... @ Q^t for small t."""
    cfg = DiffusionConfig(num_diffusion_steps=10)
    ba, betas = make_schedule(cfg)
    c = 2
    q_iter = jnp.eye(c + 1)
    for t in range(10):
        q_iter = q_iter @ transition_matrix(betas[t], num_clean_classes=c)
    q_bar_closed = cumulative_transition_matrix(ba[10], num_clean_classes=c)
    # Allow a small numerical tolerance for the iterative product.
    np.testing.assert_allclose(np.asarray(q_iter), np.asarray(q_bar_closed), atol=1e-5)


# ---------------------------------------------------------------------------
# Closed-form sampling
# ---------------------------------------------------------------------------


def test_sample_q_zt_zero_noise_returns_input():
    """At t=0 (bar_alpha=1), no masking should occur."""
    z0 = jnp.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=jnp.int32)
    key = jax.random.key(0)
    zt = sample_q_zt_given_z0(z0, jnp.array(1.0), 2, key)
    np.testing.assert_array_equal(np.asarray(zt), np.asarray(z0))


def test_sample_q_zt_full_noise_masks_everything():
    """At t=T (bar_alpha≈0), every entry should be MASK = num_clean_classes."""
    z0 = jnp.zeros((4, 4), dtype=jnp.int32)
    key = jax.random.key(0)
    zt = sample_q_zt_given_z0(z0, jnp.array(0.0), 2, key)
    np.testing.assert_array_equal(np.asarray(zt), np.full((4, 4), 2, dtype=np.int32))


def test_sample_q_zt_for_edges_preserves_symmetry():
    rng = np.random.default_rng(0)
    z0 = rng.integers(0, 2, size=(8, 30, 30), dtype=np.int32)
    # Symmetrise + zero diagonal.
    z0 = np.triu(z0, k=1)
    z0 = z0 + z0.transpose(0, 2, 1)
    z0 = jnp.asarray(z0, dtype=jnp.int32)
    key = jax.random.key(42)
    zt = sample_q_zt_for_edges(z0, jnp.array(0.5), 2, key)
    assert bool(jnp.all(zt == jnp.transpose(zt, (0, 2, 1))))


def test_sample_q_zt_for_edges_preserves_diagonal():
    rng = np.random.default_rng(1)
    z0 = rng.integers(0, 2, size=(4, 10, 10), dtype=np.int32)
    z0 = np.triu(z0, k=1) + np.triu(z0, k=1).transpose(0, 2, 1)
    z0 = jnp.asarray(z0, dtype=jnp.int32)
    key = jax.random.key(2)
    zt = sample_q_zt_for_edges(z0, jnp.array(0.3), 2, key)
    diag = jnp.diagonal(zt, axis1=1, axis2=2)
    assert bool(jnp.all(diag == 0))


def test_sample_q_zt_for_edges_per_sample_noise():
    """Per-sample bar_alpha should produce per-sample masking rates."""
    z0 = jnp.zeros((4, 30, 30), dtype=jnp.int32)
    bar_alpha_per = jnp.array([1.0, 0.0, 1.0, 0.0])
    key = jax.random.key(7)
    zt = sample_q_zt_for_edges(z0, bar_alpha_per, 2, key)
    # Samples 0 and 2: no masking (bar_alpha=1)
    assert bool(jnp.all(zt[0] == 0))
    assert bool(jnp.all(zt[2] == 0))
    # Samples 1 and 3: full masking (bar_alpha=0); diagonal preserved at 0,
    # off-diagonal masked to 2.
    off_diag = jnp.where(jnp.eye(30, dtype=bool), -1, zt[1])
    assert bool(jnp.all(jnp.where(off_diag != -1, off_diag == 2, True)))


def test_sample_q_zt_determinism_under_same_key():
    z0 = jnp.array(np.random.RandomState(0).randint(0, 2, size=(2, 30, 30)), dtype=jnp.int32)
    z0 = jnp.triu(z0, k=1) + jnp.transpose(jnp.triu(z0, k=1), (0, 2, 1))
    key = jax.random.key(123)
    zt_a = sample_q_zt_for_edges(z0, jnp.array(0.5), 2, key)
    zt_b = sample_q_zt_for_edges(z0, jnp.array(0.5), 2, key)
    np.testing.assert_array_equal(np.asarray(zt_a), np.asarray(zt_b))


def test_sample_q_zt_c3_alphabet():
    """Multi-class extensibility: C=3 means MASK index = 3."""
    z0 = jnp.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=jnp.int32)
    key = jax.random.key(0)
    zt = sample_q_zt_given_z0(z0, jnp.array(0.0), 3, key)
    np.testing.assert_array_equal(np.asarray(zt), np.full((3, 3), 3))
