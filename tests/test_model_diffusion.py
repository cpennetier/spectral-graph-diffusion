"""Tests for :mod:`model.diffusion` — DiffusionProcess wrapper.

Loss correctness, gradient flow, sentinel handling. `docs/DESIGN.md` §CFG-guided sampling
plan covers the unconditional-path tests in this file.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from model.config import DenoiserConfig, DiffusionConfig
from model.diffusion import DiffusionProcess
from model.gnn import Denoiser

# ---------------------------------------------------------------------------
# Schedule integration
# ---------------------------------------------------------------------------


def test_diffusion_process_holds_schedule():
    proc = DiffusionProcess(DiffusionConfig(), DenoiserConfig())
    assert proc.bar_alpha.shape == (501,)
    assert proc.betas.shape == (500,)
    assert proc.num_clean_classes == 2
    assert proc.num_steps == 500


def test_sample_t_in_range():
    proc = DiffusionProcess(DiffusionConfig(), DenoiserConfig())
    key = jax.random.key(0)
    t = proc.sample_t(key, batch_size=128)
    assert t.shape == (128,)
    assert int(jnp.min(t)) >= 1
    assert int(jnp.max(t)) <= 500


def test_sample_t_uniform_distribution():
    """t should be roughly uniform across [1, T]."""
    proc = DiffusionProcess(DiffusionConfig(num_diffusion_steps=10), DenoiserConfig())
    key = jax.random.key(0)
    t = np.asarray(proc.sample_t(key, batch_size=10_000))
    counts = np.bincount(t, minlength=11)
    # Expect 1000 per bin in [1, 10]; allow loose tolerance.
    assert all(700 < c < 1300 for c in counts[1:])


# ---------------------------------------------------------------------------
# add_noise
# ---------------------------------------------------------------------------


def test_add_noise_at_t_eq_1_minimal_masking():
    proc = DiffusionProcess(DiffusionConfig(), DenoiserConfig())
    rng = np.random.default_rng(0)
    z0 = rng.integers(0, 2, size=(4, 30, 30), dtype=np.int32)
    z0 = np.triu(z0, k=1) + np.triu(z0, k=1).transpose(0, 2, 1)
    z0_arr = jnp.asarray(z0)
    t = jnp.array([1, 1, 1, 1], dtype=jnp.int32)
    key = jax.random.key(7)
    zt = proc.add_noise(z0_arr, t, key)
    # At t=1 with cosine schedule, β_1 ≈ 1e-4 → very few mask positions.
    n_masked = int(jnp.sum(zt == 2))
    assert n_masked < 10  # 4*30*30 = 3600 entries; expect very few masks.


def test_add_noise_at_t_eq_t_almost_all_masked():
    proc = DiffusionProcess(DiffusionConfig(), DenoiserConfig())
    rng = np.random.default_rng(0)
    z0 = rng.integers(0, 2, size=(4, 30, 30), dtype=np.int32)
    z0 = np.triu(z0, k=1) + np.triu(z0, k=1).transpose(0, 2, 1)
    z0_arr = jnp.asarray(z0)
    t = jnp.array([500, 500, 500, 500], dtype=jnp.int32)
    key = jax.random.key(7)
    zt = proc.add_noise(z0_arr, t, key)
    # Off-diagonal: 4 * 30 * 29 = 3480 positions. At t=T, bar_alpha ≈ 0,
    # so almost everything off-diag is MASK = 2.
    off_diag_mask = ~np.eye(30, dtype=bool)
    masked = np.asarray(zt)[:, off_diag_mask] == 2
    assert masked.mean() > 0.999


def test_add_noise_preserves_symmetry():
    proc = DiffusionProcess(DiffusionConfig(), DenoiserConfig())
    rng = np.random.default_rng(1)
    z0 = rng.integers(0, 2, size=(4, 30, 30), dtype=np.int32)
    z0 = np.triu(z0, k=1) + np.triu(z0, k=1).transpose(0, 2, 1)
    z0_arr = jnp.asarray(z0)
    t = jnp.array([100, 200, 300, 400], dtype=jnp.int32)
    key = jax.random.key(9)
    zt = proc.add_noise(z0_arr, t, key)
    np.testing.assert_array_equal(np.asarray(zt), np.asarray(jnp.transpose(zt, (0, 2, 1))))


# ---------------------------------------------------------------------------
# CFG sentinel substitution (`docs/DESIGN.md` §CFG-guided sampling)
# ---------------------------------------------------------------------------


def test_p_uncond_zero_never_uses_sentinel():
    cfg = DenoiserConfig(p_uncond=0.0, lambda2_uncond_sentinel=-1.0)
    proc = DiffusionProcess(DiffusionConfig(), cfg)
    ls = jnp.array([1.0, 5.0, 25.0, 30.0], dtype=jnp.float32)
    out = proc.cfg_mask_lambda(ls, jax.random.key(0))
    # No values should equal the sentinel.
    np.testing.assert_array_equal(np.asarray(out), np.asarray(ls))


def test_p_uncond_one_always_uses_sentinel():
    cfg = DenoiserConfig(p_uncond=1.0, lambda2_uncond_sentinel=-1.0)
    proc = DiffusionProcess(DiffusionConfig(), cfg)
    ls = jnp.array([1.0, 5.0, 25.0, 30.0], dtype=jnp.float32)
    out = proc.cfg_mask_lambda(ls, jax.random.key(0))
    assert bool(jnp.all(out == -1.0))


def test_p_uncond_default_drops_about_ten_percent():
    """`docs/DESIGN.md` §CFG-guided sampling defaults p_uncond=0.1 → ~10 % of samples masked."""
    cfg = DenoiserConfig()  # default p_uncond=0.1
    proc = DiffusionProcess(DiffusionConfig(), cfg)
    rng = np.random.default_rng(0)
    ls = jnp.asarray(rng.uniform(0, 30, size=10_000).astype(np.float32))
    key = jax.random.key(0)
    out = proc.cfg_mask_lambda(ls, key)
    n_sentinel = int(jnp.sum(out == cfg.lambda2_uncond_sentinel))
    fraction = n_sentinel / 10_000
    # Expect 0.1 ± 0.02 at this sample size.
    assert 0.08 < fraction < 0.12


def test_sentinel_passes_through_embedding_without_nan():
    """`docs/DESIGN.md` §CFG-guided sampling plan: feeding the sentinel must produce a finite output."""
    cfg = DenoiserConfig(num_layers=2, d_model=32, n_heads=4, d_ff=64)
    model = Denoiser(cfg=cfg)
    e_in = jnp.zeros((1, cfg.n, cfg.n), dtype=jnp.int32)
    t = jnp.array([10], dtype=jnp.int32)
    sentinel = jnp.array([cfg.lambda2_uncond_sentinel], dtype=jnp.float32)
    params = model.init(jax.random.key(0), e_in, t, sentinel)
    out = model.apply(params, e_in, t, sentinel)
    assert bool(jnp.all(jnp.isfinite(out)))


def test_conditional_and_unconditional_paths_share_parameters():
    """`docs/DESIGN.md` §CFG-guided sampling: same params for conditional and unconditional paths."""
    cfg = DenoiserConfig(num_layers=2, d_model=32, n_heads=4, d_ff=64)
    model = Denoiser(cfg=cfg)
    e_in = jnp.zeros((1, cfg.n, cfg.n), dtype=jnp.int32)
    t = jnp.array([10], dtype=jnp.int32)
    params = model.init(jax.random.key(0), e_in, t, jnp.array([5.0], dtype=jnp.float32))
    sentinel = jnp.array([cfg.lambda2_uncond_sentinel], dtype=jnp.float32)
    cond_out = model.apply(params, e_in, t, jnp.array([5.0], dtype=jnp.float32))
    uncond_out = model.apply(params, e_in, t, sentinel)
    # Same param tree drives both — apply works without re-initialising.
    assert cond_out.shape == uncond_out.shape
    # And the outputs differ (the network actually uses λ*).
    assert not bool(jnp.allclose(cond_out, uncond_out))


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def test_edge_cross_entropy_perfect_prediction_zero_loss():
    """One-hot logits at the true class should give ~0 loss."""
    n, c = 4, 2
    z0 = jnp.array([[[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]]], dtype=jnp.int32)
    # Build logits with a huge bias toward the true class.
    one_hot = jax.nn.one_hot(z0, c)  # (1, n, n, c)
    logits = one_hot * 100.0  # near-perfect
    loss = DiffusionProcess.edge_cross_entropy(logits, z0, n)
    assert float(loss) < 1e-3


def test_edge_cross_entropy_uniform_prediction_log_c():
    """Uniform logits give log(C) per edge."""
    n, c = 4, 2
    z0 = jnp.zeros((1, n, n), dtype=jnp.int32)
    logits = jnp.zeros((1, n, n, c))
    loss = DiffusionProcess.edge_cross_entropy(logits, z0, n)
    expected = float(jnp.log(c))  # ≈ 0.6931
    assert float(loss) == pytest.approx(expected, abs=1e-5)


def test_edge_cross_entropy_only_upper_triangle():
    """Lower triangle and diagonal don't contribute."""
    n, c = 4, 2
    # Logits maximally wrong on lower + diagonal; upper triangle is uniform.
    z0 = jnp.zeros((1, n, n), dtype=jnp.int32)
    bad = jnp.array(
        [
            [[0, 0], [10, 0], [10, 0], [10, 0]],
            [[0, 0], [0, 0], [10, 0], [10, 0]],
            [[0, 0], [0, 0], [0, 0], [10, 0]],
            [[0, 0], [0, 0], [0, 0], [0, 0]],
        ]
    )
    lower_mask = jnp.tril(jnp.ones((n, n), dtype=bool), k=0)
    bad_logits = jnp.where(lower_mask[None, :, :, None], bad[None] * 1.0, 0.0)
    loss = DiffusionProcess.edge_cross_entropy(bad_logits, z0, n)
    # Upper triangle is uniform → log(2). Lower / diag should be ignored.
    expected = float(jnp.log(c))
    assert float(loss) == pytest.approx(expected, abs=1e-5)


def test_loss_gradient_flows_through_model():
    """The gradient w.r.t. params must be non-zero (model is connected)."""
    cfg = DenoiserConfig(num_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0)
    model = Denoiser(cfg=cfg)
    e_in = jnp.zeros((1, cfg.n, cfg.n), dtype=jnp.int32)
    t = jnp.array([10], dtype=jnp.int32)
    ls = jnp.array([5.0], dtype=jnp.float32)
    params = model.init(jax.random.key(0), e_in, t, ls)
    z0 = jnp.zeros((1, cfg.n, cfg.n), dtype=jnp.int32)

    def loss_fn(p):
        logits = model.apply(p, e_in, t, ls)
        return DiffusionProcess.edge_cross_entropy(logits, z0, cfg.n)

    grads = jax.grad(loss_fn)(params)
    norms = [float(jnp.linalg.norm(g)) for g in jax.tree.leaves(grads)]
    assert max(norms) > 1e-6, "all gradients are essentially zero"
