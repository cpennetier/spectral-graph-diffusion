"""Permutation-equivariance gate for the denoiser.

`docs/DESIGN.md` §Denoiser architecture equivariance is the contract:

    φ_θ(σ · G^t, t, λ*)_{ij} = φ_θ(G^t, t, λ*)_{σ⁻¹(i), σ⁻¹(j)}

for any permutation σ of the n vertex indices. This file is the
non-negotiable test gate (Phase 2a §2.4): if it fails, the
architecture has a bug and the fix is in this stage, not deferred.

The test uses 10 random permutations × 5 random graphs and asserts
agreement to 1e-5 absolute tolerance.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from model.config import DenoiserConfig
from model.gnn import Denoiser


def _random_symmetric_adj(n: int, rng: np.random.Generator, num_classes: int) -> np.ndarray:
    """Random symmetric int32 adjacency in ``[0, num_classes)`` with zero diagonal."""
    upper = rng.integers(0, num_classes, size=(n, n)).astype(np.int32)
    upper = np.triu(upper, k=1)
    return upper + upper.T


def _permute_adj(adj: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Apply ``perm`` simultaneously to rows and columns."""
    return adj[np.ix_(perm, perm)]


def _permute_pred(pred: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Apply σ to the (i, j) axes of an ``(n, n, C)`` prediction tensor."""
    return pred[np.ix_(perm, perm)]


def _equivariance_max_dev(
    model: Denoiser,
    params,
    adj: np.ndarray,
    perm: np.ndarray,
    t: int,
    lambda_star: float,
) -> float:
    """Max absolute deviation between φ(σ · G) and σ · φ(G)."""
    e_in = jnp.asarray(adj[None, :, :], dtype=jnp.int32)
    e_in_perm = jnp.asarray(_permute_adj(adj, perm)[None, :, :], dtype=jnp.int32)
    t_arr = jnp.array([t], dtype=jnp.int32)
    ls_arr = jnp.array([lambda_star], dtype=jnp.float32)

    pred = np.asarray(model.apply(params, e_in, t_arr, ls_arr))[0]  # (n, n, C)
    pred_perm = np.asarray(model.apply(params, e_in_perm, t_arr, ls_arr))[0]

    expected = _permute_pred(pred, perm)
    return float(np.max(np.abs(pred_perm - expected)))


@pytest.mark.parametrize("num_edge_classes", [2, 3])
def test_denoiser_permutation_equivariance(num_edge_classes: int):
    """φ_θ commutes with vertex permutation, for both C=2 and C=3."""
    cfg = DenoiserConfig(
        num_edge_classes=num_edge_classes,
        num_layers=2,
        d_model=32,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
    )
    model = Denoiser(cfg=cfg)

    rng = np.random.default_rng(42)
    init_e = jnp.zeros((1, cfg.n, cfg.n), dtype=jnp.int32)
    init_t = jnp.array([0], dtype=jnp.int32)
    init_l = jnp.array([0.0], dtype=jnp.float32)
    params = model.init(jax.random.key(0), init_e, init_t, init_l)

    n_perms = 10
    n_graphs = 5
    for g_idx in range(n_graphs):
        adj = _random_symmetric_adj(cfg.n, rng, num_edge_classes)
        for p_idx in range(n_perms):
            perm = rng.permutation(cfg.n)
            t = int(rng.integers(0, 500))
            lambda_star = float(rng.uniform(0.0, 30.0))
            max_dev = _equivariance_max_dev(model, params, adj, perm, t, lambda_star)
            assert max_dev < 1e-5, (
                f"equivariance broken: C={num_edge_classes}, graph {g_idx}, "
                f"perm {p_idx}, t={t}, λ*={lambda_star:.2f}, "
                f"max abs deviation = {max_dev:.2e}"
            )


def test_denoiser_equivariance_with_unconditional_sentinel():
    """Same equivariance must hold when λ* is the unconditional sentinel."""
    cfg = DenoiserConfig(num_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0)
    model = Denoiser(cfg=cfg)

    rng = np.random.default_rng(7)
    init_e = jnp.zeros((1, cfg.n, cfg.n), dtype=jnp.int32)
    init_t = jnp.array([0], dtype=jnp.int32)
    init_l = jnp.array([0.0], dtype=jnp.float32)
    params = model.init(jax.random.key(0), init_e, init_t, init_l)

    sentinel = cfg.lambda2_uncond_sentinel
    for _ in range(5):
        adj = _random_symmetric_adj(cfg.n, rng, cfg.num_edge_classes)
        perm = rng.permutation(cfg.n)
        t = int(rng.integers(0, 500))
        max_dev = _equivariance_max_dev(model, params, adj, perm, t, sentinel)
        assert max_dev < 1e-5, f"equivariance broken under sentinel: {max_dev:.2e}"
