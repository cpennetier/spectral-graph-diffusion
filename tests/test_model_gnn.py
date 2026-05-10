"""Tests for :mod:`model.gnn` — embeddings, GraphAttention, Denoiser shapes.

Architecture contract: `docs/DESIGN.md` §Denoiser architecture. Equivariance test lives in a sibling
file (``test_denoiser_equivariance.py``) so it can be run in isolation
when chasing equivariance bugs.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from model.config import DenoiserConfig
from model.gnn import (
    Denoiser,
    EdgeEmbedding,
    FiLM,
    GraphAttention,
    GraphTransformerLayer,
    PositionalEmbedding,
    SpectralTargetEmbedding,
    TimeEmbedding,
)

# ---------------------------------------------------------------------------
# Embedding shapes
# ---------------------------------------------------------------------------


def test_positional_embedding_shape_and_dtype():
    layer = PositionalEmbedding(n=30, d_model=128)
    params = layer.init(jax.random.key(0), 4)
    out = layer.apply(params, 4)
    assert out.shape == (4, 30, 128)
    assert out.dtype == jnp.float32


def test_positional_embedding_invariant_across_batch():
    layer = PositionalEmbedding(n=30, d_model=64)
    params = layer.init(jax.random.key(1), 3)
    out = layer.apply(params, 5)
    np.testing.assert_array_equal(np.asarray(out[0]), np.asarray(out[2]))


def test_positional_embedding_invariant_across_vertices():
    """Equivariance gate: the same embedding is broadcast to every vertex."""
    layer = PositionalEmbedding(n=30, d_model=64)
    params = layer.init(jax.random.key(0), 1)
    out = layer.apply(params, 1)
    # Every vertex gets the same vector; the param table is shape (1, d_model).
    np.testing.assert_array_equal(np.asarray(out[0, 0]), np.asarray(out[0, 15]))


def test_edge_embedding_shape_and_dtype():
    layer = EdgeEmbedding(num_classes=3, d_model=64)
    e_in = jnp.zeros((2, 30, 30), dtype=jnp.int32)
    params = layer.init(jax.random.key(0), e_in)
    out = layer.apply(params, e_in)
    assert out.shape == (2, 30, 30, 64)


def test_edge_embedding_lookup_distinct_classes():
    """Two distinct classes should produce two distinct embedding vectors."""
    layer = EdgeEmbedding(num_classes=3, d_model=8)
    e_zero = jnp.zeros((1, 4, 4), dtype=jnp.int32)
    e_one = jnp.ones((1, 4, 4), dtype=jnp.int32)
    params = layer.init(jax.random.key(0), e_zero)
    out_zero = layer.apply(params, e_zero)
    out_one = layer.apply(params, e_one)
    assert not bool(jnp.allclose(out_zero, out_one))


def test_time_embedding_shape():
    layer = TimeEmbedding(d_model=64)
    t = jnp.array([0, 100, 250, 499], dtype=jnp.int32)
    params = layer.init(jax.random.key(0), t)
    out = layer.apply(params, t)
    assert out.shape == (4, 64)


def test_time_embedding_distinct_t_distinct_output():
    layer = TimeEmbedding(d_model=32)
    t = jnp.array([0, 100, 250], dtype=jnp.int32)
    params = layer.init(jax.random.key(0), t)
    out = layer.apply(params, t)
    # No two rows should be equal.
    diffs = jnp.linalg.norm(out[:, None, :] - out[None, :, :], axis=-1)
    diffs = diffs + jnp.eye(3) * 1.0  # mask diagonal
    assert float(jnp.min(diffs)) > 1e-3


def test_spectral_target_embedding_handles_sentinel():
    layer = SpectralTargetEmbedding(d_model=32)
    ls = jnp.array([5.0, -1.0, 25.0], dtype=jnp.float32)
    params = layer.init(jax.random.key(0), ls)
    out = layer.apply(params, ls)
    assert out.shape == (3, 32)
    assert bool(jnp.all(jnp.isfinite(out)))


def test_spectral_target_embedding_distinguishes_lambda_values():
    layer = SpectralTargetEmbedding(d_model=32)
    ls = jnp.array([1.0, 5.0, 25.0], dtype=jnp.float32)
    params = layer.init(jax.random.key(0), ls)
    out = layer.apply(params, ls)
    # Distinct lambda* should give distinct embeddings.
    assert not bool(jnp.allclose(out[0], out[1]))
    assert not bool(jnp.allclose(out[1], out[2]))


# ---------------------------------------------------------------------------
# FiLM
# ---------------------------------------------------------------------------


def test_film_node_features():
    layer = FiLM(d_model=32)
    h = jnp.ones((2, 30, 32), dtype=jnp.float32)
    cond = jnp.ones((2, 32), dtype=jnp.float32)
    params = layer.init(jax.random.key(0), h, cond)
    out = layer.apply(params, h, cond)
    assert out.shape == h.shape


def test_film_edge_features():
    layer = FiLM(d_model=32)
    e = jnp.ones((2, 30, 30, 32), dtype=jnp.float32)
    cond = jnp.ones((2, 32), dtype=jnp.float32)
    params = layer.init(jax.random.key(0), e, cond)
    out = layer.apply(params, e, cond)
    assert out.shape == e.shape


# ---------------------------------------------------------------------------
# GraphAttention
# ---------------------------------------------------------------------------


def test_graph_attention_shapes():
    layer = GraphAttention(d_model=64, n_heads=4)
    x = jnp.ones((2, 10, 64), dtype=jnp.float32)
    e = jnp.ones((2, 10, 10, 64), dtype=jnp.float32)
    y = jnp.ones((2, 64), dtype=jnp.float32)
    params = layer.init(jax.random.key(0), x, e, y)
    new_x, new_e, new_y = layer.apply(params, x, e, y)
    assert new_x.shape == x.shape
    assert new_e.shape == e.shape
    assert new_y.shape == y.shape


def test_graph_attention_rejects_invalid_n_heads():
    """d_model must be divisible by n_heads."""
    layer = GraphAttention(d_model=32, n_heads=5)
    x = jnp.ones((1, 4, 32))
    e = jnp.ones((1, 4, 4, 32))
    y = jnp.ones((1, 32))
    with pytest.raises(ValueError, match="divisible"):
        layer.init(jax.random.key(0), x, e, y)


def test_graph_attention_preserves_edge_symmetry():
    layer = GraphAttention(d_model=32, n_heads=4)
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(1, 6, 32)).astype(np.float32))
    raw_e = jnp.asarray(rng.normal(size=(1, 6, 6, 32)).astype(np.float32))
    e = 0.5 * (raw_e + jnp.transpose(raw_e, (0, 2, 1, 3)))
    y = jnp.asarray(rng.normal(size=(1, 32)).astype(np.float32))
    params = layer.init(jax.random.key(1), x, e, y)
    _, new_e, _ = layer.apply(params, x, e, y)
    np.testing.assert_allclose(
        np.asarray(new_e),
        np.asarray(jnp.transpose(new_e, (0, 2, 1, 3))),
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# GraphTransformerLayer
# ---------------------------------------------------------------------------


def test_transformer_layer_shapes():
    layer = GraphTransformerLayer(d_model=32, n_heads=4, d_ff=64, dropout=0.1)
    x = jnp.ones((2, 10, 32))
    e = jnp.ones((2, 10, 10, 32))
    y = jnp.ones((2, 32))
    t_emb = jnp.ones((2, 32))
    l_emb = jnp.ones((2, 32))
    params = layer.init(jax.random.key(0), x, e, y, t_emb, l_emb, deterministic=True)
    new_x, new_e, new_y = layer.apply(params, x, e, y, t_emb, l_emb, deterministic=True)
    assert new_x.shape == x.shape
    assert new_e.shape == e.shape
    assert new_y.shape == y.shape


def test_transformer_layer_film_changes_output():
    """Different conditioning → different output (FiLM is wired)."""
    layer = GraphTransformerLayer(d_model=16, n_heads=4, d_ff=32, dropout=0.0)
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(1, 5, 16)).astype(np.float32))
    e = jnp.asarray(rng.normal(size=(1, 5, 5, 16)).astype(np.float32))
    e = 0.5 * (e + jnp.transpose(e, (0, 2, 1, 3)))
    y = jnp.asarray(rng.normal(size=(1, 16)).astype(np.float32))
    t_emb_a = jnp.zeros((1, 16))
    t_emb_b = jnp.ones((1, 16))
    l_emb = jnp.zeros((1, 16))
    params = layer.init(jax.random.key(0), x, e, y, t_emb_a, l_emb, deterministic=True)
    out_a = layer.apply(params, x, e, y, t_emb_a, l_emb, deterministic=True)
    out_b = layer.apply(params, x, e, y, t_emb_b, l_emb, deterministic=True)
    # The X stream should differ when t embedding changes.
    assert not bool(jnp.allclose(out_a[0], out_b[0]))


# ---------------------------------------------------------------------------
# Denoiser end-to-end
# ---------------------------------------------------------------------------


def test_denoiser_default_shapes():
    cfg = DenoiserConfig()
    model = Denoiser(cfg=cfg)
    e_in = jnp.zeros((2, cfg.n, cfg.n), dtype=jnp.int32)
    t = jnp.array([10, 200], dtype=jnp.int32)
    ls = jnp.array([5.0, -1.0], dtype=jnp.float32)
    params = model.init(jax.random.key(0), e_in, t, ls)
    out = model.apply(params, e_in, t, ls)
    assert out.shape == (2, cfg.n, cfg.n, cfg.num_edge_classes)


def test_denoiser_output_symmetric():
    cfg = DenoiserConfig(num_layers=2, d_model=32, n_heads=4, d_ff=64)
    model = Denoiser(cfg=cfg)
    e_in = jnp.zeros((1, cfg.n, cfg.n), dtype=jnp.int32)
    t = jnp.array([100], dtype=jnp.int32)
    ls = jnp.array([5.0], dtype=jnp.float32)
    params = model.init(jax.random.key(0), e_in, t, ls)
    out = model.apply(params, e_in, t, ls)
    np.testing.assert_allclose(
        np.asarray(out),
        np.asarray(jnp.transpose(out, (0, 2, 1, 3))),
        atol=1e-5,
    )


def test_denoiser_supports_c2():
    cfg = DenoiserConfig(num_edge_classes=2, num_layers=2, d_model=32, n_heads=4, d_ff=64)
    model = Denoiser(cfg=cfg)
    e_in = jnp.zeros((1, cfg.n, cfg.n), dtype=jnp.int32)
    t = jnp.array([10], dtype=jnp.int32)
    ls = jnp.array([3.0], dtype=jnp.float32)
    params = model.init(jax.random.key(0), e_in, t, ls)
    out = model.apply(params, e_in, t, ls)
    assert out.shape[-1] == 2


def test_denoiser_supports_c3():
    """`docs/DESIGN.md` §Denoiser architecture extensibility: bumping num_edge_classes is one config line."""
    cfg = DenoiserConfig(num_edge_classes=3, num_layers=2, d_model=32, n_heads=4, d_ff=64)
    model = Denoiser(cfg=cfg)
    # MASK index = 3 in the noisy alphabet.
    e_in = jnp.zeros((1, cfg.n, cfg.n), dtype=jnp.int32)
    t = jnp.array([10], dtype=jnp.int32)
    ls = jnp.array([3.0], dtype=jnp.float32)
    params = model.init(jax.random.key(0), e_in, t, ls)
    out = model.apply(params, e_in, t, ls)
    assert out.shape[-1] == 3


def test_denoiser_responds_to_lambda_change():
    """Changing λ* changes the prediction (FiLM is wired through)."""
    cfg = DenoiserConfig(num_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0)
    model = Denoiser(cfg=cfg)
    e_in = jnp.zeros((1, cfg.n, cfg.n), dtype=jnp.int32)
    t = jnp.array([100], dtype=jnp.int32)
    params = model.init(jax.random.key(0), e_in, t, jnp.array([5.0], dtype=jnp.float32))
    out_a = model.apply(params, e_in, t, jnp.array([5.0], dtype=jnp.float32))
    out_b = model.apply(params, e_in, t, jnp.array([20.0], dtype=jnp.float32))
    assert not bool(jnp.allclose(out_a, out_b))


def test_denoiser_responds_to_t_change():
    cfg = DenoiserConfig(num_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0)
    model = Denoiser(cfg=cfg)
    e_in = jnp.zeros((1, cfg.n, cfg.n), dtype=jnp.int32)
    ls = jnp.array([5.0], dtype=jnp.float32)
    params = model.init(jax.random.key(0), e_in, jnp.array([100], dtype=jnp.int32), ls)
    out_a = model.apply(params, e_in, jnp.array([100], dtype=jnp.int32), ls)
    out_b = model.apply(params, e_in, jnp.array([400], dtype=jnp.int32), ls)
    assert not bool(jnp.allclose(out_a, out_b))


def test_denoiser_jit_compiles():
    """Forward must be jit-compatible."""
    cfg = DenoiserConfig(num_layers=2, d_model=32, n_heads=4, d_ff=64)
    model = Denoiser(cfg=cfg)
    e_in = jnp.zeros((2, cfg.n, cfg.n), dtype=jnp.int32)
    t = jnp.array([10, 200], dtype=jnp.int32)
    ls = jnp.array([5.0, -1.0], dtype=jnp.float32)
    params = model.init(jax.random.key(0), e_in, t, ls)

    @jax.jit
    def forward(p, e, t, ls):
        return model.apply(p, e, t, ls)

    out = forward(params, e_in, t, ls)
    assert out.shape == (2, cfg.n, cfg.n, cfg.num_edge_classes)
