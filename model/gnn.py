"""Graph transformer denoiser with three-FiLM conditioning.

Architecture (`docs/DESIGN.md` §Denoiser architecture):

* :class:`PositionalEmbedding`     - per-vertex learnable embedding (n, d_model)
* :class:`EdgeEmbedding`           - per-class learnable embedding (C+1, d_model)
* :class:`TimeEmbedding`           - sinusoidal(t) → MLP → R^{d_model}
* :class:`SpectralTargetEmbedding` - sinusoidal(λ*) → MLP → R^{d_model}
* :class:`GraphAttention`          - DiGress Fig 6: edge-conditioned multi-head
                                     self-attention with FiLM(t, y, λ*)
* :class:`GraphTransformerLayer`   - Attention + FFN + LayerNorm + residual on
                                     each of (X, E, y)
* :class:`Denoiser`                - stack of L layers + prediction head

Permutation equivariance is by construction:

* PositionalEmbedding is keyed by vertex *index*; permuting the input
  permutes the lookup, which is the equivariant action.
* Self-attention with edge bias is pairwise-equivariant.
* PNA (mean / min / max / std) aggregations are permutation-*invariant*
  for the global y; broadcasting y back is invariant.
* Symmetrising the prediction ``(P + P^T) / 2`` commutes with row/col
  permutation.

The equivariance test in ``tests/test_denoiser_equivariance.py`` is the
non-negotiable gate.

Shape conventions:

* ``X``  : ``(B, n, d_model)`` f32 — node embeddings.
* ``E``  : ``(B, n, n, d_model)`` f32 — edge embeddings.
* ``y``  : ``(B, d_model)`` f32 — global graph summary.
* ``t``  : ``(B,)`` int32 — diffusion step indices in ``[0, T)``.
* ``ls`` : ``(B,)`` f32 — spectral target λ* (or sentinel -1.0).
* ``E_in``  (model input)  : ``(B, n, n)`` int32 — noisy edge classes,
  values in ``[0, C]`` (C = MASK).
* ``E_out`` (model output) : ``(B, n, n, num_edge_classes)`` f32 logits.

`docs/DESIGN.md` §Denoiser architecture records the rationale; `docs/DESIGN.md` §CFG-guided sampling records the CFG protocol.
"""

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp

from model.config import DenoiserConfig

# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


class PositionalEmbedding(nn.Module):
    """Permutation-invariant initial node embedding.

    Originally specified in Phase 2a §2.2 as a per-vertex table of
    shape ``(n, d_model)`` indexed by vertex id, but a per-vertex
    table breaks permutation equivariance: the embedding at index 0
    is *different* from the embedding at index 5, so permuting the
    adjacency does not produce a correspondingly permuted output.
    The equivariance gate (§2.4) is non-negotiable, so we ship a
    single learned vector broadcast to every vertex instead. This
    is the minimal modification that preserves equivariance and
    keeps the X stream a non-zero starting point. Recorded in the
    Phase 2a close-out as Deviation A.

    Node identity ends up flowing through the GNN entirely from the
    edge embedding (which sees the asymmetric noisy adjacency) and
    the FiLM conditioning channels — exactly the design DiGress uses
    for QM9 once the per-atom features are stripped.

    Attributes:
        n: Vertex count (unused at apply time; kept for API stability).
        d_model: Embedding width.
    """

    n: int
    d_model: int

    @nn.compact
    def __call__(self, batch_size: int) -> jax.Array:
        """Return ``(B, n, d_model)`` f32 — same embedding for every
        position and every batch element."""
        emb = self.param(
            "embedding",
            nn.initializers.normal(stddev=0.02),
            (1, self.d_model),
            jnp.float32,
        )
        return jnp.broadcast_to(emb, (batch_size, self.n, self.d_model))


class EdgeEmbedding(nn.Module):
    """Per-edge-class learnable embedding.

    Maps integer edge classes in ``[0, C]`` (C = MASK index) to
    ``d_model``-dim vectors via a learnable lookup table.

    Attributes:
        num_classes: Alphabet size including MASK (i.e., C + 1).
        d_model: Embedding width.
    """

    num_classes: int
    d_model: int

    @nn.compact
    def __call__(self, e_idx: jax.Array) -> jax.Array:
        """Args:
            e_idx: ``(B, n, n)`` int32 with values in ``[0, num_classes)``.

        Returns:
            ``(B, n, n, d_model)`` f32.
        """
        emb = self.param(
            "embedding",
            nn.initializers.normal(stddev=0.02),
            (self.num_classes, self.d_model),
            jnp.float32,
        )
        return emb[e_idx]


def _sinusoidal_embedding(x: jax.Array, dim: int) -> jax.Array:
    """Standard transformer sinusoidal embedding for a scalar/vector.

    Args:
        x: ``(B,)`` f32 or int32. Cast to f32 internally.
        dim: Output dimension (must be even).

    Returns:
        ``(B, dim)`` f32.
    """
    if dim % 2 != 0:
        raise ValueError(f"dim must be even, got {dim}")
    half = dim // 2
    freqs = jnp.exp(-jnp.log(10_000.0) * jnp.arange(half, dtype=jnp.float32) / max(half - 1, 1))
    angles = x.astype(jnp.float32)[:, None] * freqs[None, :]
    return jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1)


class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding followed by a 2-layer MLP.

    Attributes:
        d_model: Output width.
    """

    d_model: int

    @nn.compact
    def __call__(self, t: jax.Array) -> jax.Array:
        """Args:
            t: ``(B,)`` int32 diffusion step indices.

        Returns:
            ``(B, d_model)`` f32.
        """
        h = _sinusoidal_embedding(t, self.d_model)
        h = nn.Dense(self.d_model)(h)
        h = nn.gelu(h)
        h = nn.Dense(self.d_model)(h)
        return h


class SpectralTargetEmbedding(nn.Module):
    """Sinusoidal embedding of λ* followed by a 2-layer MLP.

    The sentinel value ``cfg.lambda2_uncond_sentinel`` (default -1.0)
    flows through the same path; the MLP learns to map it to the
    "neutral" embedding for the unconditional CFG path. `docs/DESIGN.md` §CFG-guided sampling.

    Attributes:
        d_model: Output width.
        scale: Multiplier on λ* before sinusoidal embedding. Default
            10.0 spreads typical λ ∈ [0, 30] across the sinusoidal
            frequencies.
    """

    d_model: int
    scale: float = 10.0

    @nn.compact
    def __call__(self, lambda_star: jax.Array) -> jax.Array:
        """Args:
            lambda_star: ``(B,)`` f32. Includes the sentinel value
                ``-1.0`` for unconditional samples (with probability
                ``cfg.p_uncond`` during training).

        Returns:
            ``(B, d_model)`` f32.
        """
        x = lambda_star * self.scale
        h = _sinusoidal_embedding(x, self.d_model)
        h = nn.Dense(self.d_model)(h)
        h = nn.gelu(h)
        h = nn.Dense(self.d_model)(h)
        return h


# ---------------------------------------------------------------------------
# FiLM helper
# ---------------------------------------------------------------------------


class FiLM(nn.Module):
    """Affine modulation: ``h ← (1 + γ) ⊙ h + β`` with γ, β predicted from cond.

    Three FiLM channels feed each transformer layer (t, y, λ*); each
    instantiation of FiLM is one channel.

    Attributes:
        d_model: Width of the modulated tensor.
    """

    d_model: int

    @nn.compact
    def __call__(self, h: jax.Array, cond: jax.Array) -> jax.Array:
        """Args:
            h: ``(..., d_model)`` f32 — the tensor being modulated.
            cond: ``(B, d_model)`` f32 — the conditioning vector.

        Returns:
            Modulated ``h`` of the same shape as the input.
        """
        out = nn.Dense(2 * self.d_model)(cond)  # (B, 2*d)
        gamma, beta = jnp.split(out, 2, axis=-1)
        # Broadcast over leading dims of h (n or n*n).
        n_extra_dims = h.ndim - cond.ndim
        for _ in range(n_extra_dims):
            gamma = gamma[:, None, ...]
            beta = beta[:, None, ...]
        return (1.0 + gamma) * h + beta


# ---------------------------------------------------------------------------
# Graph attention block (DiGress Fig 6)
# ---------------------------------------------------------------------------


class GraphAttention(nn.Module):
    """Edge-conditioned multi-head self-attention with global FiLM.

    Mirrors DiGress's :class:`NodeEdgeBlock` (see
    ``reference/DiGress/src/models/transformer_model.py``) but in JAX/
    Flax with three FiLM channels (t, y, λ*) instead of two.

    Attributes:
        d_model: Width of X, E, y.
        n_heads: Number of attention heads. ``d_model % n_heads == 0``.
    """

    d_model: int
    n_heads: int

    def setup(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        self.d_head = self.d_model // self.n_heads

        # Q, K, V projections
        self.q = nn.Dense(self.d_model, name="q")
        self.k = nn.Dense(self.d_model, name="k")
        self.v = nn.Dense(self.d_model, name="v")

        # E → attention bias and FiLM scale on QK^T
        self.e_mul = nn.Dense(self.d_model, name="e_mul")
        self.e_add = nn.Dense(self.d_model, name="e_add")

        # y → FiLM on E
        self.y_e_mul = nn.Dense(self.d_model, name="y_e_mul")
        self.y_e_add = nn.Dense(self.d_model, name="y_e_add")

        # y → FiLM on X
        self.y_x_mul = nn.Dense(self.d_model, name="y_x_mul")
        self.y_x_add = nn.Dense(self.d_model, name="y_x_add")

        # Output projections
        self.x_out = nn.Dense(self.d_model, name="x_out")
        self.e_out = nn.Dense(self.d_model, name="e_out")

        # y update
        self.y_y = nn.Dense(self.d_model, name="y_y")
        self.x_to_y = nn.Dense(self.d_model, name="x_to_y")
        self.e_to_y = nn.Dense(self.d_model, name="e_to_y")
        self.y_out_1 = nn.Dense(self.d_model, name="y_out_1")
        self.y_out_2 = nn.Dense(self.d_model, name="y_out_2")

    def __call__(
        self, x: jax.Array, e: jax.Array, y: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Args:
            x: ``(B, n, d_model)`` f32 node features.
            e: ``(B, n, n, d_model)`` f32 edge features (symmetric).
            y: ``(B, d_model)`` f32 global features.

        Returns:
            ``(x', e', y')`` of the same shapes.
        """
        b, n, d = x.shape

        # 1. Q, K, V → reshape to heads.
        q = self.q(x).reshape(b, n, self.n_heads, self.d_head)
        k = self.k(x).reshape(b, n, self.n_heads, self.d_head)
        v = self.v(x).reshape(b, n, self.n_heads, self.d_head)

        # Pairwise outer-product Q ⊙ K (over n_i, n_j) per head.
        # Y[b, i, j, h, d] = Q[b, i, h, d] * K[b, j, h, d]
        attn = q[:, :, None, :, :] * k[:, None, :, :, :]  # (B, n, n, H, d_head)
        attn = attn / jnp.sqrt(self.d_head)

        # 2. Incorporate E into attention scores via FiLM-style scale + bias.
        # Reshape e_mul(E), e_add(E) into heads.
        e_mul = self.e_mul(e).reshape(b, n, n, self.n_heads, self.d_head)
        e_add = self.e_add(e).reshape(b, n, n, self.n_heads, self.d_head)
        attn = attn * (e_mul + 1.0) + e_add  # (B, n, n, H, d_head)

        # 3. Update E with y FiLM. New E uses the attention tensor flattened.
        new_e = attn.reshape(b, n, n, self.d_model)
        ye_mul = self.y_e_mul(y)[:, None, None, :]  # (B, 1, 1, d_model)
        ye_add = self.y_e_add(y)[:, None, None, :]
        new_e = ye_add + (ye_mul + 1.0) * new_e
        new_e = self.e_out(new_e)
        # Symmetrise — preserve A_ij = A_ji equivariance.
        new_e = 0.5 * (new_e + jnp.transpose(new_e, (0, 2, 1, 3)))

        # 4. Compute attention weights via softmax over j (reduce dim).
        #    attn is the per-pair logit before reduction; sum over d_head.
        attn_logits = jnp.sum(attn, axis=-1)  # (B, n, n, H)
        attn_weights = jax.nn.softmax(attn_logits, axis=2)  # softmax over j

        # 5. Weighted sum of V: out[b, i, h, d] = Σ_j attn[b, i, j, h] * V[b, j, h, d]
        v_expanded = v[:, None, :, :, :]  # (B, 1, n, H, d_head)
        weighted = attn_weights[..., None] * v_expanded
        new_x = jnp.sum(weighted, axis=2)  # (B, n, H, d_head)
        new_x = new_x.reshape(b, n, self.d_model)

        # 6. y FiLM on X
        yx_mul = self.y_x_mul(y)[:, None, :]  # (B, 1, d_model)
        yx_add = self.y_x_add(y)[:, None, :]
        new_x = yx_add + (yx_mul + 1.0) * new_x
        new_x = self.x_out(new_x)

        # 7. Update y: PNA-style aggregation of X and E feeds y.
        x_summary = _pna_node(x)  # (B, 4*d_model) → mean/min/max/std hstack
        e_summary = _pna_edge(e)  # (B, 4*d_model)
        new_y = self.y_y(y) + self.x_to_y(x_summary) + self.e_to_y(e_summary)
        new_y = self.y_out_2(nn.gelu(self.y_out_1(new_y)))

        return new_x, new_e, new_y


_PNA_STD_EPS: float = 1e-6
"""Numerical-stability epsilon under the sqrt in the PNA std aggregator.

Without this, ``std`` of a near-constant feature column is zero and
its gradient is ``1 / (2 * sqrt(0)) = inf``. A constant per-vertex
positional embedding produces exactly that condition at the very
first training step, cascading the parameter update to NaN."""


def _pna_node(x: jax.Array) -> jax.Array:
    """PNA-style permutation-invariant aggregation of node features.

    Args:
        x: ``(B, n, d)`` f32.

    Returns:
        ``(B, 4*d)`` f32 — concatenation of ``[mean, min, max, std]``.
    """
    mean = jnp.mean(x, axis=1)
    mn = jnp.min(x, axis=1)
    mx = jnp.max(x, axis=1)
    var = jnp.var(x, axis=1)
    std = jnp.sqrt(var + _PNA_STD_EPS)
    return jnp.concatenate([mean, mn, mx, std], axis=-1)


def _pna_edge(e: jax.Array) -> jax.Array:
    """PNA-style permutation-invariant aggregation of edge features.

    Args:
        e: ``(B, n, n, d)`` f32.

    Returns:
        ``(B, 4*d)`` f32 — concatenation of ``[mean, min, max, std]``
        over the (n, n) axes.
    """
    mean = jnp.mean(e, axis=(1, 2))
    mn = jnp.min(e, axis=(1, 2))
    mx = jnp.max(e, axis=(1, 2))
    var = jnp.var(e, axis=(1, 2))
    std = jnp.sqrt(var + _PNA_STD_EPS)
    return jnp.concatenate([mean, mn, mx, std], axis=-1)


# ---------------------------------------------------------------------------
# Graph transformer layer
# ---------------------------------------------------------------------------


class GraphTransformerLayer(nn.Module):
    """One DiGress-style transformer layer with three FiLM conditioning channels.

    Layer order:

    1. FiLM modulation of (x, e) by t, y_global (the running y), and λ*.
       y_global is the *running* global summary; y_residual_in is what
       the residual stream uses.
    2. GraphAttention(x, e, y_residual_in).
    3. Dropout + LayerNorm + residual on (x, e, y).
    4. FFN + Dropout + LayerNorm + residual on (x, e, y).

    Attributes:
        d_model: Hidden width.
        n_heads: Number of attention heads.
        d_ff: FFN inner width.
        dropout: Dropout rate.
    """

    d_model: int
    n_heads: int
    d_ff: int
    dropout: float

    def setup(self) -> None:
        self.attn = GraphAttention(d_model=self.d_model, n_heads=self.n_heads)

        # Three FiLM channels per stream (X, E) — λ*, t, y are the three
        # conditioning signals. We apply all three sequentially.
        self.film_t_x = FiLM(d_model=self.d_model)
        self.film_y_x = FiLM(d_model=self.d_model)
        self.film_l_x = FiLM(d_model=self.d_model)
        self.film_t_e = FiLM(d_model=self.d_model)
        self.film_y_e = FiLM(d_model=self.d_model)
        self.film_l_e = FiLM(d_model=self.d_model)

        self.norm_x_1 = nn.LayerNorm()
        self.norm_x_2 = nn.LayerNorm()
        self.norm_e_1 = nn.LayerNorm()
        self.norm_e_2 = nn.LayerNorm()
        self.norm_y_1 = nn.LayerNorm()
        self.norm_y_2 = nn.LayerNorm()

        self.ffn_x_1 = nn.Dense(self.d_ff)
        self.ffn_x_2 = nn.Dense(self.d_model)
        self.ffn_e_1 = nn.Dense(self.d_ff)
        self.ffn_e_2 = nn.Dense(self.d_model)
        self.ffn_y_1 = nn.Dense(self.d_ff)
        self.ffn_y_2 = nn.Dense(self.d_model)

        self.drop = nn.Dropout(rate=self.dropout)

    def __call__(
        self,
        x: jax.Array,
        e: jax.Array,
        y: jax.Array,
        t_emb: jax.Array,
        l_emb: jax.Array,
        deterministic: bool,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Args:
            x: ``(B, n, d_model)`` f32 node stream.
            e: ``(B, n, n, d_model)`` f32 edge stream.
            y: ``(B, d_model)`` f32 global stream.
            t_emb: ``(B, d_model)`` f32 — time embedding.
            l_emb: ``(B, d_model)`` f32 — λ* embedding.
            deterministic: If True, dropout is disabled (eval / sampling).

        Returns:
            ``(x', e', y')`` after attention + FFN + residuals.
        """
        # FiLM on x and e by (t, y, λ*).
        x_mod = self.film_l_x(self.film_y_x(self.film_t_x(x, t_emb), y), l_emb)
        e_mod = self.film_l_e(self.film_y_e(self.film_t_e(e, t_emb), y), l_emb)

        # Attention + residual + LayerNorm.
        attn_x, attn_e, attn_y = self.attn(x_mod, e_mod, y)
        x = self.norm_x_1(x + self.drop(attn_x, deterministic=deterministic))
        e = self.norm_e_1(e + self.drop(attn_e, deterministic=deterministic))
        y = self.norm_y_1(y + self.drop(attn_y, deterministic=deterministic))

        # FFN on each stream + residual + LayerNorm.
        x_ff = self.ffn_x_2(nn.gelu(self.ffn_x_1(x)))
        e_ff = self.ffn_e_2(nn.gelu(self.ffn_e_1(e)))
        y_ff = self.ffn_y_2(nn.gelu(self.ffn_y_1(y)))
        x = self.norm_x_2(x + self.drop(x_ff, deterministic=deterministic))
        e = self.norm_e_2(e + self.drop(e_ff, deterministic=deterministic))
        y = self.norm_y_2(y + self.drop(y_ff, deterministic=deterministic))
        # Symmetrise edges to preserve undirected-graph equivariance.
        e = 0.5 * (e + jnp.transpose(e, (0, 2, 1, 3)))
        return x, e, y


# ---------------------------------------------------------------------------
# Top-level denoiser
# ---------------------------------------------------------------------------


class Denoiser(nn.Module):
    """Graph transformer denoiser with three-FiLM conditioning.

    Inputs: noisy edge classes ``(B, n, n)`` int32 in ``[0, num_edge_classes]``,
    diffusion step ``(B,)`` int32, and spectral target ``(B,)`` f32.

    Outputs: per-edge logits over the ``num_edge_classes`` *clean* classes
    (no MASK in the output) of shape ``(B, n, n, num_edge_classes)``.

    The output is symmetrised over the (i, j) axes before return.

    Attributes:
        cfg: A frozen :class:`DenoiserConfig`.
    """

    cfg: DenoiserConfig

    def setup(self) -> None:
        c = self.cfg
        self.pos_emb = PositionalEmbedding(n=c.n, d_model=c.d_model)
        self.edge_emb = EdgeEmbedding(num_classes=c.num_edge_classes + 1, d_model=c.d_model)
        self.time_emb = TimeEmbedding(d_model=c.d_model)
        self.lambda_emb = SpectralTargetEmbedding(d_model=c.d_model)

        self.layers = [
            GraphTransformerLayer(
                d_model=c.d_model,
                n_heads=c.n_heads,
                d_ff=c.d_ff,
                dropout=c.dropout,
                name=f"layer_{i}",
            )
            for i in range(c.num_layers)
        ]

        # Initial y bootstrap from PNA aggregations.
        self.y_init_dense = nn.Dense(c.d_model, name="y_init")

        # Output head produces logits over clean classes only (no MASK).
        self.head = nn.Dense(c.num_edge_classes, name="head")

    def __call__(
        self,
        e_in: jax.Array,
        t: jax.Array,
        lambda_star: jax.Array,
        *,
        deterministic: bool = True,
    ) -> jax.Array:
        """Args:
            e_in: ``(B, n, n)`` int32 noisy edge classes in
                ``[0, num_edge_classes]`` (the upper end is MASK).
            t: ``(B,)`` int32 diffusion step indices.
            lambda_star: ``(B,)`` f32 spectral target (or sentinel).
            deterministic: If True, dropout is disabled.

        Returns:
            ``(B, n, n, num_edge_classes)`` f32 logits over clean
            classes. Symmetric over (i, j).
        """
        b = e_in.shape[0]

        # Embeddings.
        x = self.pos_emb(b)  # (B, n, d_model)
        e = self.edge_emb(e_in)  # (B, n, n, d_model)
        # Symmetrise edge embedding for equivariance with the symmetric input.
        e = 0.5 * (e + jnp.transpose(e, (0, 2, 1, 3)))

        t_emb = self.time_emb(t)  # (B, d_model)
        l_emb = self.lambda_emb(lambda_star)  # (B, d_model)

        # Initial y from PNA aggregations of (X, E).
        x_summary = _pna_node(x)
        e_summary = _pna_edge(e)
        y = self.y_init_dense(jnp.concatenate([x_summary, e_summary], axis=-1))

        for layer in self.layers:
            x, e, y = layer(x, e, y, t_emb, l_emb, deterministic=deterministic)

        # Prediction head.
        logits = self.head(e)  # (B, n, n, num_edge_classes)
        # Symmetrise over (i, j) — class axis is unaffected.
        logits = 0.5 * (logits + jnp.transpose(logits, (0, 2, 1, 3)))
        return logits


__all__ = [
    "Denoiser",
    "EdgeEmbedding",
    "FiLM",
    "GraphAttention",
    "GraphTransformerLayer",
    "PositionalEmbedding",
    "SpectralTargetEmbedding",
    "TimeEmbedding",
]
