"""Noise schedule + closed-form forward sampling for absorbing diffusion.

For an alphabet of size ``C + 1`` — ``C`` clean classes plus a MASK
state — the per-step forward kernel is

.. math::

    Q^t = \\begin{pmatrix}
      (1-\\beta_t) I_C & \\beta_t \\mathbf{1} \\\\
      0 & 1
    \\end{pmatrix},

i.e. with probability ``1 - β_t`` an unmasked token stays, with
probability ``β_t`` it transitions to MASK; once masked, always
masked. This is the absorbing-state formulation from Austin et al.
2021 / Sahoo et al. 2024 (MDLM §3.2). For binary edges (``C = 2``)
the alphabet is ``{0, 1, MASK}`` and the kernel is the 3×3 matrix
documented in the technical note §5.1.

The cumulative kernel and the closed form for ``q(z^t | z^0)`` are
much simpler than the general categorical case because the only
non-self transition is *mask*. Concretely, for any clean class
``i ∈ [0, C)``:

* ``Pr[z^t = i | z^0 = i] = bar_alpha_t``  (stayed unmasked)
* ``Pr[z^t = MASK | z^0 = i] = 1 - bar_alpha_t``
* ``Pr[z^t = j | z^0 = i] = 0`` for ``j ∉ {i, MASK}``

where ``bar_alpha_t = prod_{s=1}^{t} (1 - β_s)``. This is the
fast-sampling property that makes diffusion training cheap: we
*never* iterate ``t`` steps of the kernel, only sample directly
from the closed form.

Schedule: cosine (Nichol & Dhariwal 2021 §3.2),
``bar_alpha_t = cos(0.5 π (t/T + s) / (1 + s))^2`` with ``s = 0.008``,
clipped to ``[eps, 1 - eps]`` for numerical stability.

`docs/DESIGN.md` §Denoiser architecture config.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from model.config import DiffusionConfig


def cosine_alpha_bar(num_steps: int, s: float = 0.008) -> jax.Array:
    """Compute ``bar_alpha_t`` for ``t ∈ [0, num_steps]``.

    Args:
        num_steps: Number of forward-process steps T (≥ 1).
        s: Offset preventing β_t = 0 at t = 0.

    Returns:
        Array of shape ``(num_steps + 1,)`` f32 with
        ``bar_alpha[0] = 1.0`` and ``bar_alpha[T] ≈ 0``. Strictly
        decreasing.

    Notes:
        Index 0 corresponds to "no noise" (clean graph, never used
        in training but defined for the schedule edge case).
        Index t ∈ [1, T] is the noise level at diffusion step t.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    t = jnp.arange(num_steps + 1, dtype=jnp.float32) / num_steps
    f = jnp.cos((t + s) / (1.0 + s) * 0.5 * jnp.pi) ** 2
    # Normalise so bar_alpha[0] = 1 exactly.
    return f / f[0]


def derive_betas(alpha_bar: jax.Array, eps_clip: float = 1e-5) -> jax.Array:
    """Recover the per-step β_t from the cumulative ``bar_alpha`` curve.

    Args:
        alpha_bar: Array of shape ``(T + 1,)`` from
            :func:`cosine_alpha_bar`. ``alpha_bar[0]`` corresponds to
            t = 0 and must be 1.0; ``alpha_bar[t]`` corresponds to
            cumulative survival after t steps.
        eps_clip: Lower bound on ``β_t`` to prevent log(0) and upper
            bound on ``1 - β_t`` to prevent the kernel from collapsing.

    Returns:
        Array of shape ``(T,)`` f32 with ``betas[t-1]`` being the
        single-step mask probability β_t. Clipped to ``[eps_clip,
        1 - eps_clip]``.
    """
    # β_t = 1 - bar_alpha_t / bar_alpha_{t-1}, defined for t = 1 .. T.
    ratio = alpha_bar[1:] / alpha_bar[:-1]
    betas = 1.0 - ratio
    return jnp.clip(betas, eps_clip, 1.0 - eps_clip)


def make_schedule(cfg: DiffusionConfig) -> tuple[jax.Array, jax.Array]:
    """Build ``(bar_alpha, betas)`` from a :class:`DiffusionConfig`.

    Returns:
        bar_alpha: ``(T + 1,)`` f32 cumulative survival.
        betas: ``(T,)`` f32 per-step mask probability.
    """
    if cfg.schedule != "cosine":
        raise ValueError(f"Phase 2a only implements the cosine schedule; got {cfg.schedule!r}")
    bar_alpha = cosine_alpha_bar(cfg.num_diffusion_steps, s=cfg.cosine_s)
    betas = derive_betas(bar_alpha, eps_clip=cfg.eps_clip)
    return bar_alpha, betas


def transition_matrix(beta_t: jax.Array, num_clean_classes: int) -> jax.Array:
    """Build the per-step forward kernel ``Q^t`` of shape ``(C+1, C+1)``.

    Args:
        beta_t: Scalar f32 mask probability at step t.
        num_clean_classes: Number of clean classes C; output alphabet
            is C + 1 (clean classes + MASK).

    Returns:
        Array of shape ``(C+1, C+1)`` f32. Rows index the *previous*
        state, columns index the *next* state. Row sums are 1.

    Layout (with clean classes 0..C-1 and MASK at index C):

    * ``Q[i, i]   = 1 - β_t`` for clean ``i``
    * ``Q[i, C]   = β_t``     for clean ``i``
    * ``Q[C, C]   = 1``        (MASK is absorbing)
    """
    c = num_clean_classes
    q = jnp.zeros((c + 1, c + 1), dtype=jnp.float32)
    # Clean → clean (self-stay)
    q = q.at[jnp.arange(c), jnp.arange(c)].set(1.0 - beta_t)
    # Clean → MASK
    q = q.at[:c, c].set(beta_t)
    # MASK → MASK
    q = q.at[c, c].set(1.0)
    return q


def cumulative_transition_matrix(bar_alpha_t: jax.Array, num_clean_classes: int) -> jax.Array:
    """Build the cumulative kernel ``bar_Q^t`` directly from ``bar_alpha_t``.

    Closed form for absorbing diffusion: at time t,

    * a clean token stays at its clean value with probability ``bar_alpha_t``
    * else it has transitioned to MASK (with probability ``1 - bar_alpha_t``)

    This avoids matrix-multiplying ``Q^1 · ... · Q^t`` and is what makes
    forward sampling cheap.

    Args:
        bar_alpha_t: Scalar f32 cumulative survival probability.
        num_clean_classes: Number of clean classes C.

    Returns:
        Array of shape ``(C+1, C+1)`` f32 with ``bar_Q^t[i, j]`` being
        ``Pr[z^t = j | z^0 = i]``.
    """
    c = num_clean_classes
    q_bar = jnp.zeros((c + 1, c + 1), dtype=jnp.float32)
    # Clean i → clean i with bar_alpha
    q_bar = q_bar.at[jnp.arange(c), jnp.arange(c)].set(bar_alpha_t)
    # Clean i → MASK with 1 - bar_alpha
    q_bar = q_bar.at[:c, c].set(1.0 - bar_alpha_t)
    # MASK absorbing
    q_bar = q_bar.at[c, c].set(1.0)
    return q_bar


def sample_q_zt_given_z0(
    z0: jax.Array,
    bar_alpha_t: jax.Array,
    num_clean_classes: int,
    rng_key: jax.Array,
) -> jax.Array:
    """Sample ``z^t ~ q(z^t | z^0)`` from the closed form.

    For each entry of ``z0``, with probability ``bar_alpha_t`` keep
    its current class and with probability ``1 - bar_alpha_t``
    replace by the MASK index ``num_clean_classes``.

    Args:
        z0: Integer tensor of clean classes, any shape ``(...)``,
            values in ``[0, C)``.
        bar_alpha_t: Scalar f32 cumulative survival probability at
            step t (broadcasts over ``z0``'s shape).
        num_clean_classes: C.
        rng_key: PRNG key for the Bernoulli draw.

    Returns:
        Integer tensor of the same shape as ``z0`` with values in
        ``[0, C]`` (C = MASK).
    """
    # Bernoulli(1 - bar_alpha_t) → True ⇒ mask, False ⇒ keep.
    mask_prob = 1.0 - bar_alpha_t
    u = jax.random.uniform(rng_key, shape=z0.shape, dtype=jnp.float32)
    masked = u < mask_prob
    mask_value = jnp.array(num_clean_classes, dtype=z0.dtype)
    return jnp.where(masked, mask_value, z0)


def sample_q_zt_for_edges(
    edges_z0: jax.Array,
    bar_alpha_t: jax.Array,
    num_clean_classes: int,
    rng_key: jax.Array,
) -> jax.Array:
    """Convenience wrapper for the symmetric upper-triangle edge tensor.

    Samples noise on the upper triangle (i < j) and mirrors to the
    lower triangle so the noisy adjacency stays symmetric. The
    diagonal is preserved (returns the input z0's diagonal, which the
    caller is responsible for keeping at the clean-zero class).

    Args:
        edges_z0: ``(B, n, n)`` int32, clean edge classes (values in
            ``[0, C)``). Symmetric, zero-diagonal.
        bar_alpha_t: Scalar f32 or ``(B,)`` f32 (per-sample noise
            level). Broadcasts to ``(B, n, n)``.
        num_clean_classes: C.
        rng_key: PRNG key.

    Returns:
        ``(B, n, n)`` int32 with values in ``[0, C]``, symmetric,
        same diagonal as ``edges_z0``.
    """
    b, n, _ = edges_z0.shape
    if bar_alpha_t.ndim == 0:
        ba = jnp.broadcast_to(bar_alpha_t, (b, n, n))
    else:
        ba = bar_alpha_t[:, None, None]
        ba = jnp.broadcast_to(ba, (b, n, n))

    # Upper-triangle Bernoulli: same noise applied to (i,j) and (j,i).
    upper_mask = jnp.triu(jnp.ones((n, n), dtype=bool), k=1)  # (n, n)
    u = jax.random.uniform(rng_key, shape=(b, n, n), dtype=jnp.float32)
    u_sym = jnp.where(upper_mask, u, jnp.transpose(u, (0, 2, 1)))
    masked = u_sym < (1.0 - ba)
    mask_value = jnp.array(num_clean_classes, dtype=edges_z0.dtype)

    # Apply masking on off-diagonal only; preserve diagonal.
    diag_mask = jnp.eye(n, dtype=bool)
    masked = jnp.where(diag_mask[None, :, :], False, masked)
    return jnp.where(masked, mask_value, edges_z0)


__all__ = [
    "cosine_alpha_bar",
    "cumulative_transition_matrix",
    "derive_betas",
    "make_schedule",
    "sample_q_zt_for_edges",
    "sample_q_zt_given_z0",
    "transition_matrix",
]
