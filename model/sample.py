"""Reverse-diffusion sampling with classifier-free guidance (Phase 3).

`docs/DESIGN.md` §CFG-guided sampling specifies the protocol; this module implements it.

The reverse process takes the trained denoiser :math:`\\phi_\\theta`
(production checkpoint at step 52,000; the project release notes pin) and turns it into conditional graph generation.

Algorithm summary (`docs/DESIGN.md` §CFG-guided sampling; see the ADR for the math):

* Initialise :math:`z^T` to all-MASK off-diagonal, zero on diagonal.
* For ``t = T, ..., 1``:

    1. Two CFG forward passes:
       ``L_cond = phi(z^t, t, lambda_star)``,
       ``L_uncond = phi(z^t, t, sentinel = -1.0)``.
    2. ``L_guided = (1 + w) * L_cond - w * L_uncond`` per `docs/DESIGN.md` §CFG-guided sampling.
    3. ``log_p_guided = log_softmax(L_guided, -1)``; assert finite.
    4. ``r = clip(bar_alpha[t-1] / bar_alpha[t], 0, 1)``.
    5. Per slot: stay-MASK with prob ``r``; else unmask to clean
       class ``c`` with prob ``(1 - r) * softmax(L_guided)[c]``.
    6. Sample categorically on the upper triangle only; mirror to
       lower; diagonal stays at clean class 0.

After ``T`` steps, ``z^0`` is a clean adjacency.

Wall-clock at production preset on M2 CPU (option P from the
Phase 3 plan): T=500, internal batch 16, 64 samples per cell ⇒
4 batches/cell × 500 steps × 2 fwd/step ≈ a few minutes per
``(target, w)`` cell. The first-look measurement (12 cells) targets
under 10 minutes total.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState

from model.config import DenoiserConfig
from model.diffusion import DiffusionProcess

SAMPLING_INTERNAL_BATCH: int = 16
"""Maximum number of graphs sampled in a single JIT-traced reverse loop.

Larger values are memory-bound at production preset on M2 CPU; smaller
values waste compile-vs-cached headroom. `docs/DESIGN.md` §CFG-guided sampling notes.
"""


# ---------------------------------------------------------------------------
# Reverse process — JIT-traced inner step + lax.scan loop
# ---------------------------------------------------------------------------


def _initial_z_t(n: int, mask_idx: int, batch_size: int) -> jax.Array:
    """All-MASK off-diagonal, zero on diagonal. Shape ``(B, n, n)`` int32."""
    z = jnp.full((batch_size, n, n), mask_idx, dtype=jnp.int32)
    diag = jnp.eye(n, dtype=bool)
    return jnp.where(diag, jnp.int32(0), z)


def _reverse_step_body(
    z_t: jax.Array,
    t: jax.Array,
    rng_key: jax.Array,
    apply_fn: Callable,
    params,
    target_per_sample: jax.Array,
    sentinel_per_sample: jax.Array,
    guidance_weight: jax.Array,
    bar_alpha: jax.Array,
    n: int,
    num_edge_classes: int,
) -> tuple[jax.Array, jax.Array]:
    """One reverse step. Returns ``(z_{t-1}, finite)`` where ``finite`` is
    a scalar bool — True iff the guided log-probabilities are finite."""
    t_arr = jnp.broadcast_to(t, (z_t.shape[0],)).astype(jnp.int32)

    # Two CFG forward passes. deterministic=True so dropout is off.
    L_cond = apply_fn(params, z_t, t_arr, target_per_sample, deterministic=True)
    L_uncond = apply_fn(params, z_t, t_arr, sentinel_per_sample, deterministic=True)
    L_guided = (1.0 + guidance_weight) * L_cond - guidance_weight * L_uncond
    log_p_guided = jax.nn.log_softmax(L_guided, axis=-1)  # (B, n, n, C)
    finite = jnp.all(jnp.isfinite(log_p_guided))

    # MDLM reverse-process posterior for the absorbing chain
    # (`docs/DESIGN.md` §CFG-guided sampling). With ``ba_t = bar_alpha[t]`` decreasing in t:
    #
    #   stay_mask = (1 - bar_alpha_{t-1}) / (1 - bar_alpha_t)
    #   unmask    = (bar_alpha_{t-1} - bar_alpha_t) / (1 - bar_alpha_t)
    #
    # Both are non-negative for any t ≥ 1 (since bar_alpha is strictly
    # decreasing), and at t = 1 we have bar_alpha_0 = 1 → stay_mask = 0
    # → every remaining MASK unmasks at the final step. No clip needed.
    ba_tm1 = bar_alpha[t - 1]
    ba_t = bar_alpha[t]
    denom = jnp.maximum(1.0 - ba_t, 1e-30)
    p_stay_mask_scalar = (1.0 - ba_tm1) / denom
    p_unmask_scalar = (ba_tm1 - ba_t) / denom

    # Build (C+1)-class reverse-step distribution per slot.
    p_clean = jnp.exp(log_p_guided)  # (B, n, n, C)
    p_unmask = p_unmask_scalar * p_clean  # (B, n, n, C)
    # Stay-MASK column. Broadcast scalar to (B, n, n, 1).
    p_stay_mask = jnp.broadcast_to(p_stay_mask_scalar, (*p_clean.shape[:-1], 1))
    p_full = jnp.concatenate([p_unmask, p_stay_mask], axis=-1)  # (B, n, n, C+1)
    # log_p_full for jax.random.categorical; clip floor avoids -inf at p=0.
    log_p_full = jnp.log(jnp.clip(p_full, 1e-30, 1.0))

    # Categorical draw per slot. categorical samples along axis=-1.
    new_classes = jax.random.categorical(rng_key, log_p_full, axis=-1).astype(jnp.int32)

    # Absorbing rule: where z_t is unmasked, keep it.
    keep_mask = z_t != num_edge_classes  # (B, n, n) bool
    proposed = jnp.where(keep_mask, z_t, new_classes)

    # Symmetrise via upper-triangle-only sampling. The model already
    # symmetrises *logits*, but independent draws on (i, j) and (j, i)
    # would still disagree. We take the upper triangle, mirror to lower,
    # and set the diagonal to clean class 0.
    upper_mask = jnp.triu(jnp.ones((n, n), dtype=bool), k=1)  # (n, n)
    upper = jnp.where(upper_mask[None, :, :], proposed, jnp.int32(0))  # (B, n, n)
    lower = jnp.transpose(upper, (0, 2, 1))
    z_tm1 = upper + lower  # diagonal is 0 by construction
    return z_tm1, finite


def _full_reverse(
    apply_fn: Callable,
    params,
    rng_key: jax.Array,
    target_per_sample: jax.Array,
    sentinel_per_sample: jax.Array,
    guidance_weight: jax.Array,
    bar_alpha: jax.Array,
    num_steps: int,
    n: int,
    num_edge_classes: int,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run T reverse steps via ``jax.lax.scan``.

    Returns:
        ``(z_0, all_finite, first_bad_step)`` where ``z_0`` is the
        final clean adjacency batch ``(B, n, n) int32``,
        ``all_finite`` is a scalar bool (True iff every step's guided
        log-probabilities were finite), and ``first_bad_step`` is the
        ``t`` index of the earliest non-finite step or ``-1`` when
        none.
    """
    z_T = _initial_z_t(n, num_edge_classes, batch_size)
    keys = jax.random.split(rng_key, num_steps)
    # t goes from T down to 1.
    ts = jnp.arange(num_steps, 0, -1, dtype=jnp.int32)

    def body(carry, scan_in):
        z_t, all_finite, first_bad = carry
        t, key = scan_in
        z_tm1, finite = _reverse_step_body(
            z_t,
            t,
            key,
            apply_fn,
            params,
            target_per_sample,
            sentinel_per_sample,
            guidance_weight,
            bar_alpha,
            n,
            num_edge_classes,
        )
        # Update first-bad-step on the *first* failure only.
        new_first_bad = jnp.where(all_finite & (~finite), t, first_bad)
        return (z_tm1, all_finite & finite, new_first_bad), None

    init = (z_T, jnp.bool_(True), jnp.int32(-1))
    (z_0, all_finite, first_bad_step), _ = jax.lax.scan(body, init, (ts, keys))
    return z_0, all_finite, first_bad_step


@partial(
    jax.jit,
    static_argnames=(
        "apply_fn",
        "num_steps",
        "n",
        "num_edge_classes",
        "batch_size",
    ),
)
def _full_reverse_jit(
    apply_fn: Callable,
    params,
    rng_key: jax.Array,
    target_per_sample: jax.Array,
    sentinel_per_sample: jax.Array,
    guidance_weight: jax.Array,
    bar_alpha: jax.Array,
    num_steps: int,
    n: int,
    num_edge_classes: int,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """JIT-cached wrapper around :func:`_full_reverse`."""
    return _full_reverse(
        apply_fn,
        params,
        rng_key,
        target_per_sample,
        sentinel_per_sample,
        guidance_weight,
        bar_alpha,
        num_steps,
        n,
        num_edge_classes,
        batch_size,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def sample_batch(
    state: TrainState,
    config: DenoiserConfig,
    diffusion: DiffusionProcess,
    target_lambda2: float,
    guidance_weight: float,
    num_samples: int,
    rng_key: jax.Array,
) -> np.ndarray:
    """Sample ``num_samples`` graphs from the trained denoiser.

    The reverse process is JIT-compiled; the *first* call for a given
    ``(apply_fn, n, num_edge_classes, T, batch_size)`` signature pays
    the trace cost (~5–30 s at production preset), subsequent calls
    are cached.

    Args:
        state: Trained model parameters + state (carries
            ``apply_fn = model.apply``).
        config: Denoiser config (must match the trained checkpoint).
        diffusion: Diffusion process (carries the noise schedule).
        target_lambda2: Conditioning target. Pass
            ``config.lambda2_uncond_sentinel`` (typically ``-1.0``)
            to draw from the unconditional model.
        guidance_weight: CFG weight ``w``; ``0.0`` disables guidance.
        num_samples: Number of graphs to draw. Internally chunked to
            :data:`SAMPLING_INTERNAL_BATCH` for memory predictability.
        rng_key: PRNG key.

    Returns:
        ``np.uint8`` array of shape ``(num_samples, n, n)``,
        symmetric, zero-diagonal. Every entry is in
        ``[0, num_edge_classes)`` (no MASK in the output).

    Raises:
        RuntimeError: A step's guided log-probabilities contained a
            non-finite value (Phase 2a's NaN-cascade invariant
            carries into sampling per `docs/DESIGN.md` §CFG-guided sampling).
    """
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")

    # Chunk sizes summing to num_samples; last may be smaller.
    full = num_samples // SAMPLING_INTERNAL_BATCH
    remainder = num_samples - full * SAMPLING_INTERNAL_BATCH
    chunks = [SAMPLING_INTERNAL_BATCH] * full
    if remainder > 0:
        chunks.append(remainder)
    chunk_keys = jax.random.split(rng_key, len(chunks))

    sentinel_value = float(config.lambda2_uncond_sentinel)
    n = int(config.n)
    num_edge_classes = int(config.num_edge_classes)
    num_steps = int(diffusion.num_steps)
    bar_alpha = diffusion.bar_alpha

    out_chunks: list[np.ndarray] = []
    for i, (chunk_size, chunk_key) in enumerate(zip(chunks, chunk_keys, strict=True)):
        target_per_sample = jnp.full((chunk_size,), float(target_lambda2), dtype=jnp.float32)
        sentinel_per_sample = jnp.full((chunk_size,), sentinel_value, dtype=jnp.float32)
        z0, all_finite, first_bad_step = _full_reverse_jit(
            apply_fn=state.apply_fn,
            params=state.params,
            rng_key=chunk_key,
            target_per_sample=target_per_sample,
            sentinel_per_sample=sentinel_per_sample,
            guidance_weight=jnp.float32(guidance_weight),
            bar_alpha=bar_alpha,
            num_steps=num_steps,
            n=n,
            num_edge_classes=num_edge_classes,
            batch_size=chunk_size,
        )
        if not bool(all_finite):
            raise RuntimeError(
                f"non-finite guided log-probabilities during sampling "
                f"(chunk {i}, target_lambda2={target_lambda2}, "
                f"guidance_weight={guidance_weight}, "
                f"first_bad_step={int(first_bad_step)}); aborting "
                "(finiteness invariant on guided log-probabilities)."
            )
        out_chunks.append(np.asarray(z0, dtype=np.uint8))
    return np.concatenate(out_chunks, axis=0)


def sample_one(
    state: TrainState,
    config: DenoiserConfig,
    diffusion: DiffusionProcess,
    target_lambda2: float,
    guidance_weight: float,
    rng_key: jax.Array,
) -> np.ndarray:
    """Sample a single graph adjacency. Thin wrapper over :func:`sample_batch`.

    Returns:
        ``np.uint8`` array of shape ``(n, n)``, symmetric,
        zero-diagonal.
    """
    batch = sample_batch(
        state=state,
        config=config,
        diffusion=diffusion,
        target_lambda2=target_lambda2,
        guidance_weight=guidance_weight,
        num_samples=1,
        rng_key=rng_key,
    )
    return batch[0]


__all__ = [
    "SAMPLING_INTERNAL_BATCH",
    "sample_batch",
    "sample_batch_with_diagnostic",
    "sample_one",
]


# ---------------------------------------------------------------------------
# Logit-diagnostic sampling (paper §6.2 mechanism diagnostic)
# ---------------------------------------------------------------------------
#
# Records the per-step mean edge-present log-probability under both the
# conditional pass (target = λ*) and the unconditional pass (target =
# sentinel) along a single trajectory. Log-probability (post-softmax)
# is the right scale for the diagnostic: raw logits are invariant under
# adding a constant to every class, so the difference of *raw* edge-1
# logits does not directly measure the guidance amplification
# direction. Log-probabilities of the binary edge-present class are
# the directly amplified quantity once one fixes the softmax.
#
# Cost is two forward passes per step — same as standard CFG with
# w > 0; no extra forward passes versus the existing sampler.


def _reverse_step_diagnostic(
    z_t: jax.Array,
    t: jax.Array,
    rng_key: jax.Array,
    apply_fn: Callable,
    params,
    lambda_star_per_sample: jax.Array,
    sentinel_per_sample: jax.Array,
    use_cond_for_trajectory: jax.Array,
    bar_alpha: jax.Array,
    n: int,
    num_edge_classes: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """One reverse step that also records per-graph edge-present log-probabilities.

    Returns ``(z_{t-1}, finite, log_p_cond_e1_per_graph,
    log_p_uncond_e1_per_graph)`` where the last two have shape
    ``(B,)`` — for each graph in the batch, the mean of
    ``log_softmax(L)[..., 1]`` over the upper-triangle off-diagonal
    entries. Preserving the batch dimension lets downstream
    aggregation report per-graph dispersion (mean ± std) at each
    timestep, not just the batch mean.
    """
    t_arr = jnp.broadcast_to(t, (z_t.shape[0],)).astype(jnp.int32)

    L_cond = apply_fn(params, z_t, t_arr, lambda_star_per_sample, deterministic=True)
    L_uncond = apply_fn(params, z_t, t_arr, sentinel_per_sample, deterministic=True)

    log_p_cond = jax.nn.log_softmax(L_cond, axis=-1)
    log_p_uncond = jax.nn.log_softmax(L_uncond, axis=-1)

    upper_mask = jnp.triu(jnp.ones((n, n), dtype=jnp.float32), k=1)  # (n, n)
    upper_count = jnp.sum(upper_mask)
    # Per-graph mean over the upper triangle (preserve batch dim).
    log_p_cond_e1_per_graph = (
        jnp.sum(log_p_cond[..., 1] * upper_mask[None], axis=(1, 2)) / upper_count
    )
    log_p_uncond_e1_per_graph = (
        jnp.sum(log_p_uncond[..., 1] * upper_mask[None], axis=(1, 2)) / upper_count
    )

    L_traj = jnp.where(use_cond_for_trajectory, L_cond, L_uncond)
    log_p_traj = jax.nn.log_softmax(L_traj, axis=-1)
    finite = jnp.all(jnp.isfinite(log_p_traj))

    ba_tm1 = bar_alpha[t - 1]
    ba_t = bar_alpha[t]
    denom = jnp.maximum(1.0 - ba_t, 1e-30)
    p_stay_mask_scalar = (1.0 - ba_tm1) / denom
    p_unmask_scalar = (ba_tm1 - ba_t) / denom

    p_clean = jnp.exp(log_p_traj)
    p_unmask = p_unmask_scalar * p_clean
    p_stay_mask = jnp.broadcast_to(p_stay_mask_scalar, (*p_clean.shape[:-1], 1))
    p_full = jnp.concatenate([p_unmask, p_stay_mask], axis=-1)
    log_p_full = jnp.log(jnp.clip(p_full, 1e-30, 1.0))

    new_classes = jax.random.categorical(rng_key, log_p_full, axis=-1).astype(jnp.int32)
    keep_mask = z_t != num_edge_classes
    proposed = jnp.where(keep_mask, z_t, new_classes)

    upper_mask_bool = jnp.triu(jnp.ones((n, n), dtype=bool), k=1)
    upper = jnp.where(upper_mask_bool[None, :, :], proposed, jnp.int32(0))
    lower = jnp.transpose(upper, (0, 2, 1))
    z_tm1 = upper + lower
    return z_tm1, finite, log_p_cond_e1_per_graph, log_p_uncond_e1_per_graph


def _full_reverse_diagnostic(
    apply_fn: Callable,
    params,
    rng_key: jax.Array,
    lambda_star_per_sample: jax.Array,
    sentinel_per_sample: jax.Array,
    use_cond_for_trajectory: jax.Array,
    bar_alpha: jax.Array,
    num_steps: int,
    n: int,
    num_edge_classes: int,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run T reverse steps, recording per-graph per-step log-probabilities.

    Returns ``(z_0, all_finite, first_bad_step, log_p_cond_per_t,
    log_p_uncond_per_t)`` where the two trajectory tensors have shape
    ``(T, B)`` f32 in *forward* time order (index 0 is step ``T``,
    index ``T-1`` is step 1; second axis is the per-graph batch index).
    """
    z_T = _initial_z_t(n, num_edge_classes, batch_size)
    keys = jax.random.split(rng_key, num_steps)
    ts = jnp.arange(num_steps, 0, -1, dtype=jnp.int32)

    def body(carry, scan_in):
        z_t, all_finite, first_bad = carry
        t, key = scan_in
        z_tm1, finite, log_p_cond_e1, log_p_uncond_e1 = _reverse_step_diagnostic(
            z_t,
            t,
            key,
            apply_fn,
            params,
            lambda_star_per_sample,
            sentinel_per_sample,
            use_cond_for_trajectory,
            bar_alpha,
            n,
            num_edge_classes,
        )
        new_first_bad = jnp.where(all_finite & (~finite), t, first_bad)
        return (z_tm1, all_finite & finite, new_first_bad), (
            log_p_cond_e1,
            log_p_uncond_e1,
        )

    init = (z_T, jnp.bool_(True), jnp.int32(-1))
    (
        (z_0, all_finite, first_bad_step),
        (
            log_p_cond_per_t,
            log_p_uncond_per_t,
        ),
    ) = jax.lax.scan(body, init, (ts, keys))
    return (
        z_0,
        all_finite,
        first_bad_step,
        log_p_cond_per_t,
        log_p_uncond_per_t,
    )


@partial(
    jax.jit,
    static_argnames=(
        "apply_fn",
        "num_steps",
        "n",
        "num_edge_classes",
        "batch_size",
    ),
)
def _full_reverse_diagnostic_jit(
    apply_fn: Callable,
    params,
    rng_key: jax.Array,
    lambda_star_per_sample: jax.Array,
    sentinel_per_sample: jax.Array,
    use_cond_for_trajectory: jax.Array,
    bar_alpha: jax.Array,
    num_steps: int,
    n: int,
    num_edge_classes: int,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    return _full_reverse_diagnostic(
        apply_fn,
        params,
        rng_key,
        lambda_star_per_sample,
        sentinel_per_sample,
        use_cond_for_trajectory,
        bar_alpha,
        num_steps,
        n,
        num_edge_classes,
        batch_size,
    )


def sample_batch_with_diagnostic(
    state: TrainState,
    config: DenoiserConfig,
    diffusion: DiffusionProcess,
    target_lambda2: float,
    trajectory_mode: str,
    num_samples: int,
    rng_key: jax.Array,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample with per-step recording of mean edge-present log-probabilities.

    Both forward passes (target = λ\\*) and (target = sentinel) are
    computed at every reverse step regardless of which one drives the
    trajectory. The per-step means are taken over the upper-triangle
    off-diagonal edge slots and the batch *after* applying
    ``log_softmax`` to each pass — softmax invariance under additive
    constants means raw single-class logits are not directly comparable
    across the two passes; log-probabilities are.

    Args:
        state: Trained model state.
        config: Denoiser config.
        diffusion: Diffusion process (carries the noise schedule).
        target_lambda2: λ\\* target. Used for the conditional pass and,
            when ``trajectory_mode="conditional"``, also drives sampling.
        trajectory_mode: Either ``"conditional"`` (sample under the
            target's logits) or ``"unconditional"`` (sample under the
            sentinel's logits). The recorded per-step means are
            functions of ``z^t``, which depends on the trajectory.
        num_samples: Number of graphs to draw. Internally chunked to
            :data:`SAMPLING_INTERNAL_BATCH`.
        rng_key: PRNG key.

    Returns:
        ``(samples, log_p_cond_per_graph_per_t, log_p_uncond_per_graph_per_t)``
          - ``samples``: ``np.uint8`` of shape ``(num_samples, n, n)``.
          - ``log_p_cond_per_graph_per_t``: ``np.float32`` of shape
            ``(num_samples, T)``. ``[i, j]`` is the mean of
            ``log_softmax(L_cond)[..., 1]`` on the upper triangle for
            graph ``i`` at step ``T - j`` (forward time; index 0 is
            step ``T``, index ``T-1`` is step 1). Internal chunks are
            concatenated along the graph axis preserving order.
          - ``log_p_uncond_per_graph_per_t``: same for the unconditional
            pass.
    """
    if trajectory_mode not in ("conditional", "unconditional"):
        raise ValueError(
            f"trajectory_mode must be 'conditional' or 'unconditional', got {trajectory_mode!r}"
        )
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")

    use_cond = trajectory_mode == "conditional"

    full = num_samples // SAMPLING_INTERNAL_BATCH
    remainder = num_samples - full * SAMPLING_INTERNAL_BATCH
    chunks = [SAMPLING_INTERNAL_BATCH] * full
    if remainder > 0:
        chunks.append(remainder)
    chunk_keys = jax.random.split(rng_key, len(chunks))

    sentinel_value = float(config.lambda2_uncond_sentinel)
    n = int(config.n)
    num_edge_classes = int(config.num_edge_classes)
    num_steps = int(diffusion.num_steps)
    bar_alpha = diffusion.bar_alpha

    out_chunks: list[np.ndarray] = []
    log_p_cond_chunks: list[np.ndarray] = []
    log_p_uncond_chunks: list[np.ndarray] = []
    chunk_weights: list[int] = []
    for i, (chunk_size, chunk_key) in enumerate(zip(chunks, chunk_keys, strict=True)):
        lambda_star_per_sample = jnp.full((chunk_size,), float(target_lambda2), dtype=jnp.float32)
        sentinel_per_sample = jnp.full((chunk_size,), sentinel_value, dtype=jnp.float32)
        (
            z0,
            all_finite,
            first_bad_step,
            log_p_cond_per_t,
            log_p_uncond_per_t,
        ) = _full_reverse_diagnostic_jit(
            apply_fn=state.apply_fn,
            params=state.params,
            rng_key=chunk_key,
            lambda_star_per_sample=lambda_star_per_sample,
            sentinel_per_sample=sentinel_per_sample,
            use_cond_for_trajectory=jnp.bool_(use_cond),
            bar_alpha=bar_alpha,
            num_steps=num_steps,
            n=n,
            num_edge_classes=num_edge_classes,
            batch_size=chunk_size,
        )
        if not bool(all_finite):
            raise RuntimeError(
                f"non-finite log-probabilities during diagnostic sampling "
                f"(chunk {i}, target_lambda2={target_lambda2}, "
                f"trajectory_mode={trajectory_mode}, "
                f"first_bad_step={int(first_bad_step)})."
            )
        out_chunks.append(np.asarray(z0, dtype=np.uint8))
        # `_full_reverse_diagnostic` returns shape (T, B). We transpose
        # to (B, T) so concatenation along the graph axis is natural.
        log_p_cond_chunks.append(np.asarray(log_p_cond_per_t, dtype=np.float32).transpose())
        log_p_uncond_chunks.append(np.asarray(log_p_uncond_per_t, dtype=np.float32).transpose())
        chunk_weights.append(chunk_size)

    samples = np.concatenate(out_chunks, axis=0)
    log_p_cond_per_graph_per_t = np.concatenate(log_p_cond_chunks, axis=0)
    log_p_uncond_per_graph_per_t = np.concatenate(log_p_uncond_chunks, axis=0)
    return samples, log_p_cond_per_graph_per_t, log_p_uncond_per_graph_per_t
