"""Forward absorbing diffusion + cross-entropy edge loss.

The :class:`DiffusionProcess` ties together the noise schedule
(:mod:`model.noise`) and the denoiser (:mod:`model.gnn`) into one
training-time API:

* :meth:`DiffusionProcess.add_noise` — sample ``z^t ~ q(z^t | z^0)``
  from the closed form for absorbing diffusion (Phase 2a §1.2).
* :meth:`DiffusionProcess.cfg_mask_lambda` — apply CFG sentinel
  substitution per `docs/DESIGN.md` §CFG-guided sampling.
* :meth:`DiffusionProcess.compute_loss` — cross-entropy on upper-
  triangular edge logits versus the clean adjacency, after
  symmetrising the prediction (Phase 2a §1.4).

Loss spec:

* Predict logits over the C *clean* edge classes (not the C+1 noisy
  alphabet — the clean graph has no MASK).
* Take the upper triangle (``i < j``) only — the lower is a mirror
  by symmetry, the diagonal is not an edge.
* Cross-entropy is computed against the integer clean class
  ``z^0[i, j] ∈ [0, C)``.

Pure JAX functions; ``jax.jit``-compatible.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from model.config import DenoiserConfig, DiffusionConfig
from model.noise import make_schedule, sample_q_zt_for_edges


class DiffusionProcess:
    """Wraps schedule + forward sampling + edge loss.

    Not a Flax module — this is a stateful container of the schedule
    arrays plus pure functions. The denoiser model is passed in via
    :meth:`compute_loss` so the same DiffusionProcess instance can be
    reused across model variants.
    """

    def __init__(self, diff_cfg: DiffusionConfig, denoiser_cfg: DenoiserConfig) -> None:
        """Args:
        diff_cfg: Noise schedule config.
        denoiser_cfg: Denoiser config (we read num_edge_classes,
            p_uncond, lambda2_uncond_sentinel from here).
        """
        self.diff_cfg = diff_cfg
        self.denoiser_cfg = denoiser_cfg
        self.bar_alpha, self.betas = make_schedule(diff_cfg)
        self.num_clean_classes = denoiser_cfg.num_edge_classes
        self.num_steps = diff_cfg.num_diffusion_steps

    # -----------------------------------------------------------------
    # Forward sampling
    # -----------------------------------------------------------------

    def sample_t(self, rng_key: jax.Array, batch_size: int) -> jax.Array:
        """Sample diffusion-step indices uniformly in ``[1, T]``.

        Args:
            rng_key: PRNG key.
            batch_size: B.

        Returns:
            ``(B,)`` int32 in ``[1, T]``.
        """
        return jax.random.randint(
            rng_key,
            shape=(batch_size,),
            minval=1,
            maxval=self.num_steps + 1,
            dtype=jnp.int32,
        )

    def add_noise(self, z0: jax.Array, t: jax.Array, rng_key: jax.Array) -> jax.Array:
        """Sample ``z^t ~ q(z^t | z^0)`` per-sample at step ``t[b]``.

        Args:
            z0: ``(B, n, n)`` int32 — clean edge classes in ``[0, C)``.
                Symmetric, zero-diagonal.
            t: ``(B,)`` int32 — diffusion step indices in ``[1, T]``.
            rng_key: PRNG key for the per-element Bernoulli draws.

        Returns:
            ``(B, n, n)`` int32 in ``[0, C]`` — noisy edge classes.
            Symmetric, same diagonal as ``z0``.
        """
        bar_alpha_t = self.bar_alpha[t]  # (B,) f32
        return sample_q_zt_for_edges(z0, bar_alpha_t, self.num_clean_classes, rng_key)

    # -----------------------------------------------------------------
    # CFG sentinel substitution (`docs/DESIGN.md` §CFG-guided sampling)
    # -----------------------------------------------------------------

    def cfg_mask_lambda(self, lambda_star: jax.Array, rng_key: jax.Array) -> jax.Array:
        """Replace λ* with the unconditional sentinel for a fraction of samples.

        For each sample, draw Bernoulli(p_uncond); where True, replace
        the sample's λ* with ``cfg.lambda2_uncond_sentinel``. `docs/DESIGN.md` §CFG-guided sampling.

        Args:
            lambda_star: ``(B,)`` f32 conditioning targets.
            rng_key: PRNG key for the Bernoulli draw.

        Returns:
            ``(B,)`` f32 — the input with some entries replaced by the
            sentinel value.
        """
        cfg = self.denoiser_cfg
        u = jax.random.uniform(rng_key, shape=lambda_star.shape, dtype=jnp.float32)
        flag = u < cfg.p_uncond
        sentinel = jnp.full_like(lambda_star, cfg.lambda2_uncond_sentinel)
        return jnp.where(flag, sentinel, lambda_star)

    # -----------------------------------------------------------------
    # Loss
    # -----------------------------------------------------------------

    @staticmethod
    def edge_cross_entropy(logits: jax.Array, z0: jax.Array, n: int) -> jax.Array:
        """Mean cross-entropy over the upper-triangular edge slots.

        Args:
            logits: ``(B, n, n, C)`` f32 — predicted logits over clean
                classes. Already symmetrised over (i, j).
            z0: ``(B, n, n)`` int32 — clean edge classes in ``[0, C)``.
            n: Vertex count.

        Returns:
            Scalar f32 — mean per-edge cross-entropy across the batch
            and the upper triangle.
        """
        # Per-position log-softmax then NLL against the integer label.
        log_probs = jax.nn.log_softmax(logits, axis=-1)  # (B, n, n, C)
        # Gather the log-prob of the true class.
        nll = -jnp.take_along_axis(log_probs, z0[..., None], axis=-1).squeeze(-1)
        # Mask: only upper triangle (i < j); diagonal and lower triangle
        # are zeroed.
        mask = jnp.triu(jnp.ones((n, n), dtype=jnp.float32), k=1)  # (n, n)
        nll = nll * mask[None, :, :]
        # Mean over B and over the n*(n-1)/2 upper-triangle edges.
        num_edges = n * (n - 1) / 2
        return jnp.sum(nll) / (z0.shape[0] * num_edges)


__all__ = ["DiffusionProcess"]
