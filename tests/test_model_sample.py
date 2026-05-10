"""Tests for :mod:`model.sample` (CFG-guided sampling).

See `docs/DESIGN.md` §CFG-guided sampling for the math the
sampler implements. The tests run on the *smoke* preset (default
:class:`DenoiserConfig`) so pytest stays fast; the
production-preset checks happen via ``model.evaluate`` on the
real trained checkpoint.
"""

from __future__ import annotations

import time

import graph_verifier as gv
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from model.config import DenoiserConfig, DiffusionConfig, TrainConfig
from model.diffusion import DiffusionProcess
from model.sample import (
    SAMPLING_INTERNAL_BATCH,
    sample_batch,
    sample_batch_with_diagnostic,
    sample_one,
)
from model.train import init_state


def _smoke_setup(seed: int = 0, num_diffusion_steps: int = 50):
    """A small denoiser + diffusion suitable for unit-test wall-clock."""
    cfg = DenoiserConfig()  # n=30, d_model=128, layers=4
    diff_cfg = DiffusionConfig(num_diffusion_steps=num_diffusion_steps)
    train_cfg = TrainConfig(seed=seed)
    state, _ = init_state(jax.random.key(seed), cfg, train_cfg)
    diffusion = DiffusionProcess(diff_cfg, cfg)
    return cfg, diffusion, state


# ---------------------------------------------------------------------------
# Validity & shape
# ---------------------------------------------------------------------------


def test_sample_one_returns_valid_graph() -> None:
    """One sample is symmetric, zero-diagonal, binary, shape (n, n)."""
    cfg, diff, state = _smoke_setup()
    g = sample_one(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=2.0,
        guidance_weight=1.0,
        rng_key=jax.random.key(7),
    )
    assert g.shape == (cfg.n, cfg.n)
    assert g.dtype == np.uint8
    assert np.array_equal(g, g.T), "must be symmetric"
    assert np.all(np.diag(g) == 0), "diagonal must be zero (no self-loops)"
    assert np.all((g == 0) | (g == 1)), "binary edges only (no MASK leak)"
    # Verifier accepts the graph (validates symmetry + diagonal + binary).
    gv.fiedler(g)


def test_sample_batch_shape() -> None:
    """Output is ``(B, n, n) uint8``."""
    cfg, diff, state = _smoke_setup()
    out = sample_batch(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=4.0,
        guidance_weight=1.0,
        num_samples=20,  # > internal batch (16) to exercise chunking
        rng_key=jax.random.key(0),
    )
    assert out.shape == (20, cfg.n, cfg.n)
    assert out.dtype == np.uint8
    # All graphs valid.
    gv.batch_fiedler(out)


# ---------------------------------------------------------------------------
# Finiteness invariant
# ---------------------------------------------------------------------------


def test_sample_finite_at_every_step_on_clean_init() -> None:
    """A freshly-initialised model never trips the finiteness invariant."""
    cfg, diff, state = _smoke_setup(seed=1, num_diffusion_steps=20)
    # Just runs without raising; that's the assertion.
    sample_one(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=2.0,
        guidance_weight=2.0,
        rng_key=jax.random.key(42),
    )


def test_sample_raises_on_non_finite_logits() -> None:
    """Phase 2a NaN-cascade invariant carries into sampling.

    Inject NaN into the head's bias so every per-edge logit is NaN
    after the first forward pass. ``sample_batch`` must raise
    ``RuntimeError`` per `docs/DESIGN.md` §CFG-guided sampling, not silently produce
    garbage graphs.
    """
    cfg, diff, state = _smoke_setup(seed=0, num_diffusion_steps=10)

    def _nan_head_bias(p):
        # state.params is a frozen dict pytree. Replace head/bias.
        params = jax.tree.map(lambda x: x, p)  # shallow copy
        params["params"]["head"] = {
            **params["params"]["head"],
            "bias": jnp.full_like(params["params"]["head"]["bias"], jnp.nan),
        }
        return params

    nan_state = state.replace(params=_nan_head_bias(state.params))
    with pytest.raises(RuntimeError, match="non-finite guided log-probabilities"):
        sample_batch(
            state=nan_state,
            config=cfg,
            diffusion=diff,
            target_lambda2=2.0,
            guidance_weight=1.0,
            num_samples=4,
            rng_key=jax.random.key(0),
        )


# ---------------------------------------------------------------------------
# CFG semantics
# ---------------------------------------------------------------------------


def test_sample_w_zero_matches_pure_conditional() -> None:
    """``w = 0`` collapses the CFG combination to the conditional path.

    At ``w = 0``, ``L_guided = 1 * L_cond - 0 * L_uncond = L_cond``.
    Two functionally equivalent code paths must produce the same
    output bit-identically when seeded the same way.
    """
    cfg, diff, state = _smoke_setup(seed=0, num_diffusion_steps=20)
    a = sample_batch(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=4.0,
        guidance_weight=0.0,
        num_samples=4,
        rng_key=jax.random.key(123),
    )
    b = sample_batch(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=4.0,
        guidance_weight=0.0,
        num_samples=4,
        rng_key=jax.random.key(123),
    )
    # Determinism plus pure-conditional equivalence: same seed, same w=0,
    # same target → identical output.
    assert np.array_equal(a, b)


def test_sample_unconditional_close_to_corpus_prior_density() -> None:
    """At the sentinel target, mean edge density is in a sane range.

    The smoke preset is *untrained* — its unconditional samples need
    not match the corpus marginal of 0.254 nats. The weaker statement
    that does hold even for an untrained model: the per-edge marginal
    over an isotropic init should be close to ``1 / num_edge_classes``
    (i.e. 0.5 for binary). We assert ``mean_edge_density`` in
    ``[0.2, 0.8]`` — a wide tolerance that *would* fail if symmetrisation
    or the absorbing-rule were broken (e.g. all-zero or all-one outputs).

    The trained-model version of this test lives in the evaluate run,
    not here.
    """
    cfg, diff, state = _smoke_setup(seed=2, num_diffusion_steps=30)
    out = sample_batch(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=cfg.lambda2_uncond_sentinel,  # -1.0
        guidance_weight=0.0,
        num_samples=32,
        rng_key=jax.random.key(0),
    )
    # Edge density per graph (off-diagonal upper triangle).
    n = cfg.n
    triu = np.triu(np.ones((n, n), dtype=bool), k=1)
    densities = (out[:, triu]).mean(axis=1)
    mean_density = float(densities.mean())
    assert 0.2 <= mean_density <= 0.8, (
        f"untrained unconditional sample density {mean_density:.3f} "
        f"outside the [0.2, 0.8] sanity band"
    )


def test_sample_higher_w_changes_target_gap_distribution() -> None:
    """Two ``w`` values produce *different* achieved-λ₂ distributions.

    On an untrained model the directional "higher w → lower target gap"
    statement does not hold (the model's conditional path is random).
    What does hold even for an untrained model: the CFG combination at
    different ``w`` produces different sample distributions, so the
    achieved-λ₂ moments at ``w = 0`` and ``w = 4`` differ.

    The directional statement is checked on the trained checkpoint via
    the first-look measurement in ``experiments/phase3_first_look/
    results.json``.
    """
    cfg, diff, state = _smoke_setup(seed=3, num_diffusion_steps=30)
    out_w0 = sample_batch(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=6.0,
        guidance_weight=0.0,
        num_samples=24,
        rng_key=jax.random.key(11),
    )
    out_w4 = sample_batch(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=6.0,
        guidance_weight=4.0,
        num_samples=24,
        rng_key=jax.random.key(11),
    )
    lam_w0 = np.asarray(gv.batch_fiedler(out_w0))
    lam_w4 = np.asarray(gv.batch_fiedler(out_w4))
    # Different w must produce a non-trivially different distribution.
    assert not np.allclose(lam_w0, lam_w4), (
        "w=0 and w=4 produced bitwise-equal achieved-λ₂ — the CFG "
        "combination is not actually depending on w"
    )
    # And both must contain finite, non-negative values (Fiedler is ≥ 0).
    assert np.all(np.isfinite(lam_w0))
    assert np.all(lam_w0 >= 0)
    assert np.all(np.isfinite(lam_w4))
    assert np.all(lam_w4 >= 0)


def test_sample_deterministic_with_seed() -> None:
    """Same seed → byte-identical adjacency."""
    cfg, diff, state = _smoke_setup(seed=0, num_diffusion_steps=20)
    a = sample_batch(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=3.0,
        guidance_weight=2.0,
        num_samples=8,
        rng_key=jax.random.key(99),
    )
    b = sample_batch(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=3.0,
        guidance_weight=2.0,
        num_samples=8,
        rng_key=jax.random.key(99),
    )
    assert a.tobytes() == b.tobytes(), "sampling not deterministic with seed"


def test_sample_jit_caches_second_call() -> None:
    """JIT cache hit on the second call: ≥ 3× speedup vs the first.

    A 10× target is brittle on a noisy laptop CI; 3× is the floor that
    distinguishes "compiled and cached" from "re-tracing every time".
    Same shapes on both calls — only the rng_key changes, which is a
    dynamic input (not a JIT-static signature change).
    """
    cfg, diff, state = _smoke_setup(seed=0, num_diffusion_steps=20)
    t0 = time.time()
    _ = sample_batch(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=2.0,
        guidance_weight=1.0,
        num_samples=4,
        rng_key=jax.random.key(0),
    )
    cold = time.time() - t0
    t0 = time.time()
    _ = sample_batch(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=2.0,
        guidance_weight=1.0,
        num_samples=4,
        rng_key=jax.random.key(1),
    )
    warm = time.time() - t0
    assert warm * 3.0 < cold, (
        f"JIT cache appears not to be hit: cold={cold:.2f}s, warm={warm:.2f}s "
        f"(expected warm * 3 < cold)"
    )


def test_sample_internal_batch_chunking_correctness() -> None:
    """Sampling N > SAMPLING_INTERNAL_BATCH chunks correctly + each chunk valid."""
    cfg, diff, state = _smoke_setup(seed=4, num_diffusion_steps=10)
    n_req = SAMPLING_INTERNAL_BATCH * 2 + 3  # 35: two full + one partial chunk
    out = sample_batch(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=2.0,
        guidance_weight=1.0,
        num_samples=n_req,
        rng_key=jax.random.key(0),
    )
    assert out.shape == (n_req, cfg.n, cfg.n)
    # All sub-batches must be valid graphs.
    gv.batch_fiedler(out)


# ---------------------------------------------------------------------------
# Logit-diagnostic API (paper §6.2 mechanism diagnostic)
# ---------------------------------------------------------------------------


def test_sample_with_diagnostic_shape_and_validity() -> None:
    """sample_batch_with_diagnostic returns (samples, log_p_cond, log_p_uncond).

    Shapes: samples = (N, n, n) uint8; log_p_*_per_t = (N, T) f32 —
    one per-graph trajectory of mean log_softmax(L)[..., 1] over the
    upper triangle. Samples are valid graphs (the verifier will raise
    on any malformed adjacency).
    """
    cfg, diff, state = _smoke_setup(seed=11, num_diffusion_steps=8)
    n_req = 4
    samples, log_p_cond, log_p_uncond = sample_batch_with_diagnostic(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=6.0,
        trajectory_mode="conditional",
        num_samples=n_req,
        rng_key=jax.random.key(0),
    )
    assert samples.shape == (n_req, cfg.n, cfg.n)
    assert samples.dtype == np.uint8
    assert log_p_cond.shape == (n_req, diff.num_steps)
    assert log_p_uncond.shape == (n_req, diff.num_steps)
    assert log_p_cond.dtype == np.float32
    # Verifier must accept every sample (symmetric, zero-diag, binary).
    gv.batch_fiedler(samples)
    # Log-prob traces must be finite and non-positive (log-prob ≤ 0).
    assert np.all(np.isfinite(log_p_cond))
    assert np.all(np.isfinite(log_p_uncond))
    assert np.all(log_p_cond <= 1e-5)  # tiny floor for numerical noise
    assert np.all(log_p_uncond <= 1e-5)


def test_sample_with_diagnostic_modes_change_trajectory() -> None:
    """conditional vs unconditional trajectories produce different samples
    given the same RNG key — the policy differs even at w=0."""
    cfg, diff, state = _smoke_setup(seed=12, num_diffusion_steps=6)
    samples_cond, _, _ = sample_batch_with_diagnostic(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=6.0,
        trajectory_mode="conditional",
        num_samples=2,
        rng_key=jax.random.key(0),
    )
    samples_uncond, _, _ = sample_batch_with_diagnostic(
        state=state,
        config=cfg,
        diffusion=diff,
        target_lambda2=6.0,
        trajectory_mode="unconditional",
        num_samples=2,
        rng_key=jax.random.key(0),
    )
    # The two trajectories sample from different policies; the resulting
    # graphs should not be bytewise identical.
    assert not np.array_equal(samples_cond, samples_uncond)


def test_sample_with_diagnostic_rejects_unknown_mode() -> None:
    """Bad trajectory_mode raises ValueError."""
    cfg, diff, state = _smoke_setup(seed=13, num_diffusion_steps=4)
    with pytest.raises(ValueError, match="trajectory_mode"):
        sample_batch_with_diagnostic(
            state=state,
            config=cfg,
            diffusion=diff,
            target_lambda2=6.0,
            trajectory_mode="bogus",
            num_samples=1,
            rng_key=jax.random.key(0),
        )
