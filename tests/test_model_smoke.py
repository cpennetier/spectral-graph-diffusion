"""End-to-end smoke training test.

The 1K-graph smoke training is the Phase 2a §6.2 acceptance gate. The
test in this file is a *cheaper* version of the full smoke run that
fits in pytest's time budget: ~50 steps with a smaller model. Phase
2a §6.2 is verified separately by ``make model-smoke``.

A second test asserts seed determinism (same seed → same loss
trajectory, `docs/DESIGN.md` §Denoiser architecture bar). That test runs at the same small
scale and is fast.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from model.config import DenoiserConfig, DiffusionConfig, TrainConfig
from model.train import run_smoke_training

CORPUS_PATH = Path("data/corpus_v1.arrow")


# Skip the entire module if the corpus archive is not on disk (e.g.
# fresh clone before `make data`). The smoke training depends on real
# data; we never mock it.
pytestmark = pytest.mark.skipif(
    not CORPUS_PATH.exists(),
    reason=(f"{CORPUS_PATH} missing; run `make data` (or `make data-smoke`) first"),
)


def _smoke_config() -> tuple[DenoiserConfig, DiffusionConfig, TrainConfig]:
    """Smaller config than the Phase 2a default, sized for pytest budget."""
    cfg = DenoiserConfig(num_layers=2, d_model=64, n_heads=4, d_ff=128)
    diff = DiffusionConfig(num_diffusion_steps=100)
    train = TrainConfig(
        num_epochs=1,
        batch_size=8,
        seed=0,
        log_every=10_000,  # silence per-step logs in pytest
    )
    return cfg, diff, train


def test_smoke_training_loss_decreases():
    """Loss decreases by ≥ 30 % over the run on a 200-row sample."""
    cfg, diff, train = _smoke_config()
    summary = run_smoke_training(CORPUS_PATH, size=200, cfg=cfg, diff_cfg=diff, train_cfg=train)
    initial = summary["initial_loss"]
    final = summary["final_loss"]
    delta = (final / initial) - 1.0
    assert delta < -0.30, (
        f"loss should drop ≥ 30 %, got {100 * delta:+.1f}% "
        f"(initial={initial:.4f}, final={final:.4f})"
    )


def test_smoke_training_loss_finite_at_every_step():
    """No NaN / Inf during training."""
    cfg, diff, train = _smoke_config()
    summary = run_smoke_training(CORPUS_PATH, size=64, cfg=cfg, diff_cfg=diff, train_cfg=train)
    losses = np.asarray(summary["losses"])
    assert np.all(np.isfinite(losses)), "non-finite loss observed"


def test_smoke_training_returns_summary_keys():
    cfg, diff, train = _smoke_config()
    summary = run_smoke_training(CORPUS_PATH, size=64, cfg=cfg, diff_cfg=diff, train_cfg=train)
    # Phase 2a invariants — these keys must always be present.
    required = {
        "initial_loss",
        "final_loss",
        "losses",
        "num_params",
        "wall_clock_s",
        "num_steps",
    }
    # Phase 2b additions — these were added in Phase 2b alongside
    # the structured logging + checkpointing extensions.
    phase_2b = {"marginal_baseline", "log_dir"}
    assert required.issubset(summary.keys()), (
        f"missing required keys: {required - set(summary.keys())}"
    )
    assert phase_2b.issubset(summary.keys()), (
        f"missing Phase 2b keys: {phase_2b - set(summary.keys())}"
    )
    assert summary["num_steps"] > 0
    assert summary["num_params"] > 0
    assert summary["marginal_baseline"] > 0.0
    # log_dir is None when no --output is passed (Phase 2a default).
    assert summary["log_dir"] is None


@pytest.mark.slow
def test_smoke_training_seed_determinism():
    """Same seed → same loss trajectory to 1e-6 (Phase 2a §5)."""
    cfg, diff, train = _smoke_config()
    summary_a = run_smoke_training(CORPUS_PATH, size=64, cfg=cfg, diff_cfg=diff, train_cfg=train)
    summary_b = run_smoke_training(CORPUS_PATH, size=64, cfg=cfg, diff_cfg=diff, train_cfg=train)
    losses_a = np.asarray(summary_a["losses"])
    losses_b = np.asarray(summary_b["losses"])
    assert losses_a.shape == losses_b.shape
    np.testing.assert_allclose(losses_a, losses_b, atol=1e-6)
