"""Marginal-predictor baseline regression tests.

`docs/DESIGN.md` §Training protocol pins the gate: the trained
model after a 10K run must beat the corpus's constant-predictor
cross-entropy floor. The Phase 1 corpus value is **0.5669 nats**
at ``p_edge = 0.2542``; the Phase 2a smoke run already lands at
0.27 (47 % below floor). This file enforces:

* ``compute_marginal_baseline`` matches the closed-form binary
  entropy to 1e-4.
* A short training run (the smoke pytest config) achieves loss
  below the baseline — a regression sentinel.

The full 10K capstone gate lives in ``make model-train-10k``; it
runs developer-side, not in pytest, and its result is recorded in
the Phase 2b close-out.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from model.config import DenoiserConfig, DiffusionConfig, TrainConfig
from model.logging import compute_marginal_baseline

CORPUS_PATH = Path("data/corpus_v1.arrow")

pytestmark = pytest.mark.skipif(
    not CORPUS_PATH.exists(),
    reason=f"{CORPUS_PATH} missing; run `make data` (or `make data-smoke`) first",
)


def test_marginal_baseline_matches_closed_form() -> None:
    """The computed floor matches the binary-entropy closed form to 1e-4."""
    h = compute_marginal_baseline(CORPUS_PATH)
    # Re-derive p_edge from the corpus directly and compare.
    from data.io import read_arrow

    table = read_arrow(CORPUS_PATH)
    n = int(table.column("n")[0].as_py())
    edges_per_graph = n * (n - 1) // 2
    n_edges = table.column("n_edges").to_numpy(zero_copy_only=False)
    total = len(table) * edges_per_graph
    p1 = float(n_edges.sum()) / total
    p0 = 1.0 - p1
    expected = -(p0 * math.log(p0) + p1 * math.log(p1))
    assert math.isclose(h, expected, abs_tol=1e-4), (
        f"compute_marginal_baseline returned {h:.6f}; closed-form gives {expected:.6f}"
    )


def test_marginal_baseline_is_phase_1_value() -> None:
    """Sanity check the documented Phase 1 corpus value 0.5669 (nats).

    The 0.5669 figure is for the *full* 100K-row corpus. CI builds a
    smaller smoke corpus (1K rows) where the realised edge density
    drifts within the stratification's tolerance band; we skip the
    pinned-value check there and rely on the closed-form match
    (which holds for any corpus size) plus the trained-model gate.
    """
    from data.io import read_arrow

    table = read_arrow(CORPUS_PATH)
    if len(table) < 50_000:
        pytest.skip(
            f"corpus has only {len(table)} rows; the pinned 0.5669 "
            "value is documented for the full 100K-row corpus. "
            "Regenerate via `make data` for the local strict gate."
        )
    h = compute_marginal_baseline(CORPUS_PATH)
    # `docs/DESIGN.md` §Training protocol documents the corpus value to 4 decimals.
    assert math.isclose(h, 0.5669, abs_tol=5e-4), (
        f"corpus marginal baseline drifted from documented 0.5669; got {h:.4f}. "
        "If the corpus was regenerated with different generators, update "
        "`docs/DESIGN.md` §Training protocol to match."
    )


def test_short_training_beats_baseline() -> None:
    """Even a smoke-sized training run lands below the baseline."""
    from model.train import run_smoke_training

    cfg = DenoiserConfig(num_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0)
    diff = DiffusionConfig(num_diffusion_steps=50)
    train = TrainConfig(num_epochs=2, batch_size=8, seed=0, log_every=10_000)
    summary = run_smoke_training(CORPUS_PATH, size=200, cfg=cfg, diff_cfg=diff, train_cfg=train)
    baseline = summary["marginal_baseline"]
    final = summary["final_loss"]
    assert final < baseline, (
        f"trained loss {final:.4f} did not beat marginal baseline "
        f"{baseline:.4f}; the model is not learning. Phase 2b §7 says "
        "refuse to ship in this case."
    )
