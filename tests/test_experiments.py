"""Smoke tests for :mod:`model.experiments` drivers (Phase 4).

All three tests are marked :func:`pytest.mark.slow` because they run a
full T=500 reverse-process sample per cell. Each ~25s on M2,
multi-minute on Ubuntu CI. Unit-level correctness for the sampling
loop is covered by ``tests/test_model_sample.py``; the schema and
aggregation are covered by ``tests/test_model_evaluate.py``. The
driver tests here are end-to-end integration; deselected from the
default `pytest -m "not slow"` invocation that `make verify` uses,
and re-included via `pytest -m slow` (cf. data-determinism's
@slow pattern).
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np
import pytest

from model.checkpoint import CheckpointStore
from model.config import DenoiserConfig, TrainConfig
from model.experiments import (
    EXPERIMENT_SCHEMA_VERSION,
    run_family_attribution,
    run_sweep,
)
from model.family_classifier import train_classifier
from model.train import init_state


def _save_synthetic_checkpoint(checkpoint_dir: Path, step: int, seed: int = 0) -> Path:
    cfg = DenoiserConfig()
    train_cfg = TrainConfig(seed=seed)
    init_state_obj, _ = init_state(jax.random.key(seed), cfg, train_cfg)
    abstract = {
        "params": init_state_obj.params,
        "opt_state": init_state_obj.opt_state,
        "step": jax.numpy.int32(step),
        "train_key": jax.random.key_data(jax.random.key(seed)),
    }
    store = CheckpointStore(checkpoint_dir, max_to_keep=3)
    store.save(step, abstract, loss=0.5)
    store.close()
    return (checkpoint_dir / str(step)).resolve()


@pytest.mark.slow
def test_run_sweep_writes_results_json(tmp_path: Path) -> None:
    """End-to-end smoke: sweep on a 2-cell grid → results.json with schema."""
    ckpt_dir = tmp_path / "ckpts"
    step_dir = _save_synthetic_checkpoint(ckpt_dir, step=10)
    out_dir = tmp_path / "sweep"

    # We need the diffusion-step override to keep this fast; experiments
    # uses DiffusionConfig() defaults which is T=500. Patch via env or
    # call DiffusionProcess directly is not exposed; we use a small
    # number-of-samples + smoke preset to keep test wall under ~1 min.
    # The integration cost is the tradeoff; a real T-override knob
    # belongs to evaluate.py, not experiments.py (Phase 3 boundary).
    res = run_sweep(
        checkpoint_path=step_dir,
        target_lambda2_values=[2.0],
        guidance_weights=[0.0, 1.0],
        num_samples_per_point=4,
        output_dir=out_dir,
        seed=0,
        config_preset="smoke",
        experiment_name="smoke_sweep",
        save_samples=False,
        extra_metrics=False,
    )

    assert res.schema_version == EXPERIMENT_SCHEMA_VERSION
    assert len(res.results) == 2  # 1 target × 2 weights
    payload = json.loads((out_dir / "results.json").read_text())
    assert payload["experiment_name"] == "smoke_sweep"
    assert payload["num_samples_per_point"] == 4
    for cell in payload["results"]:
        assert cell["samples_valid_pct"] == 100.0
        assert cell["pairwise_hamming_mean"] is None  # extra_metrics off
        assert cell["samples_npz"] is None  # save_samples off


@pytest.mark.slow
def test_run_sweep_save_samples_creates_npz(tmp_path: Path) -> None:
    """``save_samples=True`` writes ``samples/cell_NNNN.npz`` next to results."""
    ckpt_dir = tmp_path / "ckpts"
    step_dir = _save_synthetic_checkpoint(ckpt_dir, step=20)
    out_dir = tmp_path / "sweep_npz"
    res = run_sweep(
        checkpoint_path=step_dir,
        target_lambda2_values=[2.0],
        guidance_weights=[0.0],
        num_samples_per_point=4,
        output_dir=out_dir,
        seed=0,
        config_preset="smoke",
        save_samples=True,
        extra_metrics=True,
    )
    samples_dir = out_dir / "samples"
    files = sorted(samples_dir.glob("cell_*.npz"))
    assert len(files) == 1
    npz = np.load(files[0])
    assert npz["samples"].shape == (4, 30, 30)
    assert float(npz["target_lambda2"]) == 2.0
    assert float(npz["guidance_weight"]) == 0.0
    cell = res.results[0]
    assert cell.pairwise_hamming_mean is not None
    assert cell.feature_covariance_trace is not None
    assert cell.samples_npz == "samples/cell_0000.npz"


@pytest.mark.slow
def test_run_family_attribution_end_to_end(tmp_path: Path) -> None:
    """Train a tiny classifier, run a sweep with samples saved, attribute."""
    # Build a tiny 2-class classifier with synthetic features.
    ckpt_dir = tmp_path / "ckpts"
    step_dir = _save_synthetic_checkpoint(ckpt_dir, step=30)

    sweep_dir = tmp_path / "sweep_for_attr"
    run_sweep(
        checkpoint_path=step_dir,
        target_lambda2_values=[2.0, 6.0],
        guidance_weights=[0.0],
        num_samples_per_point=4,
        output_dir=sweep_dir,
        seed=0,
        config_preset="smoke",
        save_samples=True,
    )
    # Tiny 2-class classifier on synthetic features; we don't need a
    # high accuracy here, just a working bundle to run the attribution.
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(60, 6)).astype(np.float32)
    labels = ["er"] * 30 + ["ba"] * 30
    bundle = train_classifier(feats, labels, n_folds=3, seed=0)
    clf_path = tmp_path / "tiny_clf.pkl"
    bundle.save(clf_path)

    out_dir = tmp_path / "attr"
    payload = run_family_attribution(
        samples_dir=sweep_dir / "samples",
        classifier_path=clf_path,
        output_dir=out_dir,
    )
    assert payload["n_cells"] == 2
    for cell in payload["per_cell"]:
        # Distribution sums to n_samples for each cell.
        total = sum(cell["distribution"].values())
        assert total == cell["n_samples"]
    # And the JSON file lands.
    assert (out_dir / "family_distribution.json").exists()
