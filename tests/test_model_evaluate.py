"""Tests for :mod:`model.evaluate` (Phase 3 target-tracking harness).

End-to-end tests use the smoke preset, save a synthetic checkpoint
to ``tmp_path`` via the existing :class:`CheckpointStore`, then run
:func:`evaluate_target_tracking` against it. The results.json
schema and aggregation are the contracts under test.

The first-look measurement on the production checkpoint is run
once and committed under ``experiments/phase3_first_look/``; that
artifact is the production-scale evidence (not a unit test).
"""

from __future__ import annotations

import json
from pathlib import Path

import graph_verifier as gv
import jax
import numpy as np

from model.checkpoint import CheckpointStore
from model.config import DenoiserConfig, TrainConfig
from model.evaluate import (
    EVAL_SCHEMA_VERSION,
    _aggregate_cell,
    _density_per_graph,
    evaluate_target_tracking,
)
from model.train import init_state


def _save_synthetic_checkpoint(checkpoint_dir: Path, step: int, seed: int = 0) -> Path:
    """Save a freshly-initialised smoke-preset state at ``step``.

    Returns the absolute path of the step directory (suitable for
    passing to ``--checkpoint``).
    """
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


def test_evaluate_outputs_json_schema(tmp_path: Path) -> None:
    """End-to-end: run the harness on a synthetic checkpoint and verify schema."""
    ckpt_dir = tmp_path / "ckpts"
    step_dir = _save_synthetic_checkpoint(ckpt_dir, step=10)

    out_dir = tmp_path / "eval_out"
    result = evaluate_target_tracking(
        checkpoint_path=step_dir,
        target_lambda2_values=[2.0, 6.0],
        guidance_weights=[0.0, 1.0],
        num_samples_per_point=8,
        output_dir=out_dir,
        seed=0,
        config_preset="smoke",
        num_diffusion_steps=20,
    )

    # In-memory result.
    assert result.schema_version == EVAL_SCHEMA_VERSION
    assert result.num_samples_per_point == 8
    assert result.targets == [2.0, 6.0]
    assert result.guidance_weights == [0.0, 1.0]
    assert len(result.results) == 4  # 2 targets × 2 weights

    # JSON file shape.
    payload = json.loads((out_dir / "results.json").read_text())
    for key in (
        "schema_version",
        "checkpoint",
        "checkpoint_step",
        "git_sha",
        "host",
        "started_at_iso",
        "finished_at_iso",
        "wall_clock_s",
        "config",
        "targets",
        "guidance_weights",
        "num_samples_per_point",
        "results",
    ):
        assert key in payload, f"missing top-level key {key!r}"
    assert len(payload["results"]) == 4
    for cell in payload["results"]:
        for k in (
            "target_lambda2",
            "guidance_weight",
            "achieved_lambda2_mean",
            "achieved_lambda2_std",
            "achieved_lambda2_p10",
            "achieved_lambda2_p50",
            "achieved_lambda2_p90",
            "target_gap_l1_mean",
            "samples_connected_pct",
            "samples_valid_pct",
            "edge_density_mean",
            "edge_density_std",
            "wall_clock_s",
        ):
            assert k in cell, f"missing cell key {k!r}"
        assert isinstance(cell["target_lambda2"], int | float)
        assert isinstance(cell["achieved_lambda2_mean"], int | float)


def test_evaluate_aggregates_statistics_correctly() -> None:
    """``_aggregate_cell`` computes mean / std / percentiles correctly.

    Hand-built inputs: 8 graphs whose Fiedler values we know (deterministic
    by construction — a path graph has λ₂ = 2(1 - cos(π/n)); we use
    triangle and disconnected to span a wider range). The aggregate stats
    must match numpy on the verifier's reported λ₂.
    """
    n = 4
    # K_3 (triangle) embedded in n=4 with isolated vertex 3.
    g_triangle = np.zeros((n, n), dtype=np.uint8)
    g_triangle[0, 1] = g_triangle[1, 0] = 1
    g_triangle[0, 2] = g_triangle[2, 0] = 1
    g_triangle[1, 2] = g_triangle[2, 1] = 1
    # P_4 path graph.
    g_path = np.zeros((n, n), dtype=np.uint8)
    for i, j in [(0, 1), (1, 2), (2, 3)]:
        g_path[i, j] = g_path[j, i] = 1
    # K_4.
    g_k4 = np.ones((n, n), dtype=np.uint8) - np.eye(n, dtype=np.uint8)
    # Empty.
    g_empty = np.zeros((n, n), dtype=np.uint8)

    samples = np.stack([g_triangle, g_path, g_k4, g_empty] * 2, axis=0)  # 8 graphs
    # Verifier gives us the ground-truth λ₂.
    lams = np.asarray(gv.batch_fiedler(samples))

    cell = _aggregate_cell(
        target_lambda2=2.0,
        guidance_weight=1.0,
        samples=samples,
        cell_wall_s=0.01,
    )
    np.testing.assert_allclose(cell.achieved_lambda2_mean, lams.mean(), atol=1e-6)
    np.testing.assert_allclose(cell.achieved_lambda2_std, lams.std(ddof=0), atol=1e-6)
    np.testing.assert_allclose(cell.achieved_lambda2_p50, np.percentile(lams, 50), atol=1e-6)
    np.testing.assert_allclose(cell.target_gap_l1_mean, np.mean(np.abs(lams - 2.0)), atol=1e-6)
    # Validity is 100 by construction (batch_analyze raised if any failed).
    assert cell.samples_valid_pct == 100.0
    # Density mean: K_4 has density 1.0, K_3 has 3/6=0.5, P_4 has 3/6=0.5,
    # empty has 0. Two of each ⇒ mean across 8 graphs = (1+0.5+0.5+0)*2/8 = 0.5.
    np.testing.assert_allclose(cell.edge_density_mean, 0.5, atol=1e-6)


def test_evaluate_validates_with_verifier(tmp_path: Path) -> None:
    """Every sampled graph passes verifier validation; samples_valid_pct == 100."""
    ckpt_dir = tmp_path / "ckpts"
    step_dir = _save_synthetic_checkpoint(ckpt_dir, step=20)
    out_dir = tmp_path / "eval_out"
    result = evaluate_target_tracking(
        checkpoint_path=step_dir,
        target_lambda2_values=[2.0],
        guidance_weights=[0.0],
        num_samples_per_point=4,
        output_dir=out_dir,
        seed=0,
        config_preset="smoke",
        num_diffusion_steps=20,
    )
    assert len(result.results) == 1
    assert result.results[0].samples_valid_pct == 100.0
    # And achieved λ₂ is finite + non-negative (Fiedler is ≥ 0).
    assert np.isfinite(result.results[0].achieved_lambda2_mean)
    assert result.results[0].achieved_lambda2_mean >= 0.0


def test_evaluate_uses_checkpoint_correctly_deterministic(tmp_path: Path) -> None:
    """Same checkpoint + same seed → identical aggregated stats.

    The deterministic-with-seed property of sample_batch propagates
    through evaluate; two runs with the same inputs must produce
    identical ``achieved_lambda2_mean`` per cell. A floating-point
    difference here would mean we accidentally introduced state.
    """
    ckpt_dir = tmp_path / "ckpts"
    step_dir = _save_synthetic_checkpoint(ckpt_dir, step=30)
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    res_a = evaluate_target_tracking(
        checkpoint_path=step_dir,
        target_lambda2_values=[2.0, 4.0],
        guidance_weights=[0.0, 2.0],
        num_samples_per_point=4,
        output_dir=out_a,
        seed=7,
        config_preset="smoke",
        num_diffusion_steps=20,
    )
    res_b = evaluate_target_tracking(
        checkpoint_path=step_dir,
        target_lambda2_values=[2.0, 4.0],
        guidance_weights=[0.0, 2.0],
        num_samples_per_point=4,
        output_dir=out_b,
        seed=7,
        config_preset="smoke",
        num_diffusion_steps=20,
    )
    assert len(res_a.results) == len(res_b.results) == 4
    for a_cell, b_cell in zip(res_a.results, res_b.results, strict=True):
        # Bit-identical aggregate stats — same seed produces same draws.
        assert a_cell.achieved_lambda2_mean == b_cell.achieved_lambda2_mean
        assert a_cell.achieved_lambda2_std == b_cell.achieved_lambda2_std
        assert a_cell.target_gap_l1_mean == b_cell.target_gap_l1_mean


def test_density_per_graph_helper() -> None:
    """``_density_per_graph`` returns upper-triangle off-diagonal density."""
    n = 5
    # Triangle on (0, 1, 2), no other edges.
    g = np.zeros((n, n), dtype=np.uint8)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        g[i, j] = g[j, i] = 1
    out = _density_per_graph(g[None, ...])
    # 3 edges out of n*(n-1)/2 = 10.
    np.testing.assert_allclose(out, [0.3], atol=1e-6)
