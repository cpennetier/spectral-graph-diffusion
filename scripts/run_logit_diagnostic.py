"""Mechanism diagnostic for the regime-flip finding (paper §6.2).

For each ``λ* ∈ {4, 12, 20}`` (one per regime: collapse, tracking,
over-amplification) and each trajectory mode (conditional or
unconditional), sample ``num_samples`` graphs from the trained
denoiser at ``w = 0`` and record the *per-graph per-step*
conditional and unconditional log-probabilities of the edge-present
class along the trajectory. The diagnostic
``Δlog p = log p_cond(edge=1) − log p_uncond(edge=1)`` measures the
per-step amplification direction guidance would apply at any ``w > 0``,
on the correct softmax-invariant scale. The per-graph dimension is
preserved so the figure can show per-graph dispersion (mean ± 1 std).

Output schema (``experiments/phase4_logit_diagnostic/results.json``):

```json
{
  "schema_version": "phase4-diagnostic.3.0",
  "checkpoint": "<path>",
  "checkpoint_step": 52000,
  "config": {"n": 30, "num_diffusion_steps": 500, ...},
  "num_samples_per_cell": 32,
  "cells": [
    {
      "target_lambda2": 4.0,
      "trajectory_mode": "conditional",
      // Per-graph per-step traces, shape (num_samples, T).
      // Forward-time: column 0 is step T, column T-1 is step 1.
      "log_p_cond_per_graph_per_t": [[<T floats>], ...],
      "log_p_uncond_per_graph_per_t": [[<T floats>], ...],
      // Per-step batch mean and std-dev across graphs (length-T arrays).
      "delta_log_p_mean_per_t": [<T floats>],
      "delta_log_p_std_per_t": [<T floats>],
      "wall_clock_s": <float>
    },
    ...  // 6 cells total
  ]
}
```

Wall-clock at production preset on M2 CPU is ~8 min/cell; 6 cells
total runtime ~50 min.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import jax
import jax.numpy as jnp

from model.checkpoint import load_state_from_step_dir
from model.config import DenoiserConfig, DiffusionConfig, TrainConfig
from model.diffusion import DiffusionProcess
from model.sample import SAMPLING_INTERNAL_BATCH, sample_batch_with_diagnostic
from model.train import init_state

DIAGNOSTIC_SCHEMA_VERSION: str = "phase4-diagnostic.3.0"


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=2
        )
        return out.decode("ascii").strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return ""


def _host_fingerprint() -> dict[str, str]:
    """Generic host descriptor; omits node and release to avoid leaks."""
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


def _now_iso() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/release-v1-n30/checkpoints/52000"),
        help="Trained checkpoint directory.",
    )
    parser.add_argument(
        "--targets",
        type=str,
        default="4,12,20",
        help="Comma-separated λ* values (one per regime).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=32,
        help="Graphs per cell. Internally chunked at SAMPLING_INTERNAL_BATCH.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/phase4_logit_diagnostic"),
        help="Output directory; results.json lands inside.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config-preset", type=str, default="production")
    args = parser.parse_args()

    targets = [float(t.strip()) for t in args.targets.split(",") if t.strip()]
    trajectory_modes = ("conditional", "unconditional")
    cells = [(t, m) for t in targets for m in trajectory_modes]
    print(f"[diagnostic] cells: {len(cells)} = {len(targets)} targets × 2 modes")
    print(f"[diagnostic] {args.num_samples} samples per cell")
    print(f"[diagnostic] checkpoint: {args.checkpoint}")

    # Build state via the same path evaluate.py uses.
    if args.config_preset == "smoke":
        cfg = DenoiserConfig()
    elif args.config_preset == "mid":
        cfg = DenoiserConfig(d_model=192, num_layers=6, n_heads=6, d_ff=384)
    elif args.config_preset == "production":
        cfg = DenoiserConfig(d_model=256, num_layers=8, n_heads=8, d_ff=512)
    else:
        raise ValueError(f"unknown config preset: {args.config_preset!r}")
    diff_cfg = DiffusionConfig()
    train_cfg = TrainConfig(seed=args.seed)

    init_state_obj, _ = init_state(jax.random.key(args.seed), cfg, train_cfg)
    abstract = {
        "params": init_state_obj.params,
        "opt_state": init_state_obj.opt_state,
        "step": jnp.int32(0),
        "train_key": jax.random.key_data(jax.random.key(args.seed)),
    }
    restored = load_state_from_step_dir(args.checkpoint, abstract_state=abstract)
    state = init_state_obj.replace(params=restored["params"], opt_state=restored["opt_state"])
    checkpoint_step = int(restored["step"])

    diffusion = DiffusionProcess(diff_cfg, cfg)
    master = jax.random.key(args.seed)
    cell_keys = jax.random.split(master, len(cells))

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    started_at_iso = _now_iso()
    t_total_start = time.time()
    cell_records: list[dict] = []

    for (target, mode), cell_key in zip(cells, cell_keys, strict=True):
        t_cell = time.time()
        _samples, log_p_cond_per_graph_per_t, log_p_uncond_per_graph_per_t = (
            sample_batch_with_diagnostic(
                state=state,
                config=cfg,
                diffusion=diffusion,
                target_lambda2=float(target),
                trajectory_mode=mode,
                num_samples=int(args.num_samples),
                rng_key=cell_key,
            )
        )
        cell_wall = time.time() - t_cell
        # Per-graph per-step Δlog p, shape (num_samples, T).
        delta_log_p_per_graph_per_t = log_p_cond_per_graph_per_t - log_p_uncond_per_graph_per_t
        # Per-step mean and std across the graph dimension.
        delta_log_p_mean_per_t = delta_log_p_per_graph_per_t.mean(axis=0)
        delta_log_p_std_per_t = delta_log_p_per_graph_per_t.std(axis=0, ddof=0)
        cell_records.append(
            {
                "target_lambda2": float(target),
                "trajectory_mode": mode,
                "log_p_cond_per_graph_per_t": log_p_cond_per_graph_per_t.tolist(),
                "log_p_uncond_per_graph_per_t": log_p_uncond_per_graph_per_t.tolist(),
                "delta_log_p_mean_per_t": [float(x) for x in delta_log_p_mean_per_t.tolist()],
                "delta_log_p_std_per_t": [float(x) for x in delta_log_p_std_per_t.tolist()],
                "wall_clock_s": float(cell_wall),
            }
        )
        # Compact stdout summary: mean ± std at three sample timesteps.
        T = delta_log_p_per_graph_per_t.shape[1]
        idxs = [0, T // 2, T - 1]
        triples = [
            f"{float(delta_log_p_mean_per_t[i]):+.4f}±{float(delta_log_p_std_per_t[i]):.4f}"
            for i in idxs
        ]
        print(
            f"[diagnostic] target={target:5.2f} mode={mode:13s}  "
            f"Δlog p[t=T]={triples[0]}  "
            f"Δlog p[t=T/2]={triples[1]}  "
            f"Δlog p[t=1]={triples[2]}  "
            f"({cell_wall:.1f}s)",
            flush=True,
        )

    wall_clock_s = time.time() - t_total_start
    finished_at_iso = _now_iso()

    payload = {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint_step,
        "git_sha": _git_sha(),
        "host": _host_fingerprint(),
        "started_at_iso": started_at_iso,
        "finished_at_iso": finished_at_iso,
        "wall_clock_s": float(wall_clock_s),
        "config": {
            "n": cfg.n,
            "num_edge_classes": cfg.num_edge_classes,
            "num_diffusion_steps": diff_cfg.num_diffusion_steps,
            "preset": args.config_preset,
            "internal_batch": SAMPLING_INTERNAL_BATCH,
            "seed": args.seed,
        },
        "targets": targets,
        "trajectory_modes": list(trajectory_modes),
        "num_samples_per_cell": int(args.num_samples),
        "cells": cell_records,
    }

    out_json = output_dir / "results.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"[diagnostic] wrote {out_json}  (total wall {wall_clock_s:.1f}s)")


if __name__ == "__main__":
    main()
