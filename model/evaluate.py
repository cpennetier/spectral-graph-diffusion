"""Target-tracking evaluation harness for Phase 3 (CFG-guided sampling).

The Phase 3 first-look measurement: for each ``(target_lambda2,
guidance_weight)`` cell, sample ``num_samples`` graphs from the
trained denoiser and score the achieved λ₂ via the verifier. Aggregate
into the `docs/DESIGN.md` §CFG-guided sampling schema and write to JSON.

CLI:

    python -m model.evaluate \\
        --checkpoint artifacts/release-v1-n30/checkpoints/52000 \\
        --targets 2.0,6.0,12.0 \\
        --guidance-weights 0.0,1.0,2.0,4.0 \\
        --num-samples 64 \\
        --output runs/eval_target_tracking_<utc> \\
        --seed 0

Wall-clock at production preset on M2 CPU is ~minutes per cell.
The first 64-sample cell pays a one-time JIT trace cost; subsequent
cells with the same shape signature reuse the cache.

`docs/DESIGN.md` §CFG-guided sampling schema is the contract. `docs/DESIGN.md` §CFG-guided sampling
notes covers the JIT/internal-batch decisions.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import graph_verifier as gv
import jax
import jax.numpy as jnp
import numpy as np

from model.checkpoint import load_state_from_step_dir
from model.config import DenoiserConfig, DiffusionConfig, TrainConfig
from model.diffusion import DiffusionProcess
from model.sample import SAMPLING_INTERNAL_BATCH, sample_batch
from model.train import init_state

EVAL_SCHEMA_VERSION: str = "1.0"


# ---------------------------------------------------------------------------
# Result data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CellResult:
    """One ``(target, w)`` cell of the target-tracking measurement."""

    target_lambda2: float
    guidance_weight: float
    achieved_lambda2_mean: float
    achieved_lambda2_std: float
    achieved_lambda2_p10: float
    achieved_lambda2_p50: float
    achieved_lambda2_p90: float
    target_gap_l1_mean: float
    samples_connected_pct: float
    samples_valid_pct: float
    edge_density_mean: float
    edge_density_std: float
    wall_clock_s: float


@dataclass(frozen=True)
class EvalResult:
    """The full evaluation report — what gets serialised to JSON."""

    schema_version: str
    checkpoint: str
    checkpoint_step: int
    git_sha: str
    host: dict[str, str]
    started_at_iso: str
    finished_at_iso: str
    wall_clock_s: float
    config: dict[str, Any]
    targets: list[float]
    guidance_weights: list[float]
    num_samples_per_point: int
    results: list[CellResult]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=2
        )
        return out.decode("ascii").strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return ""


def _host_fingerprint() -> dict[str, str]:
    """Generic host descriptor for the run JSON.

    We omit the host node and OS release from metadata to avoid
    leaking hostnames into committed artifacts. Generic CPU arch,
    OS family, and Python version remain for reproducibility audits.
    """
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


def _now_iso() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _density_per_graph(adjacencies: np.ndarray) -> np.ndarray:
    """Mean off-diagonal upper-triangle edge density per graph.

    Args:
        adjacencies: ``(B, n, n) uint8`` symmetric, zero-diagonal,
            binary.

    Returns:
        ``(B,) f32`` density ∈ [0, 1].
    """
    n = adjacencies.shape[-1]
    triu = np.triu(np.ones((n, n), dtype=bool), k=1)
    return adjacencies[:, triu].mean(axis=1).astype(np.float32)


def _aggregate_cell(
    target_lambda2: float,
    guidance_weight: float,
    samples: np.ndarray,
    cell_wall_s: float,
) -> CellResult:
    """Compute the per-cell statistics from a batch of generated graphs."""
    # The verifier validates symmetry / diagonal / binary on every graph;
    # raises ValueError on any violation. We catch violations as a
    # validity rate < 100, but per `docs/DESIGN.md` §CFG-guided sampling a sub-100 validity
    # rate is a hard failure that aborts the run upstream.
    properties = gv.batch_analyze(samples)
    achieved = np.asarray([float(p["fiedler_value"]) for p in properties], dtype=np.float64)
    connected = np.asarray([bool(p["is_connected"]) for p in properties], dtype=bool)
    n_samples = len(samples)
    valid_pct = 100.0  # batch_analyze raised if any were invalid
    densities = _density_per_graph(samples)
    return CellResult(
        target_lambda2=float(target_lambda2),
        guidance_weight=float(guidance_weight),
        achieved_lambda2_mean=float(achieved.mean()),
        achieved_lambda2_std=float(achieved.std(ddof=0)),
        achieved_lambda2_p10=float(np.percentile(achieved, 10)),
        achieved_lambda2_p50=float(np.percentile(achieved, 50)),
        achieved_lambda2_p90=float(np.percentile(achieved, 90)),
        target_gap_l1_mean=float(np.mean(np.abs(achieved - target_lambda2))),
        samples_connected_pct=float(100.0 * connected.mean()) if n_samples > 0 else 0.0,
        samples_valid_pct=valid_pct,
        edge_density_mean=float(densities.mean()),
        edge_density_std=float(densities.std(ddof=0)),
        wall_clock_s=float(cell_wall_s),
    )


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------


def evaluate_target_tracking(
    checkpoint_path: Path | str,
    target_lambda2_values: Sequence[float],
    guidance_weights: Sequence[float],
    num_samples_per_point: int,
    output_dir: Path | str,
    seed: int = 0,
    config_preset: str = "production",
    num_diffusion_steps: int | None = None,
) -> EvalResult:
    """Run the target-tracking sweep and write a JSON report.

    Args:
        checkpoint_path: Path to a single Orbax step directory
            (e.g. ``artifacts/.../checkpoints/52000``).
        target_lambda2_values: λ₂* values to condition on.
        guidance_weights: CFG weights ``w`` to sweep.
        num_samples_per_point: Graphs sampled per ``(target, w)``
            cell. Internally chunked at
            :data:`model.sample.SAMPLING_INTERNAL_BATCH`.
        output_dir: Run directory; ``results.json`` lands inside.
            Created if absent.
        seed: Master PRNG seed. Per-cell sub-keys split off this.
        config_preset: ``"smoke" | "mid" | "production"``. Must
            match the trained checkpoint's preset; the function
            does not validate this against the checkpoint's
            metadata sidecar (the caller is responsible).

    Returns:
        :class:`EvalResult` (also written to
        ``output_dir / 'results.json'``).
    """
    started_at_iso = _now_iso()
    t_total_start = time.time()

    if config_preset == "smoke":
        cfg = DenoiserConfig()
    elif config_preset == "mid":
        cfg = DenoiserConfig(d_model=192, num_layers=6, n_heads=6, d_ff=384)
    elif config_preset == "production":
        cfg = DenoiserConfig(d_model=256, num_layers=8, n_heads=8, d_ff=512)
    else:
        raise ValueError(f"unknown config preset: {config_preset!r}")
    diff_cfg = DiffusionConfig()
    if num_diffusion_steps is not None:
        diff_cfg = diff_cfg.replace(num_diffusion_steps=int(num_diffusion_steps))
    train_cfg = TrainConfig(seed=seed)

    # Build a fresh state to obtain the abstract pytree shape, then
    # restore the trained weights from the step directory.
    init_state_obj, _ = init_state(jax.random.key(seed), cfg, train_cfg)
    abstract = {
        "params": init_state_obj.params,
        "opt_state": init_state_obj.opt_state,
        "step": jnp.int32(0),
        "train_key": jax.random.key_data(jax.random.key(seed)),
    }
    restored = load_state_from_step_dir(checkpoint_path, abstract_state=abstract)
    state = init_state_obj.replace(params=restored["params"], opt_state=restored["opt_state"])
    checkpoint_step = int(restored["step"])

    diffusion = DiffusionProcess(diff_cfg, cfg)

    # PRNG management: one master key, deterministic per-cell sub-keys.
    master = jax.random.key(seed)
    cells = [(t, w) for t in target_lambda2_values for w in guidance_weights]
    cell_keys = jax.random.split(master, len(cells))

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cell_results: list[CellResult] = []
    for (target, w), cell_key in zip(cells, cell_keys, strict=True):
        t_cell = time.time()
        samples = sample_batch(
            state=state,
            config=cfg,
            diffusion=diffusion,
            target_lambda2=float(target),
            guidance_weight=float(w),
            num_samples=int(num_samples_per_point),
            rng_key=cell_key,
        )
        cell_wall = time.time() - t_cell
        result = _aggregate_cell(
            target_lambda2=float(target),
            guidance_weight=float(w),
            samples=samples,
            cell_wall_s=cell_wall,
        )
        if result.samples_valid_pct < 100.0:
            raise RuntimeError(
                f"cell (target={target}, w={w}) produced invalid graphs "
                f"({result.samples_valid_pct}% valid); `docs/DESIGN.md` §CFG-guided sampling"
                "requires 100% validity"
            )
        cell_results.append(result)
        # Per-cell stdout line. Keeps the operator informed during a
        # long run; the JSON has the durable record.
        print(
            f"[evaluate] target={target:5.2f} w={w:4.2f}  "
            f"achieved λ₂ mean={result.achieved_lambda2_mean:5.3f} "
            f"std={result.achieved_lambda2_std:5.3f}  "
            f"gap={result.target_gap_l1_mean:5.3f}  "
            f"density={result.edge_density_mean:5.3f}  "
            f"connected={result.samples_connected_pct:5.1f}%  "
            f"({cell_wall:.1f}s)",
            flush=True,
        )

    finished_at_iso = _now_iso()
    wall_clock_s = time.time() - t_total_start

    # Record the *given* path (typically a repo-relative path like
    # ``artifacts/.../checkpoints/52000``) rather than ``.resolve()``,
    # which would write the developer's absolute filesystem location
    # into committed JSON outputs.
    eval_result = EvalResult(
        schema_version=EVAL_SCHEMA_VERSION,
        checkpoint=str(checkpoint_path),
        checkpoint_step=checkpoint_step,
        git_sha=_git_sha(),
        host=_host_fingerprint(),
        started_at_iso=started_at_iso,
        finished_at_iso=finished_at_iso,
        wall_clock_s=wall_clock_s,
        config={
            "n": cfg.n,
            "num_edge_classes": cfg.num_edge_classes,
            "num_diffusion_steps": diff_cfg.num_diffusion_steps,
            "preset": config_preset,
            "internal_batch": SAMPLING_INTERNAL_BATCH,
            "seed": seed,
        },
        targets=[float(x) for x in target_lambda2_values],
        guidance_weights=[float(x) for x in guidance_weights],
        num_samples_per_point=int(num_samples_per_point),
        results=cell_results,
    )

    # Serialise to JSON. dataclasses.asdict handles nested dataclasses.
    json_path = output_dir / "results.json"
    json_path.write_text(json.dumps(asdict(eval_result), indent=2, sort_keys=True))
    print(f"[evaluate] wrote {json_path}", flush=True)
    return eval_result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_floats(s: str) -> list[float]:
    """Parse a comma-separated list of floats."""
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="model.evaluate",
        description=(
            "Phase 3 target-tracking evaluation: sample from the trained "
            "denoiser at multiple (target_lambda2, guidance_weight) cells "
            "and score achieved λ₂ via graph_verifier."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to an Orbax checkpoint step directory.",
    )
    parser.add_argument(
        "--targets",
        type=_parse_floats,
        required=True,
        help="Comma-separated λ₂* targets (e.g. '2.0,6.0,12.0').",
    )
    parser.add_argument(
        "--guidance-weights",
        type=_parse_floats,
        required=True,
        help="Comma-separated CFG weights (e.g. '0.0,1.0,2.0,4.0').",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        required=True,
        help="Graphs sampled per (target, w) cell.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory; results.json is written inside.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Master PRNG seed (default 0).",
    )
    parser.add_argument(
        "--config-preset",
        type=str,
        default="production",
        choices=["smoke", "mid", "production"],
        help="Architectural preset (must match the trained checkpoint).",
    )
    parser.add_argument(
        "--num-diffusion-steps",
        type=int,
        default=None,
        help=(
            "Override the diffusion T (default 500). Used by the smoke "
            "tests; production sampling should match the training T to "
            "avoid train-sample noise-schedule mismatch."
        ),
    )
    args = parser.parse_args(argv)

    evaluate_target_tracking(
        checkpoint_path=args.checkpoint,
        target_lambda2_values=args.targets,
        guidance_weights=args.guidance_weights,
        num_samples_per_point=args.num_samples,
        output_dir=args.output,
        seed=args.seed,
        config_preset=args.config_preset,
        num_diffusion_steps=args.num_diffusion_steps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
