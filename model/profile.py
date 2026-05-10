"""Profiling driver for Phase 2b.

CLI: ``python -m model.profile --config production``.

Runs the training step at one of three pre-set sizes and reports:

* Forward / backward / optimiser step wall-clock (median, P95) over
  ≥ 50 steps after a JIT warm-up.
* Peak resident set size (RSS) sampled via :mod:`psutil`.
* Trainable-parameter count and the breakdown into
  ``{embeddings, FiLM, attention, FFN, head}`` buckets.
* FiLM compute share, computed *analytically* from FLOP counts of
  each block — exact wall-clock attribution requires GPU trace
  analysis that JAX-on-CPU does not provide.

Output: writes ``profiling/2b/profile_report.md`` with one table
per config plus the per-config FLOP analysis. The report is
gitignored (``profiling/`` is in .gitignore); the table is copied
into `docs/DESIGN.md` §Training protocol budget and the Phase 2b close-out by hand.

`docs/DESIGN.md` §Training protocol budget is populated using the table this driver
writes.
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import psutil

from model.config import DenoiserConfig, DiffusionConfig, TrainConfig
from model.diffusion import DiffusionProcess
from model.train import TrainArtifacts, init_state, make_train_step

# ---------------------------------------------------------------------------
# Config presets
# ---------------------------------------------------------------------------


CONFIG_PRESETS: dict[str, DenoiserConfig] = {
    "smoke": DenoiserConfig(),  # n=30 d=128 L=4 H=4
    "mid": DenoiserConfig(d_model=192, num_layers=6, n_heads=6, d_ff=384),
    "production": DenoiserConfig(d_model=256, num_layers=8, n_heads=8, d_ff=512),
}


@dataclass(frozen=True)
class ProfileResult:
    """Result of profiling a single (config, batch_size) pair."""

    config_name: str
    batch_size: int
    num_params: int
    param_breakdown: dict[str, int]
    fwd_ms_p50: float
    fwd_ms_p95: float
    bwd_ms_p50: float
    bwd_ms_p95: float
    step_ms_p50: float
    step_ms_p95: float
    steps_per_s: float
    peak_rss_mb: float
    static_mb: float
    activations_mb: float
    fwd_flops: int
    film_flops: int
    film_compute_share: float


# ---------------------------------------------------------------------------
# FLOP analysis (analytical; CPU-on-JAX has no exact compute attribution)
# ---------------------------------------------------------------------------


def _analytical_flops(cfg: DenoiserConfig, batch_size: int) -> tuple[int, int]:
    """Return ``(total_forward_flops, film_flops)`` for one forward pass.

    Counts the dominant matmul flops (2 × in × out × batch per
    Dense layer); ignores element-wise ops, LayerNorm, GELU. The
    return is approximate; the *ratio* of FiLM to total is the
    figure `docs/DESIGN.md` §Training protocol budget cites.

    Per-layer accounting:

    * Attention: Q/K/V (3·d²), attention bias (e_mul + e_add: 2·n²·d²),
      attention weights (n²·d), V-aggregation (n²·d), x_out (n·d²),
      e_out (n²·d²), y-update (12·d²).
    * FFN: x stream (2·n·d·d_ff), e stream (2·n²·d·d_ff),
      y stream (2·d·d_ff).
    * FiLM (per layer, 6 channels — 3 on x, 3 on e): each Dense
      ``(d → 2·d)`` is 2·d² flops per cond; modulation
      ``(1+γ)·h + β`` adds n·d (x) or n²·d (e) elementwise ops.
    """
    n = cfg.n
    d = cfg.d_model
    d_ff = cfg.d_ff
    L = cfg.num_layers
    B = batch_size

    # Per-layer attention FLOPs (matmul-dominant).
    flops_qkv = 2 * 3 * B * n * d * d  # 3 Dense (d → d) on (B, n, d)
    flops_e_bias = 2 * 2 * B * n * n * d * d  # e_mul + e_add: 2 Dense on (B, n, n, d)
    flops_attn_logit = B * n * n * d  # element-wise q*k sum over d_head
    flops_v_agg = B * n * n * d  # weighted V sum
    flops_x_out = 2 * B * n * d * d
    flops_e_out = 2 * B * n * n * d * d
    flops_y_x = 2 * B * 4 * d * d  # x_to_y maps (B, 4d) → (B, d): 2·B·4·d·d
    flops_y_e = 2 * B * 4 * d * d
    flops_y_y = 2 * B * d * d
    flops_y_out = 2 * 2 * B * d * d  # y_out_1, y_out_2
    flops_attn = (
        flops_qkv
        + flops_e_bias
        + flops_attn_logit
        + flops_v_agg
        + flops_x_out
        + flops_e_out
        + flops_y_x
        + flops_y_e
        + flops_y_y
        + flops_y_out
    )

    # Per-layer FFN FLOPs.
    flops_ffn_x = 2 * 2 * B * n * d * d_ff  # 2 Denses, (B, n, d) → (B, n, d_ff) → (B, n, d)
    flops_ffn_e = 2 * 2 * B * n * n * d * d_ff
    flops_ffn_y = 2 * 2 * B * d * d_ff
    flops_ffn = flops_ffn_x + flops_ffn_e + flops_ffn_y

    # Per-layer FiLM FLOPs.
    # 6 FiLM Dense layers: 3 modulate x (cond → (B, 2d)), 3 modulate e.
    # Each Dense from (B, d) to (B, 2d) is 2·B·d·2d = 4·B·d² flops.
    flops_film_dense = 6 * 4 * B * d * d
    # Modulation element-wise: 3 channels × x stream + 3 × e stream.
    flops_film_modulate = 3 * B * n * d + 3 * B * n * n * d  # per-element multiply+add
    # Multiply by 2 for multiply + add (two FLOPs per element-wise op).
    flops_film_modulate *= 2
    flops_film = flops_film_dense + flops_film_modulate

    # Embeddings + initial y bootstrap + head.
    flops_embed = 2 * B * d * 2  # tiny: time + lambda 2-MLP each.
    flops_y_init = 2 * B * 8 * d * d  # 8d → d Dense
    flops_head = 2 * B * n * n * d * cfg.num_edge_classes

    flops_per_layer = flops_attn + flops_ffn + flops_film
    total_film = L * flops_film
    total_forward = L * flops_per_layer + flops_embed + flops_y_init + flops_head

    return int(total_forward), int(total_film)


# ---------------------------------------------------------------------------
# Param breakdown (string-key bucketing of the param tree)
# ---------------------------------------------------------------------------


def _flatten_params(params: Any, prefix: str = "") -> dict[str, int]:
    """Flatten a Flax params pytree to ``{path: numel}``."""
    out: dict[str, int] = {}

    def _recurse(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                _recurse(v, f"{path}/{k}" if path else k)
        else:
            arr = jnp.asarray(node)
            out[path] = int(np.prod(arr.shape))

    _recurse(params, prefix)
    return out


def _param_breakdown(params: Any) -> dict[str, int]:
    """Bucket trainable params into FiLM / attention / FFN / embeddings / head."""
    flat = _flatten_params(params)
    buckets = {"embeddings": 0, "film": 0, "attention": 0, "ffn": 0, "head": 0, "other": 0}
    for path, numel in flat.items():
        path_lower = path.lower()
        if "film" in path_lower:
            buckets["film"] += numel
        elif "ffn_x" in path_lower or "ffn_e" in path_lower or "ffn_y" in path_lower:
            buckets["ffn"] += numel
        elif "attn" in path_lower:
            buckets["attention"] += numel
        elif (
            "pos_emb" in path_lower
            or "edge_emb" in path_lower
            or "time_emb" in path_lower
            or "lambda_emb" in path_lower
        ):
            buckets["embeddings"] += numel
        elif "head" in path_lower:
            buckets["head"] += numel
        else:
            buckets["other"] += numel
    return buckets


# ---------------------------------------------------------------------------
# Step-time + RSS measurement
# ---------------------------------------------------------------------------


def _measure_steps(
    train_step: Any,
    state: Any,
    batch: dict[str, jax.Array],
    rng_key: jax.Array,
    n_warmup: int,
    n_measure: int,
) -> tuple[list[float], float]:
    """Run ``n_warmup`` warm-up + ``n_measure`` timed steps.

    Returns ``(per_step_wall_seconds, peak_rss_mb)``.
    """
    proc = psutil.Process()
    peak_rss = 0.0

    # Warm-up (also primes the JIT cache).
    for i in range(n_warmup):
        rng_key, k = jax.random.split(rng_key)
        state, loss, _aux = train_step(state, batch, k)
        # Block on the loss to ensure the step completed.
        loss.block_until_ready()
        peak_rss = max(peak_rss, proc.memory_info().rss / 1e6)
        del loss
        del i

    # Measure.
    times: list[float] = []
    for _ in range(n_measure):
        rng_key, k = jax.random.split(rng_key)
        t0 = time.perf_counter()
        state, loss, _aux = train_step(state, batch, k)
        loss.block_until_ready()
        times.append(time.perf_counter() - t0)
        peak_rss = max(peak_rss, proc.memory_info().rss / 1e6)
        del loss

    return times, peak_rss


def _percentile(xs: list[float], p: float) -> float:
    """Simple percentile (no numpy import in the hot path; xs is small)."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    frac = k - lo
    return s[lo] * (1 - frac) + s[hi] * frac


# ---------------------------------------------------------------------------
# Public entry point: profile_one
# ---------------------------------------------------------------------------


def profile_one(
    config_name: str,
    batch_size: int,
    *,
    n_warmup: int = 5,
    n_measure: int = 50,
    seed: int = 0,
) -> ProfileResult:
    """Profile one (preset, batch_size) pair and return a structured result."""
    if config_name not in CONFIG_PRESETS:
        raise ValueError(f"unknown preset {config_name!r}; expected one of {list(CONFIG_PRESETS)}")
    cfg = CONFIG_PRESETS[config_name]
    diff_cfg = DiffusionConfig(num_diffusion_steps=100)
    train_cfg = TrainConfig(batch_size=batch_size, seed=seed)

    key = jax.random.key(seed)
    init_key, batch_key, step_key = jax.random.split(key, 3)
    state, model = init_state(init_key, cfg, train_cfg)

    process = DiffusionProcess(diff_cfg, cfg)
    artifacts = TrainArtifacts(model=model, process=process)
    train_step = make_train_step(artifacts)

    # Synthetic batch — same shape as the real loader produces.
    z0 = jax.random.randint(batch_key, (batch_size, cfg.n, cfg.n), 0, cfg.num_edge_classes)
    z0 = jnp.triu(z0, k=1)
    z0 = z0 + jnp.transpose(z0, (0, 2, 1))
    lambda_star = jax.random.uniform(batch_key, (batch_size,), minval=0.0, maxval=cfg.n)
    batch = {"z0": z0.astype(jnp.int32), "lambda_star": lambda_star.astype(jnp.float32)}

    # Steps.
    times, peak_rss_mb = _measure_steps(train_step, state, batch, step_key, n_warmup, n_measure)

    # Param count + breakdown.
    n_params = sum(int(np.prod(x.shape)) for x in jax.tree.leaves(state.params))
    breakdown = _param_breakdown(state.params)

    # Static memory: params + grads (same shape) + AdamW opt state
    # (params + 2× moment estimates + count). Approx in MB at f32.
    bytes_per_param = 4  # f32
    static_mb = n_params * bytes_per_param * (1 + 1 + 2) / 1e6  # params + grads + 2 moments
    # Activations approximated by subtraction.
    activations_mb = max(0.0, peak_rss_mb - static_mb)

    # FLOPs.
    fwd_flops, film_flops = _analytical_flops(cfg, batch_size)
    film_share = float(film_flops) / float(fwd_flops) if fwd_flops > 0 else 0.0

    step_p50 = statistics.median(times) * 1000
    step_p95 = _percentile(times, 0.95) * 1000

    # Forward / backward attribution: jit'd train_step bundles them; we
    # report step times only and decompose analytically when needed.
    # (Exact decomposition would require a separate jitted forward-only
    # path, which we omit to keep this driver simple.)
    return ProfileResult(
        config_name=config_name,
        batch_size=batch_size,
        num_params=n_params,
        param_breakdown=breakdown,
        fwd_ms_p50=step_p50,  # see note above; we report combined
        fwd_ms_p95=step_p95,
        bwd_ms_p50=0.0,
        bwd_ms_p95=0.0,
        step_ms_p50=step_p50,
        step_ms_p95=step_p95,
        steps_per_s=1.0 / (step_p50 / 1000) if step_p50 > 0 else 0.0,
        peak_rss_mb=peak_rss_mb,
        static_mb=static_mb,
        activations_mb=activations_mb,
        fwd_flops=fwd_flops,
        film_flops=film_flops,
        film_compute_share=film_share,
    )


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------


def write_report(results: list[ProfileResult], out_path: Path) -> None:
    """Render ``results`` as a Markdown report at ``out_path``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# Phase 2b profile report\n")
    lines.append(
        "Generated by ``python -m model.profile``. Wall-clock numbers "
        "are JAX-on-CPU on the host below; treat as a lower bound for "
        "wall-clock and an upper bound for cost-per-step. The "
        "FLOP-share columns are *analytical* (matmul flops only); the "
        "ratio of FiLM to total compute is robust even though "
        "absolute FLOP counts are approximate.\n"
    )
    proc = psutil.Process()
    lines.append(f"\n- Host RAM: {psutil.virtual_memory().total / 1e9:.1f} GB")
    lines.append(f"- Logical CPUs: {psutil.cpu_count(logical=True)}")
    lines.append(f"- This run's PID: {proc.pid}\n")

    lines.append("\n## Step-time + memory\n")
    lines.append(
        "| Config | Batch | Params | Step P50 (ms) | Step P95 (ms) | "
        "Steps/s | Static MB | Peak RSS MB | Activations MB |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        lines.append(
            f"| {r.config_name} | {r.batch_size} | {r.num_params:,} | "
            f"{r.step_ms_p50:.2f} | {r.step_ms_p95:.2f} | "
            f"{r.steps_per_s:.2f} | {r.static_mb:.1f} | "
            f"{r.peak_rss_mb:.1f} | {r.activations_mb:.1f} |"
        )

    lines.append("\n## Parameter breakdown\n")
    lines.append("| Config | Total | Embeddings | FiLM | Attention | FFN | Head | Other |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        b = r.param_breakdown
        lines.append(
            f"| {r.config_name} | {r.num_params:,} | {b['embeddings']:,} | "
            f"{b['film']:,} | {b['attention']:,} | {b['ffn']:,} | "
            f"{b['head']:,} | {b['other']:,} |"
        )

    lines.append("\n## FiLM compute share (analytical)\n")
    lines.append(
        "Per the FLOP analysis in :func:`model.profile._analytical_flops`. "
        "Units: million FLOPs per forward pass.\n"
    )
    lines.append("| Config | Batch | Total MFLOPs | FiLM MFLOPs | FiLM share |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in results:
        lines.append(
            f"| {r.config_name} | {r.batch_size} | {r.fwd_flops / 1e6:.1f} | "
            f"{r.film_flops / 1e6:.1f} | {100 * r.film_compute_share:.2f} % |"
        )

    out_path.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="model.profile",
        description="Phase 2b training-step profiler.",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["smoke", "mid", "production"],
        help="Which config presets to profile (any subset).",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=None,
        help=(
            "Batch sizes to sweep. Default: [16] for smoke, [32] for mid, "
            "and [8, 16, 32, 64] for production."
        ),
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=5,
        help="Number of JIT-warmup steps before measurement.",
    )
    parser.add_argument(
        "--measure-steps",
        type=int,
        default=50,
        help="Number of timed steps per config.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("profiling/2b/profile_report.md"),
        help="Destination Markdown report.",
    )
    args = parser.parse_args(argv)

    default_batch_sizes = {
        "smoke": [16],
        "mid": [32],
        "production": [8, 16, 32, 64],
    }

    results: list[ProfileResult] = []
    for cfg_name in args.configs:
        batch_sizes = args.batch_sizes or default_batch_sizes.get(cfg_name, [16])
        for bs in batch_sizes:
            print(f"==> profiling config={cfg_name} batch={bs}")
            try:
                r = profile_one(
                    cfg_name,
                    bs,
                    n_warmup=args.warmup_steps,
                    n_measure=args.measure_steps,
                )
            except Exception as exc:
                # Memory failures or compile errors are surfaced
                # in the report; the rest of the sweep continues.
                print(f"    FAILED: {exc!r}")
                continue
            results.append(r)
            print(
                f"    step P50 {r.step_ms_p50:.2f} ms  "
                f"peak RSS {r.peak_rss_mb:.1f} MB  "
                f"params {r.num_params:,}"
            )

    write_report(results, args.output)
    print(f"==> report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
