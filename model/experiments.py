"""Phase 4 experiment drivers built on top of :mod:`model.sample`.

Three drivers; one harness:

* :func:`run_sweep` — generic ``(target × guidance)`` sweep with
  optional sample persistence and optional diversity metrics.
  Used by Experiment A (regime flip) and Experiment C (Pareto frontier).
* :func:`run_family_attribution` — apply a trained
  :class:`model.family_classifier.ClassifierBundle` to samples saved
  by a previous ``run_sweep`` call. Used by Experiment B.

This module *extends* the Phase 3 measurement infrastructure
(:mod:`model.evaluate`); ``model/sample.py`` and ``model/evaluate.py``
themselves are frozen for Phase 4 (§6 acceptance criterion 13). The
sweep harness here re-implements the per-cell loop because the Phase 3
``evaluate_target_tracking`` does not persist samples or compute the
extra diversity metrics needed for Experiment C.

CLI:

    python -m model.experiments sweep \\
        --checkpoint artifacts/.../checkpoints/52000 \\
        --targets 4,6,8,9,10,11,12,14,16,20 \\
        --guidance-weights 0,1,2,4 \\
        --num-samples 32 \\
        --output experiments/phase4_regime_flip \\
        --save-samples --seed 0

    python -m model.experiments family-attribution \\
        --samples-dir experiments/phase4_regime_flip/samples \\
        --classifier experiments/phase4_family_attribution/classifier.pkl \\
        --output experiments/phase4_family_attribution

Output JSON shape extends the Phase 3 schema with optional
``pairwise_hamming_mean`` / ``feature_covariance_trace`` fields per cell
when ``extra_metrics=True``.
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
from model.diversity import (
    feature_covariance_trace,
    pairwise_hamming_mean,
)
from model.family_classifier import (
    ClassifierBundle,
    extract_features_batch,
    family_distribution,
)
from model.sample import SAMPLING_INTERNAL_BATCH, sample_batch
from model.train import init_state

EXPERIMENT_SCHEMA_VERSION: str = "phase4.1"


# ---------------------------------------------------------------------------
# Result data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CellResult:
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
    pairwise_hamming_mean: float | None
    feature_covariance_trace: float | None
    wall_clock_s: float
    samples_npz: str | None  # relative path to saved samples, or None


@dataclass(frozen=True)
class ExperimentResult:
    schema_version: str
    experiment_name: str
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
    extra_metrics: bool
    save_samples: bool
    results: list[CellResult]


# ---------------------------------------------------------------------------
# Helpers (mirror Phase 3 leak guards in evaluate.py)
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
    """Generic descriptor — no node, no release, to avoid leaking
    hostnames into committed artifacts."""
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


def _now_iso() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _density_per_graph(adjacencies: np.ndarray) -> np.ndarray:
    n = adjacencies.shape[-1]
    triu = np.triu(np.ones((n, n), dtype=bool), k=1)
    return adjacencies[:, triu].mean(axis=1).astype(np.float32)


def _aggregate_cell(
    target_lambda2: float,
    guidance_weight: float,
    samples: np.ndarray,
    cell_wall_s: float,
    extra_metrics: bool,
    samples_npz: str | None,
) -> CellResult:
    properties = gv.batch_analyze(samples)
    achieved = np.asarray([float(p["fiedler_value"]) for p in properties], dtype=np.float64)
    connected = np.asarray([bool(p["is_connected"]) for p in properties], dtype=bool)
    densities = _density_per_graph(samples)

    pairwise_h: float | None = None
    feature_cov: float | None = None
    if extra_metrics:
        pairwise_h = pairwise_hamming_mean(samples)
        feats = extract_features_batch(samples)
        feature_cov = feature_covariance_trace(feats)

    return CellResult(
        target_lambda2=float(target_lambda2),
        guidance_weight=float(guidance_weight),
        achieved_lambda2_mean=float(achieved.mean()),
        achieved_lambda2_std=float(achieved.std(ddof=0)),
        achieved_lambda2_p10=float(np.percentile(achieved, 10)),
        achieved_lambda2_p50=float(np.percentile(achieved, 50)),
        achieved_lambda2_p90=float(np.percentile(achieved, 90)),
        target_gap_l1_mean=float(np.mean(np.abs(achieved - target_lambda2))),
        samples_connected_pct=float(100.0 * connected.mean()),
        samples_valid_pct=100.0,  # batch_analyze raised if any failed
        edge_density_mean=float(densities.mean()),
        edge_density_std=float(densities.std(ddof=0)),
        pairwise_hamming_mean=pairwise_h,
        feature_covariance_trace=feature_cov,
        wall_clock_s=float(cell_wall_s),
        samples_npz=samples_npz,
    )


def _build_state(
    checkpoint_path: Path | str, seed: int, config_preset: str
) -> tuple[Any, DenoiserConfig, DiffusionProcess]:
    """Load the trained denoiser into a fresh TrainState. Same path as
    :func:`model.evaluate.evaluate_target_tracking` uses."""
    if config_preset == "smoke":
        cfg = DenoiserConfig()
    elif config_preset == "mid":
        cfg = DenoiserConfig(d_model=192, num_layers=6, n_heads=6, d_ff=384)
    elif config_preset == "production":
        cfg = DenoiserConfig(d_model=256, num_layers=8, n_heads=8, d_ff=512)
    else:
        raise ValueError(f"unknown config preset: {config_preset!r}")
    diff_cfg = DiffusionConfig()
    train_cfg = TrainConfig(seed=seed)

    init_state_obj, _ = init_state(jax.random.key(seed), cfg, train_cfg)
    abstract = {
        "params": init_state_obj.params,
        "opt_state": init_state_obj.opt_state,
        "step": jnp.int32(0),
        "train_key": jax.random.key_data(jax.random.key(seed)),
    }
    restored = load_state_from_step_dir(checkpoint_path, abstract_state=abstract)
    state = init_state_obj.replace(params=restored["params"], opt_state=restored["opt_state"])
    diffusion = DiffusionProcess(diff_cfg, cfg)
    return state, cfg, diffusion, int(restored["step"])


# ---------------------------------------------------------------------------
# Sweep driver (Experiments A and C)
# ---------------------------------------------------------------------------


def run_sweep(
    checkpoint_path: Path | str,
    target_lambda2_values: Sequence[float],
    guidance_weights: Sequence[float],
    num_samples_per_point: int,
    output_dir: Path | str,
    *,
    seed: int = 0,
    config_preset: str = "production",
    experiment_name: str = "sweep",
    save_samples: bool = False,
    extra_metrics: bool = False,
) -> ExperimentResult:
    """Drive a ``(target × w)`` sampling sweep and aggregate per cell.

    Args:
        checkpoint_path: Path to an Orbax step directory.
        target_lambda2_values: λ₂* values to sweep.
        guidance_weights: CFG weights to sweep.
        num_samples_per_point: Samples per ``(target, w)`` cell.
        output_dir: Directory for ``results.json`` (and ``samples/``
            if ``save_samples=True``).
        seed: Master PRNG seed; deterministic per-cell sub-keys.
        config_preset: Architectural preset matching the checkpoint.
        experiment_name: Descriptive label, recorded in the JSON.
        save_samples: If True, persist each cell's samples as
            ``samples/cell_<NNN>.npz`` under ``output_dir`` (gitignored).
            Required for downstream :func:`run_family_attribution`.
        extra_metrics: If True, compute pairwise Hamming and feature
            covariance trace per cell (Experiment C).

    Returns:
        :class:`ExperimentResult` (also written to
        ``output_dir/results.json``).

    Raises:
        RuntimeError: any cell falls below 100 % sample validity.
    """
    started_at_iso = _now_iso()
    t_total = time.time()

    state, cfg, diffusion, ckpt_step = _build_state(
        checkpoint_path, seed=seed, config_preset=config_preset
    )

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_samples:
        (output_dir / "samples").mkdir(parents=True, exist_ok=True)

    cells = [(t, w) for t in target_lambda2_values for w in guidance_weights]
    cell_keys = jax.random.split(jax.random.key(seed), len(cells))

    cell_results: list[CellResult] = []
    for cell_idx, ((target, w), key) in enumerate(zip(cells, cell_keys, strict=True)):
        t_cell = time.time()
        samples = sample_batch(
            state=state,
            config=cfg,
            diffusion=diffusion,
            target_lambda2=float(target),
            guidance_weight=float(w),
            num_samples=int(num_samples_per_point),
            rng_key=key,
        )
        cell_wall = time.time() - t_cell

        samples_rel: str | None = None
        if save_samples:
            cell_filename = f"cell_{cell_idx:04d}.npz"
            np.savez_compressed(
                output_dir / "samples" / cell_filename,
                samples=samples,
                target_lambda2=np.float32(target),
                guidance_weight=np.float32(w),
            )
            samples_rel = f"samples/{cell_filename}"

        result = _aggregate_cell(
            target_lambda2=float(target),
            guidance_weight=float(w),
            samples=samples,
            cell_wall_s=cell_wall,
            extra_metrics=extra_metrics,
            samples_npz=samples_rel,
        )
        if result.samples_valid_pct < 100.0:
            raise RuntimeError(
                f"cell {cell_idx} (target={target}, w={w}) produced invalid "
                f"graphs ({result.samples_valid_pct}% valid); aborting"
            )
        cell_results.append(result)
        msg = (
            f"[{experiment_name}] cell {cell_idx + 1}/{len(cells)} "
            f"target={target:5.2f} w={w:4.2f}  "
            f"achieved λ₂ mean={result.achieved_lambda2_mean:6.3f} "
            f"std={result.achieved_lambda2_std:5.3f}  "
            f"gap={result.target_gap_l1_mean:6.3f}  "
            f"density={result.edge_density_mean:5.3f}  "
            f"connected={result.samples_connected_pct:5.1f}%"
        )
        if extra_metrics:
            msg += (
                f"  H={result.pairwise_hamming_mean:.3f}"
                f"  fcov={result.feature_covariance_trace:.3f}"
            )
        msg += f"  ({cell_wall:.0f}s)"
        print(msg, flush=True)

    finished_at_iso = _now_iso()
    wall_clock_s = time.time() - t_total

    exp_result = ExperimentResult(
        schema_version=EXPERIMENT_SCHEMA_VERSION,
        experiment_name=experiment_name,
        checkpoint=str(checkpoint_path),
        checkpoint_step=ckpt_step,
        git_sha=_git_sha(),
        host=_host_fingerprint(),
        started_at_iso=started_at_iso,
        finished_at_iso=finished_at_iso,
        wall_clock_s=wall_clock_s,
        config={
            "n": cfg.n,
            "num_edge_classes": cfg.num_edge_classes,
            "num_diffusion_steps": diffusion.num_steps,
            "preset": config_preset,
            "internal_batch": SAMPLING_INTERNAL_BATCH,
            "seed": seed,
        },
        targets=[float(x) for x in target_lambda2_values],
        guidance_weights=[float(x) for x in guidance_weights],
        num_samples_per_point=int(num_samples_per_point),
        extra_metrics=extra_metrics,
        save_samples=save_samples,
        results=cell_results,
    )

    json_path = output_dir / "results.json"
    json_path.write_text(json.dumps(asdict(exp_result), indent=2, sort_keys=True))
    print(f"[{experiment_name}] wrote {json_path}", flush=True)
    return exp_result


# ---------------------------------------------------------------------------
# Family attribution driver (Experiment B)
# ---------------------------------------------------------------------------


def run_family_attribution(
    samples_dir: Path | str,
    classifier_path: Path | str,
    output_dir: Path | str,
) -> dict[str, Any]:
    """Apply a trained classifier to per-cell sample npz files.

    Args:
        samples_dir: Directory of ``cell_<NNNN>.npz`` files produced by
            :func:`run_sweep` with ``save_samples=True``.
        classifier_path: Path to a pickled
            :class:`model.family_classifier.ClassifierBundle`.
        output_dir: Where to write ``family_distribution.json``.

    Returns:
        The per-cell distribution dict (also written to JSON).
    """
    # Record paths *as given* (not .resolve()d) to avoid leaking
    # developer-host absolute filesystem locations into committed
    # JSON outputs. ``.resolve()`` is still used for the actual
    # filesystem walk below.
    samples_dir_for_json = str(samples_dir)
    classifier_path_for_json = str(classifier_path)
    samples_dir = Path(samples_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = ClassifierBundle.load(classifier_path)

    cell_files = sorted(samples_dir.glob("cell_*.npz"))
    if not cell_files:
        raise FileNotFoundError(f"no cell_*.npz files in {samples_dir}")

    per_cell: list[dict[str, Any]] = []
    for cell_path in cell_files:
        npz = np.load(cell_path)
        samples = npz["samples"]
        features = extract_features_batch(samples)
        probs, labels = bundle.score(features)
        dist = family_distribution(labels)
        per_cell.append(
            {
                "cell_file": cell_path.name,
                "target_lambda2": float(npz["target_lambda2"]),
                "guidance_weight": float(npz["guidance_weight"]),
                "n_samples": int(samples.shape[0]),
                "distribution": dist,
                "mean_top_prob": float(probs.max(axis=-1).mean()),
            }
        )

    payload = {
        "schema_version": "phase4.1",
        "samples_dir": samples_dir_for_json,
        "classifier_path": classifier_path_for_json,
        "classifier_cv_accuracy_mean": bundle.cv_accuracy_mean,
        "classifier_cv_accuracy_std": bundle.cv_accuracy_std,
        "started_at_iso": _now_iso(),
        "n_cells": len(per_cell),
        "per_cell": per_cell,
    }
    out_path = output_dir / "family_distribution.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"[family-attribution] wrote {out_path}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_floats(s: str) -> list[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _add_sweep_subparser(sp: argparse._SubParsersAction) -> None:
    p = sp.add_parser("sweep", help="Run a (target × w) sampling sweep.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--targets", type=_parse_floats, required=True)
    p.add_argument("--guidance-weights", type=_parse_floats, required=True)
    p.add_argument("--num-samples", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--experiment-name", type=str, default="sweep")
    p.add_argument(
        "--config-preset",
        type=str,
        default="production",
        choices=["smoke", "mid", "production"],
    )
    p.add_argument("--save-samples", action="store_true")
    p.add_argument("--extra-metrics", action="store_true")


def _add_train_classifier_subparser(sp: argparse._SubParsersAction) -> None:
    p = sp.add_parser(
        "train-classifier",
        help="Train the family classifier on the corpus and write classifier.pkl.",
    )
    p.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/corpus_v1.arrow"),
        help="Path to the corpus Arrow archive (default data/corpus_v1.arrow).",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-folds", type=int, default=10)
    p.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap on rows used for training (for development).",
    )


def run_train_classifier(
    corpus_path: Path | str,
    output_dir: Path | str,
    *,
    seed: int = 0,
    n_folds: int = 10,
    max_rows: int | None = None,
) -> ClassifierBundle:
    """Train the family classifier on the corpus.

    Walks the corpus archive, decodes each adjacency, extracts the 6-d
    feature vector via :func:`model.family_classifier.extract_features`,
    then trains via :func:`model.family_classifier.train_classifier`.

    Writes ``classifier.pkl`` and ``classifier_report.md`` to
    ``output_dir``.

    Args:
        corpus_path: Path to ``data/corpus_v1.arrow``.
        output_dir: Where to write outputs.
        seed: PRNG seed for k-fold split + Adam init.
        n_folds: Cross-validation folds.
        max_rows: Optional cap on rows (development only; production runs
            use the full 100K corpus).

    Returns:
        :class:`model.family_classifier.ClassifierBundle`.
    """
    from data.io import read_arrow
    from model.family_classifier import (
        FAMILY_NAMES,
        N_FAMILIES,
        N_FEATURES,
        extract_features,
        train_classifier,
    )

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[train-classifier] reading corpus from {corpus_path}", flush=True)
    table = read_arrow(corpus_path)
    families_col = table.column("family")
    adj_col = table.column("adjacency")
    n = int(table.column("n")[0].as_py())
    n_rows = len(table)
    if max_rows is not None:
        n_rows = min(n_rows, int(max_rows))
        table = table.slice(0, n_rows)
    print(f"[train-classifier] extracting features for {n_rows} rows", flush=True)

    feats = np.empty((n_rows, N_FEATURES), dtype=np.float32)
    labels: list[str] = []
    t0 = time.time()
    for i in range(n_rows):
        adj = np.frombuffer(adj_col[i].as_py(), dtype=np.uint8).reshape(n, n)
        feats[i] = extract_features(adj)
        labels.append(str(families_col[i].as_py()))
        if (i + 1) % 5000 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (n_rows - (i + 1)) / rate
            print(
                f"[train-classifier]   {i + 1}/{n_rows} rows ({rate:.0f}/s, ETA {eta:.0f}s)",
                flush=True,
            )
    extract_wall = time.time() - t0
    print(f"[train-classifier] feature extraction wall: {extract_wall:.1f}s", flush=True)

    # Sanity: the corpus's family values must match the classifier's
    # FAMILY_NAMES set (order may differ; only set membership matters).
    corpus_families = set(labels)
    classifier_families = set(FAMILY_NAMES)
    if corpus_families != classifier_families:
        raise ValueError(
            f"corpus family set {sorted(corpus_families)} does not match "
            f"classifier FAMILY_NAMES {sorted(classifier_families)}"
        )

    print(f"[train-classifier] training k={n_folds}-fold CV", flush=True)
    t1 = time.time()
    bundle = train_classifier(feats, labels, n_folds=n_folds, seed=seed)
    train_wall = time.time() - t1
    print(
        f"[train-classifier] CV accuracy: "
        f"{bundle.cv_accuracy_mean:.4f} ± {bundle.cv_accuracy_std:.4f} "
        f"(train wall {train_wall:.1f}s)",
        flush=True,
    )

    pkl_path = output_dir / "classifier.pkl"
    bundle.save(pkl_path)

    # Per-family CV breakdown (one-vs-rest accuracy on the full data,
    # for the report).
    feature_mean, feature_std = bundle.feature_mean, bundle.feature_std
    x_std = (feats - feature_mean) / feature_std
    logits = x_std @ bundle.coef.T + bundle.intercept
    pred_idx = logits.argmax(axis=-1)
    label_to_idx = {name: i for i, name in enumerate(FAMILY_NAMES)}
    y_idx = np.asarray([label_to_idx[lab] for lab in labels], dtype=np.int64)
    per_family: dict[str, float] = {}
    for cls_idx, name in enumerate(FAMILY_NAMES):
        mask = y_idx == cls_idx
        if mask.sum() == 0:
            per_family[name] = 0.0
        else:
            per_family[name] = float((pred_idx[mask] == cls_idx).mean())
    confusion = np.zeros((N_FAMILIES, N_FAMILIES), dtype=np.int64)
    for true_i, pred_i in zip(y_idx, pred_idx, strict=True):
        confusion[true_i, pred_i] += 1

    report = output_dir / "classifier_report.md"
    lines: list[str] = [
        "# Family classifier — CV report (Phase 4 Experiment B)",
        "",
        f"- Corpus: `{corpus_path}`",
        f"- Rows used: {n_rows}",
        f"- Features: {bundle.feature_names}",
        "- Classifier: multinomial logistic regression (pure JAX + optax)",
        f"- Folds: {n_folds}",
        f"- Seed: {seed}",
        f"- Feature extraction wall: {extract_wall:.1f}s",
        f"- Training wall: {train_wall:.1f}s",
        "",
        "## Cross-validation accuracy",
        "",
        f"**Mean: {bundle.cv_accuracy_mean:.4f} ± {bundle.cv_accuracy_std:.4f}**",
        "",
        "## Per-family one-vs-rest accuracy (refit-on-full)",
        "",
        "| family | accuracy |",
        "|---|---:|",
    ]
    for name, acc in per_family.items():
        lines.append(f"| {name} | {acc:.4f} |")
    lines.extend(
        [
            "",
            "## Confusion matrix (rows = true, columns = predicted)",
            "",
            "| true \\\\ pred | " + " | ".join(FAMILY_NAMES) + " |",
            "|---" + "|---:" * N_FAMILIES + "|",
        ]
    )
    for i, name in enumerate(FAMILY_NAMES):
        row = [f"| **{name}** "]
        for j in range(N_FAMILIES):
            row.append(f"| {confusion[i, j]} ")
        lines.append("".join(row) + "|")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "The classifier is a deliberately *simple* baseline: 6 hand-",
            "designed features + multinomial logistic regression. Phase 4 §6.2",
            "of the technical note treats it as a sanity check on the Phase 3",
            "mechanistic conjecture (high-λ₂ generation produces ER-like",
            "graphs), not as a black-box benchmark.",
            "",
            "If the CV accuracy were below 70 %, the right response would be",
            "to (a) honestly report the limitation, (b) propose richer",
            "features (spectral moments, motif counts), or (c) reframe the",
            "technical-note section as a measurement of family separability.",
        ]
    )
    report.write_text("\n".join(lines) + "\n")
    print(f"[train-classifier] wrote {pkl_path} and {report}", flush=True)
    return bundle


def _add_family_subparser(sp: argparse._SubParsersAction) -> None:
    p = sp.add_parser("family-attribution", help="Apply classifier to saved samples.")
    p.add_argument("--samples-dir", type=Path, required=True)
    p.add_argument("--classifier", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="model.experiments",
        description="Phase 4 experiment drivers (sweep + family attribution).",
    )
    sp = parser.add_subparsers(dest="command", required=True)
    _add_sweep_subparser(sp)
    _add_train_classifier_subparser(sp)
    _add_family_subparser(sp)
    args = parser.parse_args(argv)

    if args.command == "sweep":
        run_sweep(
            checkpoint_path=args.checkpoint,
            target_lambda2_values=args.targets,
            guidance_weights=args.guidance_weights,
            num_samples_per_point=args.num_samples,
            output_dir=args.output,
            seed=args.seed,
            config_preset=args.config_preset,
            experiment_name=args.experiment_name,
            save_samples=args.save_samples,
            extra_metrics=args.extra_metrics,
        )
    elif args.command == "train-classifier":
        run_train_classifier(
            corpus_path=args.corpus,
            output_dir=args.output,
            seed=args.seed,
            n_folds=args.n_folds,
            max_rows=args.max_rows,
        )
    elif args.command == "family-attribution":
        run_family_attribution(
            samples_dir=args.samples_dir,
            classifier_path=args.classifier,
            output_dir=args.output,
        )
    else:  # pragma: no cover — argparse rejects
        raise SystemExit(2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
