"""Training loop + training CLI for the Phase 2 denoiser.

Phase 2a shipped a smoke driver (1K graphs, 5 epochs, batch 16,
≤ 5 min, ≥ 30 % loss drop). Phase 2b extends the same loop with:

* Orbax checkpointing (save every ``checkpoint_every`` steps + on
  exit, retain last ``keep_last`` + best-by-loss).
* Structured JSON-Lines + TensorBoard logging.
* Per-step finiteness assert (NaN / Inf in the loss aborts the run).
* Marginal-predictor baseline printed at start (sanity floor).
* Resume from any saved checkpoint via ``--resume``.

CLI:

    # smoke (Phase 2a default)
    python -m model.train --corpus data/corpus_v1.arrow --size 1000 \\
                          --epochs 5 --batch-size 16

    # full 10K (Phase 2b capstone)
    python -m model.train --corpus data/corpus_v1.arrow --size 10000 \\
                          --epochs 20 --batch-size 32 \\
                          --output runs/2b_10k_$(date +%Y%m%d_%H%M%S)

    # resume
    python -m model.train --resume checkpoints/<run_id>/<step>

The training step is a pure ``jax.jit`` function; the data loader is
a thin wrapper over ``data.io.read_arrow`` that returns numpy
batches. Stratified sampling is via ``read_arrow_stratified_balanced``
when the loader is asked for it.

CFG-guided sampling is Phase 3, not in this module.
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import time
import traceback
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

from data.io import read_arrow, read_arrow_stratified_balanced
from model.checkpoint import CheckpointStore
from model.config import DenoiserConfig, DiffusionConfig, TrainConfig
from model.diffusion import DiffusionProcess
from model.gnn import Denoiser
from model.heartbeat import Heartbeat
from model.logging import JsonlLogger, TensorBoardLogger, compute_marginal_baseline
from model.progress import TrainingProgress

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _bytes_to_adjacency(adj_bytes: bytes, n: int) -> np.ndarray:
    """Decode a 900-byte fixed-binary cell into an ``(n, n)`` uint8 adjacency.

    The corpus stores adjacency as ``fixed_size_binary[n*n]`` (`docs/DESIGN.md` §Corpus design).
    """
    return np.frombuffer(adj_bytes, dtype=np.uint8).reshape(n, n)


def load_smoke_corpus(
    path: Path | str,
    size: int,
    seed: int = 0,
    *,
    stratified: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[int, int] | None]:
    """Load ``size`` rows from the corpus into numpy arrays.

    Args:
        path: Arrow archive path.
        size: Number of rows to take.
        seed: numpy seed for the row sample.
        stratified: If True, sample equally across the 10
            ``lambda2_bucket`` values (with replacement on rare
            buckets per `docs/DESIGN.md` §Training protocol sampling). If False
            (default, Phase 2a), uniform sampling without
            replacement.

    Returns:
        adjacencies: ``(size, n, n)`` uint8.
        lambdas: ``(size,)`` f32 — the corpus's Fiedler values.
        bucket_counts: dict mapping ``lambda2_bucket`` to number of
            rows drawn from it; ``None`` when ``stratified=False``.
    """
    rng = np.random.default_rng(seed)
    if stratified:
        sub, bucket_counts = read_arrow_stratified_balanced(path, total_rows=size, rng=rng)
    else:
        table = read_arrow(path)
        if size > len(table):
            raise ValueError(f"requested {size} rows but corpus has {len(table)}")
        indices = rng.choice(len(table), size=size, replace=False)
        indices.sort()  # arrow's take is more efficient on sorted indices
        sub = table.take(indices)
        bucket_counts = None

    n = int(sub.column("n")[0].as_py())
    adj_col = sub.column("adjacency")
    adjacencies = np.empty((size, n, n), dtype=np.uint8)
    for i in range(size):
        adjacencies[i] = _bytes_to_adjacency(adj_col[i].as_py(), n)

    lambdas = np.asarray(
        sub.column("fiedler_value").to_numpy(zero_copy_only=False),
        dtype=np.float32,
    )
    return adjacencies, lambdas, bucket_counts


def iter_batches(
    adjacencies: np.ndarray,
    lambdas: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield random shuffled batches; drops the last partial batch."""
    n_rows = adjacencies.shape[0]
    perm = rng.permutation(n_rows)
    n_batches = n_rows // batch_size
    for b in range(n_batches):
        idx = perm[b * batch_size : (b + 1) * batch_size]
        yield adjacencies[idx], lambdas[idx]


# ---------------------------------------------------------------------------
# Loss + train step
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainArtifacts:
    """Bundle of the static-but-non-pytree training artifacts."""

    model: Denoiser
    process: DiffusionProcess


def make_train_step(artifacts: TrainArtifacts):
    """Build the jitted training step closure.

    The closure captures the model and the diffusion process (both
    static); it takes ``(state, batch, rng_key)`` as the only dynamic
    arguments and returns ``(state, loss, aux)`` where ``aux`` is a
    dict of scalar metrics (grad_norm, p_uncond_realized,
    lambda_target_mean) for logging.
    """
    model = artifacts.model
    process = artifacts.process
    n = model.cfg.n
    sentinel = jnp.float32(model.cfg.lambda2_uncond_sentinel)

    def loss_fn(params, dropout_key, t, lambda_star, e_in, z0):
        logits = model.apply(
            params,
            e_in,
            t,
            lambda_star,
            deterministic=False,
            rngs={"dropout": dropout_key},
        )
        return process.edge_cross_entropy(logits, z0, n)

    @jax.jit
    def train_step(state: TrainState, batch: dict, rng_key: jax.Array):
        z0 = batch["z0"]  # (B, n, n) int32 in [0, C)
        lambda_star = batch["lambda_star"]  # (B,) f32

        k_t, k_noise, k_cfg, k_drop = jax.random.split(rng_key, 4)

        t = process.sample_t(k_t, batch_size=z0.shape[0])
        e_in = process.add_noise(z0, t, k_noise)
        ls_masked = process.cfg_mask_lambda(lambda_star, k_cfg)

        loss, grads = jax.value_and_grad(loss_fn)(state.params, k_drop, t, ls_masked, e_in, z0)
        # Pre-clip global grad norm — useful for the log even
        # though the optimiser also reports it post-clip.
        grad_norm = optax.global_norm(grads)
        state = state.apply_gradients(grads=grads)

        # Aux metrics: used for logging, never feed back into training.
        is_sentinel = ls_masked == sentinel
        p_uncond_realized = jnp.mean(is_sentinel.astype(jnp.float32))
        # Mask the sentinel out of the lambda mean so it does not
        # bias the displayed target distribution downwards.
        valid_count = jnp.sum((~is_sentinel).astype(jnp.float32))
        lambda_target_mean = jnp.where(
            valid_count > 0,
            jnp.sum(jnp.where(is_sentinel, 0.0, ls_masked)) / jnp.maximum(valid_count, 1.0),
            0.0,
        )

        aux = {
            "grad_norm": grad_norm,
            "p_uncond_realized": p_uncond_realized,
            "lambda_target_mean": lambda_target_mean,
        }
        return state, loss, aux

    return train_step


def init_state(
    rng_key: jax.Array,
    cfg: DenoiserConfig,
    train_cfg: TrainConfig,
) -> tuple[TrainState, Denoiser]:
    """Initialise the model parameters and the optimiser state.

    Returns:
        state: Flax TrainState carrying params + optimiser state.
        model: The Denoiser instance (kept for re-use in eval).
    """
    model = Denoiser(cfg=cfg)
    dummy_e = jnp.zeros((1, cfg.n, cfg.n), dtype=jnp.int32)
    dummy_t = jnp.zeros((1,), dtype=jnp.int32)
    dummy_l = jnp.zeros((1,), dtype=jnp.float32)
    params = model.init(rng_key, dummy_e, dummy_t, dummy_l)

    optimizer = optax.chain(
        optax.clip_by_global_norm(train_cfg.grad_clip),
        optax.adamw(train_cfg.learning_rate, weight_decay=train_cfg.weight_decay),
    )
    state = TrainState.create(apply_fn=model.apply, params=params, tx=optimizer)
    return state, model


# ---------------------------------------------------------------------------
# Smoke training driver
# ---------------------------------------------------------------------------


def _git_sha() -> str:
    """Best-effort git SHA for run-metadata sidecars; empty on failure."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=2
        )
        return out.decode("ascii").strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return ""


def _host_fingerprint() -> dict[str, Any]:
    """Lightweight host descriptor for run metadata."""
    return {
        "node": platform.node(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "pid": os.getpid(),
    }


def _config_dump(
    cfg: DenoiserConfig, diff_cfg: DiffusionConfig, train_cfg: TrainConfig
) -> dict[str, Any]:
    """Dump the three configs as a JSON-friendly dict."""
    out: dict[str, Any] = {}
    for prefix, c in (("denoiser", cfg), ("diffusion", diff_cfg), ("train", train_cfg)):
        for k, v in vars(c).items():
            out[f"{prefix}.{k}"] = v
    return out


def _serialise_np_rng_state(rng: np.random.Generator) -> dict[str, Any]:
    """Capture a ``numpy.random.Generator`` state as a JSON-friendly dict.

    The default PCG64 bit-generator state has a nested ``state`` dict
    plus ``has_uint32`` / ``uinteger`` fields. JSON round-trips ints
    cleanly; tuples become lists. The restore helper inverts.
    """
    raw = rng.bit_generator.state
    return {
        "bit_generator": raw["bit_generator"],
        "state": dict(raw["state"]),
        "has_uint32": int(raw["has_uint32"]),
        "uinteger": int(raw["uinteger"]),
    }


def _restore_np_rng_state(payload: dict[str, Any]) -> dict[str, Any]:
    """Inverse of :func:`_serialise_np_rng_state` — JSON dict → bit-generator state."""
    return {
        "bit_generator": payload["bit_generator"],
        "state": dict(payload["state"]),
        "has_uint32": int(payload["has_uint32"]),
        "uinteger": int(payload["uinteger"]),
    }


def _sample_rss_mb() -> float:
    """Process resident set size in MB, or NaN if psutil is unavailable.

    psutil is in the [model] extra so it should always be present
    when this module is importable; the guard exists so a degraded
    environment surfaces a clean NaN rather than ImportError.
    """
    try:
        import psutil

        return float(psutil.Process().memory_info().rss) / 1e6
    except ImportError:  # pragma: no cover -- guarded by the [model] extra
        return float("nan")


def run_smoke_training(
    corpus_path: Path | str,
    size: int = 1000,
    cfg: DenoiserConfig | None = None,
    diff_cfg: DiffusionConfig | None = None,
    train_cfg: TrainConfig | None = None,
    *,
    log_dir: Path | str | None = None,
    resume_from: Path | str | None = None,
    stratified: bool = False,
) -> dict:
    """Run a training pass and return summary stats.

    Phase 2a's smoke contract is preserved (1K graphs, 5 epochs,
    batch 16, ≤ 5 min, ≥ 30 % loss drop). Phase 2b adds optional
    structured logging (``log_dir``) and Orbax resume
    (``resume_from``).

    Args:
        corpus_path: Path to ``data/corpus_v1.arrow``.
        size: Number of rows to use.
        cfg, diff_cfg, train_cfg: Optional overrides; defaults to the
            Phase 2a smoke config.
        log_dir: If set, structured JSON-Lines + TensorBoard logs are
            written here. Orbax checkpoints land at
            ``<log_dir>/checkpoints/`` with retention per
            ``train_cfg.keep_last`` and ``train_cfg.checkpoint_every``.
            ``None`` (default) preserves the Phase 2a smoke behaviour
            (stdout only, no on-disk artifacts).
        resume_from: If set, path to a checkpoint *step directory*
            (e.g. ``checkpoints/<run_id>/100``) to restore params,
            optimiser state, step counter, and the master PRNG key
            before continuing the loop. The same ``cfg`` / ``diff_cfg``
            / ``train_cfg`` must be passed as the original run.

    Returns:
        Dict with keys:

        * ``initial_loss``: f32, first training step.
        * ``final_loss``: f32, mean of last 10 steps.
        * ``losses``: list[float] of all per-step losses.
        * ``num_params``: int, total trainable parameters.
        * ``wall_clock_s``: f32, total training wall time.
        * ``num_steps``: int, total optimisation steps.
        * ``marginal_baseline``: f32, the corpus's constant-predictor
          cross-entropy floor (the trained model must beat this).
        * ``log_dir``: str | None, where structured logs landed.
    """
    cfg = cfg or DenoiserConfig()
    diff_cfg = diff_cfg or DiffusionConfig()
    train_cfg = train_cfg or TrainConfig()

    print(
        f"==> loading {size} rows from {corpus_path} ({'stratified' if stratified else 'uniform'})"
    )
    adjacencies, lambdas, bucket_counts = load_smoke_corpus(
        corpus_path, size=size, seed=train_cfg.seed, stratified=stratified
    )
    if bucket_counts is not None:
        print(f"==> realised per-bucket counts: {bucket_counts}")
    # Convert uint8 adjacency to int32 edge classes (binary edges).
    z0_all = adjacencies.astype(np.int32)

    # Marginal-predictor floor on the *full* corpus (not the smoke
    # subset). Used as an early sanity print and recorded in the
    # summary; the gate test compares the trained loss against it.
    marginal_baseline = compute_marginal_baseline(corpus_path)
    print(f"==> marginal-predictor baseline: {marginal_baseline:.4f} nats")

    print(
        f"==> initialising model (n={cfg.n}, d_model={cfg.d_model}, "
        f"layers={cfg.num_layers}, heads={cfg.n_heads})"
    )
    key = jax.random.key(train_cfg.seed)
    init_key, train_key = jax.random.split(key)
    state, model = init_state(init_key, cfg, train_cfg)

    n_params = sum(int(np.prod(x.shape)) for x in jax.tree.leaves(state.params))
    print(f"==> num_params = {n_params:,}")

    process = DiffusionProcess(diff_cfg, cfg)
    artifacts = TrainArtifacts(model=model, process=process)
    train_step = make_train_step(artifacts)

    # Optional structured logging + checkpointing.
    run_dir: Path | None = Path(log_dir) if log_dir is not None else None
    json_logger: JsonlLogger | None = None
    tb_logger: TensorBoardLogger | None = None
    ckpt_store: CheckpointStore | None = None
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        json_logger = JsonlLogger(run_dir)
        tb_logger = TensorBoardLogger(run_dir)
        ckpt_store = CheckpointStore(
            run_dir / "checkpoints",
            max_to_keep=train_cfg.keep_last,
            keep_best=True,
        )
        run_metadata = {
            "git_sha": _git_sha(),
            "host": _host_fingerprint(),
            "config": _config_dump(cfg, diff_cfg, train_cfg),
            "marginal_baseline": marginal_baseline,
            "num_params": n_params,
            "size": size,
            "stratified": stratified,
            "bucket_counts": bucket_counts,
        }
        (run_dir / "metadata.json").write_text(_json_dumps(run_metadata))
        if bucket_counts is not None:
            (run_dir / "bucket_counts.json").write_text(_json_dumps(bucket_counts))

    # Resume: replace state.params + state.opt_state, restore step
    # counter, the master PRNG key, AND the numpy RNG state used for
    # batch shuffling (the latter via the metadata sidecar — Orbax's
    # PyTree path can't carry the bit-generator's state dict).
    initial_step = 0
    np_rng = np.random.default_rng(train_cfg.seed + 1)
    if resume_from is not None:
        if ckpt_store is None:
            raise ValueError(
                "resume_from requires log_dir (the Orbax store lives under <log_dir>/checkpoints/)"
            )
        resume_path = Path(resume_from)
        # The user passes a step directory; the parent is the store root.
        step_to_load = int(resume_path.name)
        loaded = ckpt_store.load(
            step_to_load,
            abstract_state={
                "params": state.params,
                "opt_state": state.opt_state,
                "step": jnp.int32(0),
                "train_key": jax.random.key_data(train_key),
            },
        )
        state = state.replace(params=loaded["params"], opt_state=loaded["opt_state"])
        initial_step = int(loaded["step"])
        train_key = jax.random.wrap_key_data(loaded["train_key"])
        # Restore numpy RNG state from the metadata sidecar.
        meta = ckpt_store.load_metadata(step_to_load)
        np_rng_state = meta.get("np_rng_state")
        if np_rng_state is not None:
            # bit_generator.state expects nested ints; JSON round-trips
            # tuples as lists, so we may need a small conversion.
            np_rng.bit_generator.state = _restore_np_rng_state(np_rng_state)
        print(f"==> resumed from {resume_from} at step {initial_step}")

    losses: list[float] = []
    t_start = time.time()
    step = initial_step
    last_rss_mb = _sample_rss_mb()

    # Total optimisation steps the run will perform — used by the
    # progress reporter for ETA + the heartbeat for the user-visible
    # progress bar. Epochs × full batches per epoch (last partial
    # dropped by ``iter_batches``), capped at ``max_steps`` if set.
    batches_per_epoch = z0_all.shape[0] // train_cfg.batch_size
    total_steps_planned = batches_per_epoch * train_cfg.num_epochs
    if train_cfg.max_steps is not None:
        total_steps_planned = min(total_steps_planned, int(train_cfg.max_steps))

    progress = TrainingProgress(
        total_steps=max(total_steps_planned, 1),
        total_epochs=train_cfg.num_epochs,
        print_every=train_cfg.progress_print_every,
    )
    progress.start()

    # Heartbeat is opt-in via train_cfg + only when log_dir is set
    # (the file lives in the run dir). Daemon thread; context manager
    # ensures a final write captures completed/failed status.
    heartbeat: Heartbeat | None = None
    if run_dir is not None and train_cfg.heartbeat_enabled:
        heartbeat = Heartbeat(
            run_dir=run_dir,
            run_id=run_dir.name,
            total_steps=max(total_steps_planned, 1),
            total_epochs=train_cfg.num_epochs,
            interval_seconds=train_cfg.heartbeat_interval_seconds,
        )
        heartbeat.start()

    last_checkpoint_path: Path | None = None
    stop_requested = False

    try:
        for epoch in range(train_cfg.num_epochs):
            if stop_requested:
                break
            for adj_batch, lam_batch in iter_batches(z0_all, lambdas, train_cfg.batch_size, np_rng):
                train_key, step_key = jax.random.split(train_key)
                batch = {
                    "z0": jnp.asarray(adj_batch, dtype=jnp.int32),
                    "lambda_star": jnp.asarray(lam_batch, dtype=jnp.float32),
                }
                t_step_start = time.time()
                state, loss, aux = train_step(state, batch, step_key)
                loss_v = float(loss)
                wall_step = time.time() - t_step_start

                # Hard finiteness gate — Phase 2a's NaN-cascade lesson.
                if not np.isfinite(loss_v):
                    if heartbeat is not None:
                        heartbeat.set_status("failed", error=f"non-finite loss at step {step + 1}")
                    raise RuntimeError(
                        f"non-finite loss at step {step + 1}: {loss_v}; "
                        "training aborted (see Phase 2a NaN-cascade close-out)"
                    )

                losses.append(loss_v)
                step += 1
                if step % train_cfg.rss_sample_every == 0 or step == 1:
                    last_rss_mb = _sample_rss_mb()

                progress.update(step, loss_v, epoch)
                if heartbeat is not None:
                    heartbeat.update(
                        current_step=step,
                        current_epoch=epoch,
                        loss_smoothed=progress.smoothed_loss,
                        best_loss=progress.best_loss,
                        best_loss_step=progress.best_step,
                        throughput_steps_per_sec=progress.throughput_steps_per_sec,
                        last_checkpoint_path=last_checkpoint_path,
                    )

                if json_logger is not None:
                    json_logger.log_step(
                        {
                            "step": step,
                            "epoch": epoch,
                            "loss": loss_v,
                            "grad_norm": float(aux["grad_norm"]),
                            "lr": float(train_cfg.learning_rate),
                            "wall_s": wall_step,
                            "rss_mb": last_rss_mb,
                            "lambda_target_mean": float(aux["lambda_target_mean"]),
                            "p_uncond_realized": float(aux["p_uncond_realized"]),
                            "loss_finite": True,
                        }
                    )
                if tb_logger is not None:
                    tb_logger.log_scalars(
                        {
                            "loss": loss_v,
                            "grad_norm": float(aux["grad_norm"]),
                            "lr": float(train_cfg.learning_rate),
                            "wall_s": wall_step,
                            "rss_mb": last_rss_mb,
                            "p_uncond_realized": float(aux["p_uncond_realized"]),
                        },
                        step=step,
                    )
                if ckpt_store is not None and step % train_cfg.checkpoint_every == 0:
                    ckpt_store.save(
                        step,
                        state={
                            "params": state.params,
                            "opt_state": state.opt_state,
                            "step": jnp.int32(step),
                            "train_key": jax.random.key_data(train_key),
                        },
                        metadata={
                            "git_sha": _git_sha(),
                            "host": _host_fingerprint(),
                            "config": _config_dump(cfg, diff_cfg, train_cfg),
                            "loss": loss_v,
                            "np_rng_state": _serialise_np_rng_state(np_rng),
                        },
                        loss=loss_v,
                    )
                    last_checkpoint_path = ckpt_store.directory / str(step)
                    # Phase 2c follow-up §1.2: republish the
                    # checkpointed-best to the heartbeat after every
                    # save so the live status reflects the best
                    # *loadable* model, not just the smoothed-loss
                    # tracker.
                    if heartbeat is not None:
                        ckpt_best_loss = ckpt_store.best_loss()
                        ckpt_best_step = ckpt_store.best_step()
                        if ckpt_best_loss is not None and ckpt_best_step is not None:
                            heartbeat.update_checkpointed_best(
                                loss=ckpt_best_loss, step=ckpt_best_step
                            )

                if train_cfg.max_steps is not None and (step - initial_step) >= int(
                    train_cfg.max_steps
                ):
                    stop_requested = True
                    break
    except Exception:
        if heartbeat is not None:
            # Heartbeat's __exit__ would do this, but we are not using
            # it as a context manager so the failure path needs an
            # explicit set+stop. Re-raise so the caller's except
            # chain is preserved.
            heartbeat.stop(status="failed", error=traceback.format_exc(limit=3))
        progress.finalise()
        raise

    progress.finalise()

    wall = time.time() - t_start
    print(f"==> done in {wall:.1f}s, {step} steps")

    # Final unconditional checkpoint (if logging is enabled).
    if ckpt_store is not None and (step != initial_step):
        # Avoid double-save if the last regular cadence already
        # caught this step.
        if step not in ckpt_store.all_steps():
            ckpt_store.save(
                step,
                state={
                    "params": state.params,
                    "opt_state": state.opt_state,
                    "step": jnp.int32(step),
                    "train_key": jax.random.key_data(train_key),
                },
                metadata={
                    "git_sha": _git_sha(),
                    "host": _host_fingerprint(),
                    "config": _config_dump(cfg, diff_cfg, train_cfg),
                    "loss": float(losses[-1]),
                    "final": True,
                    "np_rng_state": _serialise_np_rng_state(np_rng),
                },
                loss=float(losses[-1]),
            )
            if heartbeat is not None:
                ckpt_best_loss = ckpt_store.best_loss()
                ckpt_best_step = ckpt_store.best_step()
                if ckpt_best_loss is not None and ckpt_best_step is not None:
                    heartbeat.update_checkpointed_best(loss=ckpt_best_loss, step=ckpt_best_step)
        ckpt_store.close()
    if json_logger is not None:
        json_logger.close()
    if tb_logger is not None:
        tb_logger.close()
    if heartbeat is not None:
        heartbeat.stop(status="completed")

    initial_loss = float(losses[0])
    final_loss = float(np.mean(losses[-10:])) if len(losses) >= 10 else float(losses[-1])
    print(
        f"==> initial loss {initial_loss:.5f}  final loss {final_loss:.5f}  "
        f"({100 * (final_loss / initial_loss - 1):+.1f} %)"
    )
    print(
        f"==> marginal baseline {marginal_baseline:.4f}; trained beats it: {final_loss < marginal_baseline}"
    )

    return {
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "losses": losses,
        "num_params": n_params,
        "wall_clock_s": wall,
        "num_steps": step - initial_step,
        "marginal_baseline": marginal_baseline,
        "log_dir": str(run_dir) if run_dir is not None else None,
    }


def _json_dumps(payload: dict[str, Any]) -> str:
    """Stable JSON dump with non-trivial type fallbacks (Path, etc.)."""
    import json

    def _default(obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        if hasattr(obj, "tolist"):  # numpy scalars / arrays
            return obj.tolist()
        return str(obj)

    return json.dumps(payload, indent=2, sort_keys=True, default=_default)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="model.train",
        description=(
            "Phase 2 training driver: smoke (1K) and full (10K+) "
            "with optional logging and Orbax checkpointing."
        ),
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/corpus_v1.arrow"),
        help="Path to the Arrow archive.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=1000,
        help="Number of rows to use.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override train_cfg.num_epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override train_cfg.batch_size.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Master PRNG seed.",
    )
    parser.add_argument(
        "--num-diffusion-steps",
        type=int,
        default=None,
        help="Override DiffusionConfig.num_diffusion_steps.",
    )
    # Phase 2b additions ---------------------------------------------------
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Run directory for log.jsonl, TensorBoard event files, and "
            "Orbax checkpoints. Disables structured output if absent."
        ),
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="Override train_cfg.checkpoint_every (default 1000).",
    )
    parser.add_argument(
        "--keep-last",
        type=int,
        default=None,
        help="Override train_cfg.keep_last (default 3).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help=(
            "Path to a checkpoint *step directory* to resume from "
            "(e.g. runs/<id>/checkpoints/1000). Requires --output to "
            "point at the same run directory."
        ),
    )
    parser.add_argument(
        "--config-preset",
        type=str,
        default="smoke",
        choices=["smoke", "mid", "production"],
        help=(
            "Architectural preset for the denoiser. smoke = Phase 2a "
            "default (d_model=128, layers=4); mid = d_model=192, "
            "layers=6; production = d_model=256, layers=8."
        ),
    )
    parser.add_argument(
        "--stratified",
        action="store_true",
        help=(
            "Sample equally across the 10 lambda2 buckets (with "
            "replacement on rare buckets per `docs/DESIGN.md` §Training protocol"
            "sampling). Default off to preserve Phase 2a smoke "
            "behaviour."
        ),
    )
    # Phase 2c additions ---------------------------------------------------
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=(
            "Optional hard cap on optimisation steps. Used by the "
            "logging-UX smoke; not used in production."
        ),
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=None,
        help=(
            "Override train_cfg.progress_print_every — cadence of the "
            "TrainingProgress single-line refresh. Defaults to "
            "max(1, total_steps // 500)."
        ),
    )
    parser.add_argument(
        "--no-heartbeat",
        action="store_true",
        help=(
            "Disable the background heartbeat writer "
            "(runs/<id>/heartbeat.json). Default on; "
            "`docs/DESIGN.md` §Training protocol."
        ),
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help=(
            "Allow training to proceed when JAX sees no GPU/TPU device. "
            "Default off: the CLI is intended for the GCP T4 production "
            "tier, and a CPU fallback at production scale is ~10× slower "
            "and ~10× more expensive (Phase 2c follow-up §1.3). Pass "
            "explicitly for laptop CPU smokes and for the *-cpu Makefile "
            "targets."
        ),
    )
    args = parser.parse_args(argv)

    # GPU presence gate (Phase 2c follow-up §1.3) — refuse to silently
    # train on CPU at production scale. The Phase 2c production run hit
    # this when the Makefile's sync chain stripped the CUDA wheels;
    # JAX printed one INFO line about CPU fallback and continued. The
    # gate flips that into a hard error unless --allow-cpu is set.
    devices = jax.devices()
    has_accel = any(("gpu" in str(d).lower() or "cuda" in str(d).lower()) for d in devices)
    if not has_accel and not args.allow_cpu:
        raise RuntimeError(
            f"No GPU device visible to JAX (devices={devices}). "
            "model.train refuses CPU-only execution by default to prevent "
            "silent ~10× slowdowns at production scale (Phase 2c follow-up "
            "§1.3). Pass --allow-cpu to override (used by the *-cpu "
            "Makefile targets and laptop CPU smokes)."
        )

    # Architectural preset -------------------------------------------------
    if args.config_preset == "smoke":
        cfg = DenoiserConfig()
    elif args.config_preset == "mid":
        cfg = DenoiserConfig(d_model=192, num_layers=6, n_heads=6, d_ff=384)
    elif args.config_preset == "production":
        cfg = DenoiserConfig(d_model=256, num_layers=8, n_heads=8, d_ff=512)
    else:  # pragma: no cover - argparse validates
        raise ValueError(args.config_preset)

    diff_cfg = DiffusionConfig()
    if args.num_diffusion_steps is not None:
        diff_cfg = diff_cfg.replace(num_diffusion_steps=args.num_diffusion_steps)
    train_cfg = TrainConfig(seed=args.seed)
    if args.epochs is not None:
        train_cfg = train_cfg.replace(num_epochs=args.epochs)
    if args.batch_size is not None:
        train_cfg = train_cfg.replace(batch_size=args.batch_size)
    if args.checkpoint_every is not None:
        train_cfg = train_cfg.replace(checkpoint_every=args.checkpoint_every)
    if args.keep_last is not None:
        train_cfg = train_cfg.replace(keep_last=args.keep_last)
    if args.max_steps is not None:
        train_cfg = train_cfg.replace(max_steps=args.max_steps)
    if args.print_every is not None:
        train_cfg = train_cfg.replace(progress_print_every=args.print_every)
    if args.no_heartbeat:
        train_cfg = train_cfg.replace(heartbeat_enabled=False)

    summary = run_smoke_training(
        args.corpus,
        size=args.size,
        cfg=cfg,
        diff_cfg=diff_cfg,
        train_cfg=train_cfg,
        log_dir=args.output,
        resume_from=args.resume,
        stratified=args.stratified,
    )
    # Loss-decrease and marginal-baseline gates are quality-bar
    # checks for *training* runs. Short UX-smoke runs (--max-steps)
    # are not training runs; skip the gates.
    if args.max_steps is not None:
        print(
            f"==> training: PASSED (max-steps run, gates skipped; ran {summary['num_steps']} steps)"
        )
        return 0
    delta_pct = 100 * (summary["final_loss"] / summary["initial_loss"] - 1)
    if delta_pct > -30.0:
        print(f"WARNING: loss decreased only {delta_pct:.1f} %; Phase 2a §6.2 requires ≥ 30 %.")
        return 1
    if summary["final_loss"] >= summary["marginal_baseline"]:
        print(
            f"FAILED: final loss {summary['final_loss']:.4f} >= marginal "
            f"baseline {summary['marginal_baseline']:.4f}; the model is "
            "not learning. Refusing to ship per Phase 2b §7."
        )
        return 2
    print("==> training: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
