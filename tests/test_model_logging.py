"""Phase 2b structured-logging tests.

`docs/DESIGN.md` §Training protocol protocol pins the JSON schema and the TB scalar
list. This file enforces three invariants:

* JSONL has exactly one record per ``log_step`` call.
* Required fields are present and JSON-serialisable.
* Non-finite values raise rather than silently writing.

Plus a TensorBoard sanity check (event file is created and
non-empty) and a ``p_uncond_realized`` regression against
``cfg.p_uncond`` to catch RNG drift in the CFG mask.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from model.config import DenoiserConfig, DiffusionConfig
from model.diffusion import DiffusionProcess
from model.logging import JsonlLogger, TensorBoardLogger

# ---------------------------------------------------------------------------
# JsonlLogger
# ---------------------------------------------------------------------------


def test_jsonl_one_line_per_step(tmp_path: Path) -> None:
    """Each log_step call appends exactly one line."""
    with JsonlLogger(tmp_path) as logger:
        for s in range(5):
            logger.log_step({"step": s, "loss": 0.5 - 0.01 * s})
    lines = (tmp_path / "log.jsonl").read_text().splitlines()
    assert len(lines) == 5


def test_jsonl_fields_present(tmp_path: Path) -> None:
    """Required + optional Phase 2b fields round-trip JSON cleanly."""
    record = {
        "step": 1,
        "epoch": 0,
        "loss": 0.234,
        "grad_norm": 0.87,
        "lr": 1e-4,
        "wall_s": 0.123,
        "rss_mb": 1432.0,
        "lambda_target_mean": 12.4,
        "p_uncond_realized": 0.097,
        "loss_finite": True,
    }
    with JsonlLogger(tmp_path) as logger:
        logger.log_step(record)
    line = (tmp_path / "log.jsonl").read_text().splitlines()[0]
    parsed = json.loads(line)
    for k, v in record.items():
        assert parsed[k] == v, f"field {k} mismatch"


def test_jsonl_non_finite_value_raises(tmp_path: Path) -> None:
    """NaN / Inf in any numeric field raises rather than silently writing."""
    with JsonlLogger(tmp_path) as logger:
        logger.log_step({"step": 1, "loss": 0.5})
        with pytest.raises(ValueError, match="non-finite value for key 'loss'"):
            logger.log_step({"step": 2, "loss": float("nan")})
        with pytest.raises(ValueError, match="non-finite value for key 'grad_norm'"):
            logger.log_step({"step": 3, "loss": 0.4, "grad_norm": float("inf")})
    # The valid record made it; the invalid ones did not.
    lines = (tmp_path / "log.jsonl").read_text().splitlines()
    assert len(lines) == 1


def test_jsonl_logger_no_open_until_first_write(tmp_path: Path) -> None:
    """The log file is not created until something is logged."""
    logger = JsonlLogger(tmp_path)
    assert not (tmp_path / "log.jsonl").exists()
    logger.log_step({"step": 1, "loss": 0.5})
    assert (tmp_path / "log.jsonl").exists()
    logger.close()


# ---------------------------------------------------------------------------
# TensorBoardLogger
# ---------------------------------------------------------------------------


def test_tensorboard_writes_event_file(tmp_path: Path) -> None:
    """A scalar write produces a non-empty events.* file under tb/."""
    with TensorBoardLogger(tmp_path) as logger:
        logger.log_scalar("loss", 0.5, step=1)
        logger.log_scalars({"grad_norm": 1.2, "lr": 3e-4}, step=2)
    files = list((tmp_path / "tb").iterdir())
    assert len(files) == 1
    assert files[0].name.startswith("events.out.tfevents")
    assert files[0].stat().st_size > 0


def test_tensorboard_non_finite_raises(tmp_path: Path) -> None:
    """NaN / Inf writes raise rather than silently corrupting the event file."""
    with TensorBoardLogger(tmp_path) as logger:
        with pytest.raises(ValueError, match="non-finite value for tag 'loss'"):
            logger.log_scalar("loss", float("nan"), step=1)
        with pytest.raises(ValueError, match="non-finite value for tag 'lr'"):
            logger.log_scalars({"lr": float("inf")}, step=1)


# ---------------------------------------------------------------------------
# p_uncond_realized regression
# ---------------------------------------------------------------------------


def test_p_uncond_realized_close_to_p_uncond_over_many_batches() -> None:
    """The fraction of sentinel-substituted samples converges to cfg.p_uncond."""
    cfg = DenoiserConfig(p_uncond=0.1)
    diff_cfg = DiffusionConfig(num_diffusion_steps=10)
    process = DiffusionProcess(diff_cfg, cfg)

    sentinel = float(cfg.lambda2_uncond_sentinel)
    rng_key = jax.random.key(0)
    batch_size = 128
    n_batches = 200  # 200 × 128 = 25,600 draws — converges to 0.1 ± few %

    n_uncond = 0
    n_total = 0
    for _ in range(n_batches):
        rng_key, k = jax.random.split(rng_key)
        lambda_star = jax.random.uniform(k, (batch_size,), minval=0.0, maxval=30.0)
        rng_key, k_cfg = jax.random.split(rng_key)
        masked = process.cfg_mask_lambda(lambda_star, k_cfg)
        n_uncond += int(jnp.sum(jnp.asarray(masked == sentinel, dtype=jnp.int32)))
        n_total += batch_size

    realized = n_uncond / n_total
    assert math.isclose(realized, 0.1, abs_tol=0.01), (
        f"p_uncond_realized={realized:.4f} drifted from cfg.p_uncond=0.1; "
        "`docs/DESIGN.md` §CFG-guided sampling contract violated"
    )
