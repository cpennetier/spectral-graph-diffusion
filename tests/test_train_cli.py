"""CLI-level tests for ``model.train``.

These tests exercise the ``main()`` entry point, not the in-process
``run_smoke_training`` function. The Phase 2c production training
run on GCP T4 silently fell back to CPU when the Makefile's sync
chain stripped the ``--extra gpu`` wheels (Phase 2c follow-up
§1.1); the ``--allow-cpu`` gate added in §1.3 makes that regression
loud rather than silent.

The tests assume the host has no GPU visible to JAX (true on the
M2 Pro dev box and on the CI ``ubuntu-latest`` runner). On a host
with a CUDA-capable jaxlib installed, ``test_train_refuses_cpu_by_default``
would not exercise the gate as written; that environment is out of
scope for the gated test suite.
"""

from __future__ import annotations

from pathlib import Path

import jax
import pytest

from model.train import main

CORPUS_PATH = Path("data/corpus_v1.arrow")

_REQUIRES_CORPUS = pytest.mark.skipif(
    not CORPUS_PATH.exists(),
    reason=f"{CORPUS_PATH} missing; run `make data` (or `make data-smoke`) first",
)

_REQUIRES_CPU_ONLY_HOST = pytest.mark.skipif(
    any("gpu" in str(d).lower() or "cuda" in str(d).lower() for d in jax.devices()),
    reason="CPU-refusal gate is only exercisable on a CPU-only host",
)


@_REQUIRES_CORPUS
@_REQUIRES_CPU_ONLY_HOST
def test_train_refuses_cpu_by_default(tmp_path: Path) -> None:
    """Without ``--allow-cpu`` and no GPU visible, ``main`` aborts with a clear error."""
    argv = [
        "--corpus",
        str(CORPUS_PATH),
        "--size",
        "32",
        "--epochs",
        "1",
        "--batch-size",
        "8",
        "--max-steps",
        "2",
        "--config-preset",
        "smoke",
        "--num-diffusion-steps",
        "10",
        "--output",
        str(tmp_path / "refused"),
        "--no-heartbeat",
    ]
    with pytest.raises(RuntimeError, match="No GPU device visible"):
        main(argv)


@_REQUIRES_CORPUS
@_REQUIRES_CPU_ONLY_HOST
def test_train_allow_cpu_proceeds(tmp_path: Path) -> None:
    """With ``--allow-cpu``, training starts even when only CPU is visible."""
    argv = [
        "--corpus",
        str(CORPUS_PATH),
        "--size",
        "32",
        "--epochs",
        "1",
        "--batch-size",
        "8",
        "--max-steps",
        "2",
        "--config-preset",
        "smoke",
        "--num-diffusion-steps",
        "10",
        "--output",
        str(tmp_path / "allowed"),
        "--no-heartbeat",
        "--allow-cpu",
    ]
    rc = main(argv)
    assert rc == 0, f"expected --allow-cpu to proceed cleanly, got rc={rc}"
    # The run dir should now hold the structured-output artifacts.
    assert (tmp_path / "allowed" / "metadata.json").exists()
