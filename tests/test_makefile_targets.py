"""Regression tests for the Makefile's Phase 2c training targets.

Phase 2c follow-up §1.1 — the original ``smoke-prod`` and
``train-prod`` targets each depended on ``build`` → ``sync``, where
``sync`` runs ``uv sync --extra dev --extra model`` (no ``--extra
gpu``). On a GPU host this *uninstalls* the CUDA wheels and JAX
silently falls back to CPU, which would have been ~10× slower at
~10× the cost on a $0.65/hr T4 VM. The fix splits the targets into
``-cpu`` / ``-gpu`` variants and adds a dedicated ``sync-gpu``
helper. These tests pin the post-fix shape so a future Make-edit
that re-introduces the silent fallback fails CI loudly.
"""

from __future__ import annotations

import re
from pathlib import Path

MAKEFILE = Path(__file__).resolve().parent.parent / "Makefile"


def _read_makefile() -> str:
    return MAKEFILE.read_text(encoding="utf-8")


def _target_block(text: str, name: str) -> str:
    """Return the body of the ``.PHONY: <name>`` block in the Makefile.

    The body is everything from the ``<name>:`` recipe line through the
    next blank line (Makefiles separate targets by blank lines per
    GNU Make convention).
    """
    pattern = rf"(?ms)^{re.escape(name)}:[^\n]*\n(.*?)(?=\n[A-Za-z_].*?:|\n\Z|\Z)"
    match = re.search(pattern, text)
    assert match is not None, f"target {name!r} not found in Makefile"
    return match.group(0)


def test_legacy_unsuffixed_targets_are_removed() -> None:
    """``smoke-prod`` / ``train-prod`` (no suffix) must not exist post-fix.

    Their continued presence would mean the silent-CPU-fallback
    regression is back. The split is a hard cut.
    """
    text = _read_makefile()
    assert not re.search(r"(?m)^\.PHONY:\s+smoke-prod\s*$", text), (
        "smoke-prod (un-suffixed) still present; should be smoke-prod-{cpu,gpu}"
    )
    assert not re.search(r"(?m)^\.PHONY:\s+train-prod\s*$", text), (
        "train-prod (un-suffixed) still present; should be train-prod-{cpu,gpu}"
    )


def test_split_targets_present() -> None:
    """The four split targets must be declared as ``.PHONY``."""
    text = _read_makefile()
    for name in ("smoke-prod-cpu", "smoke-prod-gpu", "train-prod-cpu", "train-prod-gpu"):
        assert re.search(rf"(?m)^\.PHONY:\s+{re.escape(name)}\s*$", text), f"missing .PHONY: {name}"


def test_gpu_variants_inherit_gpu_extra() -> None:
    """``smoke-prod-gpu`` / ``train-prod-gpu`` reach a sync that includes --extra gpu.

    Pinned via the ``sync-gpu`` helper recipe — the GPU train targets
    depend on ``build-gpu``, which depends on ``sync-gpu``, which
    runs ``uv sync ... --extra gpu``.
    """
    text = _read_makefile()
    # The recipe must exist and pass --extra gpu through uv sync.
    sync_gpu = _target_block(text, "sync-gpu")
    assert "uv sync" in sync_gpu or "$(UV) sync" in sync_gpu
    assert "--extra gpu" in sync_gpu, f"sync-gpu missing --extra gpu:\n{sync_gpu}"

    # build-gpu must depend on sync-gpu (not on the CPU sync).
    build_gpu = _target_block(text, "build-gpu")
    assert "build-gpu: sync-gpu" in build_gpu, f"build-gpu must depend on sync-gpu:\n{build_gpu}"

    # The two GPU train targets must depend on build-gpu (which carries
    # the gpu extra), not on the bare ``build`` (which strips it).
    smoke_gpu = _target_block(text, "smoke-prod-gpu")
    train_gpu = _target_block(text, "train-prod-gpu")
    assert re.match(r"^smoke-prod-gpu: build-gpu", smoke_gpu), (
        f"smoke-prod-gpu must depend on build-gpu:\n{smoke_gpu}"
    )
    assert re.match(r"^train-prod-gpu: build-gpu", train_gpu), (
        f"train-prod-gpu must depend on build-gpu:\n{train_gpu}"
    )


def test_cpu_variants_pass_allow_cpu() -> None:
    """``-cpu`` variants must pass ``--allow-cpu`` so model.train doesn't refuse.

    Phase 2c follow-up §1.3 makes model.train refuse CPU-only by
    default; the ``-cpu`` variants are the documented opt-out for
    laptop development.
    """
    text = _read_makefile()
    smoke_cpu = _target_block(text, "smoke-prod-cpu")
    train_cpu = _target_block(text, "train-prod-cpu")
    assert "--allow-cpu" in smoke_cpu, f"smoke-prod-cpu must pass --allow-cpu:\n{smoke_cpu}"
    assert "--allow-cpu" in train_cpu, f"train-prod-cpu must pass --allow-cpu:\n{train_cpu}"
