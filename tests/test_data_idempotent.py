"""``@slow`` byte-for-byte determinism test for the corpus driver.

Runs the full driver twice with the same root_seed and asserts the two
archives are SHA-256 identical. **Not** part of ``make verify``: the
default pytest invocation deselects ``-m "not slow"``. Triggered via
``make data-determinism`` for explicit reproducibility audits.

The 1000-row size keeps the test under 10 s wall-clock (vs ~100 s for
the full 100K), while still exercising the deterministic seed stream
across all six families (every family's first ~30 slots are visited).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from data.generate import generate_corpus

pytestmark = pytest.mark.slow


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(64 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def test_two_runs_same_root_seed_byte_for_byte_identical(
    tmp_path: Path,
) -> None:
    """Run generate_corpus twice with --root-seed 0 → identical SHA-256."""
    out_a = tmp_path / "run_a.arrow"
    out_b = tmp_path / "run_b.arrow"
    generate_corpus(root_seed=0, output=out_a, size=1000, n=30, retries_sidecar="")
    generate_corpus(root_seed=0, output=out_b, size=1000, n=30, retries_sidecar="")
    sha_a = _file_sha256(out_a)
    sha_b = _file_sha256(out_b)
    assert sha_a == sha_b, (
        f"non-deterministic archive\n  run_a sha256={sha_a}\n  run_b sha256={sha_b}"
    )


def test_different_root_seed_different_archive(tmp_path: Path) -> None:
    """Sanity check the seed plumbing: distinct seeds → distinct bytes."""
    out_a = tmp_path / "seed_0.arrow"
    out_b = tmp_path / "seed_1.arrow"
    generate_corpus(root_seed=0, output=out_a, size=200, n=30, retries_sidecar="")
    generate_corpus(root_seed=1, output=out_b, size=200, n=30, retries_sidecar="")
    assert _file_sha256(out_a) != _file_sha256(out_b)
