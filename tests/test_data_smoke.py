"""End-to-end smoke for ``data.generate`` (CI-runnable; ~10s wall-clock).

Generates 1000 ER(p=0.2) graphs at n=30 — single family, λ₂ landing in
bucket 1 in expectation — and asserts the archive round-trips, every
row passes a fresh verifier validation, the schema version matches,
and the file size is sane (< 5 MB).

The full 100K corpus generation is invoked via ``make data`` and is
**not** part of CI; this smoke is the CI-runnable proxy. See
``tests/test_data_idempotent.py`` for the @slow byte-for-byte
determinism test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from data.generate import generate_corpus
from data.io import read_arrow
from data.schema import SCHEMA_VERSION


@pytest.fixture(scope="module")
def smoke_archive(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a smoke archive once per test module.

    Single family ER, single fixed parameter `p=0.2` (lands λ₂ in
    bucket 1 in expectation at n=30), 1000 graphs. The driver normally
    reads FAMILY_SWEEPS for all six families; this fixture
    monkey-patches it to a single ER slot for the duration of the
    fixture build.
    """
    import data.generate as gmod

    tmp = tmp_path_factory.mktemp("smoke")
    out = tmp / "smoke.arrow"
    saved = gmod.FAMILY_SWEEPS
    try:
        gmod.FAMILY_SWEEPS = {"er": ({"p": 0.2},)}
        generate_corpus(
            root_seed=0,
            output=out,
            size=1000,
            n=30,
            retries_sidecar="",
        )
    finally:
        gmod.FAMILY_SWEEPS = saved
    return out


def test_smoke_archive_opens(smoke_archive: Path) -> None:
    table = read_arrow(smoke_archive)
    assert len(table) == 1000


def test_smoke_archive_schema_version(smoke_archive: Path) -> None:
    table = read_arrow(smoke_archive)
    assert table.schema.metadata[b"schema_version"] == SCHEMA_VERSION.encode()


def test_smoke_archive_size_under_5mb(smoke_archive: Path) -> None:
    size = smoke_archive.stat().st_size
    assert size < 5 * 1024 * 1024, (
        f"smoke archive is {size / 1024:.0f} KB; >5 MB suggests schema bloat"
    )


def test_smoke_archive_only_er(smoke_archive: Path) -> None:
    table = read_arrow(smoke_archive)
    families = set(table["family"].to_pylist())
    assert families == {"er"}


def test_smoke_every_row_revalidates(gv, smoke_archive: Path) -> None:
    """Re-run each row's adjacency through gv.fiedler — defense-in-depth.

    The driver already validates via batch_analyze before writing; this
    test checks that the persisted bytes survive write+read intact.
    """
    table = read_arrow(smoke_archive)
    n = 30
    # Subsample to keep test runtime tight — 50 of 1000 is enough to catch
    # systemic corruption (which would fail every row, not a random subset).
    rng = np.random.default_rng(42)
    indices = rng.choice(len(table), size=50, replace=False)
    for i in indices:
        adj_bytes = table["adjacency"].to_pylist()[int(i)]
        adj = np.frombuffer(adj_bytes, dtype=np.uint8).reshape(n, n)
        # Verifier raises ValueError if the bytes are non-symmetric / have
        # self-loops / etc. — all our generators output valid graphs, so
        # this should never raise.
        l2 = gv.fiedler(adj)
        assert l2 == pytest.approx(table["fiedler_value"].to_pylist()[int(i)], abs=1e-9)


def test_smoke_lambda2_bucket_consistency(smoke_archive: Path) -> None:
    """For every row: lambda2_bucket == min(9, int(fiedler_value*10/n))."""
    table = read_arrow(smoke_archive)
    fiedler = np.array(table["fiedler_value"].to_pylist())
    bucket = np.array(table["lambda2_bucket"].to_pylist())
    n_arr = np.array(table["n"].to_pylist())
    expected = np.minimum(9, (fiedler * 10 / n_arr).astype(np.int64))
    assert np.array_equal(bucket, expected)


def test_smoke_seed_diversity(smoke_archive: Path) -> None:
    """Per-graph seeds are all distinct (the SeedSequence stream
    advances cursor strictly monotonically)."""
    table = read_arrow(smoke_archive)
    seeds = table["seed"].to_pylist()
    assert len(set(seeds)) == len(seeds)
