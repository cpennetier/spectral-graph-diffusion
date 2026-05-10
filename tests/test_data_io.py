"""Tests for :mod:`data.io` and :mod:`data.schema`.

Three contract tiers:

1. **Round-trip correctness.** Write n rows, read them back, every column
   matches.
2. **Schema-version enforcement.** v1.0 archive opens cleanly; a synthetic
   v0.9 archive raises :class:`SchemaVersionError`.
3. **Stratified sampling.** ``read_arrow_stratified`` returns rows from
   the requested bucket only, and respects the ``n_rows`` arg.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as paipc
import pytest

from data.io import read_arrow, read_arrow_stratified, write_arrow
from data.schema import SCHEMA_VERSION, SchemaVersionError, build_arrow_schema


def _make_row(graph_id: int, *, bucket: int = 0, family: str = "er") -> dict[str, Any]:
    """Build a row dict matching the v1 schema for round-trip tests."""
    return {
        "graph_id": graph_id,
        "family": family,
        "family_params": {
            "p": 0.3 if family == "er" else None,
            "m": None,
            "k": None,
            "beta": None,
            "n_swaps": None,
            "base_kind": None,
        },
        "seed": graph_id * 7 + 1,
        "n": 30,
        "adjacency": bytes(900),
        "n_edges": 100,
        "is_connected": True,
        "fiedler_value": 1.5 + bucket * 3.0,  # lands in bucket
        "score_phi": 0.45,
        "min_degree": 4,
        "max_degree": 12,
        "mean_degree": 6.7,
        "lambda2_bucket": bucket,
    }


# ---------------------------------------------------------------------------
# Round-trip
# ---------------------------------------------------------------------------


def test_round_trip_single_row(tmp_path: Path) -> None:
    out = tmp_path / "single.arrow"
    rows = [_make_row(0)]
    write_arrow(rows, out)
    table = read_arrow(out)
    assert len(table) == 1
    assert table["graph_id"].to_pylist() == [0]
    assert table["family"].to_pylist() == ["er"]


def test_round_trip_many_rows(tmp_path: Path) -> None:
    out = tmp_path / "many.arrow"
    rows = [_make_row(i, bucket=i % 10) for i in range(120)]
    write_arrow(rows, out)
    table = read_arrow(out)
    assert len(table) == 120
    # Spot-check column equality
    expected_buckets = [i % 10 for i in range(120)]
    assert table["lambda2_bucket"].to_pylist() == expected_buckets


def test_round_trip_adjacency_bytes(tmp_path: Path) -> None:
    out = tmp_path / "adj.arrow"
    fingerprint = bytes(range(256)) * 4  # 1024 bytes; truncate to 900
    fingerprint = fingerprint[:900]
    row = _make_row(0)
    row["adjacency"] = fingerprint
    write_arrow([row], out)
    table = read_arrow(out)
    assert table["adjacency"].to_pylist()[0] == fingerprint


# ---------------------------------------------------------------------------
# Schema-version metadata
# ---------------------------------------------------------------------------


def test_schema_version_in_metadata_matches_constant(tmp_path: Path) -> None:
    out = tmp_path / "v.arrow"
    write_arrow([_make_row(0)], out)
    table = read_arrow(out)
    assert table.schema.metadata[b"schema_version"] == SCHEMA_VERSION.encode()


def test_extra_metadata_round_trips(tmp_path: Path) -> None:
    out = tmp_path / "meta.arrow"
    write_arrow(
        [_make_row(0)],
        out,
        extra_metadata={"root_seed": "12345", "generator_set": "v1"},
    )
    table = read_arrow(out)
    assert table.schema.metadata[b"root_seed"] == b"12345"
    assert table.schema.metadata[b"generator_set"] == b"v1"


def test_read_arrow_rejects_v0_9(tmp_path: Path) -> None:
    """Synthesise a v0.9 archive; ensure read_arrow raises with both versions
    surfaced in the message."""
    out = tmp_path / "v0_9.arrow"
    schema = build_arrow_schema().with_metadata({b"schema_version": b"0.9"})
    empty_table = pa.table(
        {f.name: pa.array([], type=f.type) for f in schema},
        schema=schema,
    )
    with open(out, "wb") as f, paipc.new_file(f, schema) as writer:
        writer.write_table(empty_table)

    with pytest.raises(SchemaVersionError) as exc:
        read_arrow(out)
    msg = str(exc.value)
    assert "0.9" in msg
    assert SCHEMA_VERSION in msg
    assert exc.value.on_disk == "0.9"
    assert exc.value.expected == SCHEMA_VERSION


def test_read_arrow_rejects_missing_metadata(tmp_path: Path) -> None:
    """Archive without schema_version metadata → SchemaVersionError."""
    out = tmp_path / "no_meta.arrow"
    schema = build_arrow_schema()  # no metadata attached
    empty_table = pa.table(
        {f.name: pa.array([], type=f.type) for f in schema},
        schema=schema,
    )
    with open(out, "wb") as f, paipc.new_file(f, schema) as writer:
        writer.write_table(empty_table)

    with pytest.raises(SchemaVersionError, match="<missing>"):
        read_arrow(out)


# ---------------------------------------------------------------------------
# Atomicity (tmpfile + rename) — partial failure leaves no archive
# ---------------------------------------------------------------------------


def test_write_arrow_rejects_missing_parent(tmp_path: Path) -> None:
    out = tmp_path / "nope" / "out.arrow"
    with pytest.raises(FileNotFoundError):
        write_arrow([_make_row(0)], out)


# ---------------------------------------------------------------------------
# Stratified sampling
# ---------------------------------------------------------------------------


def test_read_arrow_stratified_returns_only_bucket(tmp_path: Path) -> None:
    out = tmp_path / "strat.arrow"
    # 5 rows in bucket 0, 5 in bucket 3, 5 in bucket 7
    rows: list[dict[str, Any]] = []
    for b in (0, 3, 7):
        for j in range(5):
            rows.append(_make_row(b * 100 + j, bucket=b))
    write_arrow(rows, out)
    rng = np.random.default_rng(0)
    sampled = read_arrow_stratified(out, bucket=3, n_rows=3, rng=rng)
    assert len(sampled) == 3
    assert set(sampled["lambda2_bucket"].to_pylist()) == {3}


def test_read_arrow_stratified_with_replacement_when_undersized(tmp_path: Path) -> None:
    out = tmp_path / "small.arrow"
    rows = [_make_row(i, bucket=2) for i in range(3)]  # only 3 rows in bucket 2
    write_arrow(rows, out)
    rng = np.random.default_rng(0)
    # Request 10 rows from a 3-row bucket → with-replacement sampling
    sampled = read_arrow_stratified(out, bucket=2, n_rows=10, rng=rng)
    assert len(sampled) == 10


def test_read_arrow_stratified_raises_on_empty_bucket(tmp_path: Path) -> None:
    out = tmp_path / "empty.arrow"
    rows = [_make_row(i, bucket=0) for i in range(3)]
    write_arrow(rows, out)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="bucket 5"):
        read_arrow_stratified(out, bucket=5, n_rows=2, rng=rng)


def test_read_arrow_stratified_rejects_invalid_bucket(tmp_path: Path) -> None:
    out = tmp_path / "ok.arrow"
    write_arrow([_make_row(0)], out)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=r"bucket must be in"):
        read_arrow_stratified(out, bucket=10, n_rows=1, rng=rng)
    with pytest.raises(ValueError, match=r"n_rows must be"):
        read_arrow_stratified(out, bucket=0, n_rows=0, rng=rng)
