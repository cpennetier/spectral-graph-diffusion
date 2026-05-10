"""Atomic write / mmap read / stratified sampling over Arrow IPC archives.

Public callables:

* :func:`write_arrow` — atomically write a list of row-dicts to disk.
* :func:`read_arrow` — mmap-aware read; verifies schema version on
  open; raises :class:`~data.schema.SchemaVersionError` on mismatch.
* :func:`read_arrow_stratified` — sample rows from a *single*
  ``lambda2_bucket``.
* :func:`read_arrow_stratified_balanced` — sample ``total_rows``
  *equally* across all buckets, with replacement on rare buckets
  (Phase 2b's training loader; `docs/DESIGN.md` §Training protocol sampling).

Versioning behaviour is governed by `docs/DESIGN.md` §Corpus design. The on-disk format is a
single Arrow IPC *file* (not stream): the IPC file format permits
random-access reads, which is what mmap-based loaders want.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as paipc

from data.schema import (
    SCHEMA_VERSION,
    SchemaVersionError,
    build_arrow_schema,
    schema_version_tuple,
)

_METADATA_KEY_VERSION: bytes = b"schema_version"


def _table_from_rows(
    rows: Sequence[dict[str, Any]],
    schema: pa.Schema,
) -> pa.Table:
    """Build a Table from a list of dicts using the canonical schema.

    pyarrow's ``Table.from_pylist`` does the type coercion for us, but
    we go via per-column arrays to control dictionary encoding for
    ``family`` and ``family_params.base_kind`` deterministically.
    """
    columns: dict[str, pa.Array] = {}
    for field in schema:
        col = [row[field.name] for row in rows]
        columns[field.name] = pa.array(col, type=field.type)
    return pa.table(columns, schema=schema)


def write_arrow(
    rows: Sequence[dict[str, Any]],
    path: Path | str,
    *,
    extra_metadata: dict[str, str] | None = None,
    adjacency_size: int = 30 * 30,
) -> None:
    """Write ``rows`` to ``path`` as a single Arrow IPC file.

    Atomic on POSIX: writes to ``path.tmp`` in the same directory and
    ``os.replace`` into place, so a partial write never leaves a
    corrupt file at ``path``.

    Args:
        rows: List of dicts, one per graph. Column names must match
            the schema returned by :func:`data.schema.build_arrow_schema`.
        path: Output path. Parent directory must exist.
        extra_metadata: Additional ``str → str`` metadata to stamp on the
            file. ``schema_version`` is added unconditionally; explicit
            keys here override / supplement.
        adjacency_size: Forwarded to ``build_arrow_schema``. Default 900
            (n=30).

    Raises:
        FileNotFoundError: parent directory missing.
        ValueError: rows fail Arrow type coercion.
    """
    out_path = Path(path)
    parent = out_path.parent
    if not parent.exists():
        raise FileNotFoundError(f"parent directory does not exist: {parent}")

    base_schema = build_arrow_schema(adjacency_size=adjacency_size)
    metadata: dict[bytes, bytes] = {
        _METADATA_KEY_VERSION: SCHEMA_VERSION.encode("ascii"),
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            metadata[k.encode("ascii")] = v.encode("ascii")
    schema = base_schema.with_metadata(metadata)
    table = _table_from_rows(rows, schema)

    # Atomic write: tmpfile in same dir + os.replace.
    fd, tmp_path = tempfile.mkstemp(
        prefix=out_path.name + ".",
        suffix=".tmp",
        dir=parent,
    )
    try:
        with os.fdopen(fd, "wb") as f, paipc.new_file(f, schema) as writer:
            writer.write_table(table)
        os.replace(tmp_path, out_path)
    except BaseException:
        # Best-effort cleanup on any failure (KeyboardInterrupt included).
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_path)
        raise


def _check_schema_version(
    on_disk_metadata: dict[bytes, bytes] | None,
    path: Path,
) -> str:
    """Return the on-disk schema_version after major-compat check.

    Major must match :data:`data.schema.SCHEMA_VERSION` exactly; minor
    may differ (additive-only changes per `docs/DESIGN.md` §Corpus design).
    """
    if on_disk_metadata is None or _METADATA_KEY_VERSION not in on_disk_metadata:
        raise SchemaVersionError(
            on_disk="<missing>",
            expected=SCHEMA_VERSION,
            path=str(path),
        )
    on_disk = on_disk_metadata[_METADATA_KEY_VERSION].decode("ascii")
    on_disk_major, _ = schema_version_tuple(on_disk)
    expected_major, _ = schema_version_tuple(SCHEMA_VERSION)
    if on_disk_major != expected_major:
        raise SchemaVersionError(on_disk=on_disk, expected=SCHEMA_VERSION, path=str(path))
    return on_disk


def read_arrow(path: Path | str) -> pa.Table:
    """Open an Arrow IPC archive with mmap; verify schema version.

    Args:
        path: Path to an Arrow IPC *file* (not stream). The file format
            supports random-access reads, which is what we want for
            stratified sampling.

    Returns:
        The full :class:`pa.Table`. Backed by ``MemoryMappedFile``, so
        Python-side memory tracks only the touched rows.

    Raises:
        SchemaVersionError: ``schema_version`` metadata missing or
            major-mismatch with the in-process :data:`SCHEMA_VERSION`.
        FileNotFoundError / OSError: pyarrow's standard set.
    """
    in_path = Path(path)
    source = pa.memory_map(str(in_path), "r")
    reader = paipc.open_file(source)
    _check_schema_version(reader.schema.metadata, in_path)
    return reader.read_all()


def read_arrow_stratified(
    path: Path | str,
    bucket: int,
    n_rows: int,
    rng: Any,  # numpy.random.Generator; typed loosely to avoid hard import
) -> pa.Table:
    """Sample ``n_rows`` from rows where ``lambda2_bucket == bucket``.

    Used by Phase 2's data loader for bucket-balanced training batches.
    Sampling is *with replacement* if the requested ``n_rows`` exceeds
    the bucket's row count, *without replacement* otherwise. The corpus
    driver in Stage 3 records the realized per-bucket counts in the
    Stage 3 close-out so the caller can size requests appropriately.

    Args:
        path: Archive path.
        bucket: Integer in ``[0, 9]``.
        n_rows: Number of rows to return. Must be > 0.
        rng: ``numpy.random.Generator`` for the row sampling.

    Returns:
        A :class:`pa.Table` of length ``n_rows`` with rows from the
        requested bucket. Column order matches the schema.

    Raises:
        ValueError: ``bucket`` outside ``[0, 9]`` or ``n_rows <= 0``.
    """
    import numpy as np  # local import keeps numpy off the IPC-only paths

    if not (0 <= bucket <= 9):
        raise ValueError(f"bucket must be in [0, 9], got {bucket}")
    if n_rows <= 0:
        raise ValueError(f"n_rows must be > 0, got {n_rows}")

    table = read_arrow(path)
    mask = pc.equal(table["lambda2_bucket"], bucket)
    filtered = table.filter(mask)
    available = len(filtered)
    if available == 0:
        raise ValueError(
            f"bucket {bucket} has zero rows in {path}; "
            "see `docs/DESIGN.md` §Corpus design distribution for which buckets are sparse"
        )
    replace = n_rows > available
    indices = rng.choice(available, size=n_rows, replace=replace)
    return filtered.take(pa.array(np.asarray(indices, dtype=np.int64)))


def read_arrow_stratified_balanced(
    path: Path | str,
    total_rows: int,
    rng: Any,  # numpy.random.Generator; typed loosely to avoid hard import
    *,
    bucket_count: int = 10,
) -> tuple[pa.Table, dict[int, int]]:
    """Sample ``total_rows`` evenly across ``lambda2_bucket`` ∈ ``[0, bucket_count)``.

    The Phase 1 corpus is heavily skewed in the bucket dimension:
    bucket 0 holds 76,820 rows, bucket 5 only 295 (see `docs/DESIGN.md` §Training protocol sampling). Equal-allocation 1K-per-bucket × 10 = 10K
    therefore requires sampling **with replacement** on the rare
    buckets (~3.4× on bucket 5). This is acceptable for training
    (each batch sees a mix of buckets and the model never memorises
    individual graphs at this scale) but the *realised* per-bucket
    counts are returned as a side payload so the caller can record
    them in the run log.

    The allocation per bucket is:

    * ``base = total_rows // bucket_count`` to every bucket
    * the remainder ``total_rows - base * bucket_count`` is
      distributed one extra row to each of the first
      ``remainder`` bucket indices, so the total exactly equals
      ``total_rows``.

    Args:
        path: Arrow archive path.
        total_rows: Number of rows in the returned table. Must be > 0.
        rng: ``numpy.random.Generator`` for the row sampling.
        bucket_count: Number of distinct ``lambda2_bucket`` values
            to sample across; defaults to 10 (the corpus convention).

    Returns:
        ``(table, realised_counts)`` where ``table`` has length
        exactly ``total_rows`` and ``realised_counts`` maps bucket
        index to the number of rows drawn (``with_replacement``
        rows count once per draw — the same source row appearing
        twice contributes 2 to the count).

    Raises:
        ValueError: ``total_rows <= 0`` or ``bucket_count <= 0``.
    """
    import numpy as np  # local import keeps numpy off the IPC-only paths

    if total_rows <= 0:
        raise ValueError(f"total_rows must be > 0, got {total_rows}")
    if bucket_count <= 0:
        raise ValueError(f"bucket_count must be > 0, got {bucket_count}")

    table = read_arrow(path)
    base, remainder = divmod(total_rows, bucket_count)

    chunks: list[pa.Table] = []
    realised: dict[int, int] = {}
    for bucket in range(bucket_count):
        per_bucket = base + (1 if bucket < remainder else 0)
        if per_bucket == 0:
            realised[bucket] = 0
            continue
        mask = pc.equal(table["lambda2_bucket"], bucket)
        filtered = table.filter(mask)
        available = len(filtered)
        if available == 0:
            raise ValueError(
                f"bucket {bucket} has zero rows in {path}; "
                "cannot sample a balanced set including this bucket. "
                "See `docs/DESIGN.md` §Corpus design distribution."
            )
        replace = per_bucket > available
        indices = rng.choice(available, size=per_bucket, replace=replace)
        chunks.append(filtered.take(pa.array(np.asarray(indices, dtype=np.int64))))
        realised[bucket] = per_bucket

    out = pa.concat_tables(chunks)
    return out, realised


__all__ = [
    "SCHEMA_VERSION",
    "SchemaVersionError",
    "read_arrow",
    "read_arrow_stratified",
    "read_arrow_stratified_balanced",
    "write_arrow",
]
