"""Arrow IPC schema v1 for the Stage 3 corpus.

Single source of truth: :data:`SCHEMA_VERSION` and
:func:`build_arrow_schema`. The versioning policy lives in `docs/DESIGN.md` §Corpus design;
the column rationale lives in `docs/DESIGN.md` §Corpus design.

The schema is a *contract*. Adding optional columns bumps MINOR
(``1.0`` → ``1.1``). Renaming, removing, or retyping a column bumps
MAJOR (``1.x`` → ``2.0``) and requires a migration script under
:mod:`data.migrations`.
"""

from __future__ import annotations

from typing import Final

import pyarrow as pa

# ---------------------------------------------------------------------------
# Version constant — single source of truth (`docs/DESIGN.md` §Corpus design)
# ---------------------------------------------------------------------------

SCHEMA_VERSION: Final[str] = "1.0"
"""Major.minor version of the on-disk Arrow schema.

Stored verbatim in the Arrow file's top-level metadata under
``b"schema_version"``. :func:`data.io.read_arrow` rejects any archive
whose major component does not match this constant's major; minor
mismatches are tolerated (additive-only changes; `docs/DESIGN.md` §Corpus design
compatibility).

Bump rules:

* Add an optional column with a default value → bump MINOR.
* Rename / remove / retype any column → bump MAJOR + ship a migration
  script ``data/migrations/v<from>_to_v<to>.py``.
"""


def schema_version_tuple(version: str = SCHEMA_VERSION) -> tuple[int, int]:
    """Parse ``"X.Y"`` into ``(X, Y)``. Raises ``ValueError`` on garbage.

    Used by :func:`data.io.read_arrow` to decide whether a v1.0 reader
    can open an archive carrying ``schema_version`` of ``"X.Y"``: yes
    iff ``X`` matches.
    """
    try:
        major, minor = version.split(".", 1)
        return int(major), int(minor)
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"schema_version must be 'MAJOR.MINOR', got {version!r}") from exc


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SchemaVersionError(RuntimeError):
    """Raised by :func:`data.io.read_arrow` on a major-version mismatch.

    Includes both the on-disk version and the in-process version so the
    error message is self-describing in CI logs without requiring the
    reader to grep ``data/schema.py`` to learn what version they are
    running.
    """

    def __init__(self, on_disk: str, expected: str, path: str | None = None) -> None:
        suffix = f" (path={path})" if path else ""
        super().__init__(
            f"Arrow archive schema_version {on_disk!r} is incompatible "
            f"with reader's SCHEMA_VERSION {expected!r}{suffix}. "
            "Major-version mismatch requires a migration "
            "script in data/migrations/. See `docs/DESIGN.md` §Corpus design."
        )
        self.on_disk = on_disk
        self.expected = expected
        self.path = path


# ---------------------------------------------------------------------------
# Schema construction
# ---------------------------------------------------------------------------


# Dictionary-encoded value sets. Listed here (not in the schema literal
# below) so adding a new family or a new edge-swap base is a one-line
# change that bumps MINOR (per `docs/DESIGN.md` §Corpus design).
_FAMILY_VALUES: Final[tuple[str, ...]] = (
    "er",
    "ba",
    "ws",
    "regular",
    "knn_sphere",
    "edge_swap",
)
"""Known generator families. Adding a new entry is MINOR (additive)."""

_BASE_KIND_VALUES: Final[tuple[str, ...]] = ("er",)
"""Known edge-swap base families. ``null`` for non-edge-swap rows."""


def family_values() -> tuple[str, ...]:
    """Return the canonical family-name tuple in dictionary order."""
    return _FAMILY_VALUES


def base_kind_values() -> tuple[str, ...]:
    """Return the canonical edge-swap-base-name tuple."""
    return _BASE_KIND_VALUES


def _family_params_struct() -> pa.StructType:
    """Return the family_params struct type.

    All fields are nullable; only the slots relevant to a row's
    ``family`` are populated. Adding a new field here is a MINOR bump
    (additive).
    """
    return pa.struct(
        [
            pa.field("p", pa.float64(), nullable=True),
            pa.field("m", pa.int32(), nullable=True),
            pa.field("k", pa.int32(), nullable=True),
            pa.field("beta", pa.float64(), nullable=True),
            pa.field("n_swaps", pa.int32(), nullable=True),
            pa.field(
                "base_kind",
                pa.dictionary(pa.int8(), pa.string()),
                nullable=True,
            ),
        ]
    )


def build_arrow_schema(adjacency_size: int = 30 * 30) -> pa.Schema:
    """Build the Arrow IPC schema for the corpus archive.

    Args:
        adjacency_size: Length of the ``adjacency`` binary column in
            bytes. For the v1 corpus this is ``n * n`` with ``n = 30``,
            i.e. 900 bytes per row. Argument exists so the schema is
            re-usable for varying-``n`` archives in a future ADR.

    Returns:
        A :class:`pyarrow.Schema` with the Stage 3 columns. Top-level
        metadata is *not* attached here — the writer adds it via
        ``schema.with_metadata(...)`` so the schema_version,
        root_seed, and verifier_version are stamped at write time.

    See `docs/DESIGN.md` §Corpus design for the column rationale and `docs/DESIGN.md` §Corpus design for
    the versioning contract.
    """
    return pa.schema(
        [
            pa.field("graph_id", pa.uint64(), nullable=False),
            pa.field(
                "family",
                pa.dictionary(pa.int8(), pa.string()),
                nullable=False,
            ),
            pa.field("family_params", _family_params_struct(), nullable=False),
            pa.field("seed", pa.uint64(), nullable=False),
            pa.field("n", pa.uint8(), nullable=False),
            # Fixed-width binary keeps the 900 bytes contiguous and
            # mmap-friendly. pyarrow's binary(size) is fixed-size if
            # size > 0; we pin to adjacency_size = n*n.
            pa.field("adjacency", pa.binary(adjacency_size), nullable=False),
            pa.field("n_edges", pa.uint32(), nullable=False),
            pa.field("is_connected", pa.bool_(), nullable=False),
            pa.field("fiedler_value", pa.float64(), nullable=False),
            pa.field("score_phi", pa.float64(), nullable=False),
            pa.field("min_degree", pa.uint32(), nullable=False),
            pa.field("max_degree", pa.uint32(), nullable=False),
            pa.field("mean_degree", pa.float64(), nullable=False),
            pa.field("lambda2_bucket", pa.uint8(), nullable=False),
        ]
    )


__all__ = [
    "SCHEMA_VERSION",
    "SchemaVersionError",
    "base_kind_values",
    "build_arrow_schema",
    "family_values",
    "schema_version_tuple",
]
