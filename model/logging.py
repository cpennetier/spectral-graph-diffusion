"""Training-time logging + marginal-predictor baseline.

`docs/DESIGN.md` §Training protocol protocol pins the JSON schema and the TensorBoard
scalar list. Two writers + one numerical helper:

* :class:`JsonlLogger`        — one JSON record per step at
  ``runs/<run_id>/log.jsonl``. Validates JSON-serialisability and
  finite values before writing.
* :class:`TensorBoardLogger`  — scalar summaries written via the
  ``tensorboard`` package's low-level ``EventFileWriter``. No
  TensorFlow / PyTorch dependency.
* :func:`compute_marginal_baseline` — corpus-level constant-predictor
  cross-entropy floor. The trained model must beat this; the
  Phase 1 corpus floor is **0.5669 nats** at ``p_edge = 0.2542``.

Why a custom EventFileWriter wrapper rather than ``flax.metrics.
tensorboard``: the Flax wrapper imports TensorFlow, which would add
a ~700 MB dependency to the project for a few hundred KB of summary
protos. The standalone ``tensorboard`` package (already required for
the TB UI) ships ``EventFileWriter`` and the proto types, which is
all we need.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter

# ---------------------------------------------------------------------------
# JSONL logger
# ---------------------------------------------------------------------------


class JsonlLogger:
    """One JSON-Lines record per training step.

    Each ``log_step`` call validates the record (all values JSON-
    serialisable, all numeric values finite) and appends one line to
    ``<run_dir>/log.jsonl``. Validation is intentionally strict: a
    NaN reaching the log surface indicates a training bug, and the
    log is the wrong place to silently drop it.
    """

    LOG_FILENAME: str = "log.jsonl"

    def __init__(self, run_dir: Path | str) -> None:
        """Args:
        run_dir: Run directory; created if absent. The log file
            ``log.jsonl`` is created in append mode on first write.
        """
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.run_dir / self.LOG_FILENAME
        # Open lazily on first write so the file does not exist on
        # disk until something is actually logged.
        self._fh: Any = None

    def log_step(self, record: Mapping[str, Any]) -> None:
        """Append one record to ``log.jsonl``.

        Raises:
            ValueError: A value is non-finite (NaN / ±Inf) or not
                JSON-serialisable. Surface the bug rather than write
                a corrupt log.
        """
        validated: dict[str, Any] = {}
        for k, v in record.items():
            if isinstance(v, float):
                if not math.isfinite(v):
                    raise ValueError(
                        f"non-finite value for key {k!r}: {v!r} "
                        f"(NaN/Inf in the log surface indicates a "
                        f"training bug; refusing to silently log)"
                    )
                validated[k] = v
            elif isinstance(v, int | str | bool) or v is None:
                validated[k] = v
            elif isinstance(v, list | tuple):
                validated[k] = list(v)
            elif isinstance(v, Mapping):
                validated[k] = dict(v)
            else:
                # Last resort: try str(); if that fails, raise.
                try:
                    validated[k] = json.loads(json.dumps(v))
                except (TypeError, ValueError) as e:
                    raise ValueError(
                        f"value for key {k!r} of type {type(v).__name__} "
                        f"is not JSON-serialisable: {e}"
                    ) from e

        if self._fh is None:
            self._fh = self.log_path.open("a", encoding="utf-8")
        self._fh.write(json.dumps(validated, sort_keys=True))
        self._fh.write("\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> JsonlLogger:
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# TensorBoard logger
# ---------------------------------------------------------------------------


class TensorBoardLogger:
    """Scalar summaries written via tensorboard's EventFileWriter.

    No TensorFlow / PyTorch dependency. Implements the four scalar
    helpers `docs/DESIGN.md` §Training protocol requires (loss, grad_norm, lr,
    rss_mb) plus a generic :meth:`log_scalar`. Histogram support is
    deliberately omitted in Phase 2b — per-layer norms are emitted
    as named scalars (e.g. ``layer_0/grad_norm``) which gives the
    same observability without the HistogramProto bucket logic.
    """

    SUBDIR: str = "tb"

    def __init__(self, run_dir: Path | str) -> None:
        """Args:
        run_dir: Run directory; the TB writer lands in
            ``<run_dir>/tb/``.
        """
        self.run_dir = Path(run_dir)
        self.tb_dir = self.run_dir / self.SUBDIR
        self.tb_dir.mkdir(parents=True, exist_ok=True)
        self._writer = EventFileWriter(str(self.tb_dir))

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """Write a single scalar at ``step``.

        Raises:
            ValueError: ``value`` is non-finite.
        """
        v = float(value)
        if not math.isfinite(v):
            raise ValueError(f"non-finite value for tag {tag!r}: {value!r}")
        summary = summary_pb2.Summary(
            value=[summary_pb2.Summary.Value(tag=tag, simple_value=v)],
        )
        event = event_pb2.Event(
            wall_time=time.time(),
            step=int(step),
            summary=summary,
        )
        self._writer.add_event(event)

    def log_scalars(self, scalars: Mapping[str, float], step: int) -> None:
        """Write multiple scalars at the same step in one event."""
        values = []
        for tag, value in scalars.items():
            v = float(value)
            if not math.isfinite(v):
                raise ValueError(f"non-finite value for tag {tag!r}: {value!r}")
            values.append(summary_pb2.Summary.Value(tag=tag, simple_value=v))
        summary = summary_pb2.Summary(value=values)
        event = event_pb2.Event(
            wall_time=time.time(),
            step=int(step),
            summary=summary,
        )
        self._writer.add_event(event)

    def flush(self) -> None:
        self._writer.flush()

    def close(self) -> None:
        self._writer.close()

    def __enter__(self) -> TensorBoardLogger:
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Marginal-predictor baseline
# ---------------------------------------------------------------------------


def compute_marginal_baseline(
    corpus_path: Path | str,
    *,
    n_rows: int | None = None,
) -> float:
    """Cross-entropy of the constant edge-class predictor over the corpus.

    For a binary-edge corpus, the constant predictor outputs the
    empirical class frequencies ``(p_0, p_1) = (1 - p_edge, p_edge)``
    on every edge slot. Its per-edge cross-entropy versus the true
    labels is the binary entropy ``H(p_edge)`` in nats:

    .. math::

        H = -\\sum_c p_c \\log p_c.

    Any trained model that fails to beat this floor is either
    untrained or buggy. `docs/DESIGN.md` §Training protocol protocol records the
    actual Phase 1 corpus value: ``p_edge = 0.2542`` →
    ``H = 0.5669`` nats.

    Args:
        corpus_path: Arrow archive path.
        n_rows: Optional row limit (use the full corpus if None).
            Useful in tests where the smoke corpus is smaller.

    Returns:
        The cross-entropy floor in nats. Strictly positive for any
        non-degenerate distribution.
    """
    # Local import to keep the model package import-light.
    from data.io import read_arrow

    table = read_arrow(corpus_path)
    if n_rows is not None:
        table = table.slice(0, n_rows)

    n = int(table.column("n")[0].as_py())
    if n < 2:
        raise ValueError(f"corpus n must be >= 2, got {n}")

    edges_per_graph = n * (n - 1) // 2
    total_pairs = len(table) * edges_per_graph

    # n_edges in the corpus is the count of undirected edges per
    # graph (== the number of upper-triangle ones).
    n_edges = table.column("n_edges").to_numpy(zero_copy_only=False)
    total_ones = int(n_edges.sum())
    total_zeros = total_pairs - total_ones

    if total_ones == 0 or total_zeros == 0:
        # Degenerate corpus (all-empty or all-complete). The constant
        # predictor's loss is 0 in this case and any model trivially
        # matches it; surface as a hard zero rather than -inf.
        return 0.0

    p1 = total_ones / total_pairs
    p0 = total_zeros / total_pairs
    return -(p0 * math.log(p0) + p1 * math.log(p1))


__all__ = [
    "JsonlLogger",
    "TensorBoardLogger",
    "compute_marginal_baseline",
]
