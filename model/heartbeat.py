"""Background heartbeat writer for long-running unattended training.

The heartbeat is a single ``runs/<run_id>/heartbeat.json`` file
rewritten atomically every ``interval_seconds`` (default 30 s) by
a daemon thread. The user's ``./scripts/status.sh`` SSHes to the
VM and reads it; future tooling can poll without holding a shell.

Schema is versioned (``schema_version: "1.0"``); breaking changes
bump the major. The atomic-write idiom matches
:func:`data.io.write_arrow`: write to ``heartbeat.json.tmp`` in the
same directory, then ``os.replace`` into place — readers never see
a half-written file.

GPU telemetry (``gpu_memory_used_mb``, ``gpu_utilization_pct``) is
collected via :mod:`pynvml` when available and ``None`` otherwise.
The laptop CI path runs CPU-only and the heartbeat must not crash
when NVIDIA libraries are absent — :mod:`pynvml` is imported
lazily inside a try/except.

`docs/DESIGN.md` §Training protocol pins the contract.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import socket
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HEARTBEAT_SCHEMA_VERSION: str = "1.0"
"""Bumped on any breaking change to the heartbeat field set."""

HEARTBEAT_FILENAME: str = "heartbeat.json"

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Optional pynvml. Imported lazily so the module loads cleanly on hosts
# without CUDA drivers (laptop CI, the M2 Pro dev box, etc.).
# ---------------------------------------------------------------------------


def _try_pynvml():
    """Return the initialised pynvml module or ``None`` on any failure."""
    try:
        import pynvml as _pynvml

        _pynvml.nvmlInit()
        return _pynvml
    except Exception:  # broad: pynvml init can fail in many ways on non-GPU hosts
        return None


def _gpu_telemetry(pynvml) -> tuple[int | None, int | None]:
    """Return ``(used_mb, util_pct)`` for GPU 0, or ``(None, None)`` on any error.

    No-op-fast when ``pynvml`` is None. Errors at query time also
    fall through to ``(None, None)`` — the heartbeat is best-effort
    telemetry, not a training-blocking dependency.
    """
    if pynvml is None:
        return None, None
    try:
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        return int(mem.used // (1024 * 1024)), int(util.gpu)
    except Exception:  # broad: best-effort telemetry, never block training
        return None, None


# ---------------------------------------------------------------------------
# Heartbeat
# ---------------------------------------------------------------------------


@dataclass
class _HeartbeatState:
    """Mutable state the foreground updates and the daemon reads.

    Two distinct "best" trackers (Phase 2c follow-up §1.2):

    * ``best_loss`` / ``best_loss_step`` track the lowest *smoothed*
      loss seen step-by-step (window 100 in
      :class:`model.progress.TrainingProgress`). Useful for live
      training UX; not necessarily aligned with a saved checkpoint.
    * ``checkpointed_best_loss`` / ``checkpointed_best_step`` track
      the lowest *per-step* loss seen at a checkpoint cadence
      boundary. Always corresponds to a loadable checkpoint on disk
      (protected from eviction by the Phase 2b Deviation G
      ``should_keep_fn`` mechanism). Phase 3 sampling reads from
      this checkpoint.
    """

    current_step: int = 0
    current_epoch: int = 0
    loss_smoothed_window100: float = float("nan")
    best_loss: float = float("inf")
    best_loss_step: int = 0
    checkpointed_best_loss: float = float("inf")
    checkpointed_best_step: int = 0
    last_checkpoint_path: str | None = None
    elapsed_seconds: int = 0
    eta_seconds: int = 0
    throughput_steps_per_sec: float = 0.0
    status: str = "running"
    error: str | None = None


class Heartbeat:
    """Background writer of ``runs/<run_id>/heartbeat.json``.

    Use as a context manager so the daemon is always shut down
    cleanly (final write captures ``status: "completed"`` or
    ``"failed"`` and the daemon thread joins promptly).
    """

    def __init__(
        self,
        run_dir: Path | str,
        run_id: str,
        total_steps: int,
        total_epochs: int,
        *,
        interval_seconds: float = 30.0,
        write_initial: bool = True,
    ) -> None:
        """Args:
        run_dir: Run directory; created if absent. The heartbeat
            lives at ``<run_dir>/heartbeat.json``.
        run_id: Identifier echoed into every heartbeat (used by
            status.sh to disambiguate concurrent runs).
        total_steps: Optimisation steps the run will do.
        total_epochs: Epochs the run will do.
        interval_seconds: Cadence of background writes.
        write_initial: If True (default), write a "running" frame
            immediately on construction so ``status.sh`` can show
            something even before the first step completes.
        """
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.total_steps = int(total_steps)
        self.total_epochs = int(total_epochs)
        self.interval_seconds = float(interval_seconds)

        self._path = self.run_dir / HEARTBEAT_FILENAME
        self._state = _HeartbeatState()
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_at_iso = self._now_iso()
        self._started_at_perf = time.time()
        self._pynvml = _try_pynvml()
        self._host = self._resolve_host()
        self._pid = os.getpid()

        if write_initial:
            self._write_now()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Spawn the daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._loop,
            name=f"heartbeat[{self.run_id}]",
            daemon=True,
        )
        self._thread.start()

    def stop(self, *, status: str = "completed", error: str | None = None) -> None:
        """Signal the daemon to exit and write a final frame."""
        with self._state_lock:
            self._state.status = status
            self._state.error = error
            if status == "completed":
                # When training succeeds, the user-facing ETA is zero.
                self._state.eta_seconds = 0
                self._state.elapsed_seconds = int(time.time() - self._started_at_perf)
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        # One synchronous final write to capture the terminal state
        # even if the daemon was already napping when we set the
        # event.
        self._write_now()

    def set_status(self, status: str, error: str | None = None) -> None:
        """Update the status without stopping the daemon."""
        with self._state_lock:
            self._state.status = status
            self._state.error = error

    def __enter__(self) -> Heartbeat:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is not None:
            error_summary = f"{exc_type.__name__}: {exc}"
            tb_short = "".join(traceback.format_tb(tb)[-3:])
            self.stop(status="failed", error=f"{error_summary}\n{tb_short}")
        else:
            self.stop(status="completed")

    # ------------------------------------------------------------------
    # Updates from the foreground
    # ------------------------------------------------------------------

    def update(
        self,
        *,
        current_step: int,
        current_epoch: int,
        loss_smoothed: float,
        best_loss: float,
        best_loss_step: int,
        throughput_steps_per_sec: float,
        last_checkpoint_path: Path | str | None = None,
    ) -> None:
        """Update the live state with the latest training metrics.

        Called from the training loop on each progress refresh; the
        daemon publishes whatever the most recent call left behind.
        """
        with self._state_lock:
            self._state.current_step = int(current_step)
            self._state.current_epoch = int(current_epoch)
            self._state.loss_smoothed_window100 = float(loss_smoothed)
            self._state.best_loss = float(best_loss)
            self._state.best_loss_step = int(best_loss_step)
            self._state.throughput_steps_per_sec = float(throughput_steps_per_sec)
            if last_checkpoint_path is not None:
                self._state.last_checkpoint_path = str(last_checkpoint_path)

    def update_checkpointed_best(self, *, loss: float, step: int) -> None:
        """Record the lowest-loss CHECKPOINTED step (Phase 2c follow-up §1.2).

        Called by the training loop after each :class:`CheckpointStore.save`
        whose ``loss`` argument established a new on-disk best. Distinct
        from :meth:`update`'s ``best_loss``, which tracks the smoothed-
        loss tracker over every step (not necessarily a saved
        checkpoint). Phase 3 sampling reads the checkpointed-best.
        """
        with self._state_lock:
            self._state.checkpointed_best_loss = float(loss)
            self._state.checkpointed_best_step = int(step)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @property
    def path(self) -> Path:
        return self._path

    def _resolve_host(self) -> str:
        with contextlib.suppress(OSError):
            return socket.gethostname()
        return "unknown"

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _payload(self) -> dict[str, Any]:
        with self._state_lock:
            s = _HeartbeatState(**self._state.__dict__)

        elapsed = int(time.time() - self._started_at_perf)
        progress = s.current_step / max(self.total_steps, 1)
        if s.throughput_steps_per_sec > 0 and s.current_step < self.total_steps:
            eta_seconds = int((self.total_steps - s.current_step) / s.throughput_steps_per_sec)
        elif s.status == "completed":
            eta_seconds = 0
        else:
            eta_seconds = 0

        gpu_mem, gpu_util = _gpu_telemetry(self._pynvml)
        payload: dict[str, Any] = {
            "schema_version": HEARTBEAT_SCHEMA_VERSION,
            "run_id": self.run_id,
            "host": self._host,
            "pid": self._pid,
            "status": s.status,
            "error": s.error,
            "started_at_iso": self._started_at_iso,
            "updated_at_iso": self._now_iso(),
            "current_step": s.current_step,
            "total_steps": self.total_steps,
            "current_epoch": s.current_epoch,
            "total_epochs": self.total_epochs,
            "progress_pct": round(progress * 100.0, 2),
            "loss_smoothed_window100": s.loss_smoothed_window100,
            "best_loss": s.best_loss,
            "best_loss_step": s.best_loss_step,
            "checkpointed_best_loss": s.checkpointed_best_loss,
            "checkpointed_best_step": s.checkpointed_best_step,
            "last_checkpoint_path": s.last_checkpoint_path,
            "elapsed_seconds": elapsed,
            "eta_seconds": eta_seconds,
            "throughput_steps_per_sec": round(s.throughput_steps_per_sec, 4),
            "gpu_memory_used_mb": gpu_mem,
            "gpu_utilization_pct": gpu_util,
        }
        return payload

    def _write_now(self) -> None:
        """Synchronously write the current state to disk, atomically."""
        try:
            payload = self._payload()
            self._atomic_write(payload)
        except Exception:  # broad: never raise from a background writer
            logger.exception("heartbeat: write failed; continuing")

    def _atomic_write(self, payload: dict[str, Any]) -> None:
        # Pre-clean payload: json.dumps would emit ``NaN`` / ``Infinity``
        # (which strict JSON parsers reject) before our ``default``
        # hook ever fires, so we walk the tree first and replace
        # non-finite floats with None.
        payload = self._sanitise_for_json(payload)
        body = json.dumps(payload, indent=2, sort_keys=True, default=self._json_default)
        fd, tmp_path = tempfile.mkstemp(
            prefix=HEARTBEAT_FILENAME + ".",
            suffix=".tmp",
            dir=self.run_dir,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)
            os.replace(tmp_path, self._path)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp_path)
            raise

    @staticmethod
    def _json_default(obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        return str(obj)

    @classmethod
    def _sanitise_for_json(cls, value: Any) -> Any:
        """Recursively replace non-finite floats with ``None``."""
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: cls._sanitise_for_json(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [cls._sanitise_for_json(v) for v in value]
        return value

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self._write_now()
            # Wait with early-exit when stop is signalled.
            self._stop_event.wait(timeout=self.interval_seconds)


__all__ = [
    "HEARTBEAT_FILENAME",
    "HEARTBEAT_SCHEMA_VERSION",
    "Heartbeat",
]
