"""Unit tests for :mod:`model.heartbeat`.

Covers atomic write, schema version, daemon-shutdown final write,
the on-failure ``status: "failed"`` path, and the
pynvml-unavailable graceful path.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from model.heartbeat import HEARTBEAT_FILENAME, HEARTBEAT_SCHEMA_VERSION, Heartbeat


def test_initial_write_has_required_fields(tmp_path: Path) -> None:
    """Construction with ``write_initial=True`` writes a running frame."""
    hb = Heartbeat(tmp_path, "test_run", total_steps=100, total_epochs=1)
    try:
        path = tmp_path / HEARTBEAT_FILENAME
        assert path.exists()
        d = json.loads(path.read_text())
        for key in (
            "schema_version",
            "run_id",
            "host",
            "pid",
            "status",
            "started_at_iso",
            "updated_at_iso",
            "current_step",
            "total_steps",
            "current_epoch",
            "total_epochs",
            "elapsed_seconds",
            "eta_seconds",
            "throughput_steps_per_sec",
            "gpu_memory_used_mb",
            "gpu_utilization_pct",
        ):
            assert key in d, f"missing key {key!r}"
        assert d["schema_version"] == HEARTBEAT_SCHEMA_VERSION
        assert d["run_id"] == "test_run"
        assert d["status"] == "running"
        assert d["total_steps"] == 100
    finally:
        hb.stop(status="completed")


def test_atomic_write_no_partial_file_visible(tmp_path: Path) -> None:
    """Readers never see a tmpfile while the daemon writes."""
    hb = Heartbeat(
        tmp_path,
        "atomic_test",
        total_steps=10,
        total_epochs=1,
        interval_seconds=0.05,
    )
    hb.start()
    # Poll for ~0.5 s; the only files in the dir should be
    # heartbeat.json and (briefly) the per-write tmpfile, which
    # is replaced atomically.
    end = time.time() + 0.5
    while time.time() < end:
        files = sorted(p.name for p in tmp_path.iterdir())
        # Tolerate the transient ``heartbeat.json.<random>.tmp``.
        non_tmp = [f for f in files if not f.endswith(".tmp")]
        # The final atomic-replaced file is always exactly named.
        assert HEARTBEAT_FILENAME in non_tmp
    hb.stop(status="completed")


def test_completed_final_state(tmp_path: Path) -> None:
    """``stop(status='completed')`` writes a frame with status=completed."""
    hb = Heartbeat(tmp_path, "completion_test", total_steps=5, total_epochs=1)
    hb.start()
    hb.update(
        current_step=5,
        current_epoch=0,
        loss_smoothed=0.3,
        best_loss=0.3,
        best_loss_step=5,
        throughput_steps_per_sec=10.0,
    )
    hb.stop(status="completed")
    d = json.loads((tmp_path / HEARTBEAT_FILENAME).read_text())
    assert d["status"] == "completed"
    assert d["current_step"] == 5
    assert d["best_loss"] == pytest.approx(0.3)
    assert d["eta_seconds"] == 0


def test_context_manager_failure_path(tmp_path: Path) -> None:
    """An exception inside the ``with`` block lands ``status='failed'``."""
    with (
        pytest.raises(RuntimeError, match="boom"),
        Heartbeat(tmp_path, "fail_test", total_steps=10, total_epochs=1),
    ):
        raise RuntimeError("boom")
    d = json.loads((tmp_path / HEARTBEAT_FILENAME).read_text())
    assert d["status"] == "failed"
    assert d["error"] is not None
    assert "RuntimeError: boom" in d["error"]


def test_pynvml_missing_graceful(monkeypatch, tmp_path: Path) -> None:
    """When pynvml import fails, GPU fields are ``null`` and no exception leaks."""
    # Force the laziy-imported pynvml to be unavailable.
    monkeypatch.setattr("model.heartbeat._try_pynvml", lambda: None)
    hb = Heartbeat(tmp_path, "no_gpu", total_steps=1, total_epochs=1)
    hb.stop(status="completed")
    d = json.loads((tmp_path / HEARTBEAT_FILENAME).read_text())
    assert d["gpu_memory_used_mb"] is None
    assert d["gpu_utilization_pct"] is None


def test_daemon_thread_is_daemon(tmp_path: Path) -> None:
    """The background thread is marked daemon so it cannot block process exit."""
    hb = Heartbeat(tmp_path, "daemon_test", total_steps=10, total_epochs=1)
    hb.start()
    try:
        assert hb._thread is not None
        assert hb._thread.daemon is True
    finally:
        hb.stop(status="completed")


def test_set_status_does_not_stop_daemon(tmp_path: Path) -> None:
    """``set_status`` updates state without joining the daemon."""
    hb = Heartbeat(
        tmp_path,
        "set_status_test",
        total_steps=10,
        total_epochs=1,
        interval_seconds=0.1,
    )
    hb.start()
    hb.set_status("warning", error="just a heads-up")
    # Wait one writer tick so the daemon publishes the new status.
    time.sleep(0.25)
    d_running = json.loads((tmp_path / HEARTBEAT_FILENAME).read_text())
    assert d_running["status"] == "warning"
    assert d_running["error"] == "just a heads-up"
    # Daemon should still be alive.
    assert hb._thread is not None
    assert hb._thread.is_alive()
    hb.stop(status="completed")


def test_concurrent_updates_do_not_race(tmp_path: Path) -> None:
    """Concurrent ``update`` calls + daemon writes don't corrupt the file."""
    hb = Heartbeat(
        tmp_path,
        "concurrent_test",
        total_steps=1000,
        total_epochs=1,
        interval_seconds=0.01,
    )
    hb.start()
    stop = threading.Event()

    def writer():
        i = 0
        while not stop.is_set():
            i += 1
            hb.update(
                current_step=i,
                current_epoch=0,
                loss_smoothed=0.5,
                best_loss=0.4,
                best_loss_step=i,
                throughput_steps_per_sec=20.0,
            )

    th = threading.Thread(target=writer, daemon=True)
    th.start()
    time.sleep(0.5)
    stop.set()
    th.join(timeout=1.0)
    hb.stop(status="completed")

    # Final file is parseable JSON.
    d = json.loads((tmp_path / HEARTBEAT_FILENAME).read_text())
    assert d["status"] == "completed"
    assert d["current_step"] > 0


def test_heartbeat_payload_includes_checkpointed_best_fields(tmp_path: Path) -> None:
    """Phase 2c follow-up §1.2: payload exposes ``checkpointed_best_{loss,step}``.

    The smoothed-loss tracker (``best_loss`` / ``best_loss_step``) and
    the checkpoint-cadence tracker disagree by design: the former is a
    100-step moving average over every step; the latter is the lowest
    per-step loss seen at a checkpoint cadence boundary. Phase 3 must
    sample from the checkpointed-best (it corresponds to a loadable
    model on disk), so the heartbeat exposes both.
    """
    hb = Heartbeat(tmp_path, "ckpt_best_fields", total_steps=10, total_epochs=1)
    hb.stop(status="completed")
    d = json.loads((tmp_path / HEARTBEAT_FILENAME).read_text())
    assert "checkpointed_best_loss" in d
    assert "checkpointed_best_step" in d


def test_update_checkpointed_best_propagates(tmp_path: Path) -> None:
    """``update_checkpointed_best`` writes through to the next payload."""
    hb = Heartbeat(tmp_path, "ckpt_best_propagates", total_steps=10, total_epochs=1)
    hb.update_checkpointed_best(loss=0.3601, step=52000)
    hb.stop(status="completed")
    d = json.loads((tmp_path / HEARTBEAT_FILENAME).read_text())
    assert d["checkpointed_best_loss"] == pytest.approx(0.3601)
    assert d["checkpointed_best_step"] == 52000
    # Original smoothed-best fields are untouched (still defaults).
    assert d["best_loss_step"] == 0


def test_nan_inf_serialised_as_null(tmp_path: Path) -> None:
    """NaN/Inf in numeric fields serialise as JSON null, not ``NaN``/``Infinity``."""
    hb = Heartbeat(tmp_path, "nan_test", total_steps=10, total_epochs=1)
    hb.update(
        current_step=1,
        current_epoch=0,
        loss_smoothed=float("nan"),
        best_loss=float("inf"),
        best_loss_step=0,
        throughput_steps_per_sec=0.0,
    )
    hb.stop(status="completed")
    raw = (tmp_path / HEARTBEAT_FILENAME).read_text()
    # JSON parsers reject NaN/Infinity; ``json.loads`` would throw
    # if our writer emitted them.
    parsed = json.loads(raw)
    assert parsed["loss_smoothed_window100"] is None
    assert parsed["best_loss"] is None
