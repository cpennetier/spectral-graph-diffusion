"""Unit tests for :mod:`model.progress`.

Covers TTY-vs-non-TTY rendering, ETA arithmetic, throughput
window, and best-loss smoothing. The integration test (the
`logging-smoke` Makefile target wired into `make verify`) covers
the wired-into-train.py path.
"""

from __future__ import annotations

import io
import re

import pytest

from model.progress import TrainingProgress, _fmt_seconds

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(s: str) -> str:
    return _ANSI_RE.sub("", s)


# ---------------------------------------------------------------------------
# _fmt_seconds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "0s"),
        (5, "5s"),
        (62, "1m02s"),
        (3661, "1h01m01s"),
        (-1, "—"),
        (float("nan"), "—"),
    ],
)
def test_fmt_seconds(seconds: float, expected: str) -> None:
    assert _fmt_seconds(seconds) == expected


# ---------------------------------------------------------------------------
# Plain-stream output (non-TTY)
# ---------------------------------------------------------------------------


def test_plain_stream_emits_one_line_per_print_step() -> None:
    """Non-TTY output is plain newline-terminated lines, no ANSI."""
    buf = io.StringIO()
    p = TrainingProgress(
        total_steps=10,
        total_epochs=1,
        print_every=2,
        stream=buf,
        force_tty=False,
    )
    p.start()
    for step in range(1, 11):
        p.update(step=step, loss=1.0 - 0.05 * step, epoch=0)
    output = buf.getvalue()
    # ``\r`` is TTY-only; plain mode never writes one.
    assert "\r" not in output
    # No ANSI escape codes in plain mode.
    assert "\x1b[" not in output
    # Step 1 is forced; then 2, 4, 6, 8, 10 by cadence; new-best
    # also emits on monotone decrease so every step prints. Total
    # lines = 10.
    lines = [ln for ln in output.splitlines() if ln.strip()]
    assert len(lines) == 10


def test_plain_stream_includes_required_fields() -> None:
    """Every progress line includes the documented metric names."""
    buf = io.StringIO()
    p = TrainingProgress(total_steps=4, total_epochs=2, print_every=1, stream=buf, force_tty=False)
    p.start()
    p.update(step=1, loss=0.5, epoch=0)
    p.update(step=2, loss=0.4, epoch=0)
    line = buf.getvalue().splitlines()[-1]
    for needle in ("Epoch ", "step ", "loss ", "best ", "it/s", "elapsed", "ETA"):
        assert needle in line, f"missing {needle!r} in: {line}"


# ---------------------------------------------------------------------------
# TTY output
# ---------------------------------------------------------------------------


def test_tty_uses_carriage_return_and_clears_line() -> None:
    """TTY output rewrites a single line via \\r + ANSI clear."""
    buf = io.StringIO()
    p = TrainingProgress(total_steps=4, total_epochs=1, print_every=1, stream=buf, force_tty=True)
    p.start()
    p.update(step=1, loss=0.6, epoch=0)
    p.update(step=2, loss=0.5, epoch=0)
    out = buf.getvalue()
    # Carriage return + ANSI 2K clear-line sequence is present.
    assert "\r\x1b[2K" in out
    # finalise() emits a newline so subsequent stdout is clean.
    p.finalise()
    assert buf.getvalue().endswith("\n")


# ---------------------------------------------------------------------------
# Best-loss tracking + throughput
# ---------------------------------------------------------------------------


def test_best_loss_uses_smoothed_window() -> None:
    """Best is tracked on the smoothed (windowed) loss, not raw loss."""
    buf = io.StringIO()
    p = TrainingProgress(
        total_steps=20,
        total_epochs=1,
        print_every=100,  # silence per-step prints; we read state directly
        best_window=3,
        stream=buf,
        force_tty=False,
    )
    p.start()
    # Slowly decreasing losses — smoothed average decreases.
    for i, loss in enumerate([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], start=1):
        p.update(step=i, loss=loss, epoch=0)
    # After 6 steps with window=3, smoothed = mean(0.6, 0.5, 0.4) = 0.5.
    assert p.best_loss == pytest.approx(0.5, abs=1e-6)
    # The best step is the step at which the smoothed minimum was reached.
    assert p.best_step == 6


def test_throughput_uses_recent_window() -> None:
    """Throughput is steps/sec over the recent ``throughput_window`` durations."""
    import time

    buf = io.StringIO()
    p = TrainingProgress(
        total_steps=10,
        total_epochs=1,
        print_every=100,
        throughput_window=2,
        stream=buf,
        force_tty=False,
    )
    p.start()
    # First step: ~10 ms.
    time.sleep(0.01)
    p.update(step=1, loss=0.5, epoch=0)
    # Second step: ~10 ms.
    time.sleep(0.01)
    p.update(step=2, loss=0.5, epoch=0)
    rate = p.throughput_steps_per_sec
    # 2 steps in ~20 ms means ~100 it/s, give it generous slack on
    # CI-busy hosts.
    assert 5 < rate < 1000, f"unexpected throughput {rate}"


# ---------------------------------------------------------------------------
# Print cadence
# ---------------------------------------------------------------------------


def test_print_every_default_aims_for_500_lines() -> None:
    """The default cadence aims for ~500 lines regardless of run length."""
    p = TrainingProgress(total_steps=100_000, total_epochs=1, force_tty=False)
    # 100k / 500 = 200; the cadence resolved to 200.
    assert p._resolved_print_every == 200
    p2 = TrainingProgress(total_steps=10, total_epochs=1, force_tty=False)
    # Floor at 1 (10 / 500 = 0).
    assert p2._resolved_print_every == 1


def test_explicit_print_every_overrides_default() -> None:
    p = TrainingProgress(total_steps=100_000, total_epochs=1, print_every=50, force_tty=False)
    assert p._resolved_print_every == 50
