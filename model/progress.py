"""tqdm-style training progress reporter for long-running runs.

Written for Phase 2c's GCP T4 production run (10–18 h unattended);
also used by the Phase 2b smoke and the logging-UX smoke. The
output is a single carriage-return-rewritten line in a TTY, and a
one-line-per-update plain stream when stdout is not a TTY (CI,
log-redirected runs). Best-loss tracking uses a moving average
over the last ``best_window`` step losses to avoid oscillating on
single-step noise.

Sample TTY output::

    Epoch 12/30 | step 24,531/60,000 (40.9%) | loss 0.183
    (best 0.176 @ ep10) | 14.3 it/s | elapsed 28m43s | ETA 41m12s

`docs/DESIGN.md` §Training protocol pins the contract.
"""

from __future__ import annotations

import math
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TextIO

# Bright colours for the TTY-only path.
_ANSI_BOLD = "\x1b[1m"
_ANSI_DIM = "\x1b[2m"
_ANSI_RESET = "\x1b[0m"


def _fmt_seconds(seconds: float) -> str:
    """Format wall-clock seconds as a compact human-readable string."""
    if seconds < 0 or math.isnan(seconds):
        return "—"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


@dataclass
class _Best:
    loss: float = float("inf")
    step: int = 0
    epoch: int = 0


@dataclass
class TrainingProgress:
    """Single-line progress reporter with smoothed best-loss tracking.

    Attributes:
        total_steps: Total number of optimisation steps the run will do.
        total_epochs: Total epochs the run will do.
        print_every: Refresh cadence (in steps). When unset, defaults to
            ``max(1, total_steps // 500)`` so a run of any length emits
            ~500 progress lines.
        throughput_window: Number of recent step durations used to
            compute the displayed throughput (default 100).
        best_window: Number of recent step losses used to compute the
            *smoothed* loss tracked as ``best`` (default 100). Mitigates
            picking up a single-step lucky draw as the best.
        stream: Where to write progress lines. Defaults to ``sys.stdout``.
        force_tty: Optional override of the auto TTY detection. ``True``
            forces carriage-return rewriting, ``False`` forces plain-line
            output, ``None`` (default) uses ``stream.isatty()``.
    """

    total_steps: int
    total_epochs: int
    print_every: int | None = None
    throughput_window: int = 100
    best_window: int = 100
    stream: TextIO = field(default_factory=lambda: sys.stdout)
    force_tty: bool | None = None

    # Internal mutable state.
    _start_time: float = field(default=0.0, init=False)
    _step_durations: deque[float] = field(default_factory=deque, init=False)
    _smoothed_losses: deque[float] = field(default_factory=deque, init=False)
    _last_step_time: float = field(default=0.0, init=False)
    _best: _Best = field(default_factory=_Best, init=False)
    _last_step_seen: int = field(default=0, init=False)
    _last_print_step: int = field(default=-1, init=False)
    _is_tty: bool = field(default=False, init=False)
    _resolved_print_every: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        self._is_tty = self.force_tty if self.force_tty is not None else bool(self.stream.isatty())
        if self.print_every is None:
            # Aim for ~500 progress lines over the run regardless of length.
            self._resolved_print_every = max(1, self.total_steps // 500)
        else:
            self._resolved_print_every = max(1, int(self.print_every))

    @property
    def best_loss(self) -> float:
        return self._best.loss

    @property
    def best_step(self) -> int:
        return self._best.step

    @property
    def best_epoch(self) -> int:
        return self._best.epoch

    @property
    def smoothed_loss(self) -> float:
        if not self._smoothed_losses:
            return float("nan")
        return sum(self._smoothed_losses) / len(self._smoothed_losses)

    @property
    def throughput_steps_per_sec(self) -> float:
        if not self._step_durations:
            return 0.0
        avg = sum(self._step_durations) / len(self._step_durations)
        return 1.0 / avg if avg > 0 else 0.0

    def start(self) -> None:
        """Mark the start of the run (sets the elapsed-time origin)."""
        self._start_time = time.time()
        self._last_step_time = self._start_time

    def update(self, step: int, loss: float, epoch: int) -> None:
        """Record one step.

        Args:
            step: The 1-based optimisation step counter.
            loss: The per-step training loss.
            epoch: The 0-based epoch counter (mirrored from the
                training loop).
        """
        if self._start_time == 0.0:
            self.start()
        now = time.time()
        # Record this step's wall time for the throughput average.
        if step != self._last_step_seen:
            duration = now - self._last_step_time
            self._step_durations.append(duration)
            while len(self._step_durations) > self.throughput_window:
                self._step_durations.popleft()
            self._last_step_time = now
            self._last_step_seen = step

        # Smoothed loss + best tracking.
        if math.isfinite(loss):
            self._smoothed_losses.append(float(loss))
            while len(self._smoothed_losses) > self.best_window:
                self._smoothed_losses.popleft()
        smoothed = self.smoothed_loss
        if math.isfinite(smoothed) and smoothed < self._best.loss:
            self._best = _Best(loss=smoothed, step=step, epoch=epoch)

        # Print decision: every Nth step OR a new best.
        new_best = self._best.step == step
        cadence = step % self._resolved_print_every == 0 or step == 1
        is_final = step >= self.total_steps
        if cadence or new_best or is_final:
            self._print_line(step, epoch)

    def finalise(self) -> None:
        """Emit a trailing newline (TTY mode) so the next stdout line lands cleanly."""
        if self._is_tty:
            self.stream.write("\n")
            self.stream.flush()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _print_line(self, step: int, epoch: int) -> None:
        if step == self._last_print_step:
            return
        self._last_print_step = step

        elapsed = time.time() - self._start_time
        rate = self.throughput_steps_per_sec
        remaining = max(self.total_steps - step, 0)
        eta = (remaining / rate) if rate > 0 else float("nan")
        pct = (step / max(self.total_steps, 1)) * 100.0
        smoothed = self.smoothed_loss
        best = self._best

        # Plain (non-TTY / CI / log-redirected) output: one line per
        # update, no ANSI, no carriage return.
        if not self._is_tty:
            line = (
                f"Epoch {epoch + 1}/{self.total_epochs} | "
                f"step {step:,}/{self.total_steps:,} ({pct:.1f}%) | "
                f"loss {smoothed:.4f} (best {best.loss:.4f} @ ep{best.epoch + 1}) | "
                f"{rate:.1f} it/s | "
                f"elapsed {_fmt_seconds(elapsed)} | "
                f"ETA {_fmt_seconds(eta)}"
            )
            self.stream.write(line + "\n")
            self.stream.flush()
            return

        # TTY: bold the loss, dim the metadata, carriage-return rewrite.
        line = (
            f"Epoch {epoch + 1}/{self.total_epochs} | "
            f"step {step:,}/{self.total_steps:,} ({pct:.1f}%) | "
            f"{_ANSI_BOLD}loss {smoothed:.4f}{_ANSI_RESET} "
            f"{_ANSI_DIM}(best {best.loss:.4f} @ ep{best.epoch + 1}){_ANSI_RESET} | "
            f"{rate:.1f} it/s | "
            f"elapsed {_fmt_seconds(elapsed)} | "
            f"ETA {_fmt_seconds(eta)}"
        )
        self.stream.write("\r\x1b[2K" + line)
        self.stream.flush()


__all__ = ["TrainingProgress"]
