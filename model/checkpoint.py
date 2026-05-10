"""Orbax checkpointing for Phase 2b training.

`docs/DESIGN.md` §Training protocol protocol pins the contract. The library is
``orbax-checkpoint`` (the JAX/Flax-blessed format since 2024); the
legacy ``flax.training.checkpoints`` API is deprecated and not used
anywhere in this project.

The state saved per checkpoint is a flat dict:

* ``params``    — nested pytree of jnp.ndarray (model parameters)
* ``opt_state`` — nested pytree of jnp.ndarray (AdamW μ, ν, count)
* ``step``      — int (training step counter)
* ``train_key`` — jnp.ndarray uint32 PRNG key, **as raw key data**

PRNG-key serialisation rule: pass the *raw integer array* form
returned by :func:`jax.random.key_data`, not the typed ``KeyArray``
that :func:`jax.random.key` returns. Orbax cannot serialise wrapped
keys directly. The training loop is responsible for the
``key_data`` ↔ ``wrap_key_data`` conversions at the checkpoint
boundary.

A small JSON sidecar (``step_<NNNN>_metadata.json``) carries
schema-version, git SHA, host fingerprint, and the full config dump.

Determinism guarantee: a resume from step N produces the same
``(state, train_key)`` tuple as a no-kill run at step N. Asserted by
``tests/test_model_checkpoint.py``.

Retention: last-K most recent checkpoints (default 3) plus the best-
by-loss checkpoint. Older checkpoints are deleted by Orbax's
``CheckpointManager`` automatically when the K+1-th save lands.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import orbax.checkpoint as ocp

CHECKPOINT_SCHEMA_VERSION: str = "2b.1"
"""Bumped on any breaking change to the on-disk pytree shape."""

_METADATA_SUFFIX: str = "_metadata.json"
_BEST_STATE_FILENAME: str = "_best.json"
"""Sidecar at the run-directory root tracking the lowest-loss step.

Persists across process restarts so a resumed training run continues
to protect the previously-best checkpoint."""


def _step_dir_name(step: int) -> str:
    """Orbax's default step-directory layout: zero-padded integer."""
    return f"{step}"


def _metadata_path(directory: Path, step: int) -> Path:
    """Path to the JSON sidecar for a given step."""
    return directory / f"step_{step:08d}{_METADATA_SUFFIX}"


class CheckpointStore:
    """Wraps :class:`orbax.checkpoint.CheckpointManager` with retention + sidecar.

    A single instance manages one ``run_id`` directory. Checkpoints
    inside are step-keyed; the latest can be queried via
    :meth:`latest_step` and the best (lowest-loss) via
    :meth:`best_step`.
    """

    def __init__(
        self,
        directory: Path | str,
        *,
        max_to_keep: int = 3,
        keep_best: bool = True,
    ) -> None:
        """Args:
        directory: Root directory for this run's checkpoints. Created
            if it does not exist.
        max_to_keep: Number of most recent checkpoints to retain.
            Older are deleted on the next save.
        keep_best: If True, also retain the lowest-loss checkpoint
            seen so far (in addition to ``max_to_keep`` most recent).
        """
        # Orbax requires an absolute path (it stamps the path into
        # internal manifests; relative paths break across cwd
        # changes). Resolve here so callers can pass relative
        # paths from the CLI without surprises.
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)

        # Best-step tracking is done in-process; Orbax's ``best_fn``
        # changes ``max_to_keep`` semantics from "keep N most-recent"
        # to "keep N best-by-metric" (verified against orbax 0.11.5
        # source). We want both, so we track the best externally and
        # protect that step via ``should_keep_fn``. The state
        # persists across process restarts via ``_best.json``.
        self._best_step: int | None = None
        self._best_loss: float = float("inf")
        self._keep_best = keep_best
        self._load_best_state()

        options = ocp.CheckpointManagerOptions(
            max_to_keep=max_to_keep,
            should_keep_fn=(self._is_protected_step if keep_best else None),
            # Synchronous saves: we want save() to be visible to test
            # assertions immediately. Async I/O introduces a race
            # pytest cannot easily wait on.
            enable_async_checkpointing=False,
        )
        self._mgr = ocp.CheckpointManager(directory=self.directory, options=options)

    def _is_protected_step(self, step: int) -> bool:
        """Closure passed to Orbax: True iff the step is the current best."""
        return self._keep_best and self._best_step is not None and step == self._best_step

    def _best_state_path(self) -> Path:
        return self.directory / _BEST_STATE_FILENAME

    def _load_best_state(self) -> None:
        """Recover ``(_best_step, _best_loss)`` from the sidecar if present."""
        path = self._best_state_path()
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text())
            self._best_step = int(payload["step"])
            self._best_loss = float(payload["loss"])
        except (json.JSONDecodeError, KeyError, ValueError):
            # Corrupt sidecar: treat as missing rather than crash.
            self._best_step = None
            self._best_loss = float("inf")

    def _save_best_state(self) -> None:
        """Persist ``(_best_step, _best_loss)`` to the sidecar."""
        if self._best_step is None:
            return
        self._best_state_path().write_text(
            json.dumps({"step": self._best_step, "loss": self._best_loss}, sort_keys=True)
        )

    # -----------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------

    def save(
        self,
        step: int,
        state: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
        loss: float | None = None,
    ) -> None:
        """Persist ``state`` at ``step`` and optionally write a metadata sidecar.

        Args:
            step: Strictly-monotone training step counter. Orbax
                rejects re-saves at the same step (we surface the
                error rather than silently dropping the save).
            state: Flat dict mapping ``params``, ``opt_state``,
                ``step``, ``train_key`` to JAX-pytree values.
            metadata: Optional sidecar payload (must be JSON-
                serialisable). Written to
                ``directory/step_<NNNN>_metadata.json``.
            loss: Per-step loss recorded for best-by-loss retention.
                If ``None``, this checkpoint is not eligible to be
                kept as ``best``.
        """
        # Update best-step *before* save so retention sees the new
        # protected step in the same call.
        if loss is not None and float(loss) < self._best_loss:
            self._best_loss = float(loss)
            self._best_step = int(step)
            self._save_best_state()

        self._mgr.save(step, args=ocp.args.StandardSave(state))
        self._mgr.wait_until_finished()

        if metadata is not None:
            sidecar = _metadata_path(self.directory, step)
            payload = {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                **metadata,
            }
            sidecar.write_text(json.dumps(payload, indent=2, sort_keys=True))

        # GC orphan sidecars left over from checkpoints Orbax just
        # deleted via max_to_keep retention. Sidecars and step
        # directories have independent lifecycles; without this
        # pass the directory accumulates stale ``step_*_metadata.json``
        # files indefinitely.
        self._cleanup_orphan_sidecars()

    def _cleanup_orphan_sidecars(self) -> None:
        live_steps = set(self.all_steps())
        for path in self.directory.glob(f"step_*{_METADATA_SUFFIX}"):
            stem = path.name.removeprefix("step_").removesuffix(_METADATA_SUFFIX)
            try:
                step = int(stem)
            except ValueError:
                continue
            if step not in live_steps:
                path.unlink(missing_ok=True)

    # -----------------------------------------------------------------
    # Load
    # -----------------------------------------------------------------

    def load(self, step: int, abstract_state: dict[str, Any]) -> dict[str, Any]:
        """Restore the pytree at ``step`` using ``abstract_state`` as the target.

        Args:
            step: The step to restore. Must be one of
                :meth:`all_steps`.
            abstract_state: A pytree with the same structure / shapes
                / dtypes as the saved state. Easiest source: the
                fresh ``init_state`` output before any training step.

        Returns:
            A dict with the same keys as ``abstract_state`` carrying
            the restored values.

        Raises:
            FileNotFoundError: ``step`` is not present.
        """
        if step not in self.all_steps():
            raise FileNotFoundError(
                f"checkpoint step {step} not found in {self.directory}; "
                f"available steps: {sorted(self.all_steps())}"
            )
        return self._mgr.restore(step, args=ocp.args.StandardRestore(abstract_state))

    def load_metadata(self, step: int) -> dict[str, Any]:
        """Read the JSON sidecar for ``step``.

        Returns:
            Parsed JSON content, or an empty dict if the sidecar is
            absent (some checkpoints may have been saved without
            metadata).

        Raises:
            FileNotFoundError: the step's checkpoint directory is
                absent (the sidecar's absence does not raise).
        """
        if step not in self.all_steps():
            raise FileNotFoundError(f"checkpoint step {step} not found in {self.directory}")
        sidecar = _metadata_path(self.directory, step)
        if not sidecar.exists():
            return {}
        return json.loads(sidecar.read_text())

    # -----------------------------------------------------------------
    # Inspection
    # -----------------------------------------------------------------

    def latest_step(self) -> int | None:
        """The highest step index currently on disk, or None if empty."""
        return self._mgr.latest_step()

    def all_steps(self) -> list[int]:
        """All step indices on disk, sorted ascending."""
        return sorted(self._mgr.all_steps())

    def best_step(self) -> int | None:
        """The step with the lowest recorded ``loss`` metric, or None.

        Persisted across process restarts via ``_best.json`` in the
        run directory; a fresh store opened on an existing run
        recovers the previous best step at construction time.
        """
        return self._best_step

    def best_loss(self) -> float | None:
        """The lowest recorded ``loss`` metric, or None if never set.

        Companion to :meth:`best_step`; both are persisted via
        ``_best.json``. Used by the heartbeat (Phase 2c follow-up
        §1.2) to expose the checkpointed-best alongside the
        smoothed-best tracker.
        """
        return None if self._best_step is None else self._best_loss

    # -----------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------

    def close(self) -> None:
        """Flush and release the underlying Orbax manager."""
        self._mgr.close()


def load_state_from_step_dir(
    step_dir: Path | str,
    abstract_state: dict[str, Any],
) -> dict[str, Any]:
    """Restore the four-field training-state pytree from a step directory.

    Phase 3 sampling-time helper (`docs/DESIGN.md` §CFG-guided sampling notes).
    Single source of truth for how the saved state is reconstructed
    from disk: the directory passed in is the *step* directory
    (e.g. ``artifacts/.../checkpoints/52000``), not the parent.

    Args:
        step_dir: Path to one step directory under a run's
            ``checkpoints/`` tree.
        abstract_state: A pytree with the same structure / shapes /
            dtypes as the saved state. The caller is responsible for
            building it (typically via ``init_state``); we do not
            import :mod:`model.train` here to avoid a circular import.

    Returns:
        Dict with keys ``params``, ``opt_state``, ``step``,
        ``train_key`` carrying the restored values.

    Raises:
        FileNotFoundError: ``step_dir`` does not exist or is not the
            expected layout.
        ValueError: ``step_dir.name`` is not a parseable integer step.
    """
    path = Path(step_dir).resolve()
    if not path.exists():
        raise FileNotFoundError(f"checkpoint step directory not found: {path}")
    try:
        step = int(path.name)
    except ValueError as exc:
        raise ValueError(
            f"checkpoint step directory must be named with an integer step; got {path.name!r}"
        ) from exc
    parent = path.parent
    # max_to_keep=1 + keep_best=False makes this a read-only-ish open;
    # we never call save() on this store.
    options = ocp.CheckpointManagerOptions(
        max_to_keep=10_000,
        enable_async_checkpointing=False,
    )
    mgr = ocp.CheckpointManager(directory=parent, options=options)
    if step not in mgr.all_steps():
        raise FileNotFoundError(
            f"step {step} not present in {parent}; available: {sorted(mgr.all_steps())}"
        )
    return mgr.restore(step, args=ocp.args.StandardRestore(abstract_state))


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "CheckpointStore",
    "load_state_from_step_dir",
]
