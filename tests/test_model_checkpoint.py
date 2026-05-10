"""Orbax checkpoint round-trip + resume tests.

`docs/DESIGN.md` §Training protocol protocol pins the contract:

* Save / load round-trips params, optimizer state, step counter,
  and the master PRNG key bitwise.
* Retention policy keeps last K most-recent + the lowest-loss
  checkpoint; orphan metadata sidecars are GCed alongside.
* Resume from step N produces the same loss trajectory as a
  no-kill run, to within 1e-6 absolute tolerance (Phase 2a's
  determinism invariant).

The resume gate (``test_resume_matches_no_kill_loss_trajectory``)
is the most expensive test in the file (~10 s) — it runs two
short training runs and compares their losses. The remaining
tests use synthetic state to keep pytest's budget manageable.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from model.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointStore,
    load_state_from_step_dir,
)
from model.config import DenoiserConfig, DiffusionConfig, TrainConfig

CORPUS_PATH = Path("data/corpus_v1.arrow")


# ---------------------------------------------------------------------------
# Synthetic state factory
# ---------------------------------------------------------------------------


def _synthetic_state(seed: int = 0) -> dict:
    """Return a flat dict shaped like a real TrainState payload."""
    key = jax.random.key(seed)
    return {
        "params": {
            "layer_0": {"kernel": jnp.array([[1.0, 2.0], [3.0, 4.0]])},
            "layer_1": {"bias": jnp.array([0.1, 0.2, 0.3])},
        },
        "opt_state": {
            "count": jnp.array(seed * 100, dtype=jnp.int32),
            "mu": {"layer_0": {"kernel": jnp.zeros((2, 2))}},
        },
        "step": jnp.array(seed * 100, dtype=jnp.int32),
        "train_key": jax.random.key_data(key),
    }


# ---------------------------------------------------------------------------
# Round-trip tests
# ---------------------------------------------------------------------------


def test_checkpoint_round_trip_params_bitwise(tmp_path: Path) -> None:
    """Saved → loaded params are bitwise-equal to the originals."""
    store = CheckpointStore(tmp_path)
    state = _synthetic_state(seed=42)
    store.save(100, state, loss=0.5)
    store.close()

    store2 = CheckpointStore(tmp_path)
    restored = store2.load(100, abstract_state=state)
    assert np.array_equal(
        restored["params"]["layer_0"]["kernel"],
        state["params"]["layer_0"]["kernel"],
    )
    assert np.array_equal(
        restored["params"]["layer_1"]["bias"],
        state["params"]["layer_1"]["bias"],
    )


def test_checkpoint_round_trip_optimizer_state(tmp_path: Path) -> None:
    """Saved → loaded optimizer state matches the originals."""
    store = CheckpointStore(tmp_path)
    state = _synthetic_state(seed=7)
    state["opt_state"]["count"] = jnp.array(12345, dtype=jnp.int32)
    state["opt_state"]["mu"]["layer_0"]["kernel"] = jnp.array([[5.0, 6.0], [7.0, 8.0]])
    store.save(50, state, loss=0.3)
    store.close()

    store2 = CheckpointStore(tmp_path)
    restored = store2.load(50, abstract_state=state)
    assert int(restored["opt_state"]["count"]) == 12345
    assert np.array_equal(
        restored["opt_state"]["mu"]["layer_0"]["kernel"],
        state["opt_state"]["mu"]["layer_0"]["kernel"],
    )


def test_checkpoint_round_trip_step_counter(tmp_path: Path) -> None:
    """The step counter survives the round-trip exactly."""
    store = CheckpointStore(tmp_path)
    state = _synthetic_state()
    state["step"] = jnp.array(987, dtype=jnp.int32)
    store.save(987, state)
    store.close()

    store2 = CheckpointStore(tmp_path)
    restored = store2.load(987, abstract_state=state)
    assert int(restored["step"]) == 987


def test_checkpoint_round_trip_rng_key(tmp_path: Path) -> None:
    """The PRNG key data round-trips bitwise."""
    store = CheckpointStore(tmp_path)
    state = _synthetic_state(seed=123)
    saved_key = state["train_key"]
    store.save(1, state)
    store.close()

    store2 = CheckpointStore(tmp_path)
    restored = store2.load(1, abstract_state=state)
    assert np.array_equal(restored["train_key"], saved_key)
    # And the wrapped key produced from the round-trip is functionally
    # equal: same `random.split` produces the same outputs.
    k_orig = jax.random.wrap_key_data(saved_key)
    k_round = jax.random.wrap_key_data(restored["train_key"])
    a, b = jax.random.split(k_orig)
    c, d = jax.random.split(k_round)
    assert np.array_equal(jax.random.key_data(a), jax.random.key_data(c))
    assert np.array_equal(jax.random.key_data(b), jax.random.key_data(d))


def test_checkpoint_load_nonexistent_raises_clean_error(tmp_path: Path) -> None:
    """Loading a step that was never saved raises FileNotFoundError, not garbage."""
    store = CheckpointStore(tmp_path)
    state = _synthetic_state()
    with pytest.raises(FileNotFoundError, match="step 999 not found"):
        store.load(999, abstract_state=state)


# ---------------------------------------------------------------------------
# Retention tests
# ---------------------------------------------------------------------------


def test_checkpoint_retention_keeps_last_k(tmp_path: Path) -> None:
    """With keep_best=False, exactly K most-recent checkpoints survive."""
    store = CheckpointStore(tmp_path, max_to_keep=3, keep_best=False)
    state = _synthetic_state()
    for s in [10, 20, 30, 40, 50]:
        store.save(s, state)
    assert sorted(store.all_steps()) == [30, 40, 50]
    store.close()


def test_checkpoint_best_by_loss_kept(tmp_path: Path) -> None:
    """The lowest-loss step is retained beyond the recency window."""
    store = CheckpointStore(tmp_path, max_to_keep=2, keep_best=True)
    state = _synthetic_state()
    # Best is step 20 (loss 0.3); steps 30, 40 keep going up.
    for s, ls in [(10, 0.5), (20, 0.3), (30, 0.7), (40, 0.6)]:
        store.save(s, state, loss=ls)
    # Final retained: max_to_keep=2 most-recent (30, 40) + best (20).
    assert set(store.all_steps()) == {20, 30, 40}
    assert store.best_step() == 20


def test_keep_last_protects_best_at_long_distance(tmp_path: Path) -> None:
    """Phase 2c follow-up §1.2 pin test for Phase 2b Deviation G.

    The Phase 2c production run on T4 saved 36 checkpoints (cadence
    every 2,000 steps over 72,000 steps). The lowest-loss checkpoint
    landed at step 52,000; the rolling ``keep_last=5`` window had
    moved 10 cadences past that by the time training ended. The
    ``should_keep_fn`` mechanism must keep step 52,000 alive even
    when it is far outside the rolling window.

    This test pins the behaviour at production scale: best at step 1,
    then 30 more cadences that would otherwise evict it.
    """
    store = CheckpointStore(tmp_path, max_to_keep=5, keep_best=True)
    state = _synthetic_state()
    # Best at step 1 (loss 0.1); subsequent steps strictly worse.
    store.save(1, state, loss=0.1)
    for s in range(2, 32):
        store.save(s, state, loss=0.5 + s * 0.001)
    on_disk = set(store.all_steps())
    # Rolling window: steps 27–31 (the 5 most recent).
    assert {27, 28, 29, 30, 31}.issubset(on_disk), f"rolling window missing in {on_disk}"
    # Protected best at step 1 must still be on disk.
    assert 1 in on_disk, f"best step 1 was evicted: {on_disk}"
    assert store.best_step() == 1
    store.close()


def test_protected_best_persists_across_close_reopen_and_eviction(tmp_path: Path) -> None:
    """Phase 2c follow-up §1.2 pin test: ``_best.json`` survives reopen + eviction.

    The Phase 2b Deviation G design persists ``_best_step`` across
    process restarts via ``_best.json``. Reopening the store on an
    existing directory must (a) recover the best pointer and
    (b) continue protecting it from eviction by the rolling window.
    Reopening was already pinned by
    ``test_checkpoint_best_state_persists_across_restart``; this
    extends that to confirm protection survives further saves on the
    reopened store.
    """
    store = CheckpointStore(tmp_path, max_to_keep=3, keep_best=True)
    state = _synthetic_state()
    store.save(5, state, loss=0.05)  # the eventual all-time best
    for s in [10, 15, 20]:
        store.save(s, state, loss=0.5)
    assert store.best_step() == 5
    store.close()

    store2 = CheckpointStore(tmp_path, max_to_keep=3, keep_best=True)
    assert store2.best_step() == 5  # recovered from sidecar
    # Push the rolling window well past step 5; protection must hold.
    for s in [25, 30, 35, 40, 45, 50]:
        store2.save(s, state, loss=0.4)
    on_disk = set(store2.all_steps())
    assert 5 in on_disk, f"best evicted after reopen + further saves: {on_disk}"
    assert {40, 45, 50}.issubset(on_disk), f"rolling window broken: {on_disk}"
    store2.close()


def test_best_overtaken_releases_protection(tmp_path: Path) -> None:
    """Phase 2c follow-up §1.2 pin test: when a new best lands, the old loses protection.

    Once ``loss_new < _best_loss``, ``_best_step`` flips to the new
    step and the old step becomes eligible for normal rolling-window
    eviction. This is the *intended* behaviour and is what allowed
    the Phase 2c run to keep step 52,000 (loss 0.3601) instead of an
    earlier-but-worse step.
    """
    store = CheckpointStore(tmp_path, max_to_keep=2, keep_best=True)
    state = _synthetic_state()
    store.save(1, state, loss=0.5)  # initial best
    assert store.best_step() == 1
    store.save(2, state, loss=0.3)  # new best supersedes step 1
    assert store.best_step() == 2
    # Step 1 is no longer protected; rolling window of 2 should evict it
    # once two more saves land beyond it.
    store.save(3, state, loss=0.4)
    store.save(4, state, loss=0.4)
    on_disk = set(store.all_steps())
    assert 1 not in on_disk, f"step 1 should have been evicted: {on_disk}"
    assert 2 in on_disk, f"new best step 2 must be protected: {on_disk}"
    assert {3, 4}.issubset(on_disk), f"rolling window broken: {on_disk}"
    store.close()


def test_checkpoint_best_state_persists_across_restart(tmp_path: Path) -> None:
    """Reopening a store on an existing directory recovers the best step."""
    store = CheckpointStore(tmp_path, max_to_keep=3, keep_best=True)
    state = _synthetic_state()
    for s, ls in [(10, 0.7), (20, 0.2), (30, 0.5)]:
        store.save(s, state, loss=ls)
    assert store.best_step() == 20
    store.close()

    # Reopen — _best.json should restore the best pointer.
    store2 = CheckpointStore(tmp_path, max_to_keep=3, keep_best=True)
    assert store2.best_step() == 20
    store2.close()


def test_metadata_sidecar_round_trip(tmp_path: Path) -> None:
    """The JSON sidecar is written, loadable, and stamped with schema_version."""
    store = CheckpointStore(tmp_path)
    state = _synthetic_state()
    store.save(
        7,
        state,
        metadata={"git_sha": "abc1234", "host": {"node": "test-host"}},
        loss=0.4,
    )
    md = store.load_metadata(7)
    assert md["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert md["git_sha"] == "abc1234"
    assert md["host"]["node"] == "test-host"
    store.close()


def test_orphan_sidecars_gced_after_retention(tmp_path: Path) -> None:
    """When a checkpoint is deleted by max_to_keep, its sidecar is too."""
    store = CheckpointStore(tmp_path, max_to_keep=2, keep_best=False)
    state = _synthetic_state()
    for s in [10, 20, 30]:
        store.save(s, state, metadata={"step": s})
    # After the last save: only 20 and 30 remain on disk.
    sidecars = sorted(p.name for p in tmp_path.glob("step_*_metadata.json"))
    assert sidecars == [
        "step_00000020_metadata.json",
        "step_00000030_metadata.json",
    ]
    store.close()


# ---------------------------------------------------------------------------
# Resume gate (real training mini-run)
# ---------------------------------------------------------------------------
#
# Only the resume test below needs the real corpus; the round-trip
# and retention tests above use synthetic state and run in any
# environment. Module-level pytestmark would skip the synthetic
# tests too (and was — caught by Phase 2b CI), so we apply skipif
# per-test instead.

_REQUIRES_CORPUS = pytest.mark.skipif(
    not CORPUS_PATH.exists(),
    reason=f"{CORPUS_PATH} missing; run `make data` (or `make data-smoke`) first",
)


def _resume_train_cfg() -> tuple[DenoiserConfig, DiffusionConfig, TrainConfig]:
    """Tiny config sized for fast pytest budget (≤ 10 s)."""
    cfg = DenoiserConfig(num_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0)
    diff = DiffusionConfig(num_diffusion_steps=50)
    # 64 graphs / batch 8 = 8 steps per epoch; 4 epochs = 32 steps total.
    # checkpoint_every=8 → 4 saves; we kill after the 2nd save (step 16)
    # and resume to step 32.
    train = TrainConfig(
        num_epochs=4,
        batch_size=8,
        seed=0,
        log_every=10_000,  # silence per-step prints
        checkpoint_every=8,
        keep_last=10,
    )
    return cfg, diff, train


@_REQUIRES_CORPUS
def test_resume_matches_no_kill_loss_trajectory(tmp_path: Path) -> None:
    """Kill at step N, resume, run to 2N → losses match no-kill run."""
    from model.train import run_smoke_training

    cfg, diff, train = _resume_train_cfg()

    # Run 1: no-kill, full 32 steps.
    no_kill = run_smoke_training(
        CORPUS_PATH,
        size=64,
        cfg=cfg,
        diff_cfg=diff,
        train_cfg=train,
        log_dir=tmp_path / "no_kill",
    )
    full_losses = np.asarray(no_kill["losses"])

    # Run 2a: stop at 2 epochs (16 steps).
    train_a = train.replace(num_epochs=2)
    run_a = run_smoke_training(
        CORPUS_PATH,
        size=64,
        cfg=cfg,
        diff_cfg=diff,
        train_cfg=train_a,
        log_dir=tmp_path / "kill",
    )
    losses_a = np.asarray(run_a["losses"])
    assert losses_a.shape[0] == 16

    # Run 2b: resume from the last checkpoint of run 2a, continue 2 more epochs.
    resume_dir = tmp_path / "kill" / "checkpoints"
    latest_step = max(int(p.name) for p in resume_dir.iterdir() if p.is_dir() and p.name.isdigit())
    assert latest_step == 16, f"expected last checkpoint at 16, got {latest_step}"
    train_b = train.replace(num_epochs=2)
    run_b = run_smoke_training(
        CORPUS_PATH,
        size=64,
        cfg=cfg,
        diff_cfg=diff,
        train_cfg=train_b,
        log_dir=tmp_path / "kill",
        resume_from=resume_dir / str(latest_step),
    )
    losses_b = np.asarray(run_b["losses"])
    assert losses_b.shape[0] == 16

    resumed = np.concatenate([losses_a, losses_b])
    np.testing.assert_allclose(
        resumed,
        full_losses,
        atol=1e-6,
        err_msg=(
            "resume must reproduce the no-kill loss trajectory; "
            f"max abs diff = {float(np.max(np.abs(resumed - full_losses))):.2e}"
        ),
    )


# ---------------------------------------------------------------------------
# Best-state corruption tolerance
# ---------------------------------------------------------------------------


def test_relative_path_resolves_to_absolute(tmp_path: Path, monkeypatch) -> None:
    """A relative directory works without surprises (Orbax needs absolute).

    Reproduces the bug observed during the Phase 2b 10K capstone:
    invoking the training CLI with ``--output runs/<id>`` (a
    relative path) caused Orbax to raise ``ValueError: Checkpoint
    path should be absolute`` at the first save (step 200, the
    first checkpoint cadence). The fix in CheckpointStore is to
    resolve() the directory at construction time.
    """
    monkeypatch.chdir(tmp_path)
    rel = Path("runs/test_relative")
    store = CheckpointStore(rel, max_to_keep=2)
    state = _synthetic_state()
    # Save and load round-trip; the underlying directory must be
    # the resolved absolute form.
    store.save(1, state, loss=0.5)
    assert store.directory.is_absolute()
    restored = store.load(1, abstract_state=state)
    assert np.array_equal(
        restored["params"]["layer_0"]["kernel"],
        state["params"]["layer_0"]["kernel"],
    )
    store.close()


def test_load_state_from_step_dir_round_trip(tmp_path: Path) -> None:
    """Phase 3 sampling-time helper: restore from a step directory directly.

    Saves a synthetic state at step 100 in ``tmp_path/checkpoints/100``,
    then ``load_state_from_step_dir`` reconstructs the same state when
    pointed at the *step* directory (not the parent). This is the
    single-source-of-truth restore path used by ``model.evaluate`` to
    consume the production checkpoint at
    ``artifacts/.../checkpoints/52000``.
    """
    ckpt_root = tmp_path / "checkpoints"
    store = CheckpointStore(ckpt_root, max_to_keep=3)
    state = _synthetic_state(seed=11)
    store.save(100, state, loss=0.42)
    store.close()

    step_dir = ckpt_root / "100"
    assert step_dir.exists()
    restored = load_state_from_step_dir(step_dir, abstract_state=state)
    # The restored ``step`` field carries the value originally in the
    # state pytree (1100 from _synthetic_state(seed=11)), not the Orbax
    # save-step (100). The two are independent.
    assert int(restored["step"]) == int(state["step"])
    assert np.array_equal(
        restored["params"]["layer_0"]["kernel"],
        state["params"]["layer_0"]["kernel"],
    )
    # Bad path → FileNotFoundError; bad name → ValueError.
    with pytest.raises(FileNotFoundError, match="not found"):
        load_state_from_step_dir(ckpt_root / "9999", abstract_state=state)
    bogus = ckpt_root / "not-an-int"
    bogus.mkdir()
    with pytest.raises(ValueError, match="integer step"):
        load_state_from_step_dir(bogus, abstract_state=state)


def test_corrupt_best_json_does_not_raise(tmp_path: Path) -> None:
    """A garbled _best.json reverts to "no best known" rather than crashing."""
    store = CheckpointStore(tmp_path)
    state = _synthetic_state()
    store.save(1, state, loss=0.5)
    store.close()

    # Corrupt the sidecar.
    (tmp_path / "_best.json").write_text("not valid json {")

    # Reopening should be silent and start fresh.
    store2 = CheckpointStore(tmp_path)
    assert store2.best_step() is None
    # And further saves still work.
    store2.save(2, state, loss=0.3)
    assert store2.best_step() == 2
    # ... persisting the new pointer again.
    payload = json.loads((tmp_path / "_best.json").read_text())
    assert payload["step"] == 2
    store2.close()
