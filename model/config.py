"""Single source of truth for Phase 2a model configuration.

Three frozen pytrees:

* :class:`DenoiserConfig` — architectural hyperparameters (n, d_model, …).
  `docs/DESIGN.md` §Denoiser architecture records the rationale for the defaults.
* :class:`DiffusionConfig` — noise schedule (T, schedule kind, eps clip).
  `docs/DESIGN.md` §Denoiser architecture config and `docs/DESIGN.md` §CFG-guided sampling.
* :class:`TrainConfig` — optimiser + smoke-training knobs (lr, batch, epochs).

Every Phase 2a code path consumes a config object; no module hard-codes
``n`` or ``num_edge_classes``. This is the lever that `docs/DESIGN.md` §Denoiser architecture
extensibility relies on: bumping ``num_edge_classes`` from 2 to 3 (or 4) is
a one-line change at the call site, exercised in the unit tests.

The configs are :func:`flax.struct.dataclass` so they are immutable
JAX pytrees and round-trip through ``jax.jit`` cleanly.
"""

from __future__ import annotations

import flax.struct


@flax.struct.dataclass
class DenoiserConfig:
    """Architectural hyperparameters for the graph transformer denoiser.

    Defaults size the model to ~1.5 M params at ``n = 30`` so smoke
    training fits in M2 Pro RAM with batch 16 in under 5 minutes
    (Phase 2a §2.3, §6.2). Phase 2c will scale to ``d_model = 256,
    num_layers = 8`` for full training (~12 M params).
    """

    # Graph dimensions
    n: int = 30
    """Vertex count. Locked at 30 by Phase 1 (corpus n)."""

    num_edge_classes: int = 2
    """Number of *clean* edge classes. The noisy alphabet is this + 1
    (the MASK state). Default 2 (binary edges); unit-tested at 3 to
    exercise the multi-class path (`docs/DESIGN.md` §Denoiser architecture extensibility)."""

    # Transformer dimensions
    num_layers: int = 4
    """Number of GraphTransformerLayer stacks. 4 is the smallest stack
    with two-hop coverage at n=30; smoke-train budget."""

    d_model: int = 128
    """Hidden width for X, E, y embeddings. Must be divisible by
    ``n_heads``."""

    n_heads: int = 4
    """Number of attention heads. ``d_model / n_heads = 32`` per head,
    matching DiGress's QM9 default."""

    d_ff: int = 256
    """Feed-forward hidden width. Standard 2× d_model."""

    dropout: float = 0.1
    """Dropout rate inside the transformer layers. DiGress default."""

    # Conditioning
    p_uncond: float = 0.1
    """Probability of dropping the conditional λ* on each training
    sample (replaced by the sentinel). Ho & Salimans 2022 §3.1
    recommends 0.1–0.2. `docs/DESIGN.md` §CFG-guided sampling."""

    lambda2_uncond_sentinel: float = -1.0
    """Sentinel value injected into the spectral-target embedding for
    the unconditional path. Outside the legitimate λ₂ ∈ [0, n]
    range. `docs/DESIGN.md` §CFG-guided sampling.0."""


@flax.struct.dataclass
class DiffusionConfig:
    """Noise schedule + forward-process parameters.

    Cosine schedule following Nichol & Dhariwal 2021 / MDLM §3.2; the
    closed-form sampler exploits the absorbing-state structure (every
    edge slot is either *stay* or *mask*, never a different clean
    class). See `docs/DESIGN.md` §Denoiser architecture config and `docs/DESIGN.md` §CFG-guided sampling.
    """

    num_diffusion_steps: int = 500
    """Number of forward-process steps. DiGress QM9 default; Phase 2c
    may reduce to 200 if smoke shows fast convergence."""

    schedule: str = "cosine"
    """Noise schedule kind. Only ``"cosine"`` is implemented in Phase
    2a; `docs/DESIGN.md` §Denoiser architecture config."""

    cosine_s: float = 0.008
    """Offset s in the cosine schedule that prevents β_t = 0 at t = 0
    (Nichol & Dhariwal 2021 §3.2)."""

    eps_clip: float = 1e-5
    """β_t is clipped to [eps_clip, 1 - eps_clip] for numerical
    stability."""


@flax.struct.dataclass
class TrainConfig:
    """Smoke-training optimiser + loop hyperparameters.

    Phase 2a default values target the 1K-graph smoke pass that runs in
    ≤ 5 minutes on M2 Pro and produces a final loss ≥ 30 % below
    initial (Phase 2a §6.2). Phase 2b will retune for 10K and Phase 2c
    for 100K.
    """

    learning_rate: float = 3e-4
    """AdamW peak learning rate."""

    weight_decay: float = 0.01
    """AdamW weight decay coefficient."""

    grad_clip: float = 1.0
    """Global-norm gradient clip. Diffusion training is sensitive to
    occasional spikes; 1.0 is the standard."""

    batch_size: int = 16
    """Number of graphs per training step. Smoke fits in M2 Pro RAM."""

    num_epochs: int = 5
    """Number of passes over the smoke corpus."""

    seed: int = 0
    """Master PRNG seed for the training run. Determinism is asserted
    by ``test_smoke_training_deterministic`` (Phase 2a §5)."""

    log_every: int = 10
    """Print loss every N steps during training (also drives the
    structured JSON / TensorBoard logging cadence; Phase 2b)."""

    # ---- Phase 2b: checkpointing + logging knobs --------------------

    checkpoint_every: int = 1000
    """Save an Orbax checkpoint every N optimisation steps. The last
    step of every run is always saved unconditionally regardless of
    this value. `docs/DESIGN.md` §Training protocol protocol."""

    keep_last: int = 3
    """Number of most recent checkpoints to retain on disk. The
    lowest-loss checkpoint is retained additionally regardless of
    age, by ``CheckpointStore``'s ``should_keep_fn``. `docs/DESIGN.md` §Training protocol."""

    log_dir: str | None = None
    """Optional run directory for ``log.jsonl`` + TensorBoard event
    files. ``None`` disables structured logging (only stdout prints
    survive, matching the Phase 2a smoke behaviour). Stored as a
    string so the dataclass remains a JAX-friendly pytree."""

    rss_sample_every: int = 10
    """Sample ``psutil`` RSS every N steps; the previous value is
    reused on intermediate steps. Sampling is cheap (~10 µs) but
    not free, and per-step RSS adds noise without information."""

    # ---- Phase 2c: progress + heartbeat UX --------------------------

    max_steps: int | None = None
    """Optional hard cap on the number of optimisation steps.
    ``None`` (default) lets the run go to ``num_epochs * batches``.
    Used by the logging-UX smoke (``--max-steps 50``) and as an
    emergency early-stop knob; not used in production."""

    progress_print_every: int | None = None
    """Cadence (in steps) at which :class:`model.progress.TrainingProgress`
    refreshes its line. ``None`` (default) means
    ``max(1, total_steps // 500)`` so any run length emits ~500
    progress lines."""

    heartbeat_enabled: bool = True
    """Whether to spawn the background heartbeat writer
    (``runs/<id>/heartbeat.json`` every 30 s). `docs/DESIGN.md` §Training protocol."""

    heartbeat_interval_seconds: float = 30.0
    """Cadence of background heartbeat writes."""


__all__ = ["DenoiserConfig", "DiffusionConfig", "TrainConfig"]
