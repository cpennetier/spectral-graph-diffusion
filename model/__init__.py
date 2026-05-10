"""Spectrally-conditioned discrete diffusion for graph generation.

Phase 2a public surface:

* :class:`DenoiserConfig`, :class:`DiffusionConfig`, :class:`TrainConfig`
  — frozen pytree configs (see :mod:`model.config`).
* :class:`Denoiser` — graph transformer with three-FiLM conditioning
  (see :mod:`model.gnn`, `docs/DESIGN.md` §Denoiser architecture).
* :class:`DiffusionProcess` — schedule + forward sampling + edge loss
  (see :mod:`model.diffusion`).

Training loop and CLI live in :mod:`model.train`.
"""

from __future__ import annotations

from model.config import DenoiserConfig, DiffusionConfig, TrainConfig
from model.diffusion import DiffusionProcess
from model.gnn import Denoiser

__all__ = [
    "Denoiser",
    "DenoiserConfig",
    "DiffusionConfig",
    "DiffusionProcess",
    "TrainConfig",
]
