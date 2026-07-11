# Spectral Graph Diffusion

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/cpennetier/spectral-graph-diffusion/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cpennetier/spectral-graph-diffusion/actions/workflows/ci.yml)

**Discrete denoising diffusion for graphs with prescribed algebraic connectivity, with the target enforced by measurement rather than assumed from conditioning.**

> **Research program — verifiable learning and decision systems.**  
> Proposal mechanisms may be heuristic or learned; the structures they produce, their feasibility, and their value remain independently measurable.
>
> **Role of this repository:** learned proposal generation for constrained graph structures.  
> [PatternBoost](https://github.com/cpennetier/spectral-graph-patternboost) ·
> [Graph diffusion](https://github.com/cpennetier/spectral-graph-diffusion) ·
> [Ephemeris Kernel](https://github.com/cpennetier/ephemeris-kernel) ·
> [Epure Arena](https://github.com/cpennetier/epure-arena)

**[Technical report (PDF)](docs/paper.pdf)** ·
**[Model card](MODEL_CARD.md)** ·
**[System design](docs/DESIGN.md)**

## Research question

Can a discrete generative model produce graphs at a prescribed global spectral property—and what does classifier-free guidance actually do when the requested target lies near, inside, or beyond the support of the training distribution?

The target is the Fiedler value

\[
\lambda_2(L_G),
\]

the second-smallest eigenvalue of the graph Laplacian. The denoiser proposes graphs. A native verifier computes the realized target exactly.

## Central finding

Classifier-free guidance does not act as a smooth scalar control knob.

For the reported \(n=30\) run, its behavior separates into three empirical regimes around a critical value \(\lambda_c^\* \approx 9.5\):

| Target regime | Observed behavior under positive guidance |
|---|---|
| Low targets | Collapse toward disconnected, near-empty graphs |
| Middle targets, approximately \(\lambda^\* \in [10,14]\) | Target tracking |
| High targets | Over-amplification toward dense and eventually complete graphs |

A per-step diagnostic explains the split: guidance amplifies the conditional-versus-unconditional edge-present log-probability gap, but the sign and magnitude of that gap change with target support.

The diversity result is equally important. Across the reported CFG sweep,

\[
\frac{H}{2p(1-p)} = 1.000 \pm 0.003,
\]

so pairwise Hamming distance is dominated by edge density. On every higher-order metric measured, intra-cell diversity remains pinned to the Bernoulli-density baseline. At the regime boundary and under extrapolation, guidance primarily **moves the sampled population through structural state space**; near the support center, it is close to informationless.

## What is verified—and what is not

- Generated adjacency matrices are binary, symmetric, and zero-diagonal because the sampling protocol enforces those constraints architecturally.
- This is **not** presented as model-learned validity.
- The Rust verifier is the source of truth for every \(\lambda_2\) comparison.
- The reported results come from one graph size, one training seed, and one trained run.
- No hosted checkpoint is assumed by this README. Commands that consume model artifacts require a locally trained checkpoint.

## Figures

![Target tracking across classifier-free guidance regimes](figures/phase4_target_tracking.png)

*Rendered from [`figures/phase4_target_tracking.pdf`](figures/phase4_target_tracking.pdf); the PDF is the source of record.*

- [Target tracking](figures/phase4_target_tracking.pdf)
- [Conditional–unconditional logit difference](figures/phase4_logit_diff.pdf)
- [Family distribution](figures/phase4_family_distribution.pdf)
- [Population translation / duality analysis](figures/phase4_duality.pdf)
- [Target-adherence and diversity analysis](figures/phase4_pareto.pdf)

Full panels, definitions, and per-cell tables are in the [technical report](docs/paper.pdf).

## Quick start

```bash
git clone https://github.com/cpennetier/spectral-graph-diffusion
cd spectral-graph-diffusion

uv sync --extra dev --extra model
make build
make verify
```

`make verify` is the canonical green-or-red software check. It compiles the Rust + PyO3 verifier and exercises the verifier, data, and model surfaces.

## Reproduction levels

The repository separates software verification from empirical reproduction.

| Goal | Command | What it establishes |
|---|---|---|
| Verify the code paths | `make verify` | Build and test the software artifact |
| Rebuild the corpus | `make data` | Regenerate the deterministic 100K-graph Arrow corpus |
| Exercise training on CPU | `make smoke-prod-cpu` | Run a reduced production-shaped training loop |
| Train the reported model | See `docs/DESIGN.md` | Follow the documented single-T4 training protocol |
| Re-run Phase 4 analyses | `make experiment-all` | Requires a compatible local checkpoint |
| Render report figures | `make figures-phase4` | Regenerate the Phase 4 figure files |
| Compile the report | `make paper-pdf` | Rebuild `docs/paper.pdf` |

The corpus and pipeline are seeded from `0`. Reported full training used one NVIDIA T4 for approximately 7 hours at an approximate compute cost of $4.50. See [`docs/DESIGN.md`](docs/DESIGN.md) for the exact protocol and engineering assumptions.

## Architecture

The system has three layers, each with one source of authority.

```text
synthetic graph generators
          │
          ▼
versioned Arrow corpus
          │
          ▼
JAX / Flax discrete denoiser ─────► candidate graphs
                                           │
                                           ▼
                                  Rust + PyO3 verifier
                                           │
                                           ▼
                                 realized λ₂ and diagnostics
```

### 1. Native verifier

`verifier/` contains a Rust + PyO3 implementation using a native `nalgebra` eigensolver.

Its role is deliberately narrow:

- validate the graph representation;
- compute ground-truth \(\lambda_2\);
- serve batched verification to Python;
- remain independent of the learned model.

Reported batched throughput is approximately 245K graphs/s.

### 2. Versioned data layer

`data/` contains:

- six synthetic graph-generator families;
- the Arrow IPC schema;
- deterministic corpus generation;
- memory-mapped loading;
- corpus versioning and fingerprints.

The reported corpus contains 100,000 graphs at \(n=30\), stratified over generator family and spectral buckets.

### 3. JAX / Flax denoiser

`model/` contains an 8-layer, approximately 25M-parameter graph transformer with:

- an absorbing-MASK discrete diffusion process;
- \(T=500\) ancestral reverse steps;
- classifier-free guidance combined on per-edge logits;
- FiLM conditioning on diffusion time, graph readout, and the spectral target;
- a hard finiteness invariant during sampling.

The complete architecture and training protocol are documented in [`docs/DESIGN.md`](docs/DESIGN.md).

## Repository map

```text
verifier/      Rust + PyO3 spectral verifier
model/         JAX/Flax denoiser, sampler, evaluation, experiments
data/          graph generators, Arrow schema, deterministic corpus
tests/         verifier, data, and model tests
docs/          technical report and system design
experiments/   committed aggregate result extracts
figures/       rendered Phase 4 figures
scripts/       build and experiment utilities
Makefile       canonical build, verification, and reproduction targets
MODEL_CARD.md  model scope, measurements, and limitations
CITATION.cff   software citation metadata
```

## Scope and limitations

- The model is trained and evaluated only at \(n=30\).
- The reported measurements come from one seed and one training run; cross-seed variance is not measured.
- Conditional support is bounded by the training corpus. Only part of the six-family mixture spans the high-\(\lambda_2\) range.
- Positive guidance collapses low targets in the measured regime.
- High targets become increasingly ER-like and then over-amplify toward \(K_{30}\).
- The denoiser does not receive spectral features of the noisy graph as input.
- The conditioning and aggregation design is not fully ablated.
- The model is a research artifact for synthetic graphs, not a production graph-design system.

## Companion experiment

[`spectral-graph-patternboost`](https://github.com/cpennetier/spectral-graph-patternboost) studies an externally measured spectral objective using population-based search and classical local search.

The pairing is intentional:

```text
search-based proposal ─┐
                       ├──► exact spectral measurement
learned proposal ──────┘
```

A direct controlled comparison between the two proposal mechanisms remains future work.

## Citation

```bibtex
@misc{pennetier2026spectralgraphdiffusion,
  author       = {Pennetier, Christophe},
  title        = {Spectral Graph Diffusion:
                  Discrete Denoising Diffusion for Graphs
                  with Prescribed Algebraic Connectivity},
  year         = {2026},
  howpublished = {Technical report and software artifact},
  url          = {https://github.com/cpennetier/spectral-graph-diffusion}
}
```

See [`CITATION.cff`](CITATION.cff) for machine-readable software metadata.

## Acknowledgments

This work builds on DiGress (Vignac et al., ICLR 2023) and MDLM (Sahoo et al., NeurIPS 2024).

## License

MIT — see [LICENSE](LICENSE).  
Copyright © 2026 Christophe Pennetier.
