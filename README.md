# spectral-graph-diffusion

[![arXiv](https://img.shields.io/badge/arXiv-TBD-b31b1b.svg)](https://arxiv.org/abs/TBD)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/cpennetier/spectral-graph-diffusion/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cpennetier/spectral-graph-diffusion/actions/workflows/ci.yml)

Discrete denoising diffusion for graphs with prescribed algebraic
connectivity (Fiedler value λ₂), conditioned via classifier-free
guidance on the clean-graph spectral target.

## Headline results

The release checkpoint generates `n = 30` graphs at prescribed λ₂
with **100 % sample validity** across 55 measurement cells × {32, 64}
samples (≈ 2 240 graphs; every output passes the verifier's symmetry,
zero-diagonal, and binary checks). Empirical sweeps identify a
**regime-flip critical value λ\*_c ≈ 9.5**: below it any positive
guidance weight collapses output to disconnected near-empty graphs;
on `[10, 14]` guidance helps; above 14 guidance over-amplifies
toward `K_30`. The diversity–fidelity Pareto frontier is
**bidirectional** — at the regime boundary λ\* = 10 the classical CFG
trade-off holds (sweet-spot `w = 2`); at λ\* = 12 higher `w` improves
both axes simultaneously; at λ\* = 16 every `w > 0` worsens both.
Companion repository
[`spectral-graph-patternboost`](https://github.com/cpennetier/spectral-graph-patternboost)
solves the same target by local search; head-to-head comparison is
future work.

Full numbers and figures are in the paper at
[`docs/paper.pdf`](docs/paper.pdf).

## Quick start

```bash
git clone https://github.com/cpennetier/spectral-graph-diffusion
cd spectral-graph-diffusion
uv sync --extra dev --extra model
make build         # compiles the Rust + PyO3 verifier into the venv
make verify        # canonical green-or-red, ~3 min
```

To evaluate against the released checkpoint (once hosted at
`huggingface.co/cpennetier/spectral-graph-diffusion-n30`):

```bash
# After downloading the checkpoint to artifacts/2c_prod_*/checkpoints/52000
make evaluate-first-look           # ~100 min on M2 CPU; 12 cells × 64 samples
make experiment-all                # ~10 h on M2 CPU; the full Phase 4 sweep
```

## Reproducing the paper

The pipeline is deterministic from `--seed 0` end-to-end. On a CPU
laptop:

```bash
make data                # ~2 min: regenerate the 100K-graph corpus
make smoke-prod-cpu      # ~30 min: dry-run the production training loop
make experiment-all      # ~10 h:  re-run the three Phase 4 sweeps
make figures-phase4      # render the four publication figures
make paper-pdf           # compile docs/paper.pdf
```

Full GPU training (≈ 7 h, ≈ \$4.50 on a single T4 in `us-west3-b`)
reproduces the released checkpoint from the same seed. The runbook
is in [`docs/DESIGN.md`](docs/DESIGN.md) §Training protocol.

## Architecture

Three layers, each owns one thing: a Rust + PyO3 verifier that
returns ground-truth λ₂ at 245 K graphs/s batched; a Python data
layer that emits a versioned, mmap-able 100K-graph Arrow IPC corpus;
a JAX/Flax denoiser (8-layer graph transformer, 25 M parameters,
three-FiLM conditioning on diffusion time, graph readout, and the
spectral target). Sampling runs ancestral T = 500 reverse steps with
classifier-free guidance combined on per-edge logits at every step
under a hard finiteness invariant. The full design is in
[`docs/DESIGN.md`](docs/DESIGN.md).

## Repository layout

```
verifier/            -- Rust + PyO3 verifier (native nalgebra eigensolver)
model/               -- JAX/Flax denoiser, sampling, evaluation, experiments
data/                -- generators, schema, IO; corpus_v1.arrow lives here
tests/               -- pytest (model + data + verifier surfaces)
docs/
  paper.pdf          -- publication-grade write-up (Typst source: paper.typ)
  DESIGN.md          -- system design and engineering rationale
  figures/           -- Typst sources for the four phase-4 figures
experiments/         -- aggregated phase-3 / phase-4 results.json
figures/             -- rendered phase-4 PDFs (committed)
Makefile             -- canonical run targets
```

## Citation

```bibtex
@misc{pennetier2026spectralgraphdiffusion,
  author       = {Christophe Pennetier},
  title        = {{spectral-graph-diffusion}: Discrete denoising
                  diffusion for graphs with prescribed algebraic
                  connectivity},
  year         = {2026},
  howpublished = {GitHub},
  url          = {https://github.com/cpennetier/spectral-graph-diffusion},
  note         = {arXiv:XXXX.XXXXX (placeholder)}
}
```

See also [`CITATION.cff`](CITATION.cff) for a Citation File Format
record consumable by GitHub and Zenodo.

## License

MIT — see [`LICENSE`](LICENSE). Copyright © 2026 Christophe Pennetier.

## Acknowledgments

This work builds directly on DiGress (Vignac et al., ICLR 2023) and
MDLM (Sahoo et al., NeurIPS 2024). The framing as the generative
counterpart to local search is shared with the author's companion
project
[`spectral-graph-patternboost`](https://github.com/cpennetier/spectral-graph-patternboost).
