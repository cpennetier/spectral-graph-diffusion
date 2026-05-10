# Model card — spectral-graph-diffusion-n30

This card follows the structure of Mitchell et al., *Model Cards for
Model Reporting* (FAT* 2019, [arXiv:1810.03993](https://arxiv.org/abs/1810.03993)).

## Model details

- **Name.** `spectral-graph-diffusion-n30`
- **Author.** Christophe Pennetier (cpennetier@gmail.com).
- **Date.** Trained 2026-05-03; checkpoint released with the v1.0.0 tag
  on 2026-05-09.
- **Type.** Conditional discrete-state denoising diffusion model
  (absorbing-MASK alphabet) for binary symmetric adjacency matrices on
  `n = 30` vertices.
- **Architecture.** Eight-layer graph transformer (`d_model = 256`,
  4 attention heads, PNA aggregator) with three independent FiLM
  conditioning channels (diffusion-time `t`, graph readout `y`,
  spectral target `λ*₂`). Total trainable parameters: **25.0 M**.
  See `docs/DESIGN.md` §Denoiser architecture for the full diagram.
- **Training data.** 100 000 graphs at `n = 30`, stratified across
  six generator families (Erdős–Rényi, Barabási–Albert,
  Watts–Strogatz, k-regular, KNN-on-sphere, edge-swap-from-ER) and
  ten equal-width λ₂ buckets over `[0, 30]`. Family-exact (~16 667
  graphs/family); bucket distribution best-effort with sparse cells
  documented. Single Arrow IPC v1 archive at `data/corpus_v1.arrow`,
  byte-deterministic from `--root-seed 0`.
- **Training protocol.** MDLM-style absorbing-state discrete diffusion
  (T = 500, cosine ᾱ schedule); classifier-free guidance via a sentinel
  λ_∅ = −1.0 fed through the same FiLM channel on a `p_uncond = 0.1`
  fraction of training samples; AdamW with cosine LR schedule and
  warmup; `seed = 0`. See `docs/DESIGN.md` §Training protocol for the
  full hyperparameter table and the math.
- **Compute.** Trained on a single Google Cloud `n1-standard-8` VM
  with one NVIDIA T4 (16 GB GPU) in zone `us-west3-b`. Best
  checkpointed loss **0.3601 nats** at step 52 000 (the released
  checkpoint), against the corpus marginal-edge baseline of
  0.5669 nats — 36.5 % below baseline. Wall-clock to best
  checkpoint ≈ 7 h, total cost ≈ \$4.50.
- **License.** MIT (see [`LICENSE`](LICENSE)).
- **Cite.** [`CITATION.cff`](CITATION.cff) and the accompanying paper
  ([`docs/paper.pdf`](docs/paper.pdf)).

## Intended use

- **Primary use.** Research and educational use: studying the
  generative behaviour of discrete diffusion models conditioned on a
  spectral graph property, and reproducing the empirical results
  reported in the paper (regime flip, mechanism diagnostic,
  population-level structural response, family attribution).
- **Primary users.** Researchers in graph machine learning, discrete
  diffusion, spectral graph theory, and combinatorial structure
  generation.
- **Out-of-scope use.**
  - Production decisions of any kind.
  - Generation of graphs at sizes other than `n = 30`. The model is
    trained on a single graph size and contains no architectural
    inductive bias for size generalisation.
  - Application to real-world social-network, molecular, or biological
    graph data. The training corpus is entirely synthetic; transfer to
    out-of-distribution structure is not characterised.
  - Any setting where the failure modes documented in §Limitations
    below could cause harm (e.g., the low-target collapse regime
    silently produces empty graphs).

## Performance

The release checkpoint was evaluated on three sweeps comprising
55 measurement cells × {32, 64} samples ≈ 2 240 generated graphs.
All numbers below are reproducible by checking out tag v1.0.0 and
running `make experiment-all` (≈ 10 h on Apple M2 Pro CPU) against
the trained checkpoint.

| Property | Value |
|---|---|
| Best training loss | **0.3601 nats** (step 52 000) |
| Marginal-edge baseline (corpus) | 0.5669 nats |
| Sample validity (symmetry, zero diagonal, binary) | enforced architecturally by the sampling protocol (no model-learned validity claimed) |
| Connectedness within tracking regime λ\* ∈ [10, 14] | 100 % |
| Regime-flip critical value λ\*_c | **≈ 9.5** |
| Family-classifier CV accuracy (10-fold, six features) | 0.8517 ± 0.0020 |
| Family attribution at λ\* ≥ 10, all w | 32 / 32 ER (mean top-class prob 0.93–0.99) |
| Sweet-spot guidance weight at λ\* = 10 | **w = 2** (gap 0.83, edge density ≈ 0.58) |
| Pair-level Hamming `H / 2p(1−p)` across all 15 Pareto-sweep cells | 1.000 ± 0.003 (Hamming is a density proxy, not a structural-diversity metric) |
| Cross-w cell-separation vs intra-cell spread (higher-order metrics) | 1.3–2.5× at λ\* = 10 and λ\* = 16; ≈ 1× at λ\* = 12 |

The headline qualitative finding is that classifier-free guidance has
**three regimes** — guided collapse below λ\*_c, guided tracking on
[10, 14], and guidance-driven over-amplification toward `K_30` for
λ\* ≥ 16. A per-step diagnostic of the conditional-vs-unconditional
edge-present log-probability gap (paper §6.2) explains the split:
guidance amplifies the gap, whose sign and magnitude vary with
target support. Higher-order structural analysis (paper §6.4) shows
that intra-cell diversity is Bernoulli-density-pinned on every
metric measured (pair Hamming, triangle counts, sorted degree
sequence, top Laplacian eigenvalues), while CFG translates the
sampled population through structural state space at the regime
boundary and at extrapolation; at the support-centre guidance is
near-informationless. The earlier "bidirectional Pareto"
interpretation does not survive density normalisation; what we
observe is density movement plus population translation. See the
paper §6 for the full panels and per-cell tables.

## Limitations

- **Single graph size.** `n = 30`. Performance at other sizes is
  uncharacterised.
- **Single seed, single training run.** The reported Phase 4 numbers
  come from one trained checkpoint at one seed. Variance across seeds
  is unmeasured. Multi-seed training is the first item in the paper's
  §Future work.
- **Conditional support is bounded by the corpus.** Among the six
  training families, only Erdős–Rényi spans the full λ₂ range at
  `n = 30`; BA tops out near λ₂ ≈ 11.1, WS at 5.7, edge-swap at 3.2,
  KNN-on-sphere at 3.2, k-regular at 1.3. Targets above the supported
  range produce ER-like outputs by construction; targets above
  λ\* ≈ 16 over-amplify toward `K_30`. The fix is corpus extension
  (Margulis–Gabber–Galil, Ramanujan, complement-of-sparse), not a
  sampler change.
- **Low-target collapse is a measured limitation, not a bug.** At
  λ\* ∈ {4, 6}, any positive guidance weight produces near-empty,
  disconnected graphs (achieved λ₂ = 0; edge density ≤ 4 %). The
  unconditional path (`w = 0`) handles low targets correctly.
- **No spectral feature input on the noisy graph.** Unlike DiGress,
  the denoiser does not see eigenvalues of `L(z^t)` as inputs; the
  spectral signal is purely a target condition. Combining the two
  designs is a clean future ablation.
- **Single hub layout.** The PNA aggregator and FiLM-on-graph-readout
  are not ablated. The paper does not characterise sensitivity to the
  three-channel FiLM design.

## Ethical considerations

- **Data.** All training data is synthetic, drawn from six classical
  random-graph generator families; no personal, biological, or
  proprietary data is involved.
- **Dual-use.** No identified dual-use concern. The model generates
  abstract graphs with prescribed connectivity; it is not a substitute
  for a network-design or routing system.
- **Bias.** Bias relative to graph families that do not appear in the
  six-family corpus is undefined; see §Limitations.

## Reproducibility

- **Determinism.** With `seed = 0`, the same corpus archive (byte-
  identical from `make data`), and the same training protocol, the
  loss curve to step 52 000 reproduces to the precision documented in
  `docs/DESIGN.md` §Engineering discipline. Sampling against the
  released checkpoint is byte-deterministic per `(checkpoint, seed,
  internal_batch, T)`.
- **Reproducing the paper.** `make verify` (≈ 3 min) gates the test
  surface; `make data` (≈ 2 min) regenerates the corpus;
  `make smoke-prod-cpu` exercises the training loop without GPUs;
  `make experiment-all` (≈ 10 h on M2 CPU) re-runs the three Phase 4
  sweeps; `make figures-phase4` re-renders the four figures;
  `make paper-pdf` recompiles the paper.
- **Checkpoint hosting.** A future release will host the trained
  checkpoint at
  `huggingface.co/cpennetier/spectral-graph-diffusion-n30`. Until
  then, full GPU training (≈ 7 h, ≈ \$4.50 on a T4) reproduces the
  release checkpoint from `--seed 0`; see the paper §5
  *Experimental setup* for the GCP runbook summary.

## Caveats and recommendations

- Treat the ER-extrapolation behaviour at high λ\* as informative
  about the corpus, not the architecture.
- When re-running the Pareto sweep, use `extra_metrics=True` to
  collect pairwise Hamming and feature-covariance trace per cell.
- The verifier is the ground truth for any λ₂ comparison; do not
  substitute a learned approximation.
