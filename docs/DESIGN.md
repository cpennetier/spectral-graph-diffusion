# Design — spectral-graph-diffusion

This document explains the system as a working engineer would
encounter it: what each component does, why it is built that way,
and what the failure modes are. It is the system's design memory in
one place. The accompanying paper (`docs/paper.pdf`) reports the
empirical results; this document explains the machine that produced
them.

The system has three layers, each with a single responsibility.
The **verifier** is a Rust + PyO3 oracle that, given a binary
symmetric adjacency, returns the algebraic connectivity λ₂ and a
small set of structural properties. The **data layer** is a Python
generator that produces a stratified 100 000-graph corpus across
six random-graph families and persists it as a single mmap-able
Arrow IPC archive. The **model** is a JAX/Flax discrete-diffusion
denoiser conditioned on a target λ\* via classifier-free guidance,
trained on the corpus and sampled through an ancestral reverse
process.

The boundary contracts between layers are intentionally narrow:
the verifier accepts `np.uint8` symmetric arrays of shape `(n, n)`
or `(k, n, n)` with zero diagonal and emits typed errors at the
PyO3 boundary on violation; the data layer writes Arrow IPC and
persists only graphs that have already cleared verifier validation;
the model reads from the Arrow archive via PyArrow and never
touches raw `.npz` files.

## System overview

```
                ┌───────────────────────────────────────┐
                │  verifier (Rust + PyO3)               │
                │  symmetric adjacency  →  λ₂ + props   │
                │  29 µs single, 245 K graphs/s batched │
                └──────────────────────────────────────-┘
                         ▲                      ▲
                         │ ground truth         │ score
                         │                      │
┌────────────────────────┼─────────────┐   ┌────┴────────────────┐
│  data layer (Python)   │             │   │  model (JAX / Flax) │
│  six generators        │             │   │  graph transformer  │
│  + stratified sampling │             │   │  + classifier-free  │
│  → Arrow IPC archive   │ ─ training ─┘─ ▶│    guidance on λ\*  │
│  100 K graphs at n=30  │                 │  T = 500 reverse    │
└────────────────────────┘                 └─────────────────────┘
```

End-to-end determinism is by construction. A single root seed
controls every random draw downstream — the corpus archive, the
training-time noise schedule, the CFG dropout pattern, the JAX
parameter init, and the per-cell sampling RNG. Re-running any
stage with the same root seed and the same code revision produces
byte-identical outputs.

## Verifier design

The verifier solves one problem: take a binary symmetric
adjacency `A ∈ {0, 1}^(n×n)` with zero diagonal, return the second
smallest eigenvalue of the combinatorial Laplacian `L = D − A`,
where `D` is the diagonal degree matrix. λ₂ is the algebraic
connectivity of `G`: it is zero iff `G` is disconnected, and its
multiplicity at zero counts connected components. The verifier
also returns edge count, connectivity, the degree statistics, and
the spectral score `Φ = λ₂ · n / |E|` so the data and model layers
can score generated graphs without re-implementing graph
arithmetic.

The eigensolver is `nalgebra::Matrix::symmetric_eigenvalues`. The
choice was made head-to-head against `faer` and
`ndarray-linalg + OpenBLAS`. Both alternatives were measurably
slower at `n = 30`. `faer` reaches parity at much larger `n`;
`ndarray-linalg` brings a system OpenBLAS dependency that defeats
the point of a self-contained Rust binary. `nalgebra` runs
Householder tridiagonalisation followed by implicit-shift symmetric
QR on the tridiagonal, in pure safe Rust, with no LAPACK linkage
and no system math library.

The most consequential optimisation in the verifier is one the
naming hides. The natural API is `SymmetricEigen::new(L)`, which
returns both eigenvalues and eigenvectors. λ₂ does not need the
eigenvectors; we never look at them. `Matrix::symmetric_eigenvalues`
runs the same QR sweep but skips the orthogonal-matrix update at
each iteration. The update is a `Θ(n²)` matrix-matrix product
applied `Θ(n)` times to convergence, so its cost grows
quadratically in the matrix size. Switching from `SymmetricEigen`
to `symmetric_eigenvalues` reclaimed exactly that quadratic in n:
−16.7 % at `n = 30` (35.0 → 29.2 µs single), −33 % at `n = 60`,
−45.6 % at `n = 100` (674 → 366 µs). At the corpus size used here
(`n = 30`), this is worth more than any clever vectorisation
attempt.

Two flag changes considered alongside produced no measurable
gain. Compiling with `target-cpu=native` does not help because
the QR sweep is a chain-dependent reduction that LLVM cannot
auto-vectorise. Changing `lto="thin"` to `lto="fat"` did not help
because cross-crate inlining was already near-optimal under thin
LTO. Both null results are recorded in the codebase so a future
optimiser does not retry them.

The Python boundary is built around three facts about Python.
First, the GIL serialises Python execution, so any CPU work that
runs entirely in Rust should release it. The verifier wraps the
entire validation-plus-math span in `py.allow_threads(...)`,
which lets `rayon::par_iter` do the obvious thing: parallelise
the batched eigendecomposition across the batch axis without
contending with the interpreter. Second, NumPy arrays of
`np.uint8` are contiguous and zero-copy across the FFI boundary
when accessed via `numpy::PyReadonlyArray3::as_slice`. The
verifier reads adjacency tensors as `&[u8]` views into the
Python-side buffer; no allocation, no copy. Third, batched FFI
must dispatch the *batch*, not iterate the FFI call. An earlier
shape — a Rust for-loop over `numpy.linalg.eigvalsh` calls via
PyO3 — is what *not* to do, because each FFI call pays per-call
overhead and the parallelism stays inside Python. The shipping
shape is one FFI call that hands a `(k, n, n)` u8 buffer to
Rust, which then runs `rayon::par_iter` over the batch.

The validation surface is typed-not-silent. Asymmetric input,
non-zero diagonal, non-square shape, and out-of-range entries
each raise a structured `PyValueError` with an explanation. There
are no warnings. There is no clamp-and-continue behaviour. A
graph that does not satisfy the verifier's preconditions is
rejected at the boundary with a message that names the first
offending entry.

The eigenvalue floor — values below `1e-9` are clamped to zero —
absorbs floating-point leak around the connectedness boundary.
λ₂ for a disconnected graph is exactly zero in exact arithmetic
but typically `1e-15` in finite precision; the clamp keeps
downstream `lambda2 > 0 ⇔ connected` checks honest without
rejecting numerically-zero outputs.

## Corpus design

The training corpus is 100 000 graphs at `n = 30`, sampled from
six generator families and persisted as a single Arrow IPC v1
file at `data/corpus_v1.arrow`. Six families is the smallest
number that covers the canonical regimes of the
graph-theory canon while keeping the per-family parameter sweep
manageable. The families are: Erdős–Rényi `G(n, p)`,
Barabási–Albert preferential attachment, Watts–Strogatz
small-world, configuration-model k-regular,
k-nearest-neighbour-on-sphere, and edge-swap from an ER base.

Stratification is **family-exact, bucket-best-effort**.
Each family contributes ~16 667 graphs (within 1 of uniform).
The λ₂ axis is split into ten equal-width buckets over `[0, n]`,
and parameter sweeps within each family are designed to reach
into as many buckets as that family's structural envelope
supports. The phrase "best-effort" is load-bearing: the
realised distribution is not uniform across buckets, and the
non-uniformity is the most informative diagnostic the corpus
produces.

The realised count by `(bucket, family)` reveals a structural
fact about random-graph generators at `n = 30`: only Erdős–Rényi
populates buckets four through nine. Barabási–Albert tops out at
λ₂ ≈ 11.1 (bucket 3); Watts–Strogatz at 5.7 (bucket 1);
edge-swap-from-ER at 3.2 (bucket 1); KNN-on-sphere at 3.2
(bucket 1); k-regular at 1.3 (bucket 0). Above bucket 3, ER is
the only family with mass. Reaching bucket 9 (λ₂ ∈ [27, 30])
required pushing the ER parameter sweep up to `p ∈ {0.95, 0.99}`;
a first-pass sweep ending at `p = 0.9` left the bucket empty.

This realised distribution sets the prior for everything the
generative model can do. A request for a graph with
λ\* = 25 at `n = 30` is, in the corpus, structurally a request
for "an ER-like graph with λ₂ ≈ 25" rather than "any graph with
λ₂ ≈ 25." The downstream model's behaviour at high targets is
predictable from this fact alone, and the empirical results in
the paper confirm it: at every λ\* ≥ 10, the family classifier
attributes 32 of 32 generated samples to ER. The fix to
broaden the conditional distribution is not in the sampler but
in the prior — extending the corpus with high-λ₂ structural
scaffolds (Margulis–Gabber–Galil, Ramanujan, complement-of-sparse)
relocates the spectral mass and pushes the regime-flip threshold
downward. That extension is the most productive single addition
for a follow-up study.

The corpus's overall edge density is `p_edge = 0.2542`, markedly
denser than a sparse-ER prior at `p ≈ 0.10`–0.15 would suggest,
because BA, k-regular, KNN-on-sphere, and edge-swap-from-ER are
all denser than sparse-ER on average. The constant-edge predictor's
binary-entropy loss on this corpus is therefore
`H = −p log p − (1 − p) log(1 − p) ≈ 0.5669` nats. This is the
floor any trained denoiser must beat; the released checkpoint
sits at 0.3601 nats, 36.5 % below the baseline. The corpus
records `p_edge` to four decimals so this comparison stays
honest as the corpus evolves.

The on-disk schema is versioned. The Arrow file's top-level
metadata carries `schema_version = "1.0"` with `MAJOR.MINOR`
semantics and a forward-only migration policy: adding an optional
column or dictionary value bumps the minor version and requires
no migration; renaming, removing, or retyping a column bumps the
major version and ships a migration script under `data/migrations/`.
The current corpus is at v1.0; the migrations directory exists so
the next change has a destination. The semantics borrow from
Apache Avro's reader-writer schema resolution, with the additional
constraint that every reader's `SCHEMA_VERSION` must match the
file's major version; readers refuse forward-incompatible files at
load time rather than producing silent garbage.

## Denoiser architecture

The denoiser is an eight-layer graph transformer with three
independent FiLM conditioning channels, implemented as a Flax
`nn.Module` stack. Total parameter count at the production
preset is 25.0 M.

The data path follows the Spatial Transformer template for
graphs: per-vertex node features `X ∈ ℝ^(n × d)`, per-edge
features `E ∈ ℝ^(n × n × d)`, and a graph-level readout
`y ∈ ℝ^d`. Each layer updates all three streams via one
attention block (Q/K/V on `X`, edge features as additive bias
plus FiLM scale, PNA aggregator producing `y'` from `(X, E)`)
and one residual MLP per stream. Output is per-edge logits over
the discrete clean-graph alphabet `{0, 1}`.

The conditioning channel is the system's most important
architectural choice. Three signals modulate every layer:

- The diffusion timestep `t`, sinusoidally embedded then passed
  through a 2-layer MLP to a `d_model`-dimensional vector.
- The per-graph readout `y`, computed inside the transformer
  block and re-injected as a FiLM channel on `(X, E)`.
- The spectral target `λ\*₂`, sinusoidally embedded then passed
  through a 2-layer `SpectralTargetEmbedding` MLP.

These three are summed and used as the FiLM input. The per-layer
FiLM produces a per-stream `(scale, shift)` pair via a single
Dense layer per stream, modulating the layer's output:
`y_out = γ(c) ⊙ y + β(c)`. There is one FiLM module per layer
per stream (X and E), so three streams × eight layers = 24
modulation calls per forward pass, all driven by the same
conditioning vector `c`.

This design has a striking compute/parameter asymmetry. FiLM
holds 25.3 % of the model's parameters (6.32 M of 25.0 M) but
only 0.35 % of FLOPs (1.54 GFLOPs of 442 GFLOPs at production
batch 64). The intuition transferred from CNNs and ViTs — that
"FiLM is expensive" because it modulates a tensor whose cost is
comparable to the modulated layer — does not hold for graph
transformers, where the modulated stream is the much-larger
`(B, n, n, d_model)` edge tensor. Scaling `d_model` further does
not put FiLM on the critical path; an architectural change that
would meaningfully reduce compute should target attention or the
feed-forward network, not FiLM.

The novelty boundary against DiGress (Vignac et al., ICLR 2023)
is precise. DiGress, in its appendix, augments the GNN's input
with eigenvalues and eigenvectors of the *noisy* Laplacian
`L(z^t)` at every diffusion step, providing a structural prior
about the current state. The spectrum is descriptive: it tells
the network what `z^t` looks like. The system documented here
does the opposite. It does not feed any spectral feature of the
noisy graph into the denoiser. The spectrum it uses is the
*target* λ\*₂ of the *clean* graph `z^0`, fed through the FiLM
channel and broadcast to every layer. The spectrum is
prescriptive: it tells the network what `z^0` should look like.
The two designs are not competing — they could be combined —
and the combination is a clean future ablation, but the
prescriptive design alone is what produces the regime-flip
phenomenon reported in the paper.

## Training protocol

The forward kernel is the absorbing-MASK formulation of discrete
diffusion. Each edge slot in the adjacency takes values in the
alphabet `{0, 1, MASK}`. The per-step transition matrix is

```
            [ 1 − β_t      0          β_t ]
Q^t  =      [   0       1 − β_t       β_t ]
            [   0          0           1   ]
```

— at step `t`, an unmasked edge becomes `MASK` with probability
`β_t` and otherwise stays put; masked edges remain masked. The
cumulative kernel `Q̄^t = Π_{s ≤ t} Q^s` maps a clean adjacency
`z^0` to its marginal at noise level `t` in closed form. The
schedule is the cosine ᾱ-bar over `T = 500` steps; `ᾱ_t` is the
probability that a clean token has *not* been masked by step `t`,
so `ᾱ_0 = 1` and `ᾱ` is strictly decreasing.

The reverse process predicts the clean graph
`p_θ(z^0 | z^t)`, and the posterior over the previous step
follows the standard parameterisation
`p_θ(z^{t−1} | z^t) = Σ_{z^0} q(z^{t−1} | z^t, z^0) p_θ(z^0 | z^t)`,
where `q(z^{t−1} | z^t, z^0)` is the closed-form posterior of
the absorbing forward kernel. This is the DiGress
parameterisation; we adopt it without modification.

Classifier-free guidance is wired into the same network. With
probability `p_uncond = 0.1` (Ho & Salimans 2022 §3.1), the
training-time spectral target is replaced by a sentinel value
`λ_∅ = −1.0`. The sentinel is outside `[0, n]`, so no real
target collides with it; it is also outside the bucketed
`[0, 30]` range used for stratification, so a future
bucket-conditioned variant cannot reach it. The
`SpectralTargetEmbedding` MLP sees the sentinel during training
and learns a "neutral" embedding that drives the unconditional
prediction. One network, one set of parameters, two paths.

The training loss is the cross-entropy on the predicted clean
edge classes, identical regardless of which path the input took.
Optimisation is AdamW with a cosine learning-rate schedule and a
5 %-of-steps warmup; gradient clipping is applied at the
configured maximum norm. Checkpoints are written by Orbax every
1 000 steps with a `keep-last-3` policy and a separate
`_best.json` pointer to the lowest-loss checkpoint. The released
checkpoint is the lowest-loss point on the run: 0.3601 nats at
step 52 000.

The training run that produced the released checkpoint executed
on a single Google Cloud `n1-standard-8` VM with one NVIDIA T4
(16 GB) in zone `us-west3-b`, on the
`common-cu123-py312` Deep Learning VM image. Total run wall-clock
was ≈ 8.5 h, total cost ≈ \$4.50, with the best checkpoint
captured at ≈ 7 h. Every parameter is byte-deterministic from
`--seed 0`; the `_best.json` artifact pins the exact step and
loss value so the released checkpoint is unambiguously
identified.

The single most surprising training observation is how quickly
loss flattens. Per-epoch mean loss goes 0.480 → 0.465 → 0.464 →
... after the first epoch. The model is essentially converged
within one pass through the corpus, which suggests the
absorbing-state denoising task at `n = 30` is structurally easier
than the full categorical posterior DiGress trains on QM9. There
is room to test this: reducing `T` from 500 to 100 with
matched-noise re-training is a one-line change, and MDLM's §4.2
demonstrates that absorbing diffusion is robust to step-count
reduction. The released checkpoint uses the conservative
`T = 500` setting.

## CFG-guided sampling

The reverse process is ancestral `T`-step sampling on the
absorbing-diffusion alphabet. Initialisation is the all-MASK
graph: every off-diagonal slot starts at `MASK`; the diagonal is
permanently pinned to clean class 0 (no self-loops). For each
`t = T, T−1, ..., 1`:

1. **Two forward passes** through the same trained network,
   one with the conditional target and one with the sentinel:

   ```
   L_cond  = φ_θ(z^t, t, λ\*₂)        ∈ ℝ^(n × n × C)
   L_uncon = φ_θ(z^t, t, λ_∅ = −1.0)  ∈ ℝ^(n × n × C)
   ```

   Both are symmetrised over `(i, j)` inside the network's
   forward pass.

2. **CFG combination on logits**, with guidance weight `w`:

   ```
   L_guided = (1 + w) · L_cond − w · L_uncon
   log p̂_guided = log_softmax(L_guided, axis = −1)
   ```

   A hard finiteness invariant runs at this point:
   `jnp.all(jnp.isfinite(log p̂_guided))`. A failure raises with
   the offending step index — a NaN at any step makes everything
   downstream silent garbage, so the system fails loudly instead.

3. **Per-edge reverse posterior**, derived from Bayes' rule on
   the absorbing forward kernel. With cumulative survival
   probability `ᾱ_t` (so `1 − ᾱ_t` is the probability that a
   clean token has been masked by step `t`):

   ```
   q(z^{t−1} = MASK | z^t = MASK, p̂)  =  (1 − ᾱ_{t−1}) / (1 − ᾱ_t)
   q(z^{t−1} = c    | z^t = MASK, p̂)  =  ((ᾱ_{t−1} − ᾱ_t) / (1 − ᾱ_t)) · p̂(c)
   ```

   Both quantities are in `[0, 1]` for every `t ≥ 1` by
   construction. Already-unmasked slots are absorbing:
   `q(z^{t−1} = j | z^t = i ≠ MASK, ·) = δ_{ij}`. The denominator
   uses `max(1 − ᾱ_t, 1e-30)` to guard against degenerate
   schedules; in practice the floor is never reached.

4. **Symmetric draw.** Categorical sampling runs on the upper
   triangle (`i < j`) only and mirrors to the lower triangle:
   `z^{t−1}_{ji} = z^{t−1}_{ij}`. Independent draws on the two
   halves would disagree by independent noise, producing
   non-symmetric output. The diagonal is reset to clean class 0
   after every step.

After `T` reverse steps, `z^0` is in `{0, 1}^(n × n)`, symmetric
and zero-diagonal — a clean adjacency matrix. The graph-format
constraints (symmetry, no self-loops) are enforced architecturally
by the sampling protocol — upper-triangle-only categorical draws
mirrored to the lower triangle and a permanently zero diagonal.
The verifier validates every output as a defence-in-depth check:
a failure means a sampling bug and the run aborts. We do not
claim the model has learned the constraints; the protocol
guarantees them.

The single guidance-weight knob `w` trades target adherence
against sample diversity. At `w = 0` the sampler runs purely on
the unconditional path. At `w > 0` the conditional logits are
amplified and the unconditional logits are subtracted. The
dependence of behaviour on `w` is the central empirical
finding of the paper: it is neither monotone nor symmetric, and
the trade-off direction depends on where the target sits
relative to the corpus support.

The cost of CFG is two forward passes per reverse step. At
`T = 500` and the production architecture, sampling 64 graphs at
internal batch 16 takes ~17 minutes per `(λ\*, w)` cell on Apple
M2 Pro CPU. The Phase 4 sweep totals ≈ 10 hours of unattended
laptop time across 55 cells.

## Engineering discipline

The system holds five invariants that are worth naming because
they are what made the empirical results trustworthy at the
end.

- **Byte-identical reproducibility from a single seed.** A
  `--root-seed 0` corpus regenerates to the same SHA-256 every
  time; a same-seed training run produces the same loss curve
  to bitwise precision; a same-seed sampling cell produces the
  same `results.json`. The invariant is asserted at every level:
  a slow test re-runs the corpus generator and compares the
  archive's SHA-256; the model's state pytree is round-tripped
  through Orbax; the experiment driver hashes its config block
  into the output JSON.

- **Zero-skip test surface.** `pytest.importorskip` is
  forbidden for first-party modules. A missing native build
  raises a loud error in `tests/conftest.py` rather than
  silently skipping the verifier tests. The pytest output line
  `0 skipped` is a test-suite invariant.

- **Architecturally enforced sample-format constraints.** The
  sampling protocol writes only into the upper triangle, mirrors
  to the lower, and pins the diagonal to zero, so every output
  satisfies symmetry and the no-self-loop invariant by
  construction. The verifier validates every output as a
  defence-in-depth check; a failure aborts the run on the first
  occurrence. We make no claim that the model has learned these
  constraints — the protocol enforces them.

- **Numeric assertions where one is computable.** Tests assert
  specific numeric values (`λ₂(K_n) = n` to 12 digits;
  `λ₂(C_n) = 2(1 − cos(2π/n))`; `λ₂(P_n) = 2(1 − cos(π/n))`;
  `λ₂(S_n) = 1`) rather than approximate ranges. Determinism
  asserts use bitwise float equality
  (`np.float64(x).tobytes() == np.float64(y).tobytes()`), not
  `math.isclose`. The verifier carries 22 cargo unit tests
  plus 6 proptest properties at ≥ 256 cases each.

- **Predicted-then-measured reporting.** Empirical findings are
  reported against their pre-registered prediction. The
  ER-collapse hypothesis at high λ\* was named before the
  classifier was fit; the marginal-edge baseline of 0.5669 nats
  was computed from the corpus before training started; the
  family-classifier accuracy floor of 70 % was set before the
  classifier ran. None of these landed differently than
  predicted, but the discipline is what makes that statement
  meaningful.

The codebase carries a single canonical run command. `make
verify` runs the full guard suite — formatter, linter, the Rust
unit and proptest layers, the Python boundary tests, the
data-layer smoke, the model-layer surface, the logging-stack
smoke, and coverage gates — in roughly three minutes. A red
`make verify` is information; the project's working norm is to
silence nothing without understanding it.

## Design tradeoffs and limitations

A few choices in the system are deliberately conservative and
worth flagging because they bound what the released artefact
can claim.

**Single graph size.** The model is trained at `n = 30` only.
The graph transformer architecture is size-agnostic in principle,
but the FiLM conditioning, the cosine ᾱ-bar over `T = 500` steps,
and the `p_uncond = 0.1` setting are all calibrated against the
`n = 30` corpus. Transferring to other sizes is plausible but
unmeasured.

**Single seed.** The released checkpoint comes from one
training run at `--seed 0`. Variance across seeds is unmeasured.
Two adverse outcomes are possible: the regime-flip threshold
λ\*_c could vary by ±0.5–1 across seeds, and the family
attribution at boundary targets (around λ\* = 9) could be
unstable. Multi-seed training is the first item on the
paper's future-work list.

**Conditional distribution is bounded by the corpus.** The
six-family corpus has only Erdős–Rényi mass above bucket 3.
Targets above the supported range produce ER-like outputs by
construction. The classical CFG framing of "higher `w` = lower
diversity" only holds in the ER-extrapolation regime; the
paper documents two other regimes (genuine Pareto trade-off at
the regime boundary, and a "free lunch" regime well inside
support where higher `w` improves both fidelity and diversity).
A corpus extension that brings non-ER mass into the high-λ₂
buckets is the cleanest single intervention to test the
mechanism.

**Two forward passes per sampling step.** The standard CFG
cost. Reducing `T` from 500 to 100–250 with matched-noise
re-training would multiply sampling throughput by 2–5×, but
it requires re-training the denoiser; the released checkpoint
is at the conservative `T = 500` setting.

**No descriptive spectral feature input.** The denoiser does not
see eigenvalues of the noisy Laplacian `L(z^t)`. Combining the
prescriptive (target-side) spectrum used here with the
descriptive (input-side) spectrum used in DiGress is a clean
ablation; we have not run it.

**Hand-rolled family classifier.** The Phase 4 family-attribution
classifier is a multinomial logistic regression over six
hand-designed features (degree mean, degree variance,
clustering coefficient, spectral gap, edge density, mean
shortest-path length). Its 85 % cross-validated accuracy on the
training corpus is sufficient to confirm the ER-collapse
hypothesis at the qualitative level reported in the paper, but
the WS / regular and ER / edge_swap confusions would benefit
from richer features (motif counts, spectral moments) or a
small graph-classifier network. The paper does not claim the
classifier as a contribution; it is a sanity check.

**The verifier could be faster.** A native batched-eigensolve
path that builds a single block-diagonal `(k · n) × (k · n)`
Laplacian and dispatches one eigendecomposition would be 2–4×
faster at `k ≥ 10 000`, at the cost of `O(k · n²)` more memory
than the current per-graph allocation. We have not built it
because the current 245 K graphs/s throughput is not the
binding constraint; the binding constraint is the model's
two-pass CFG sampling cost.

This is an honest design memory; it is not a defence of every
choice. Read the paper for the empirical claims and read the
code for the precise behaviour.
