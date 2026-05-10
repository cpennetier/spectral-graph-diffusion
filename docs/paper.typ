#set document(
  title: "Regime-Dependent Guidance in Spectral Graph Diffusion",
  author: "Christophe Pennetier",
)
#set page(
  paper: "a4",
  margin: (x: 2.0cm, y: 2.0cm),
  numbering: "1 / 1",
)
#set text(font: ("New Computer Modern", "Times New Roman"), size: 10pt)
#set par(justify: true, leading: 0.55em)
#set heading(numbering: "1.")
#show heading.where(level: 1): it => [
  #v(0.6em)
  #block(text(size: 13pt, weight: "bold", it.body))
  #v(0.2em)
]
#show heading.where(level: 2): it => [
  #v(0.3em)
  #block(text(size: 11pt, weight: "bold", it.body))
  #v(0.1em)
]
#show heading.where(level: 3): it => [
  #v(0.2em)
  #block(text(size: 10pt, weight: "bold", style: "italic", it.body))
  #v(0.05em)
]
#show raw.where(block: true): it => block(
  fill: luma(245), inset: 7pt, radius: 3pt, width: 100%, it,
)
#show link: it => underline(text(fill: rgb("#0066cc"), it))

#align(center)[
  #text(size: 16pt, weight: "bold")[
    Regime-Dependent Guidance in Spectral Graph Diffusion
  ]\
  #v(0.2em)
  #text(size: 12pt, style: "italic")[
    Conditional discrete diffusion for graphs with prescribed algebraic connectivity
  ]
  #v(0.4em)
  #text(size: 10pt)[
    Christophe Pennetier · 2026-05-09
  ]
]

#v(0.6em)

#align(center)[
  #box(width: 85%)[
    #set text(size: 9.5pt)
    #set par(justify: true)
    *Abstract.* We study conditional discrete diffusion for
    generating fixed-size undirected graphs with prescribed
    algebraic connectivity $lambda_2$. We condition an
    absorbing-MASK graph denoiser on the desired clean-graph
    $lambda_2$ target through a single FiLM channel @perez2018film,
    distinguishing prescriptive spectral conditioning from the
    noisy-spectrum input augmentation used by DiGress @vignac2023.
    Trained on a 100 K-graph corpus at $n = 30$, the model reaches
    a training cross-entropy of 0.3601 nats (36 % below the
    marginal-edge baseline of 0.5669 nats) and tracks $lambda_2$
    in supported regimes. All sampled graphs satisfy the
    symmetry-and-no-self-loop constraints enforced architecturally
    by the sampling protocol; we make no model-learned validity
    claim. The model's response to classifier-free guidance is
    regime-dependent: low targets collapse to disconnected
    near-empty graphs under any positive guidance weight, middle
    targets track, and high targets over-amplify toward the
    complete graph. A per-step diagnostic of the conditional-vs-
    unconditional edge-present log-probability gap explains the
    split: guidance amplifies the gap, whose sign and magnitude
    vary with target support. Higher-order structural metrics
    show that intra-cell diversity is largely Bernoulli-density-
    pinned, while guidance translates the population through
    structural state space at regime boundaries. These findings
    are demonstrated in a controlled graph setting and suggest a
    broader hypothesis: classifier-free guidance is a
    support-sensitive amplifier rather than a universal
    fidelity-diversity knob.
  ]
]

#v(0.6em)

= Introduction

Many graph problems ask for a graph satisfying a prescribed
spectral property --- a fixed value of the algebraic connectivity
$lambda_2$, say. Fix a graph size $n$ and a target $lambda^* in
[0, n]$. Produce a graph $G$ on $n$ vertices whose Fiedler value
$lambda_2(G)$ is close to $lambda^*$ @fiedler1973. The Fiedler
value is the second-smallest eigenvalue of the combinatorial
Laplacian $L = D - A$, where $A$ is the unweighted adjacency and
$D$ the diagonal degree matrix; $lambda_2(G) > 0$ iff $G$ is
connected, and the multiplicity of $0$ counts connected components.
Producing graphs with a *prescribed* $lambda_2$ value arises in
extremal combinatorics, in network design, and in spectral
machine-learning settings where the spectral gap is a direct lever
on mixing time @chung1997spectral. The problem is hard because the
target is non-local: $lambda_2$ depends on every entry of $A$
through the eigenvalue computation, and small edge perturbations
can move $lambda_2$ discontinuously across the connectedness
boundary.

Discrete denoising diffusion @austin2021 @vignac2023 @sahoo2024 has
become the dominant generative framework for combinatorial
structures. Classifier-free guidance @ho2022cfg adds a single
sampling-time knob $w$ that, in the canonical image-domain story,
trades target adherence against sample diversity along a Pareto
frontier. Whether that trade-off framing transfers to other
domains, what mechanism produces it, and whether it is monotone
across the conditional support are open questions that this work
takes up at the mechanism level.

We make four contributions. First, a methodological one: we
introduce a CFG mechanism in which the conditioning signal is the
*clean-graph* spectral target $lambda_2^*$, fed through a single
FiLM channel @perez2018film that broadcasts to every denoiser
layer. This is distinct from the design choice of DiGress
@vignac2023, which augments the GNN's input with eigenvalues and
eigenvectors of the *noisy* Laplacian $L(z^t)$ as a structural
prior. The two designs are orthogonal --- DiGress's spectrum is
descriptive of the current state, ours is prescriptive of the
desired outcome --- and could be combined; we evaluate the
prescriptive design alone. Second, an end-to-end pipeline shipped
under reproducibility discipline: every training step is
deterministic from `--seed 0`; all sampled graphs satisfy the
graph-format constraints (symmetry, no self-loops) enforced
architecturally by the sampling protocol --- not by the model;
the codebase carries a single canonical `make verify` guard and
a written design memory that surfaces every non-obvious decision. Third, an empirical mechanism finding: the
CFG sampling response has *three* regimes, not two, separated by
a regime-flip critical value $lambda^*_c approx 9.5$ at our
training scale. Below $lambda^*_c$ any positive $w$ collapses
output to disconnected near-empty graphs; on $[10, 14]$ guidance
helps; above 14 guidance over-amplifies toward $K_(30)$. Fourth, a
population-level confirmation that CFG behaviour is regime-
dependent in higher-order graph statistics: cross-$w$ cell
separation in triangle counts, sorted-degree sequences, and top
Laplacian eigenvalues exceeds intra-cell spread by 1.3--2.5$times$
at the regime boundary and at extrapolation, but cells overlap
within their own scatter at the support-centre. This aligns
with the per-step $Delta log p$ mechanism diagnostic.

A methodological observation accompanies these contributions:
unnormalised pairwise-Hamming diversity under a CFG sweep is
dominated by edge-density variation, not by structural diversity
($H / (2 p (1 - p)) = 1.000 plus.minus 0.003$ across all 15
cells; §6.4). We recommend density-controlled diversity metrics
alongside in future graph-CFG work.

This work is the generative half of a paired investigation. The
companion project `spectral-graph-patternboost`
@patternboost2026 attacks the same target by local search:
random initialisation, edge add/remove/swap moves, simulated
annealing or genetic operators, accept under reduction in
$|lambda_2(G) - lambda^*|$. Search and generation fail in
complementary ways. Search gets stuck in local optima of the
move landscape; generation extrapolates wrongly when the
conditional density is sparse in the target region. The pairing
is not academic: it determines which method will solve a given
$(n, lambda^*)$ instance and which will not. This paper
establishes the diffusion side of the duality at $n = 30$;
head-to-head benchmarking on shared instances is a follow-up
study.

The rest of the paper is organised as follows. Section 2 covers
related work on discrete diffusion, classifier-free guidance,
and spectral graph theory. Section 3 derives the absorbing-state
discrete-diffusion method and the CFG combination. Section 4
describes the denoiser architecture. Section 5 covers the
experimental setup --- the verifier oracle, the stratified
training corpus, and the training protocol. Section 6 reports
the empirical results across the three sweeps. Sections 7 and 8
discuss the mechanism findings and conclude.

= Related work

== Discrete diffusion for graphs

Discrete-state denoising diffusion was introduced by Austin
et al. @austin2021 with the D3PM family and a unified treatment
of categorical forward kernels. DiGress @vignac2023 specialised
the framework to graph generation via the QM9 / GuacaMol task,
using a graph-transformer denoiser with optional augmentation by
eigenvalues and eigenvectors of the noisy graph's Laplacian as
a structural prior. MDLM @sahoo2024 simplified the absorbing-state
case by re-deriving the reverse process through a clean
algebraic argument, with a closed-form posterior that this work
adopts directly. We use MDLM's reverse-process derivation and
DiGress's parameterisation of the clean-graph predictor; our
contribution is at the conditioning-signal layer rather than at
the diffusion-machinery layer.

== Classifier-free guidance

Classifier-free guidance @ho2022cfg trains a single network on
a mixture of conditional and unconditional inputs and combines
their logits at sampling time as $L_("guided") = (1+w) L_("cond")
- w L_("uncond")$. The dominant intuition from the image-domain
literature is that the single knob $w$ trades fidelity (target
adherence, sample quality) against diversity along a monotone
Pareto frontier. Our empirical results in Section 6 show that
this monotonicity claim is regime-dependent: it holds in the
extrapolation regime where the prior is sparse on the target,
but breaks at the regime boundary where guidance can improve
*both* fidelity and diversity, and reverses in the over-
amplification regime where guidance worsens *both*. We treat the
classical CFG trade-off framing as regime-dependent rather than a
global property of guidance.

== Spectral graph theory

The Fiedler value @fiedler1973 connects graph connectivity to
eigenvalue analysis: $lambda_2(G) > 0$ iff $G$ is connected, and
$lambda_2$ controls mixing time on $G$ via Cheeger's inequality
@chung1997spectral. The Alon--Boppana bound @alon1986eigenvalues
constrains achievable expansion in regular graphs. The companion
project `spectral-graph-patternboost` @patternboost2026 attacks
the same prescribed-$lambda_2$ problem from the search side,
working in the same combinatorial graph space. The diffusion
approach used here learns a conditional density over that space;
the search approach explores it directly through local moves.
The two are dual in the sense that they access disjoint
problem-instance fail modes (sparse-prior failures vs landscape-
trap failures).

== Combinatorial structure generation

Beyond graphs specifically, generative approaches to
combinatorial structure include GFlowNets @bengio2021flow, which
sample from an unnormalised reward distribution over discrete
objects through a flow-matching policy, and PatternBoost-style
search @patternboost2026, which combines local moves with
neural-network-guided proposal distributions. GFlowNets and
diffusion target overlapping problem classes but with
different parametrisations: GFlowNets are policies, diffusion
denoisers are densities. We do not benchmark against either
in this paper; the comparison with PatternBoost on shared
$lambda^*$ instances is a planned follow-up.

= Method

== Forward kernel for an absorbing alphabet

Each edge slot in the adjacency $A in {0, 1}^(n times n)$ is
treated as a categorical token over an alphabet of size
$|C| + 1 = 3$ in state order $(0, 1, "MASK")$. Following the
absorbing-state formulation of discrete diffusion @austin2021
@sahoo2024, the *per-step* forward transition kernel
$bold(Q)_t$ (row-stochastic, $3 times 3$) and the *cumulative*
kernel $overline(bold(Q))_t$ are
$
underbrace(bold(Q)_t = mat(
  1 - beta_t, 0, beta_t;
  0, 1 - beta_t, beta_t;
  0, 0, 1
), "per-step (3"times"3, rows sum to 1)"), quad
underbrace(overline(bold(Q))_t = bold(Q)_1 bold(Q)_2 dots.c bold(Q)_t, "cumulative (closed form below)") .
$
*Convention.* Distributions are row vectors and multiply on the
right; $bold(Q)_t$ is row-stochastic, so a row distribution
$p_(t-1)$ over the alphabet at step $t-1$ moves to
$p_t = p_(t-1) bold(Q)_t$ at step $t$. The matrix as displayed
satisfies this: row 0 is $(1-beta_t, 0, beta_t)$ summing to 1,
row 1 is $(0, 1-beta_t, beta_t)$ summing to 1, row 2 is
$(0, 0, 1)$ summing to 1 (`MASK` is absorbing). At step $t$ an
unmasked edge becomes `MASK` with probability $beta_t$ and
otherwise stays put; masked edges remain masked. We never
materialise the matrix product for $overline(bold(Q))_t$:
because the only non-self transition is to `MASK`, the
cumulative kernel reduces to the closed form
$overline(bold(Q))_t[i, i] = overline(alpha)_t$,
$overline(bold(Q))_t[i, "MASK"] = 1 - overline(alpha)_t$ for
clean $i$, with
$overline(alpha)_t = product_(s = 1)^t (1 - beta_s)$. This
closed form is what samples $z^t tilde q(z^t | z^0)$ in a
single shot; see `model/noise.py` `cumulative_transition_matrix`.

== Categorical state space, clean-graph prediction

Graph adjacencies live in ${0, 1}^(n times n)$, not $bb(R)^(n times n)$;
continuous-state diffusion has no meaningful interpolant between
*edge present* and *edge absent*. Discrete diffusion @austin2021
stays in the categorical state space throughout, with the loss as a
proper cross-entropy on classes. The reverse process predicts the
clean graph $p_theta(z^0 | z^t)$, and the posterior over the
previous step is
$
p_theta(z^(t-1) | z^t) = sum_(z^0) q(z^(t-1) | z^t, z^0) p_theta(z^0 | z^t),
$
where $q(z^(t-1) | z^t, z^0)$ is the closed-form posterior of the
forward kernel. The sum is written over $z^0$ for notational
clarity but is *never* enumerated over graphs: because the clean
predictor factorises over edge slots and the forward kernel is
edge-independent, the global sum reduces to per-edge sums of size
$|C|$ where $C = {0, 1}$ is the categorical state space. We adopt
this parameterisation from DiGress @vignac2023; for the
absorbing-state special case, the per-edge sum simplifies further
to the MDLM closed form @sahoo2024 that the sampler implements
directly: with $r_t = (overline(alpha)_(t-1) - overline(alpha)_t)
\/ (1 - overline(alpha)_t)$, an unmasked slot stays put while a
$"MASK"$ slot stays $"MASK"$ with probability $1 - r_t$ and
otherwise unmasks to clean class $c$ with probability
$r_t dot p_theta(z^0 = c | z^t)$ (see `model/sample.py`
`_reverse_step_body`).

== Classifier-free guidance on $lambda_2$

The denoiser is trained both with and without conditioning. The
target $lambda^*$ is fed as a *continuous scalar* through the
spectral-target embedding (a sinusoidal embedding of $10 dot
lambda^*$ followed by a 2-layer MLP, identical at training and
sampling time). On a Bernoulli($p_("uncond")$) fraction of
training samples the value is replaced by an unconditional
sentinel $emptyset$ (numerically $-1.0$, outside the legitimate
$[0, n]$ range), which the same MLP maps to a learned
"null-conditioning" embedding. At sampling time, the conditional
and unconditional logits are linearly combined @ho2022cfg with
guidance weight $w$:
$
"logits"_("guided") = (1 + w) "logits"_theta (z^0 | z^t, lambda^*)
  - w "logits"_theta (z^0 | z^t, emptyset).
$
The single knob $w$ trades target adherence against sample
diversity along the Pareto curve reported in Section 6.

== The novelty boundary

DiGress @vignac2023, in its appendix, augments the denoiser with
spectral *features of the noisy graph* --- eigenvalues and
eigenvectors of $L(z^t)$ are concatenated to the GNN's node and
graph-level inputs as a structural prior. This improves sample
quality empirically.

Our contribution is different. The spectral signal in our work is
not an *input* of the denoiser; it is a *target condition* on the
clean graph, fed via classifier-free guidance. We do not add
spectral features of the noisy adjacency to the denoiser's input.
The two design choices are not competing --- both could be
combined --- but they are conceptually distinct and the
distinction matters for what guidance learns: in DiGress the
spectrum is descriptive (it tells the network what the current
$z^t$ looks like); in our setting the spectrum is *prescriptive*
(it tells the network what the eventual $z^0$ should look like).
Section 6 quantifies the prescriptive signal's behaviour;
combining the two is a clean future ablation.

= Architecture

The denoiser is an eight-layer graph transformer implemented in
JAX/Flax. Per-vertex node features $X in bb(R)^(n times d)$,
per-edge features $E in bb(R)^(n times n times d)$, and a
graph-level readout $y in bb(R)^d$ are updated by each layer
through one attention block (Q/K/V on $X$, edge features as
additive bias plus FiLM scale, PNA aggregator producing $y$
from $(X, E)$) and one residual MLP per stream. Output is
per-edge logits over the discrete clean-graph alphabet
${0, 1}$. The model has $d_("model") = 256$, four attention
heads, and 25.0 M trainable parameters at the production
preset.

The conditioning channel is the architectural choice that
distinguishes this work. Three signals modulate every layer:
the diffusion timestep $t$ (sinusoidal embedding plus 2-MLP),
the per-graph readout $y$ (computed inside the transformer
block and re-injected as a FiLM channel on $(X, E)$), and the
spectral target $lambda_2^*$ (sinusoidal embedding plus 2-MLP).
These three are summed and used as the FiLM conditioning vector
$c$. Each layer per stream has its own FiLM module producing a
$(gamma(c), beta(c))$ pair via a single Dense; modulation is
$y_("out") = gamma(c) dot.o y + beta(c)$, the standard
FiLM @perez2018film form.

*$lambda^*$ encoding (training and sampling).* $lambda^*$ enters
the network as a continuous scalar of shape $(B,)$, not as a
categorical bucket index. At training time the value is read
directly from the corpus's verifier-computed $lambda_2(z^0)$
column (a real-valued scalar). The corpus $lambda_2$ buckets are
used to balance data sampling --- equal counts per bucket --- but
never as a model input. At sampling time the user-specified target
$lambda^*$ is passed unchanged through the same embedding. The
unconditional sentinel $emptyset = -1.0$ flows through the same
sinusoidal-plus-MLP path without a special branch.

A striking compute/parameter asymmetry surfaces from this design.
FiLM holds 25.3 % of the model's parameters (6.32 M of 25.0 M)
but only 0.35 % of FLOPs (1.54 GFLOPs of 442 GFLOPs at production
batch 64; constant ratio across all profiled configurations).

#table(
  columns: (auto, auto, auto, auto, auto),
  align: (left, right, right, right, right),
  table.header[*Component*][*Params (M)*][*Share*][*FLOPs (G)*][*Share*],
  [Attention (Q/K/V + edge bias + output)], [9.85], [39.4 %], [283], [64.0 %],
  [Feed-forward (per-stream MLPs)], [7.10], [28.4 %], [156], [35.3 %],
  [FiLM modulation (3 channels × layers)], [6.32], [25.3 %], [1.54], [0.35 %],
  [Embeddings + heads + readout], [1.71], [6.9 %], [1.50], [0.34 %],
  [*Total*], [*25.0*], [*100 %*], [*442*], [*100 %*],
)

The "FiLM is expensive" intuition transferred from CNNs and ViTs
--- where FiLM cost is comparable to the modulated layer's cost
--- does not hold for graph transformers at this scale, where
the modulated stream is the much-larger
$(B, n, n, d_("model"))$ edge tensor. Scaling $d_("model")$
further does not put FiLM on the critical path; an architectural
change that would meaningfully reduce compute should target
attention or the feed-forward network, not FiLM. At the measured
$n = 30$, $d_("model") = 256$ setting, FiLM is parameter-expensive
but not compute-dominant; whether this generalises to larger $n$
or to different conditioning mechanisms is an open question we
have not tested.

= Experimental setup

The experimental infrastructure is a Rust + PyO3 verifier oracle
that returns ground-truth $lambda_2$, a stratified training corpus
of 100 000 graphs at $n = 30$ across six generator families, and
a JAX/Flax training loop on a single GPU. Each is summarised
below; the public design memory at `docs/DESIGN.md` covers the
implementation rationale in detail.

== Verifier

For a binary symmetric adjacency $A in {0, 1}^(n times n)$ with zero
diagonal, the verifier returns
$ lambda_2(A) in [0, n] $
together with structural properties (edge count, connectivity,
degree statistics, the spectral score $Phi = lambda_2 dot n / |E|$).
Inputs are validated typed-not-silent at the PyO3 boundary: the
Python surface is four functions (`fiedler`, `batch_fiedler`,
`analyze`, `batch_analyze`).

The four canonical analytic identities for $lambda_2$ on
classical graph families are encoded as parametrised tests with
$1e^(-12)$ absolute tolerance and constitute the verifier's
*correctness contract*: any future eigensolver swap must clear
them.

#table(
  columns: (auto, auto, 1fr),
  align: (left, center, left),
  table.header[*Family*][*$bold(lambda_2)$*][*Source*],
  [Complete $K_n$], $n$, [eigenvalues are $0, n, dots, n$ (mult $n-1$)],
  [Cycle $C_n$], $2(1 - cos(2 pi \/ n))$, [circulant DFT identity],
  [Path $P_n$], $2(1 - cos(pi \/ n))$, [Dirichlet-Neumann mixed],
  [Star $S_n$], $1$, [hub + $n - 1$ leaves],
)

The shipping verifier achieves 245 K graphs/s in batched mode
(`batch_fiedler` at $k = 50{,}000$, $n = 30$) on commodity hardware
(Apple M2 Pro), comfortably sufficient for all sweeps reported in
this paper. Implementation details --- the `nalgebra`
eigensolver, GIL-release, the rayon batched FFI, the
eigenvalues-only optimisation, and full microbenchmarks --- are in
Appendix A.

== Corpus

The training corpus is sampled from six families chosen for
diversity in the $lambda_2$ regime they cover:

#table(
  columns: (auto, auto, 1fr),
  align: (left, left, left),
  table.header[*Family*][*Citation*][*Expected $lambda_2$ regime*],
  [Erdős--Rényi $G(n, p)$], [@erdos1959random],
    [concentrates near $n p$ for $p > log n / n$],
  [Barabási--Albert], [@barabasi1999emergence],
    [trees ($m=1$) low; dense $m$ high],
  [Watts--Strogatz], [@watts1998collective],
    [interpolates cycle $→$ ER as $beta : 0 → 1$],
  [$k$-regular], [@bollobas1980probabilistic],
    [Friedman bound: $lambda_2 in [k - 2 sqrt(k-1), k]$],
  [KNN-on-sphere], [@maier2009optimal],
    [low gap; manifold Cheeger constant],
  [Edge-swap from ER], [@bollobas1980probabilistic],
    [mixes back toward ER as $n_("swaps") → infinity$],
)

The corpus is *family-exact, bucket-best-effort*: ~16,667
graphs/family $plus.minus 1$ of uniform; ten equal-width
$lambda_2$ buckets over $[0, 30]$ are populated as the families'
parameter sweeps allow. Determinism is by construction: per-graph
seeds are derived as `SeedSequence(root_seed, spawn_key=(cursor,))`;
two runs with the same `--root-seed` produce SHA-256-identical
archives.

#table(
  columns: (auto, auto),
  align: (left, right),
  table.header[*Metric*][*Value*],
  [Total rows], [100,000],
  [Wall-clock (`make data`)], [232.6 s],
  [Verifier validation pass], [0.98 s],
  [Archive size on disk], [93.93 MB],
  [Buckets populated (count $gt.eq$ 100)], [10 of 10],
  [Family balance], [$plus.minus 1$ of uniform],
)

The realised distribution is the most important diagnostic the
corpus produces, because it reveals which targets a downstream
generative model can plausibly hit.

#figure(
  block(
    text(size: 9pt)[
      #table(
        columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto),
        align: (right, left, right, right, right, right, right, right, right),
        table.header[*Bk*][*Range*][*Count*][*ER*][*BA*][*WS*][*Reg*][*KNN*][*Swap*],
        [0], $[0, 3)$,   [76,820], [5,680], [8,340], [12,812], [16,667], [16,661], [16,660],
        [1], $[3, 6)$,   [8,989], [2,304], [2,819], [3,855], [0], [5], [6],
        [2], $[6, 9)$,   [4,475], [1,744], [2,731], [0], [0], [0], [0],
        [3], $[9, 12)$,  [3,123], [346], [2,777], [0], [0], [0], [0],
        [4], $[12, 15)$, [1,302], [1,302], [0], [0], [0], [0], [0],
        [5], $[15, 18)$, [295], [295], [0], [0], [0], [0], [0],
        [6], $[18, 21)$, [335], [335], [0], [0], [0], [0], [0],
        [7], $[21, 24)$, [1,899], [1,899], [0], [0], [0], [0], [0],
        [8], $[24, 27)$, [1,635], [1,635], [0], [0], [0], [0], [0],
        [9], $[27, 30]$, [1,127], [1,127], [0], [0], [0], [0], [0],
      )
    ]
  ),
  caption: [Realised $lambda_2$ bucket distribution by family. ER is
    the only family that visits buckets 4--9.]
)

Two findings stand out. First, all ten buckets are populated above
the "count $<$ 100" sparsity threshold, but only because the ER
parameter sweep was extended to $p in {0.95, 0.99}$ during
generation (a first pass with the sweep ending at $p = 0.9$ left
bucket 9 empty). Second, *ER is the only family that visits
buckets 4--9 at $n = 30$*: BA maxes at $lambda_2 approx 11.1$, WS
at 5.7, edge-swap at 3.2, KNN-on-sphere at 3.2, $k$-regular at 1.3.

The implication for the conditional generator is load-bearing.
Classifier-free guidance toward high-$lambda_2$ targets at $n = 30$
has only the ER manifold to extrapolate from. A target like
$lambda^* = 25$ is structurally a request for "an ER-like graph
with $lambda_2 approx 25$" rather than "any graph with
$lambda_2 approx 25$." If guidance generalisation fails in that
regime, the remediation is not "more data with these generators"
but "extend the prior with high-$lambda_2$ structural scaffolds"
--- complement-of-sparse, expander constructions
(Margulis--Gabber--Galil, Ramanujan graphs), or hybrid families
that parametrise both density and structural pattern. Section 6
quantifies the consequence.

The realised edge density across the six families is
$p_("edge") approx 0.2542$ over the full corpus --- markedly
higher than the typical sparse-ER prior ($p approx 0.1$--0.15).
The constant-edge predictor's binary-entropy loss is therefore
$H = -p log p - (1 - p) log(1 - p) approx 0.5669$ nats, which is
the regression floor any trained denoiser must beat.

The corpus is persisted as a single mmap-able Arrow IPC v1 file
at `data/corpus_v1.arrow` with a versioned schema (Appendix B).

== Training protocol

Training runs on a single Google Cloud `n1-standard-8` VM with
one NVIDIA T4 (16 GB) in zone `us-west3-b`, on the
`common-cu123-py312` Deep Learning VM image. The protocol is
production preset $d_("model")=256$, eight-layer graph
transformer, 25 M parameters; cosine $overline(alpha)$ schedule
with $T = 500$ diffusion steps; classifier-free guidance with
sentinel $lambda_(diameter) = -1.0$ and $p_("uncond") = 0.1$;
AdamW with cosine learning-rate schedule and 5 % warmup; Orbax
checkpoints every 1 000 steps with `keep-last-3` and a separate
`_best.json` pointer. Total wall-clock $approx 8.5$ h, total
cost $approx \$ 4.50$; the released checkpoint is the
lowest-loss point on the run at 0.3601 nats at step 52 000.
Every parameter is byte-deterministic from `--seed 0`. The full
design memory is in `docs/DESIGN.md` §Training protocol.

*Loss and baseline.* The reported 0.3601 nats is mean per-edge
cross-entropy over the upper-triangle off-diagonal slots
($n(n-1) \/ 2 = 435$ tokens per graph), averaged over the batch
and over uniformly sampled diffusion timesteps $t in [1, T]$.
We do *not* hold out a validation split: the model is trained
on the full 100 000-graph corpus and the reported loss is
training loss at the lowest-checkpointed step (step 52 000). The
constant-edge marginal baseline of 0.5669 nats is computed by
`compute_marginal_baseline` (`model/logging.py`) from the same
corpus's edge counts: it is the binary entropy
$H(p_("edge")) = -p log p - (1 - p) log(1 - p)$ at the
corpus-wide $p_("edge") = 0.2542$, on the same upper-triangle
token set and averaging convention. The 36 % gap below baseline
is therefore a comparison between two cross-entropies on
identical token-and-averaging conventions over the same data.
We do not claim a held-out generalisation result; the
empirical generalisation evidence comes from the §6 sampling
sweeps (which produce graphs with verifier-confirmed
$lambda_2$ values).

== Computational cost and reproducibility

The released artefacts are reproducible end-to-end from a single
root seed on commodity hardware. Training requires a GPU; the
laptop-side workflow (corpus generation, sampling, evaluation,
figure rendering) does not. Wall-clock and cost numbers below are
measured against the actual production run.

#table(
  columns: (auto, auto, auto, auto),
  align: (left, right, right, left),
  table.header[*Stage*][*Wall-clock*][*Cost*][*Hardware*],
  [Corpus generation (`make data`)], [232.6 s], [—], [M2 Pro CPU],
  [Verifier validation pass], [0.98 s], [—], [M2 Pro CPU],
  [Training to best checkpoint], [$approx 7$ h], [$approx \$ 3.70$], [GCP T4, 16 GB GPU],
  [Total training run], [$approx 8.5$ h], [$approx \$ 4.50$], [GCP T4, 16 GB GPU],
  [Sampling per cell (32 graphs)], [$approx 8.3$ min], [—], [M2 Pro CPU],
  [Sampling per cell (64 graphs, $w$-sweep)], [$approx 17$ min], [—], [M2 Pro CPU],
  [Empirical sweep (Experiments A + B + C)], [$approx 9.7$ h], [—], [M2 Pro CPU],
)

Determinism is enforced at every level. Per-graph corpus seeds
are derived as `SeedSequence(root_seed, spawn_key=(cursor,))`,
making the on-disk archive SHA-256-identical across runs. The
training-step master key is split into independent sub-keys for
the noise schedule, the CFG dropout pattern, and the per-batch
data shuffle, each consumed by a single jit-compiled function
with explicit RNG plumbing. Sampling consumes one master key per
cell, producing byte-identical outputs for any
$("checkpoint", "seed", "internal\_batch", T)$ tuple. We assert
all three reproducibility claims in the test suite using bitwise
float equality
(`np.float64(x).tobytes() == np.float64(y).tobytes()`) rather
than `math.isclose`, on the principle that a numerical drift in
"deterministic" code is a regression worth surfacing.

= Empirical results

Phases 2--3 trained the denoiser end-to-end on the 100K corpus
(production preset $d_("model")=256$, eight-layer graph
transformer, 25M parameters; cosine $alpha$-bar with $T = 500$;
classifier-free guidance with sentinel $lambda_(diameter) = -1.0$
and $p_("uncond") = 0.1$). Phase 4 ran three unattended sweeps on
an Apple M2 Pro CPU laptop using the trained checkpoint at training
step 52,000 (best checkpointed loss 0.3601 nats). All sampled
graphs across the 55 measurement cells (40 in Experiment A + 15
in Experiment C) satisfied the graph-format constraints
(symmetry, no self-loops) enforced architecturally by the
sampling protocol --- upper-triangle-only categorical draws
mirrored to the lower triangle and a permanently zero diagonal.
This is a property of the sampling code, not of the trained
model; we make no model-learned-validity claim.

== Target tracking and the regime flip

Experiment A swept ten target values
$lambda^* in {4, 6, 8, 9, 10, 11, 12, 14, 16, 20}$ against four
guidance weights $w in {0, 1, 2, 4}$, sampling 32 graphs per
cell (40 cells, ~5h41m wall on M2 CPU). The headline finding is
that classifier-free guidance has *three regimes*, not two:

#figure(
  image("../figures/phase4_target_tracking.pdf", width: 80%),
  caption: [Mean target gap (L1 distance between achieved
    $lambda_2$ and target $lambda^*$) across 40 cells of
    Experiment A. Cell colour encodes the gap (green: tight;
    red: $>= 5$ nats); annotations report achieved
    $lambda_2 plus.minus $std. Three regimes are visible:
    *guided collapse* (low $lambda^*$, $w > 0$, top rows);
    *guided tracking* (mid-high $lambda^*$, $w in [1, 4]$,
    middle band); *over-amplification* (very high $lambda^*$
    with $w > 0$, bottom rows). The transition at the
    *low-side regime boundary* lies between $lambda^*=9$
    (collapse at $w >= 1$) and $lambda^*=10$ (Pareto
    optimum at $w=2$).],
)

The collapse regime is the surprise. At $lambda^* in {4, 6}$, any
positive guidance weight produces disconnected near-empty graphs
(achieved $lambda_2 = 0$, density $<= 0.04$, connectivity
$= 0$%). At $lambda^* in {10, 11, 12, 14}$, guidance helps
monotonically or with a small U-shape. At $lambda^* >= 16$, every
$w > 0$ over-amplifies upward toward $K_(30)$ saturation: the
achieved $lambda_2$ at $(lambda^* = 20, w = 4)$ is 29.4 with edge
density 0.999.

Per-target best gaps from Experiment A:

#table(
  columns: 5,
  align: (left, right, right, right, right),
  table.header[*$lambda^*$*][*$w$* opt][*best gap*][*best $lambda_2$*][*conn %*],
  [4],  [0], [0.690], [3.73], [100%],
  [6],  [0], [0.876], [6.45], [100%],
  [8],  [0], [0.785], [7.98], [100%],
  [9],  [0], [0.661], [8.76], [100%],
  [10], [2], [0.896], [9.71], [100%],
  [11], [2], [0.929], [10.53], [100%],
  [12], [4], [0.851], [11.99], [100%],
  [14], [1], [1.004], [14.45], [100%],
  [16], [0], [1.190], [15.52], [100%],
  [20], [0], [1.607], [21.40], [100%],
)

Reading down the $w$-opt column traces the *regime-flip
critical value*: $lambda^*_c approx 9.5$. Below it, $w = 0$ is
optimal (any positive guidance collapses); within $[10, 14]$ a
positive $w$ helps; above 14 the optimum returns to $w = 0$.
This is the most quantitatively useful finding the empirical
sweep delivers.

== Mechanism diagnostic: per-step amplification direction

Why does positive guidance collapse the trajectory at
$lambda^* lt.eq 9$ but help on $[10, 14]$? At sampling time, CFG
combines the two forward passes as
$L_("guided") = (1 + w) L_("cond") - w L_("uncond")$. After
the per-step `log_softmax`, the categorical distribution
amplified by guidance has class-1 log-probability shifted by
$w dot Delta log p$ relative to the conditional path alone, where
$ Delta log p (z^t) := log p_("cond")(z^t)("edge"=1) - log p_("uncond")(z^t)("edge"=1) $
is the *per-step amplification direction* for the edge-present
class. Whether amplification is productive at a given target
depends on the sign and magnitude of $Delta log p$ along the
trajectory. We instrumented the trained denoiser to record this
quantity at every reverse step. (Raw single-class logits are not
directly comparable across the conditional and unconditional
passes because softmax is invariant under additive shifts;
log-probabilities are the right scale.)

For each $lambda^* in {4, 12, 20}$ (one per regime: collapse,
tracking, over-amplification) and each trajectory mode
(conditional vs unconditional), we sampled 32 graphs at $w = 0$
and recorded *per-graph* per-step $log p(("edge" = 1))$ on the
upper-triangle off-diagonal slots --- one trace per graph per
forward pass. Concretely, per graph and per timestep we average
$log "softmax"(L)[..., "edge" = 1]$ over the
$n(n-1) \/ 2 = 435$ upper-triangle slots; the figure plots the
cross-graph mean of this scalar across 32 graphs per cell, with
the per-graph spread shown as a $plus.minus 1$ std envelope.

#figure(
  image("../figures/phase4_logit_diff.pdf", width: 100%),
  caption: [Per-step $Delta log p ("edge" = 1) = log p_("cond")
    - log p_("uncond")$ along the conditional reverse trajectory,
    three panels by anchor $lambda^*$. The bold blue line is the
    cross-graph mean over 32 samples; thin grey traces are the 32
    per-graph trajectories; the two thin blue lines straddling the
    mean are the $plus.minus 1$ std envelope. *The per-graph
    standard deviation is $approx 10^(-8)$ at every step (peak
    $4 dot 10^(-6)$ at $lambda^* = 4$) --- numerical noise from
    float-32 arithmetic.* Per-graph traces overlay on the mean to
    six decimals; the std envelope is below the line-thickness of
    the figure. The unconditional-trajectory mean (not shown) is
    indistinguishable from the conditional within $plus.minus$ this
    std --- both modes produce identical per-step $Delta log p$ at
    our numerical resolution. The grey horizontal line marks
    $Delta log p = 0$.],
)

The figure tells the regime story directly. At $lambda^* = 4$,
$Delta log p approx -0.73$ nats throughout the trajectory. The
conditional model strongly disprefers edges relative to the
unconditional model at every reverse step, which is the
correct direction for a low-$lambda_2$ target. CFG
amplification multiplies this disprefer-edges signal by $w$:
at $w = 4$ the per-step shift is $-2.92$ nats, applied 500
times, yielding a graph driven all the way to the empty
adjacency. The collapse regime is consistent with this
mechanism: the conditional signal *is* informative; it is
informative in the direction of *no edges*, and amplification
of an informative signal in the no-edge direction empties the
graph.

At $lambda^* = 12$, $Delta log p approx -0.013$ nats throughout
--- two orders of magnitude smaller in absolute value. The
conditional and unconditional models agree on edge-present
probability at this target. Amplification has nothing to
amplify; the trajectory tracks the corpus-conditional
distribution at $w = 0$ and is essentially unchanged by
positive $w$. The middle band of the regime-flip sweep
($lambda^* in [10, 14]$ where guidance helps marginally) is
consistent with this: the conditional path at these targets
already does the work, and positive $w$ contributes only a
small refinement.

At $lambda^* = 20$, $Delta log p approx +0.26$ nats throughout.
The sign flips: the conditional model prefers edges. The
magnitude is smaller in absolute value than at $lambda^* = 4$,
but still strongly positive and non-zero. CFG amplification at
$w = 4$ shifts edge-present log-probability by $+1.04$ nats per
step, applied 500 times, which is more than enough to
saturate the trajectory toward $K_(30)$. The over-amplification
regime follows.

The asymmetry in $|Delta log p|$ (0.73 at $lambda^* = 4$ vs 0.26
at $lambda^* = 20$) reflects the corpus support: low-$lambda_2$
graphs are abundant in the corpus, so the conditional model is
confident about the no-edge direction at $lambda^* = 4$;
high-$lambda_2$ targets are at the corpus tail (only Erdős-Rényi
visits buckets 4--9), so the conditional signal toward edges
is weaker but still detectable.

The per-graph and trajectory-mode overlap deserves a separate
observation. On every panel the 32 per-graph traces collapse
onto the cross-graph mean to six decimals, and the conditional
and unconditional trajectory means are themselves indistinguishable
within that resolution; the per-graph standard deviation is
$approx 10^(-8)$ throughout (peak $4 dot 10^(-6)$ at
$lambda^* = 4$), at the float-32 noise floor. At our scale,
$Delta log p ("edge" = 1)$ therefore *appears deterministic in
$(t, lambda^*)$ within float-32 resolution* --- we measure no
$z^t$-dependence above this floor on the upper-triangle batch
mean. We do not claim it is mathematically deterministic in
$(t, lambda^*)$; the model could have z^t-dependent contributions
below 32-bit precision that we cannot resolve. The empirical
observation is consistent with the FiLM-conditioned graph
transformer's design (FiLM holds 25 % of params, §4): the
diagnostic behaves like a property of the *model under each
conditioning value*, not of the path the sampler took. We do
not claim this generalises to architectures where conditioning
is more entangled with the input state.

== Family attribution

Experiment B fits a six-feature multinomial logistic-regression
classifier --- degree mean, degree variance, clustering
coefficient, spectral gap $lambda_2$, edge density, mean shortest-
path length --- on the 100K-graph training corpus. Ten-fold
stratified cross-validation gives *85.17% $plus.minus$ 0.20%
accuracy*, far above the 70% pre-registered floor. The classifier
is hand-rolled in pure JAX + optax (no scikit-learn dependency)
and persists as a sub-kilobyte pickle.

Per-family one-vs-rest accuracy is $>$95% for `regular`, `ba`,
`edge_swap`, and `knn_sphere`; the `er`/`edge_swap` and
`ws`/`regular` pairs are the dominant confusions, structurally
expected (ER and edge-swap both produce roughly random-looking
graphs at similar density; WS and regular both have low degree
variance).

#figure(
  image("../figures/phase4_family_distribution.pdf", width: 75%),
  caption: [Family attribution of Experiment A's $w = 0$
    samples by target $lambda^*$. At $lambda^* >= 8$ the
    distribution collapses to ER (the only family in the
    training corpus that spans the full $lambda_2$ range,
    per Section 5.2). At lower targets the distribution mixes
    ER, edge-swap, and Watts-Strogatz. The collapse-regime
    cells (not shown: $lambda^* in {4, 6}$ with $w > 0$)
    attribute mostly to `edge_swap` or `unrecognised` --- the
    classifier correctly rejects the empty-graph regime as
    not-ER.],
)

The headline: at every $lambda^* >= 10$, *32 of 32* generated
samples are classified as ER with mean top-class probability
$0.93$--$0.99$. The mechanistic conjecture --- that high-
$lambda_2$ generation produces ER-like graphs because only ER
spans the high-$lambda_2$ range in training --- is empirically
confirmed. The classifier is a deliberately simple baseline; its
85 % CV accuracy is sufficient for the qualitative claim, and
the WS / regular and ER / edge-swap confusions could be
sharpened with motif-count or spectral-moment features in a
follow-up.

The "ER" verdict has a sharper structural reading, which §6.4
makes precise: across all 15 Pareto-sweep cells (64 graphs each),
the model's intra-cell spread matches an i.i.d.\ Bernoulli$(p)$
baseline at the cell's density to within $0.74$--$1.04$ on every
higher-order metric measured (pairwise Hamming, triangle-count
std, sorted-degree $L_2$, top-five-Laplacian-eigenvalue $L_2$).
The conditional distribution this model has learned is a
*density-conditioned ER family* with density varying smoothly in
$(lambda^*, w)$.

== Population-level structural response to guidance

Experiment C (15 cells × 64 samples, ~4.2h wall) sweeps three
anchor targets ($lambda^* in {10, 12, 16}$) across five guidance
weights ($w in {0, 1, 2, 3, 4}$). The original intent was to
report a fidelity-vs-diversity Pareto frontier using mean
pairwise Hamming as the diversity axis; the metric turns out to
be a density proxy, and the informative finding is a
*population-translation* statement at the cross-cell level.

*Intra-cell diversity is Bernoulli-pinned.* For a Bernoulli$(p)$
graph distribution, expected pairwise Hamming is $2 p (1 - p)$,
which falls mechanically at the extremes $p approx 0$ and
$p approx 1$. Across our 15 cells, $H / (2 p (1 - p)) = 1.000
plus.minus 0.003$. The same i.i.d.-Bernoulli baseline holds at
every cell for triangle-count std, sorted-degree-sequence $L_2$
distance, and top-five-Laplacian-eigenvalue $L_2$ distance, all
within $0.74$--$1.04$ (@tab:bernoulli-pinning). The model's intra-cell spread,
on every metric measured, matches an i.i.d.\ Bernoulli$(p)$
graph at the cell's density.

#figure(
  block(
    text(size: 8.5pt)[
      #table(
        columns: (auto, auto, auto, auto, auto),
        align: (right, right, right, right, right),
        table.header[*$lambda^*$*][*$H / 2p(1-p)$*][*tri $sigma$ / Bern*][*deg $L_2$ / Bern*][*eig $L_2$ / Bern*],
        [10 (mean over $w$)], [$1.001 plus.minus 0.001$], [$0.93 plus.minus 0.09$], [$0.95 plus.minus 0.04$], [$0.93 plus.minus 0.10$],
        [12 (mean over $w$)], [$1.000 plus.minus 0.001$], [$0.90 plus.minus 0.07$], [$0.94 plus.minus 0.04$], [$0.93 plus.minus 0.04$],
        [16 (mean over $w$)], [$1.000 plus.minus 0.002$], [$0.94 plus.minus 0.08$], [$0.97 plus.minus 0.04$], [$0.89 plus.minus 0.07$],
      )
    ]
  ),
  caption: [Per-cell intra-cell diversity, normalised against an
    i.i.d.\ Bernoulli$(p)$ baseline at each cell's density,
    aggregated as mean $plus.minus$ std over the five $w$ values
    per target. All four ratios sit at $approx 1$ at every
    target: the trained denoiser produces graphs whose intra-cell
    spread, on every metric measured, matches i.i.d.\
    Bernoulli$(p)$. Per-cell numbers (15 rows) are released with
    the codebase under `experiments/phase4_pareto/results.json`.],
) <tab:bernoulli-pinning>

*Cross-cell separation tells a different story.* Even with
intra-cell diversity Bernoulli-pinned, cells at different $w$ can
sit in structurally distinct regions. Comparing cross-$w$
cell-separation against intra-cell spread:

#figure(
  block(
    text(size: 8.5pt)[
      #table(
        columns: (auto, auto, auto, auto),
        align: (right, right, right, right),
        table.header[*$lambda^*$*][*triangle (cross/intra)*][*sorted-deg (cross/intra)*][*top-5 eig (cross/intra)*],
        [10], [156.7 / 99.0 = *1.58*],  [8.78 / 6.70 = *1.31*],  [3.29 / 2.24 = *1.47*],
        [12], [51.2 / 121.5 = *0.42*],  [6.65 / 6.55 = *1.02*],  [2.45 / 2.39 = *1.03*],
        [16], [343.3 / 139.5 = *2.46*], [7.94 / 5.09 = *1.56*],  [3.73 / 1.98 = *1.89*],
      )
    ]
  ),
  caption: [Cross-$w$ cell-separation (mean of pairwise
    inter-cell distances between consecutive-$w$ cells) divided
    by intra-cell spread (mean within-cell pairwise distance).
    Triangle column reports cross-$w$ Wasserstein-1 distance over
    triangle-count distributions divided by mean within-cell
    triangle std. Ratio $> 1$ means consecutive-$w$ cells
    separate on the metric; ratio $approx 1$ means cells overlap
    with their own intra-cell scatter. The pattern aligns
    directly with the §6.2 mechanism diagnostic:
    $|Delta log p|$ is large at $lambda^* = 4$ and $lambda^* = 20$
    but near zero at $lambda^* = 12$.],
) <tab:cross-w-separation>

CFG therefore acts as a *translation* of the population through
structural state space at the boundary and the extrapolation
regime, with no observable diversity expansion or contraction at
any target. The classical fidelity-vs-diversity framing does not
describe this behaviour cleanly: what we observe is density
movement plus population translation.

The original, unnormalised Pareto figure is kept here for
context; its $H$ axis should be read as a density proxy.

#figure(
  image("../figures/phase4_pareto.pdf", width: 85%),
  caption: [Original Experiment C report --- mean target gap
    (x-axis) vs *unnormalised* pairwise Hamming diversity
    (y-axis). The visible $H$ pattern is a density effect: at
    $lambda^* = 10$ density shifts toward $0.5$ as $w$ grows so
    $2 p (1 - p)$ rises mechanically; at $lambda^* = 16$
    density shifts toward $1$ so $2 p (1 - p)$ falls mechanically.
    Once $H$ is divided by $2 p (1 - p)$ at each cell, all 15
    panels collapse to a flat line at $1.000 plus.minus 0.003$
    (@tab:bernoulli-pinning).],
)

== Comparison with PatternBoost (framing)

#figure(
  image("../figures/phase4_duality.pdf", width: 90%),
  caption: [The duality framing for the planned head-to-head
    comparison. PatternBoost (left) traces a search trajectory
    from random initialisation through the local-move
    landscape toward a satisfying graph; diffusion-CFG (right)
    casts independent arrows from masked noise toward a *set*
    of satisfying graphs at multiple targets in parallel. The
    two methods access the graph space differently: search
    surfaces the graphs whose neighbourhoods are escapable;
    generation surfaces the graphs whose conditional density
    is learnable. We expect their failure modes to be partially
    complementary; the head-to-head comparison is left as
    future work.],
)

The empirical results above establish the diffusion side of the
planned comparison: the denoiser is a working conditional
generator of graphs at prescribed $lambda_2^*$, with a
quantified regime split and a known sweet-spot $w$. The
head-to-head measurement of which method fails first as the
target tightens on shared problem instances is a planned
follow-up.

= Discussion

The two empirical findings deserve framing because their causes
are mechanism-level rather than graph-specific. We state them
as hypotheses about CFG-with-non-uniform-prior in general;
testing whether they hold beyond graphs is future work.

*The regime flip is consistent with a CFG-support interaction,
not a graph-specific pathology.* Classifier-free guidance
amplifies the conditional logits and subtracts the unconditional
ones. When the conditional signal is weak relative to the
unconditional one --- as it is when the target sits where the
prior has very little mass --- amplifying the conditional pulls
the prediction toward a noisy direction with low signal-to-noise.
The empirical regime split we observe ($w = 0$ optimal at low
and very high targets, $w > 0$ optimal in the middle band) is
consistent with this mechanism. We expect a similar pattern in
any conditional diffusion task whose corpus has non-uniform
support on the conditioning axis, but we have not tested it
beyond the graph setting reported here.

*Low-target collapse is a real failure mode of guided sampling
in this corpus regime.* The mechanism diagnostic of §6.2 makes
it precise: at $lambda^* = 4$, $Delta log p approx -0.73$ nats
per step, so any $w > 0$ multiplies a strongly-anti-edge
amplification direction over 500 reverse steps and drives the
graph empty. The remediation is in the prior, not the sampler:
extending the corpus with high-$lambda_2$ structural scaffolds
(Margulis--Gabber--Galil, Ramanujan, complement-of-sparse) would
relocate spectral mass, push $lambda^*_c$ downward, and widen
the useful $w$ window. A hybrid diffusion-then-verifier-rejection
sampler is the other open lane.

*Where guidance carries population information versus where it
does not.* On higher-order graph statistics, CFG produces a
*translation* of the population through structural state space
at the regime boundary ($lambda^* = 10$) and at extrapolation
($lambda^* = 16$): cross-$w$ cell-separation exceeds intra-cell
spread by 1.3--2.5$times$ (@tab:cross-w-separation). At the support-centre
($lambda^* = 12$), cross-$w$ cells overlap within their own
intra-cell scatter (ratio $approx 1$); guidance is
near-informationless. This pattern aligns with the per-step
$Delta log p$ diagnostic (§6.2): $|Delta log p|$ is large at
$lambda^* = 4$ and $lambda^* = 20$ but near zero at $lambda^* = 12$.
The corpus-design implication: the location of the
"informationless band" is a function of where the corpus is
locally uniform along the conditioning axis; reshaping the
support (high-$lambda_2$ structural scaffolds) would shift the
band, though whether it would also collapse the population-
translation pattern at the boundaries is an open empirical
question. Pair-level Hamming, conversely, is a density proxy
(@tab:bernoulli-pinning) and the earlier "bidirectional Pareto" reading
does not survive normalisation; we surface this both as a
correction in our own analysis and as a methodological caveat
for future graph-CFG work.

*Search and generation are complementary.* The companion
project @patternboost2026 attacks the same problem by local
search and succeeds where the move landscape is exploitable;
diffusion succeeds where the conditional density is learnable.
The two approaches' fail modes are disjoint: search gets
stuck in local optima and chooses badly when the move set is
too narrow; diffusion extrapolates wrongly when the prior is
sparse on the target. The pairing matters because it
determines which method can solve a given $(n, lambda^*)$
instance --- an instance is "diffusion-easy and search-hard"
when the conditional density is well-supported but the move
landscape has high barriers, and vice versa. We do not run the
head-to-head measurement here; the argument that it is the
right next study is a contribution of this paper, not a
quantitative claim.

= Conclusion

We presented a discrete-diffusion conditional generator of
graphs at prescribed algebraic connectivity $lambda_2$, trained
on a stratified 100 000-graph corpus at $n = 30$. The
methodological contribution is the use of the clean-graph
spectral target as a single FiLM channel, distinct from the
noisy-spectrum input augmentation used by DiGress. The
engineering contribution is an end-to-end pipeline with
deterministic training, sample-format constraints enforced
architecturally by the sampling protocol (we do not claim
model-learned validity), and a single canonical `make verify`
guard. The first empirical contribution is the regime-flip
finding ($lambda^*_c approx 9.5$) that splits the CFG response
into three regimes (collapse, tracking, over-amplification),
not two. The second is a population-level confirmation that
this regime-dependence holds in higher-order graph statistics:
cross-$w$ cell-separation in triangle counts, sorted-degree
sequences, and top Laplacian eigenvalues exceeds intra-cell
spread by 1.3--2.5$times$ at the regime boundary and at
extrapolation, but cells overlap within their own scatter at the
support-centre. This aligns directly with the per-step
$Delta log p$ mechanism diagnostic, which is deterministic in
$(t, lambda^*)$ at our scale.

A methodological observation rather than a contribution: the
unnormalised pairwise-Hamming diversity we initially reported
across the same sweep tracks $2 p (1 - p)$ within $0.3 %$ at
every cell --- it is a density proxy, not a measure of
structural diversity. We surface this both because it nullifies
an earlier "bidirectional Pareto" interpretation in our own
analysis and because it is likely to recur in any graph-CFG
study that varies density across cells.

Three follow-ups are immediate. Multi-seed training to bound the
variance of the regime-flip threshold $lambda^*_c$ and the
sweet-spot $w$. A head-to-head comparison with the companion
search-based project on shared $(n, lambda^*)$ instances, to
quantify the duality between search and generation
operationally. Corpus extension with high-$lambda_2$ structural
scaffolds (Margulis--Gabber--Galil, Ramanujan,
complement-of-sparse) to test whether shifting the
conditioning-axis support shifts the location of CFG's
informationless band. The empirical machinery is in place; the
questions our results suggest are mechanism-level rather than
architecture-level, and a reader who reads the data we report
can form predictions about what these follow-ups will measure.

= References

#bibliography(
  "paper.bib",
  title: none,
  style: "ieee",
)

#pagebreak()

#set heading(numbering: none)

= Appendix A — Verifier engineering

The verifier is a Rust crate exposing a Python extension via
PyO3 0.23. Three engineering decisions shape its character.

*Native eigendecomposition.* The Laplacian $L = D - A$ is built
directly into a `nalgebra::DMatrix<f64>` from the row-major
adjacency byte slice; `Matrix::symmetric_eigenvalues` runs
Householder tridiagonalization plus implicit-shift symmetric QR
on the tridiagonal @golub2013, with no eigenvector accumulation,
no LAPACK dependency, and no system OpenBLAS. Head-to-head
benchmarks against `faer` and `ndarray-linalg + OpenBLAS` placed
both alternatives slower at $n = 30$; `faer` reaches parity at
much larger $n$, and `ndarray-linalg` brings a system math
dependency that defeats the point of a self-contained binary.

*GIL-released zero-copy.* The PyO3 surface accepts `np.uint8`
arrays of shape $(n, n)$ or $(k, n, n)$ via
`numpy::PyReadonlyArray3::as_slice`, returning a `&[u8]` view
into the contiguous Python-side buffer with zero copies and zero
allocations. `py.allow_threads(...)` brackets the entire
validation-plus-math span, releasing the GIL for the duration.
Inputs that violate the contract --- asymmetric matrices,
non-zero diagonal entries, non-square shapes --- raise a structured
`PyValueError` with an explanation; there are no warnings or
clamp-and-continue paths.

*Real batched FFI via rayon.* Inside `allow_threads`,
`rayon::par_iter` parallelises the eigendecomposition over the
batch axis: a single FFI dispatch handles $k$ graphs in parallel.
The earlier shape --- a Rust for-loop calling
`numpy.linalg.eigvalsh` $k$ times via PyO3 --- is what *not* to do,
because each FFI call pays per-call overhead and the parallelism
stays inside Python. The shipping shape moves the parallelism
into Rust where it belongs.

*The eigenvalues-only optimisation.* The most consequential
single change in the verifier's history was the switch from
`SymmetricEigen::new(L)` to `Matrix::symmetric_eigenvalues`.
The first returns both eigenvalues and eigenvectors; the second
runs the same QR sweep but skips the orthogonal-matrix update at
each iteration --- a $Theta(n^2)$ matrix-matrix product applied
$Theta(n)$ times to convergence. Because the verifier never reads
the eigenvectors, the update is pure waste. The change recovers
exactly the predicted quadratic-in-$n$ saving:

#table(
  columns: (auto, auto, auto, auto, auto),
  align: (left, right, right, right, right),
  table.header[*Bench*][*Naïve*][*Ship*][*Δ*][*Throughput*],
  [`fiedler/single/10`], [2.747 µs], [2.560 µs], [−6.8 %], [390 K/s],
  [`fiedler/single/30`], [35.01 µs], [*29.18 µs*], [−16.7 %], [34.3 K/s],
  [`fiedler/single/60`], [177.6 µs], [118.6 µs], [−33.2 %], [8.43 K/s],
  [`fiedler/single/100`], [673.8 µs], [366.4 µs], [−45.6 %], [2.73 K/s],
  [`fiedler/batch_n30/50000`], [286.6 ms], [*203.6 ms*], [−29.0 %], [*245.6 K g/s*],
)

Apple M2 Pro, `darwin/aarch64`, rustc 1.91.1, criterion
`sample_size = 20`. Two compilation flag changes considered
alongside this one --- `target-cpu = native` and `lto = "fat"` ---
produced no measurable gain. The QR sweep is a chain-dependent
reduction that LLVM cannot auto-vectorise, so SIMD-targeted
codegen yields nothing; cross-crate inlining was already
near-optimal under thin LTO. Both null results are documented
in the source so a future optimiser does not retry them.

= Appendix B — Corpus archive format

The corpus is a single mmap-able Arrow IPC v1 file at
`data/corpus_v1.arrow`. The schema carries
`schema_version = "1.0"` in the file's top-level metadata
@arrow_columnar_format with `MAJOR.MINOR` semantics and a
forward-only migration policy. Adding an optional column or a
new dictionary value bumps `MINOR` (additive, no migration);
renaming, removing, or retyping a column bumps `MAJOR` and
ships a migration script under `data/migrations/`. The current
corpus is at v1.0; the migrations directory exists so the next
change has a destination. The semantics borrow from Apache Avro's
reader-writer schema resolution, with the additional constraint
that every reader's `SCHEMA_VERSION` must match the file's
major version --- readers refuse forward-incompatible files at
load time rather than producing silent garbage.
