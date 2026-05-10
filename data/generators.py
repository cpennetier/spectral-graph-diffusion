"""Six graph generators for the Stage 3 corpus.

Each generator returns a ``np.uint8 (n, n)`` symmetric adjacency with
zero diagonal, guaranteed *connected*. Inputs and the random source
are explicit (``numpy.random.Generator``) — no module-level RNG, no
implicit state.

The connectivity guarantee is enforced by a reject-and-retry loop
capped at ``max_retries`` (default 100). On exhaustion each generator
raises :class:`RetryExhausted` carrying ``(family, params, seed)``;
the corpus driver in :mod:`data.generate` catches this, logs it, and
substitutes the next parameter combination from the family's sweep —
*not silent oversampling*. See `docs/DESIGN.md` §Corpus design honesty.

Pre-validation contract: every output passes
:func:`graph_verifier.fiedler` without raising. Symmetry, zero diagonal,
and the ``np.uint8`` dtype are asserted at the boundary by the verifier;
generators here construct outputs that satisfy these invariants by
construction (we symmetrise upper-triangular fills, build adjacency
lists into both ``(i, j)`` and ``(j, i)``, etc.).

Citations are inline per generator in their docstrings; the canonical
graph-theoretic references are listed in `docs/DESIGN.md` §Corpus
design.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

# ---------------------------------------------------------------------------
# Constants and small helpers
# ---------------------------------------------------------------------------

DEFAULT_MAX_RETRIES: Final[int] = 100
"""Hard cap on connectivity reject-and-retry attempts per generator call.

Documented in `docs/DESIGN.md` §Corpus design honesty as the reason why some
``(family, bucket)`` cells are empty rather than silently filled."""


@dataclass(frozen=True, slots=True)
class GeneratorParams:
    """Snapshot of a generator invocation for diagnostics on retry exhaustion.

    The corpus driver records this in ``data/corpus_v1.retries.json``
    so post-mortem on sparse buckets is fully reproducible.
    """

    family: str
    params: dict[str, object]
    seed_low64: int


class RetryExhausted(RuntimeError):
    """Raised when a generator cannot produce a connected graph in
    ``max_retries`` attempts.

    Caught by :mod:`data.generate`; **never** silently swallowed. See
    `docs/DESIGN.md` §Corpus design honesty for the rationale: cells empty for
    structural reasons (e.g., low-density ER on small ``p``) are
    surfaced, not papered over.
    """

    def __init__(self, ctx: GeneratorParams, attempts: int) -> None:
        super().__init__(
            f"{ctx.family}({ctx.params}) failed to produce a connected "
            f"graph in {attempts} attempts; seed_low64={ctx.seed_low64:#x}"
        )
        self.ctx = ctx
        self.attempts = attempts


def _is_connected_bfs(adj: np.ndarray) -> bool:
    """BFS connectivity check — used by generators to gate retries.

    The corpus driver re-validates connectivity through
    :func:`graph_verifier.batch_analyze`, so this is a fast inner-loop
    pre-check, not the trusted source of truth. O(n²) on a dense
    adjacency.
    """
    n = adj.shape[0]
    if n == 0:
        return True
    seen = np.zeros(n, dtype=np.bool_)
    seen[0] = True
    stack = [0]
    while stack:
        u = stack.pop()
        neighbours = np.flatnonzero(adj[u])
        for v in neighbours:
            if not seen[v]:
                seen[v] = True
                stack.append(int(v))
    return bool(seen.all())


def _seed_low64(rng: np.random.Generator) -> int:
    """Return a 64-bit fingerprint of the rng's current state.

    Used purely for diagnostics on :class:`RetryExhausted`. Reads
    ``state["state"]["state"]`` for PCG64; falls back to 0 for any
    other bit-generator.
    """
    try:
        st = rng.bit_generator.state
        return int(st["state"]["state"]) & ((1 << 64) - 1)
    except (KeyError, TypeError):
        return 0


def _symmetrize_upper(upper: np.ndarray) -> np.ndarray:
    """Mirror an upper-triangular ``np.uint8`` matrix into a symmetric one.

    Zeroes the diagonal. Output is ``np.uint8`` regardless of input
    dtype.
    """
    upper = np.triu(upper.astype(np.uint8, copy=False), k=1)
    return upper + upper.T


# ---------------------------------------------------------------------------
# Erdős–Rényi
# ---------------------------------------------------------------------------


def gen_er(
    n: int,
    p: float,
    rng: np.random.Generator,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> np.ndarray:
    """Erdős–Rényi G(n, p): each edge present independently with probability ``p``.

    For ``p > log(n) / n`` the graph is connected with high probability
    (Erdős & Rényi 1959); for sparser ``p`` the connectivity retry loop
    will dominate the cost or, past the retry cap, raise
    :class:`RetryExhausted`. Expected λ₂ concentrates near ``n p`` for
    ``p`` away from the connectivity threshold.

    Args:
        n: Number of vertices. Must be ≥ 2.
        p: Edge probability in (0, 1).
        rng: Explicit numpy Generator. No global state.
        max_retries: Connectivity-retry cap. Default 100 (`docs/DESIGN.md` §Corpus design).

    Returns:
        Connected ``np.uint8 (n, n)`` symmetric adjacency, zero diagonal.

    Raises:
        RetryExhausted: ``max_retries`` consecutive disconnected samples.

    References:
        Erdős, P. & Rényi, A. *On random graphs.* Publ. Math. Debrecen 6
        (1959), 290–297.
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be in (0, 1), got {p}")

    seed_low = _seed_low64(rng)
    for _attempt in range(1, max_retries + 1):
        upper = (rng.random((n, n)) < p).astype(np.uint8)
        adj = _symmetrize_upper(upper)
        if _is_connected_bfs(adj):
            return adj
    raise RetryExhausted(
        GeneratorParams("er", {"n": n, "p": p}, seed_low),
        max_retries,
    )


# ---------------------------------------------------------------------------
# Barabási–Albert
# ---------------------------------------------------------------------------


def gen_ba(
    n: int,
    m: int,
    rng: np.random.Generator,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> np.ndarray:
    """Barabási–Albert preferential attachment: each new vertex attaches
    to ``m`` existing vertices with probability proportional to their degree.

    Connectivity is guaranteed by construction (every new node attaches
    to ``m ≥ 1`` existing nodes which form a connected core). The
    retry loop is therefore a defense-in-depth check — it will only
    fire on numerical pathologies that should not occur. Expected λ₂
    is low for ``m = 1`` (trees) and grows with ``m``.

    Args:
        n: Number of vertices. Must be ≥ ``m + 1``.
        m: Edges added per new vertex. Must satisfy ``1 ≤ m < n``.
        rng: Explicit numpy Generator.
        max_retries: Defense-in-depth cap; rarely engaged for BA.

    Returns:
        Connected ``np.uint8 (n, n)`` symmetric adjacency, zero diagonal.

    Raises:
        RetryExhausted: never expected in practice; surfaces a bug if it fires.

    References:
        Barabási, A.-L. & Albert, R. *Emergence of scaling in random
        networks.* Science 286 (1999), 509–512.
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if not (1 <= m < n):
        raise ValueError(f"m must satisfy 1 <= m < n; got m={m}, n={n}")

    seed_low = _seed_low64(rng)
    for _attempt in range(1, max_retries + 1):
        adj = np.zeros((n, n), dtype=np.uint8)
        # Initial fully-connected core of m+1 vertices.
        core = m + 1
        for i in range(core):
            for j in range(i + 1, core):
                adj[i, j] = 1
                adj[j, i] = 1
        degree = adj.sum(axis=0).astype(np.float64)
        for new in range(core, n):
            # Preferential attachment: sample m distinct targets weighted by degree.
            targets: set[int] = set()
            weights = degree[:new].copy()
            while len(targets) < m:
                total = weights.sum()
                if total <= 0:
                    # Degenerate: should not happen because the core is connected
                    # and seeded with positive degree; defensive fallback.
                    break
                probs = weights / total
                t = int(rng.choice(new, p=probs))
                if t not in targets:
                    targets.add(t)
                    weights[t] = 0.0
            for t in targets:
                adj[new, t] = 1
                adj[t, new] = 1
                degree[t] += 1.0
                degree[new] += 1.0
        if _is_connected_bfs(adj):
            return adj
    raise RetryExhausted(
        GeneratorParams("ba", {"n": n, "m": m}, seed_low),
        max_retries,
    )


# ---------------------------------------------------------------------------
# Watts–Strogatz
# ---------------------------------------------------------------------------


def gen_ws(
    n: int,
    k: int,
    beta: float,
    rng: np.random.Generator,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> np.ndarray:
    """Watts–Strogatz small-world: start from a ring of ``k`` nearest
    neighbours, then rewire each edge with probability ``beta``.

    ``β = 0`` recovers the regular ring; ``β = 1`` is essentially random
    (close to ER). Intermediate ``β`` exhibits the small-world property
    (high clustering + short paths). Expected λ₂ smoothly interpolates
    between the cycle's small gap and ER's larger gap.

    Args:
        n: Number of vertices. Must be ≥ ``k + 1``.
        k: Initial nearest-neighbour count (each vertex connects to its
           ``k/2`` neighbours on each side). Must be even and < n.
        beta: Rewire probability in [0, 1]. β=0 is allowed (deterministic
           ring); β=1 is allowed.
        rng: Explicit numpy Generator.
        max_retries: Connectivity-retry cap. Default 100. The rewire
           pass can disconnect the graph for large β; small β rarely
           does.

    Returns:
        Connected ``np.uint8 (n, n)`` symmetric adjacency, zero diagonal.

    Raises:
        RetryExhausted: ``max_retries`` consecutive disconnected samples
            (most likely at high β with small k).

    References:
        Watts, D. J. & Strogatz, S. H. *Collective dynamics of "small-world"
        networks.* Nature 393 (1998), 440–442.
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if k < 2 or k >= n or k % 2 != 0:
        raise ValueError(f"k must be even and in [2, n); got k={k}, n={n}")
    if not (0.0 <= beta <= 1.0):
        raise ValueError(f"beta must be in [0, 1], got {beta}")

    seed_low = _seed_low64(rng)
    for _attempt in range(1, max_retries + 1):
        adj = np.zeros((n, n), dtype=np.uint8)
        # Build the ring lattice: each i connects to (i±1, i±2, ..., i±k/2) mod n.
        half = k // 2
        for i in range(n):
            for offset in range(1, half + 1):
                j = (i + offset) % n
                adj[i, j] = 1
                adj[j, i] = 1
        # Rewire pass: for each (i, j) with i < j and j = (i + offset) % n
        # within the ring, with probability β reattach j to a random vertex
        # that is not i and not already a neighbour of i.
        for offset in range(1, half + 1):
            for i in range(n):
                j = (i + offset) % n
                if rng.random() < beta:
                    # Candidates: all vertices except i and i's current neighbours.
                    candidates = np.flatnonzero(adj[i] == 0)
                    candidates = candidates[candidates != i]
                    if candidates.size == 0:
                        continue
                    new_j = int(rng.choice(candidates))
                    # Remove (i, j), add (i, new_j).
                    adj[i, j] = 0
                    adj[j, i] = 0
                    adj[i, new_j] = 1
                    adj[new_j, i] = 1
        if _is_connected_bfs(adj):
            return adj
    raise RetryExhausted(
        GeneratorParams("ws", {"n": n, "k": k, "beta": beta}, seed_low),
        max_retries,
    )


# ---------------------------------------------------------------------------
# k-regular (configuration model with rejection until simple)
# ---------------------------------------------------------------------------


def gen_regular(
    n: int,
    k: int,
    rng: np.random.Generator,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> np.ndarray:
    """Random ``k``-regular graph via configuration model with rejection.

    Implementation: assign each vertex ``k`` half-edges, pair them
    uniformly at random, reject if the result is non-simple
    (self-loops or parallel edges) or disconnected. Random ``k``-regular
    graphs have λ₂ in the band ``[k − 2√(k−1) + o(1), k]`` (Friedman's
    theorem on Ramanujan-like spectral gaps); for practical small ``n``
    the mass concentrates near ``k − 2√(k−1)``.

    Requires ``n * k`` even (sum of degrees must be even).

    Args:
        n: Number of vertices. Must be ≥ ``k + 1``.
        k: Target uniform degree. Must satisfy ``1 ≤ k < n`` and ``n*k``
           even.
        rng: Explicit numpy Generator.
        max_retries: Configuration-model rejection cap. Default 100.
           The configuration model rejects ~30 % of pairings at typical
           ``k`` (self-loops/parallels); 100 is comfortably above the
           99th percentile.

    Returns:
        Connected ``np.uint8 (n, n)`` symmetric adjacency, zero diagonal.

    Raises:
        RetryExhausted: ``max_retries`` rejections in a row.

    References:
        Bollobás, B. *A probabilistic proof of an asymptotic formula for
        the number of labelled regular graphs.* European J. Combin. 1
        (1980), 311–316.
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if not (1 <= k < n):
        raise ValueError(f"k must satisfy 1 <= k < n; got k={k}, n={n}")
    if (n * k) % 2 != 0:
        raise ValueError(f"n*k must be even; got n={n}, k={k}")

    seed_low = _seed_low64(rng)
    for _attempt in range(1, max_retries + 1):
        # Configuration-model stub list: each vertex appears k times.
        stubs = np.repeat(np.arange(n), k)
        rng.shuffle(stubs)
        adj = np.zeros((n, n), dtype=np.uint8)
        ok = True
        for pair in range(0, len(stubs), 2):
            u, v = int(stubs[pair]), int(stubs[pair + 1])
            if u == v or adj[u, v] != 0:
                ok = False
                break
            adj[u, v] = 1
            adj[v, u] = 1
        if not ok:
            continue
        if _is_connected_bfs(adj):
            return adj
    raise RetryExhausted(
        GeneratorParams("regular", {"n": n, "k": k}, seed_low),
        max_retries,
    )


# ---------------------------------------------------------------------------
# KNN-on-sphere
# ---------------------------------------------------------------------------


def gen_knn_sphere(
    n: int,
    k: int,
    rng: np.random.Generator,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> np.ndarray:
    """KNN graph on uniformly-sampled points of the 2-sphere.

    Sample ``n`` points uniformly on S², connect each point to its
    ``k`` nearest neighbours (Euclidean distance), symmetrise. Geometric
    graphs of this kind have a small spectral gap controlled by the
    manifold's Cheeger constant; expected λ₂ is therefore *low* across
    the parameter sweep, dominating the low-bucket portion of the
    Stage 3 corpus.

    Args:
        n: Number of vertices. Must be ≥ ``k + 1``.
        k: Number of nearest neighbours. Must satisfy ``1 ≤ k < n``.
        rng: Explicit numpy Generator.
        max_retries: Connectivity-retry cap. Default 100. KNN graphs
           with very small ``k`` can be disconnected if the sampled
           points cluster.

    Returns:
        Connected ``np.uint8 (n, n)`` symmetric adjacency, zero diagonal.

    Raises:
        RetryExhausted: ``max_retries`` disconnected samples (most likely
            at ``k = 2``).

    References:
        Maier, M., Hein, M. & von Luxburg, U. *Optimal construction of
        k-nearest-neighbor graphs for identifying noisy clusters.*
        Theoretical Computer Science 410 (2009), 1749–1764.
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if not (1 <= k < n):
        raise ValueError(f"k must satisfy 1 <= k < n; got k={k}, n={n}")

    seed_low = _seed_low64(rng)
    for _attempt in range(1, max_retries + 1):
        # Uniform on S² via the standard normal-then-normalize trick.
        pts = rng.standard_normal((n, 3))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        # Pairwise squared distances.
        diff = pts[:, None, :] - pts[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        np.fill_diagonal(d2, np.inf)  # exclude self
        # k nearest per row.
        nn = np.argpartition(d2, kth=k, axis=1)[:, :k]
        adj = np.zeros((n, n), dtype=np.uint8)
        rows = np.repeat(np.arange(n), k)
        cols = nn.reshape(-1)
        adj[rows, cols] = 1
        # Symmetrise (knn is directed; we want the undirected union).
        adj = np.maximum(adj, adj.T)
        np.fill_diagonal(adj, 0)
        if _is_connected_bfs(adj):
            return adj
    raise RetryExhausted(
        GeneratorParams("knn_sphere", {"n": n, "k": k}, seed_low),
        max_retries,
    )


# ---------------------------------------------------------------------------
# Edge-swap from a connected base
# ---------------------------------------------------------------------------


_EDGE_SWAP_BASES: Final[frozenset[str]] = frozenset({"er"})
"""Whitelist of permitted base families for :func:`gen_edge_swap`."""


def gen_edge_swap(
    n: int,
    base_kind: str,
    n_swaps: int,
    rng: np.random.Generator,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> np.ndarray:
    """Edge-swap Markov chain on a connected base graph.

    Start from a base graph (default: ER(n, p=0.2)); perform ``n_swaps``
    proposed double-edge swaps. Each proposal picks two edges (a, b)
    and (c, d) and replaces them with (a, c) and (b, d) if the result
    is simple and connected; otherwise the proposal is rejected and
    the next swap proceeds. The chain mixes back toward the
    distribution induced by the base family as ``n_swaps → ∞``;
    intermediate ``n_swaps`` values reach targeted bands of λ₂ that
    neither the base nor the limiting distribution covers.

    Connectivity is preserved by construction (rejected swaps leave
    the graph unchanged); the retry loop here only fires on a
    pathological base.

    Args:
        n: Number of vertices.
        base_kind: One of ``{"er"}``. Other bases reserved for future
            ADRs.
        n_swaps: Number of swap attempts. ≥ 0; 0 returns the base
            graph unchanged.
        rng: Explicit numpy Generator.
        max_retries: Defense-in-depth cap on base-graph regeneration.

    Returns:
        Connected ``np.uint8 (n, n)`` symmetric adjacency, zero diagonal.

    Raises:
        RetryExhausted: base generator exhausted (rare; would indicate
            a bug).
        ValueError: unknown ``base_kind``.

    References:
        Markov-chain mixing on labelled graphs; double-edge-swap chain.
        Bollobás (1980, op. cit.) for the configuration-model context.
    """
    if base_kind not in _EDGE_SWAP_BASES:
        raise ValueError(f"base_kind must be one of {sorted(_EDGE_SWAP_BASES)}; got {base_kind!r}")
    if n_swaps < 0:
        raise ValueError(f"n_swaps must be >= 0, got {n_swaps}")

    seed_low = _seed_low64(rng)
    # The base generator handles its own retries and raises RetryExhausted
    # if it fails; we bubble that up.
    if base_kind == "er":
        adj = gen_er(n, 0.2, rng, max_retries=max_retries)
    else:  # pragma: no cover — guarded by _EDGE_SWAP_BASES
        raise ValueError(f"unhandled base_kind {base_kind!r}")

    for _ in range(n_swaps):
        # Pick two distinct edges. With m edges, sample two indices in
        # [0, m). Edges are stored as upper-triangular pairs; recompute
        # cheaply each iteration since n is small (≤ 30).
        rows, cols = np.nonzero(np.triu(adj, k=1))
        m = rows.size
        if m < 2:
            break  # nothing to swap
        i, j = int(rng.integers(0, m)), int(rng.integers(0, m))
        if i == j:
            continue
        a, b = int(rows[i]), int(cols[i])
        c, d = int(rows[j]), int(cols[j])
        # Need {a, b} and {c, d} disjoint to avoid creating self-loops.
        if len({a, b, c, d}) != 4:
            continue
        # Proposed: remove (a, b), (c, d); add (a, c), (b, d).
        if adj[a, c] != 0 or adj[b, d] != 0:
            continue  # would create a parallel edge
        # Tentatively apply.
        adj[a, b] = adj[b, a] = 0
        adj[c, d] = adj[d, c] = 0
        adj[a, c] = adj[c, a] = 1
        adj[b, d] = adj[d, b] = 1
        if not _is_connected_bfs(adj):
            # Roll back.
            adj[a, b] = adj[b, a] = 1
            adj[c, d] = adj[d, c] = 1
            adj[a, c] = adj[c, a] = 0
            adj[b, d] = adj[d, b] = 0

    # Defense-in-depth: surface any disconnection bug loudly.
    if not _is_connected_bfs(adj):  # pragma: no cover — invariant by construction
        raise RetryExhausted(
            GeneratorParams(
                "edge_swap", {"n": n, "base_kind": base_kind, "n_swaps": n_swaps}, seed_low
            ),
            1,
        )
    return adj


# ---------------------------------------------------------------------------
# Public re-exports
# ---------------------------------------------------------------------------

__all__ = [
    "DEFAULT_MAX_RETRIES",
    "GeneratorParams",
    "RetryExhausted",
    "gen_ba",
    "gen_edge_swap",
    "gen_er",
    "gen_knn_sphere",
    "gen_regular",
    "gen_ws",
]
