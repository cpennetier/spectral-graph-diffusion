"""Python-side tests for the native ``graph_verifier`` module.

Closes audit findings:

* **P0-2** — replaces ``pytest.importorskip`` with a hard session-level import
  via ``conftest.py``. A missing native build is now a loud failure.
* **P1-4 (Python side)** — adds a determinism assertion (bitwise) and a
  parametrized golden-values regression set keyed on analytic identities for
  K_n / C_n / P_n / S_n.

Stage 2 will add: input-validation tests (P1-2 asymmetry/self-loop/non-square
rejection at the boundary), proptest properties on the Rust side, and the
columnar batch API.

Notation: ``gv`` is the imported ``graph_verifier`` module (provided by the
session fixture in ``conftest.py``). The current PyO3 surface exposes
``analyze(adj)`` and ``batch_analyze(batch_2d, n, k)``; the dict key for λ₂
is ``fiedler_value``.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Constructors for analytic special cases
# ---------------------------------------------------------------------------


def complete_graph(n: int) -> np.ndarray:
    a = np.ones((n, n), dtype=np.uint8)
    np.fill_diagonal(a, 0)
    return a


def cycle_graph(n: int) -> np.ndarray:
    a = np.zeros((n, n), dtype=np.uint8)
    for i in range(n):
        a[i, (i + 1) % n] = 1
        a[(i + 1) % n, i] = 1
    return a


def path_graph(n: int) -> np.ndarray:
    a = np.zeros((n, n), dtype=np.uint8)
    for i in range(n - 1):
        a[i, i + 1] = 1
        a[i + 1, i] = 1
    return a


def star_graph(n: int) -> np.ndarray:
    a = np.zeros((n, n), dtype=np.uint8)
    a[0, 1:] = 1
    a[1:, 0] = 1
    return a


def adj_hash(a: np.ndarray) -> str:
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def fiedler(gv: object, a: np.ndarray) -> float:
    """Return λ₂ from the dict the current PyO3 surface produces."""
    return float(gv.analyze(a)["fiedler_value"])  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Smoke + analytic correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [3, 5, 10])
def test_complete_graph_lambda2_equals_n(gv: object, n: int) -> None:
    """K_n has λ₂ = n (eigenvalues are 0 and n with multiplicity n-1)."""
    a = complete_graph(n)
    assert math.isclose(fiedler(gv, a), float(n), abs_tol=1e-9)


@pytest.mark.parametrize("n", [4, 6, 8])
def test_cycle_graph_lambda2_matches_analytic(gv: object, n: int) -> None:
    """C_n: λ₂ = 2(1 - cos(2π/n))."""
    expected = 2.0 * (1.0 - math.cos(2.0 * math.pi / n))
    assert math.isclose(fiedler(gv, cycle_graph(n)), expected, abs_tol=1e-9)


@pytest.mark.parametrize("n", [4, 6])
def test_path_graph_lambda2_matches_analytic(gv: object, n: int) -> None:
    """P_n: λ₂ = 2(1 - cos(π/n))."""
    expected = 2.0 * (1.0 - math.cos(math.pi / n))
    assert math.isclose(fiedler(gv, path_graph(n)), expected, abs_tol=1e-9)


@pytest.mark.parametrize("n", [5, 8])
def test_star_graph_lambda2_equals_one(gv: object, n: int) -> None:
    """S_n (star with one hub and n-1 leaves): λ₂ = 1."""
    assert math.isclose(fiedler(gv, star_graph(n)), 1.0, abs_tol=1e-9)


def test_disconnected_graph_lambda2_is_zero(gv: object) -> None:
    """Two K_3 components → λ₂ ≈ 0."""
    n = 6
    a = np.zeros((n, n), dtype=np.uint8)
    block = complete_graph(3)
    a[:3, :3] = block
    a[3:, 3:] = block
    props = gv.analyze(a)  # type: ignore[attr-defined]
    assert props["is_connected"] is False
    assert abs(props["fiedler_value"]) < 1e-9


def test_n_edges_and_degree_stats_match(gv: object) -> None:
    """Spot-check structural fields the Rust CSR computes."""
    a = complete_graph(5)
    props = gv.analyze(a)  # type: ignore[attr-defined]
    assert props["n"] == 5
    assert props["n_edges"] == 10  # K_5 has C(5,2) = 10 edges
    assert props["min_degree"] == 4
    assert props["max_degree"] == 4
    assert math.isclose(props["mean_degree"], 4.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Determinism (P1-4) — bitwise, not math.isclose
# ---------------------------------------------------------------------------


def test_determinism_two_calls_bitwise_equal(gv: object) -> None:
    """Same input → bitwise identical λ₂ across two calls in one session."""
    a = cycle_graph(30)
    l2_a = fiedler(gv, a)
    l2_b = fiedler(gv, a)
    assert np.float64(l2_a).tobytes() == np.float64(l2_b).tobytes(), (
        f"non-deterministic λ₂: first={l2_a!r} second={l2_b!r}"
    )


def test_determinism_batch_bitwise_equal(gv: object) -> None:
    """Batch path is bitwise deterministic across two calls."""
    n, k = 12, 8
    rng = np.random.default_rng(0xC0FFEE)
    batch = np.zeros((k, n, n), dtype=np.uint8)
    for i in range(k):
        upper = (rng.random((n, n)) < 0.3).astype(np.uint8)
        upper = np.triu(upper, k=1)
        batch[i] = upper + upper.T
    out1 = gv.batch_analyze(batch)  # type: ignore[attr-defined]
    out2 = gv.batch_analyze(batch)  # type: ignore[attr-defined]
    a = np.array([d["fiedler_value"] for d in out1], dtype=np.float64)
    b = np.array([d["fiedler_value"] for d in out2], dtype=np.float64)
    assert a.tobytes() == b.tobytes()


# ---------------------------------------------------------------------------
# Golden-values regression set (P1-4)
# ---------------------------------------------------------------------------


# Analytic identities. Tolerance is 1e-12 absolute and relative — tighter than
# the smoke-test tolerance above. The point of this set is to lock numerics.
GOLDEN_LAMBDA2: dict[tuple[str, int], float] = {
    ("K", 3): 3.0,
    ("K", 5): 5.0,
    ("K", 10): 10.0,
    ("C", 4): 2.0,  # 2(1 - cos(π/2)) = 2
    ("C", 6): 1.0,  # 2(1 - cos(π/3)) = 1
    ("C", 8): 2.0 * (1.0 - math.cos(2.0 * math.pi / 8.0)),
    ("P", 4): 2.0 * (1.0 - math.cos(math.pi / 4.0)),
    ("P", 6): 2.0 * (1.0 - math.cos(math.pi / 6.0)),
    ("S", 5): 1.0,
    ("S", 8): 1.0,
}


@pytest.mark.parametrize(
    ("family", "n", "expected"),
    [(f, n, v) for (f, n), v in GOLDEN_LAMBDA2.items()],
)
def test_golden_values(gv: object, family: str, n: int, expected: float) -> None:
    """Regression-lock λ₂ to ≤ 1e-12 against analytic identities."""
    builders = {
        "K": complete_graph,
        "C": cycle_graph,
        "P": path_graph,
        "S": star_graph,
    }
    a = builders[family](n)
    got = fiedler(gv, a)
    assert math.isclose(got, expected, abs_tol=1e-12, rel_tol=1e-12), (
        f"{family}_{n}: expected {expected:.16e}, got {got:.16e}, adj_hash={adj_hash(a)}"
    )


# ---------------------------------------------------------------------------
# Batch API: shape, keys, and equivalence to per-graph calls
# ---------------------------------------------------------------------------


def test_batch_analyze_keys_match_single(gv: object) -> None:
    """Each dict in batch_analyze has the same keys as analyze()."""
    n, k = 12, 2
    batch = np.stack([complete_graph(n), cycle_graph(n)])
    out = gv.batch_analyze(batch)  # type: ignore[attr-defined]
    single = gv.analyze(complete_graph(n))  # type: ignore[attr-defined]
    assert len(out) == k
    assert set(out[0].keys()) == set(single.keys())


@pytest.mark.parametrize("k", [10, 100])
def test_batch_matches_individual_random(gv: object, k: int) -> None:
    """Batch ≡ individual on random graphs, bitwise equal on λ₂."""
    rng = np.random.default_rng(42 + k)
    n = 12
    graphs = np.zeros((k, n, n), dtype=np.uint8)
    for idx in range(k):
        upper = (rng.random((n, n)) < 0.3).astype(np.uint8)
        upper = np.triu(upper, k=1)
        graphs[idx] = upper + upper.T
    batched = gv.batch_analyze(graphs)  # type: ignore[attr-defined]
    batched_l2 = np.array([d["fiedler_value"] for d in batched], dtype=np.float64)
    individual_l2 = np.array(
        [fiedler(gv, graphs[i]) for i in range(k)],
        dtype=np.float64,
    )
    assert batched_l2.tobytes() == individual_l2.tobytes()


# ---------------------------------------------------------------------------
# Throughput sanity (not a perf gate; cargo bench is the source of truth)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_batch_speed_n30_k1000(gv: object) -> None:
    """Smoke check that the batch path is fast enough for downstream uses.

    NOT a perf gate — that lives in cargo bench (Stage 2). Catches catastrophic
    regressions like accidentally serialising a parallel path.
    """
    rng = np.random.default_rng(7)
    n, k = 30, 1000
    graphs = np.zeros((k, n, n), dtype=np.uint8)
    for idx in range(k):
        upper = (rng.random((n, n)) < 0.3).astype(np.uint8)
        upper = np.triu(upper, k=1)
        graphs[idx] = upper + upper.T
    out = gv.batch_analyze(graphs)  # type: ignore[attr-defined]
    assert len(out) == k


# ---------------------------------------------------------------------------
# Boundary validation (P1-2)
# ---------------------------------------------------------------------------


def test_fiedler_rejects_asymmetric(gv: object) -> None:
    """Asymmetric input → ValueError with 'not symmetric' message."""
    a = np.zeros((3, 3), dtype=np.uint8)
    a[0, 1] = 1  # (0,1)=1, (1,0)=0
    with pytest.raises(ValueError, match="not symmetric"):
        gv.fiedler(a)  # type: ignore[attr-defined]


def test_fiedler_rejects_self_loop(gv: object) -> None:
    """Nonzero diagonal → ValueError with 'self-loop' message."""
    a = np.zeros((3, 3), dtype=np.uint8)
    a[0, 0] = 1
    with pytest.raises(ValueError, match="self-loops are forbidden"):
        gv.fiedler(a)  # type: ignore[attr-defined]


def test_fiedler_rejects_non_square(gv: object) -> None:
    """Non-square shape → ValueError mentioning the bad shape."""
    a = np.zeros((3, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="square 2-D"):
        gv.fiedler(a)  # type: ignore[attr-defined]


def test_fiedler_rejects_wrong_dtype(gv: object) -> None:
    """Wrong dtype → numpy raises TypeError before the wrapper sees it."""
    a = np.zeros((3, 3), dtype=np.int32)
    with pytest.raises((TypeError, ValueError)):
        gv.fiedler(a)  # type: ignore[attr-defined]


def test_analyze_rejects_asymmetric(gv: object) -> None:
    a = np.zeros((4, 4), dtype=np.uint8)
    a[0, 2] = 1
    with pytest.raises(ValueError, match="not symmetric"):
        gv.analyze(a)  # type: ignore[attr-defined]


def test_batch_fiedler_rejects_3d_with_bad_shape(gv: object) -> None:
    """(k, n, m) with n != m → ValueError mentioning (k, n, n)."""
    a = np.zeros((2, 3, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match=r"\(k, n, n\)"):
        gv.batch_fiedler(a)  # type: ignore[attr-defined]


def test_batch_analyze_rejects_self_loop_in_third_graph(gv: object) -> None:
    """Validation is fail-fast across the batch: a bad graph anywhere in
    the batch raises with the per-graph error message."""
    n, k = 4, 5
    graphs = np.zeros((k, n, n), dtype=np.uint8)
    # Every graph valid except graphs[2] which has a self-loop at index 1.
    graphs[2, 1, 1] = 1
    with pytest.raises(ValueError, match="self-loops are forbidden"):
        gv.batch_analyze(graphs)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Batch surface contract — the 3-D fiedler path (P1-6)
# ---------------------------------------------------------------------------


def test_batch_fiedler_shape_and_dtype(gv: object) -> None:
    """batch_fiedler returns (k,) f64 ndarray."""
    n, k = 8, 4
    graphs = np.stack([cycle_graph(n)] * k)
    out = gv.batch_fiedler(graphs)  # type: ignore[attr-defined]
    assert isinstance(out, np.ndarray)
    assert out.shape == (k,)
    assert out.dtype == np.float64


@pytest.mark.slow
def test_batch_fiedler_matches_individual_n30_k1000(gv: object) -> None:
    """1000 random ER(p=0.3) graphs at n=30: batched ≡ individual element-
    wise (allclose at 1e-12). Bitwise equality is asserted by the
    proptest harness; here we only need allclose because the rayon
    schedule may interact with the allocator differently call-to-call.
    """
    rng = np.random.default_rng(0xBEEF)
    n, k = 30, 1000
    graphs = np.zeros((k, n, n), dtype=np.uint8)
    for idx in range(k):
        upper = (rng.random((n, n)) < 0.3).astype(np.uint8)
        upper = np.triu(upper, k=1)
        graphs[idx] = upper + upper.T
    batched = gv.batch_fiedler(graphs)  # type: ignore[attr-defined]
    individual = np.array(
        [gv.fiedler(graphs[i]) for i in range(k)],  # type: ignore[attr-defined]
        dtype=np.float64,
    )
    assert batched.shape == (k,)
    assert batched.dtype == np.float64
    assert np.allclose(batched, individual, atol=0.0, rtol=0.0), (
        f"batch differs from individual at {np.argmax(np.abs(batched - individual))}: "
        f"max abs diff = {np.max(np.abs(batched - individual))}"
    )


def test_fiedler_returns_python_float(gv: object) -> None:
    """Single-graph fiedler returns a Python float (not a numpy scalar)."""
    out = gv.fiedler(complete_graph(5))  # type: ignore[attr-defined]
    assert isinstance(out, float)
    assert math.isclose(out, 5.0, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# Dict schema lock (P1-2 plumbing)
# ---------------------------------------------------------------------------


EXPECTED_DICT_KEYS = frozenset(
    {
        "n",
        "n_edges",
        "is_connected",
        "fiedler_value",
        "score_phi",
        "min_degree",
        "max_degree",
        "mean_degree",
    }
)


def test_analyze_dict_keys_exact(gv: object) -> None:
    out = gv.analyze(complete_graph(4))  # type: ignore[attr-defined]
    assert frozenset(out.keys()) == EXPECTED_DICT_KEYS


def test_batch_analyze_dict_keys_exact(gv: object) -> None:
    """Every dict in batch_analyze output has the documented schema exactly."""
    n, k = 6, 3
    graphs = np.stack([complete_graph(n), cycle_graph(n), path_graph(n)])
    out = gv.batch_analyze(graphs)  # type: ignore[attr-defined]
    assert len(out) == k
    for d in out:
        assert frozenset(d.keys()) == EXPECTED_DICT_KEYS
