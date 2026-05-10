"""Tests for the six graph generators in :mod:`data.generators`.

Two layers of contract:

1. **Golden-hash determinism.** Seven ``(seed, params) → adjacency_hash``
   fixtures per family lock the byte-level output. Any future change to
   a generator's algorithm breaks the hash, forcing a deliberate
   decision (and an ADR if appropriate).
2. **Property tests at scale** (50 random ``(seed, params)`` per family):
   output is ``np.uint8 (n, n)``, symmetric, zero-diagonal, passes
   :func:`graph_verifier.fiedler` without raising, and is connected.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from data.generators import (
    RetryExhausted,
    gen_ba,
    gen_edge_swap,
    gen_er,
    gen_knn_sphere,
    gen_regular,
    gen_ws,
)

# ---------------------------------------------------------------------------
# Golden hashes — locks determinism
# ---------------------------------------------------------------------------

ER_GOLDEN: list[tuple[int, dict, str]] = [
    (0, {"p": 0.20}, "11858de6dcdb5ab9"),
    (1, {"p": 0.30}, "3892fb0e858ceb1e"),
    (2, {"p": 0.40}, "ad84ad7b9434b98b"),
    (3, {"p": 0.50}, "122513f3542f5d90"),
    (4, {"p": 0.20}, "70ed971f31608688"),
    (5, {"p": 0.70}, "ec1a44ac9b7129fb"),
    (6, {"p": 0.90}, "0e7b0e5c3cac02e8"),
]

BA_GOLDEN: list[tuple[int, dict, str]] = [
    (0, {"m": 1}, "e02e3416c90f3455"),
    (1, {"m": 2}, "3ca3e66b0b7e27f5"),
    (2, {"m": 3}, "4b26ff68a406a1db"),
    (3, {"m": 5}, "aafb982b26572ccc"),
    (4, {"m": 8}, "b75bd6131e13b8ec"),
    (5, {"m": 12}, "edbc9bbf6e94fd2c"),
    (6, {"m": 3}, "d102d7c42a6fb308"),
]

WS_GOLDEN: list[tuple[int, dict, str]] = [
    (0, {"k": 4, "beta": 0.0}, "35e7a2052b2b3f3d"),
    (1, {"k": 4, "beta": 0.1}, "8f522ac2448f6d0e"),
    (2, {"k": 4, "beta": 0.5}, "aa887849a1667ffd"),
    (3, {"k": 6, "beta": 0.3}, "5bc7c22679a2d3f5"),
    (4, {"k": 8, "beta": 0.5}, "a8fdc796704c1adb"),
    (5, {"k": 10, "beta": 0.8}, "d2b1c77476e688cc"),
    (6, {"k": 4, "beta": 1.0}, "e89823c75206769d"),
]

REGULAR_GOLDEN: list[tuple[int, dict, str]] = [
    (100, {"k": 2}, "b9310db6be02b919"),
    (101, {"k": 3}, "4db5624017381e4d"),
    (103, {"k": 4}, "240743baf298fb74"),
    (103, {"k": 2}, "1f96de05bd47a45a"),
    (104, {"k": 3}, "30b9321d0507ddbd"),
    (105, {"k": 4}, "1646e88e290ac6ab"),
    (106, {"k": 4}, "7fb47284a4459f54"),
]

KNN_SPHERE_GOLDEN: list[tuple[int, dict, str]] = [
    (0, {"k": 2}, "df5be22748cbfdb7"),
    (1, {"k": 3}, "55857345099713b9"),
    (2, {"k": 4}, "7c3643456b44e4e3"),
    (3, {"k": 5}, "a506f835c2681fce"),
    (4, {"k": 6}, "6219f8006a6609bb"),
    (5, {"k": 8}, "7657e3db2be11797"),
    (6, {"k": 4}, "069ec227ea16fe82"),
]

EDGE_SWAP_GOLDEN: list[tuple[int, dict, str]] = [
    (0, {"base_kind": "er", "n_swaps": 10}, "4695bbe1a3596541"),
    (1, {"base_kind": "er", "n_swaps": 50}, "abb3aac8411adaaf"),
    (2, {"base_kind": "er", "n_swaps": 200}, "4f7ad97802c719bf"),
    (3, {"base_kind": "er", "n_swaps": 500}, "f2e05b4c10f0455e"),
    (4, {"base_kind": "er", "n_swaps": 1000}, "a6e67bccc44cbd37"),
    (5, {"base_kind": "er", "n_swaps": 200}, "cf7c96c1583070a8"),
    (6, {"base_kind": "er", "n_swaps": 200}, "1bf355e67621e22a"),
]


def _adj_hash(adj: np.ndarray) -> str:
    return hashlib.sha256(adj.tobytes()).hexdigest()[:16]


@pytest.mark.parametrize(("seed", "params", "expected"), ER_GOLDEN)
def test_er_golden(seed: int, params: dict, expected: str) -> None:
    rng = np.random.default_rng(seed)
    adj = gen_er(n=30, rng=rng, **params)
    assert _adj_hash(adj) == expected


@pytest.mark.parametrize(("seed", "params", "expected"), BA_GOLDEN)
def test_ba_golden(seed: int, params: dict, expected: str) -> None:
    rng = np.random.default_rng(seed)
    adj = gen_ba(n=30, rng=rng, **params)
    assert _adj_hash(adj) == expected


@pytest.mark.parametrize(("seed", "params", "expected"), WS_GOLDEN)
def test_ws_golden(seed: int, params: dict, expected: str) -> None:
    rng = np.random.default_rng(seed)
    adj = gen_ws(n=30, rng=rng, **params)
    assert _adj_hash(adj) == expected


@pytest.mark.parametrize(("seed", "params", "expected"), REGULAR_GOLDEN)
def test_regular_golden(seed: int, params: dict, expected: str) -> None:
    rng = np.random.default_rng(seed)
    adj = gen_regular(n=30, rng=rng, **params)
    assert _adj_hash(adj) == expected


@pytest.mark.parametrize(("seed", "params", "expected"), KNN_SPHERE_GOLDEN)
def test_knn_sphere_golden(seed: int, params: dict, expected: str) -> None:
    rng = np.random.default_rng(seed)
    adj = gen_knn_sphere(n=30, rng=rng, **params)
    assert _adj_hash(adj) == expected


@pytest.mark.parametrize(("seed", "params", "expected"), EDGE_SWAP_GOLDEN)
def test_edge_swap_golden(seed: int, params: dict, expected: str) -> None:
    rng = np.random.default_rng(seed)
    adj = gen_edge_swap(n=30, rng=rng, **params)
    assert _adj_hash(adj) == expected


# ---------------------------------------------------------------------------
# Property tests: shape, dtype, symmetry, zero-diagonal, verifier-acceptance
# ---------------------------------------------------------------------------


def _check_invariants(gv, adj: np.ndarray) -> None:
    """Assert the cross-cutting output contract."""
    assert adj.dtype == np.uint8
    assert adj.shape == (30, 30)
    assert np.all(np.diagonal(adj) == 0)
    assert np.array_equal(adj, adj.T)
    # Verifier-accepts is the load-bearing one; if any prior assertion
    # passes but this raises, the generator violates its boundary contract.
    gv.fiedler(adj)


def _scan_with_retry_skip(
    gen,
    fixed_params: dict,
    seed_low: int,
    seed_high: int,
    gv,
) -> int:
    """Drive ``gen`` across seeds [seed_low, seed_high). Skip RetryExhausted
    (some param combinations have legitimate connectivity-floor failures).
    Returns the count of successful, invariant-passing graphs.
    """
    successes = 0
    for s in range(seed_low, seed_high):
        try:
            adj = gen(n=30, rng=np.random.default_rng(s), **fixed_params)
        except RetryExhausted:
            continue
        _check_invariants(gv, adj)
        successes += 1
    return successes


@pytest.mark.parametrize("p", [0.20, 0.30, 0.50, 0.70])
def test_er_invariants_at_scale(gv, p: float) -> None:
    successes = _scan_with_retry_skip(gen_er, {"p": p}, 0, 50, gv)
    assert successes >= 45  # ER at p>=0.2 essentially always succeeds at n=30


@pytest.mark.parametrize("m", [1, 2, 3, 5])
def test_ba_invariants_at_scale(gv, m: int) -> None:
    successes = _scan_with_retry_skip(gen_ba, {"m": m}, 0, 50, gv)
    assert successes == 50  # BA never fails the connectivity check


@pytest.mark.parametrize("k", [2, 4, 8])
@pytest.mark.parametrize("beta", [0.1, 0.3, 0.5])
def test_ws_invariants_at_scale(gv, k: int, beta: float) -> None:
    successes = _scan_with_retry_skip(gen_ws, {"k": k, "beta": beta}, 0, 50, gv)
    # WS at small k + high β can occasionally disconnect; require >=80% success
    assert successes >= 40


@pytest.mark.parametrize("k", [2, 3, 4])
def test_regular_invariants_at_scale(gv, k: int) -> None:
    # Configuration-model rejection caps success rate; require >=80% at k<=4
    successes = _scan_with_retry_skip(gen_regular, {"k": k}, 0, 50, gv)
    assert successes >= 40


@pytest.mark.parametrize("k", [3, 4, 5, 6, 8])
def test_knn_sphere_invariants_at_scale(gv, k: int) -> None:
    successes = _scan_with_retry_skip(gen_knn_sphere, {"k": k}, 0, 50, gv)
    # k=2 sometimes disconnects on clustered samples; k>=3 robust
    assert successes >= 45


@pytest.mark.parametrize("n_swaps", [10, 50, 200, 500])
def test_edge_swap_invariants_at_scale(gv, n_swaps: int) -> None:
    successes = _scan_with_retry_skip(
        gen_edge_swap, {"base_kind": "er", "n_swaps": n_swaps}, 0, 50, gv
    )
    assert successes >= 48  # edge-swap rarely fails (ER base + connectivity-preserving swaps)


# ---------------------------------------------------------------------------
# Determinism: same (seed, params) twice → same bytes
# ---------------------------------------------------------------------------


def test_er_two_calls_same_bytes(gv) -> None:
    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)
    a = gen_er(n=30, p=0.3, rng=rng_a)
    b = gen_er(n=30, p=0.3, rng=rng_b)
    assert a.tobytes() == b.tobytes()


def test_ba_two_calls_same_bytes(gv) -> None:
    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)
    a = gen_ba(n=30, m=3, rng=rng_a)
    b = gen_ba(n=30, m=3, rng=rng_b)
    assert a.tobytes() == b.tobytes()


# ---------------------------------------------------------------------------
# Input validation: bad params raise
# ---------------------------------------------------------------------------


def test_er_rejects_p_at_boundary() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=r"p must be in"):
        gen_er(n=30, p=0.0, rng=rng)
    with pytest.raises(ValueError, match=r"p must be in"):
        gen_er(n=30, p=1.0, rng=rng)


def test_ba_rejects_m_too_large() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=r"m must satisfy"):
        gen_ba(n=5, m=5, rng=rng)


def test_ws_rejects_odd_k() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=r"k must be even"):
        gen_ws(n=30, k=3, beta=0.1, rng=rng)


def test_regular_rejects_odd_nk() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=r"n\*k must be even"):
        gen_regular(n=31, k=3, rng=rng)


def test_edge_swap_rejects_unknown_base() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=r"base_kind"):
        gen_edge_swap(n=30, base_kind="hyperbolic", n_swaps=10, rng=rng)


# ---------------------------------------------------------------------------
# RetryExhausted carries diagnostics
# ---------------------------------------------------------------------------


def test_retry_exhausted_carries_context() -> None:
    """Force an infeasible regular slot (k=20 at n=30) → typed exhaustion."""
    rng = np.random.default_rng(0)
    with pytest.raises(RetryExhausted) as exc:
        # k=20 at n=30 → simple-pairing probability is essentially zero
        gen_regular(n=30, k=20, rng=rng, max_retries=5)
    err = exc.value
    assert err.ctx.family == "regular"
    assert err.ctx.params == {"n": 30, "k": 20}
    assert err.attempts == 5
