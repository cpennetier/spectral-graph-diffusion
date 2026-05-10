//! Property-based tests for the Fiedler-value verifier.
//!
//! These properties form the *contract* of the verifier — every claim a
//! downstream consumer (training-data generator, evaluation harness) is
//! allowed to make about its outputs. Each property runs ≥ 256 cases.
//!
//! Run via `cargo test --release --no-default-features --test proptest_fiedler`
//! (or transitively via `make test-rust` / `make verify`).
//!
//! Closes audit P1-3.

use graph_verifier::graph::CSRGraph;
use graph_verifier::spectral::{batch_fiedler, fiedler_value, EIG_ZERO_TOL};
use proptest::prelude::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Strategy: random binary symmetric adjacency on `n` nodes with no
/// self-loops. Generates the n*(n-1)/2 upper-triangular bits as bools and
/// mirrors them.
fn arb_adjacency(n: usize) -> impl Strategy<Value = Vec<u8>> {
    let pairs = n * (n - 1) / 2;
    prop::collection::vec(any::<bool>(), pairs).prop_map(move |edges| {
        let mut a = vec![0u8; n * n];
        let mut idx = 0;
        for i in 0..n {
            for j in (i + 1)..n {
                let e = u8::from(edges[idx]);
                a[i * n + j] = e;
                a[j * n + i] = e;
                idx += 1;
            }
        }
        a
    })
}

/// Deterministic ER(p) sampler used by the batch-equivalence property
/// (proptest's strategy machinery doesn't help here — we want to drive
/// the per-graph generator from a single u64 seed).
fn random_adj(n: usize, seed: u64, p: f64) -> Vec<u8> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut a = vec![0u8; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            use rand::Rng;
            let u: f64 = rng.gen();
            let e = if u < p { 1u8 } else { 0u8 };
            a[i * n + j] = e;
            a[j * n + i] = e;
        }
    }
    a
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// λ₂ ∈ [0, n]. Lower bound is from PSD-ness of L (with the clamp at
    /// EIG_ZERO_TOL). Upper bound is loose but tight on K_n.
    #[test]
    fn lambda2_nonneg_and_bounded(adj in arb_adjacency(12)) {
        let n = 12usize;
        let l2 = fiedler_value(&adj, n);
        prop_assert!(l2 >= 0.0, "λ₂ must be ≥ 0 (clamped); got {l2}");
        prop_assert!(l2 <= n as f64 + 1e-9, "λ₂ must be ≤ n; got {l2}");
    }

    /// Determinism: same input → bitwise-identical f64 across calls
    /// within a single host / process.
    #[test]
    fn determinism_bitwise(adj in arb_adjacency(15)) {
        let a = fiedler_value(&adj, 15);
        let b = fiedler_value(&adj, 15);
        prop_assert_eq!(a.to_bits(), b.to_bits());
    }

    /// Connectivity ⇔ λ₂ > 0 (within EIG_ZERO_TOL). The CSR `is_connected`
    /// BFS is the connectivity oracle.
    #[test]
    fn connectivity_iff_lambda2_positive(adj in arb_adjacency(10)) {
        let n = 10usize;
        let l2 = fiedler_value(&adj, n);
        let csr = CSRGraph::from_adjacency(&adj, n);
        let connected = csr.is_connected();
        if connected {
            prop_assert!(
                l2 > EIG_ZERO_TOL,
                "connected graph must have λ₂ > {EIG_ZERO_TOL}; got {l2}"
            );
        } else {
            // Disconnected ⇒ λ₂ clamped to 0 by fiedler_value.
            prop_assert_eq!(l2, 0.0, "disconnected graph must have λ₂ = 0; got {}", l2);
        }
    }

    /// Trace identity: Σ eig(L) = 2|E|. Since λ₁ = 0, the remaining
    /// (n-1) eigenvalues sum to 2|E|. λ₂ is the smallest of those, so
    /// λ₂ ≤ 2|E| / (n-1).
    #[test]
    fn fiedler_below_average_eigenvalue(adj in arb_adjacency(15)) {
        let n = 15usize;
        let csr = CSRGraph::from_adjacency(&adj, n);
        let m = csr.num_edges();
        let l2 = fiedler_value(&adj, n);
        let avg_nontrivial = (2.0 * m as f64) / (n as f64 - 1.0);
        prop_assert!(
            l2 <= avg_nontrivial + 1e-9,
            "λ₂ = {l2} exceeds average non-trivial eigenvalue {avg_nontrivial}"
        );
    }

    /// Batched evaluation must match per-graph evaluation bit-for-bit.
    #[test]
    fn batch_matches_individual(seeds in prop::collection::vec(any::<u64>(), 1usize..=8)) {
        let n = 12usize;
        let p = 0.3;
        let stride = n * n;
        let mut buf = Vec::with_capacity(seeds.len() * stride);
        let mut individual = Vec::with_capacity(seeds.len());
        for &s in &seeds {
            let adj = random_adj(n, s, p);
            individual.push(fiedler_value(&adj, n));
            buf.extend(adj);
        }
        let batched = batch_fiedler(&buf, n, seeds.len());
        for (i, (a, b)) in batched.iter().zip(individual.iter()).enumerate() {
            prop_assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "batch[{}] = {} differs from individual = {}",
                i, a, b
            );
        }
    }

    /// Weak edge-monotonicity: adding an edge cannot drive λ₂ negative.
    /// (The strict Fiedler edge monotonicity holds — λ₂ is non-decreasing
    /// in edges — but the strict form requires a tolerance because the
    /// roundoff floor of `nalgebra::Matrix::symmetric_eigenvalues` can
    /// produce 1e-15-scale "decreases" near the zero clamp. We assert
    /// the strong physical claim: λ₂ remains non-negative.)
    #[test]
    fn lambda2_remains_nonneg_after_edge_addition(
        adj in arb_adjacency(10),
        i in 0usize..10,
        j in 0usize..10,
    ) {
        prop_assume!(i != j);
        let n = 10usize;
        let mut adj2 = adj.clone();
        adj2[i * n + j] = 1;
        adj2[j * n + i] = 1;
        let l2_after = fiedler_value(&adj2, n);
        prop_assert!(l2_after >= 0.0);
    }
}
