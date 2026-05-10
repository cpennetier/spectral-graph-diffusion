//! Spectral graph properties via native Rust eigendecomposition.
//!
//! # Background
//!
//! For an undirected graph G = (V, E) on n vertices with adjacency matrix
//! A ∈ {0,1}^{n×n} (symmetric, zero diagonal), the *combinatorial Laplacian*
//! is
//!
//! ```text
//!     L = D − A,    where D = diag(A · 1_n).
//! ```
//!
//! L is real, symmetric, and positive semi-definite. Its eigenvalues
//! 0 = λ₁ ≤ λ₂ ≤ … ≤ λₙ satisfy λ₁ = 0 with eigenvector 1_n. The
//! second-smallest eigenvalue λ₂ is the *Fiedler value* (algebraic
//! connectivity, Fiedler 1973). λ₂ > 0 iff G is connected; for
//! disconnected G, the multiplicity of 0 equals the number of connected
//! components.
//!
//! # Algorithm
//!
//! `nalgebra`'s `Matrix::symmetric_eigenvalues` performs Householder
//! tridiagonalization (≈ (4/3)·n³ flops) followed by implicit-shift
//! symmetric QR on the tridiagonal (O(n²) per iteration, ≈ 30
//! iterations to convergence), with **no eigenvector accumulation** —
//! the Q update step that `SymmetricEigen::new` performs is skipped.
//! Stage 2.5 (`docs/DESIGN.md` §Verifier design) measured this as a 17–46 % single-call speedup
//! over the full eigendecomposition, scaling with n. Batched evaluation
//! is parallelized over the batch axis via [`rayon`]. There is no
//! LAPACK dependency.
//!
//! # Accuracy
//!
//! The choice is sound for f64 throughout; eigenvalue accuracy is
//! O(n · ε) where ε is machine epsilon. For n ≤ 100 the absolute error
//! is well below `1e-12`. Single-host bitwise determinism is asserted in
//! `verifier/tests/proptest_fiedler.rs::determinism_bitwise`.
//!
//! # References
//!
//! * Fiedler, M. *Algebraic connectivity of graphs.* Czech. Math. J. 23
//!   (1973), 298–305.
//! * Golub, G. H. & Van Loan, C. F. *Matrix Computations*, 4th ed.,
//!   Johns Hopkins, 2013, §8.3.

use nalgebra::DMatrix;
use rayon::prelude::*;

/// Numerical tolerance below which a Laplacian eigenvalue is treated as
/// exactly zero. Used to clamp roundoff leak in [`fiedler_value`] and as
/// the connectivity-vs-disconnected tipping point in downstream tests.
pub const EIG_ZERO_TOL: f64 = 1e-9;

/// Errors produced by spectral validation.
///
/// The PyO3 surface (`crate::python`) maps each variant to a `PyValueError`
/// via the `Display` impl from `thiserror`. The pure-Rust API surfaces
/// `Result<_, SpectralError>` so callers can branch on the variant.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SpectralError {
    /// Slice length does not equal `n*n`.
    #[error(
        "adjacency must be square; got slice length {got} for n={n} (expected n*n = {expected})"
    )]
    NotSquare {
        /// Declared side length.
        n: usize,
        /// Actual slice length.
        got: usize,
        /// Expected slice length, `n*n`.
        expected: usize,
    },

    /// `A[i,j] != A[j,i]` for some `i < j`.
    #[error("adjacency is not symmetric: A[{i},{j}]={a} but A[{j},{i}]={b}")]
    Asymmetric {
        /// Row index of the asymmetric entry.
        i: usize,
        /// Column index of the asymmetric entry.
        j: usize,
        /// Upper-triangle value.
        a: u8,
        /// Lower-triangle value.
        b: u8,
    },

    /// `A[i,i] != 0` for some `i` (self-loops are forbidden).
    #[error("adjacency has nonzero diagonal at index {i} (self-loops are forbidden)")]
    SelfLoop {
        /// Index where the self-loop was found.
        i: usize,
    },
}

/// Validate that a flat row-major slice of length `n*n` is a binary
/// symmetric adjacency with zero diagonal.
///
/// Treats any nonzero `u8` as "edge present"; symmetry is checked on the
/// raw `u8` values, so `A[i,j]=2, A[j,i]=1` is rejected as asymmetric.
///
/// # Complexity
///
/// O(n²) reads, O(1) extra memory.
pub fn validate_adjacency(adj: &[u8], n: usize) -> Result<(), SpectralError> {
    let expected = n.checked_mul(n).expect("n*n overflows usize");
    if adj.len() != expected {
        return Err(SpectralError::NotSquare {
            n,
            got: adj.len(),
            expected,
        });
    }
    for i in 0..n {
        if adj[i * n + i] != 0 {
            return Err(SpectralError::SelfLoop { i });
        }
        for j in (i + 1)..n {
            let a = adj[i * n + j];
            let b = adj[j * n + i];
            if a != b {
                return Err(SpectralError::Asymmetric { i, j, a, b });
            }
        }
    }
    Ok(())
}

/// Build the combinatorial Laplacian L = D − A from a row-major adjacency.
///
/// Treats any nonzero entry as an edge of weight 1. **Does NOT validate
/// symmetry** — call [`validate_adjacency`] first if the input is not
/// trusted.
///
/// # Complexity
///
/// O(n²) writes, allocates a single `DMatrix<f64>` of size `n*n`.
#[inline]
pub fn build_laplacian(adj: &[u8], n: usize) -> DMatrix<f64> {
    debug_assert_eq!(adj.len(), n * n);
    let mut laplacian = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        let mut deg = 0.0_f64;
        for j in 0..n {
            if adj[i * n + j] != 0 {
                laplacian[(i, j)] = -1.0;
                deg += 1.0;
            }
        }
        laplacian[(i, i)] = deg;
    }
    laplacian
}

/// Compute the Fiedler value λ₂ for a single graph.
///
/// Returns the second-smallest eigenvalue of the combinatorial Laplacian,
/// clamped to 0 if below [`EIG_ZERO_TOL`] (absorbs floating-point leak
/// for disconnected graphs, where the true value is 0). For n < 2 returns
/// 0.0 by convention.
///
/// # Algorithm
///
/// Householder tridiagonalization + implicit-shift symmetric QR on the
/// tridiagonal, eigenvalues-only (no eigenvector accumulation). Invoked
/// via `nalgebra`'s `Matrix::symmetric_eigenvalues`, which skips the Q
/// update step that `SymmetricEigen::new` would otherwise perform. O(n³)
/// flops, with a smaller constant than the full eigendecomposition.
///
/// # Determinism
///
/// On a single host with a single allocator and a single `nalgebra`
/// build, repeated calls return bitwise-identical f64. This is asserted
/// in `verifier/tests/proptest_fiedler.rs::determinism_bitwise`.
/// Cross-host determinism is **not** guaranteed because `nalgebra`'s
/// kernels may dispatch to different SIMD widths depending on the build.
///
/// # Panics
///
/// Panics in debug builds if `adj.len() != n*n`. Use [`validate_adjacency`]
/// to convert wrong-shape inputs into a typed error.
///
/// # Examples
///
/// ```
/// use graph_verifier::spectral::fiedler_value;
/// // Triangle K_3: λ₂ = 3 (eigenvalues are 0, 3, 3).
/// let k3 = vec![0,1,1, 1,0,1, 1,1,0];
/// let l2 = fiedler_value(&k3, 3);
/// assert!((l2 - 3.0).abs() < 1e-9);
/// ```
pub fn fiedler_value(adj: &[u8], n: usize) -> f64 {
    if n < 2 {
        return 0.0;
    }
    let l = build_laplacian(adj, n);
    let mut eigs: Vec<f64> = l.symmetric_eigenvalues().iter().copied().collect();
    eigs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lambda2 = eigs[1];
    if lambda2 < EIG_ZERO_TOL {
        // Clamp roundoff. λ₂ < 0 is mathematically impossible (PSD).
        0.0
    } else {
        lambda2
    }
}

/// Compute Fiedler values for `k` graphs of size `n` packed contiguously
/// in row-major order in `adjacencies` (total length `k * n * n`).
///
/// Parallelized over the batch axis via [`rayon`]. The number of worker
/// threads is controlled by `RAYON_NUM_THREADS`.
///
/// # Performance
///
/// At n = 30 on an Apple M-series host (`darwin/aarch64`,
/// `lto="thin"`, `codegen-units=1`): median **265 ms for k = 50 000**
/// (≈ 188 K graphs/s amortized; ~6.5× over single-threaded). See
/// `verifier/benches/throughput.rs` for the authoritative numbers
/// on the build host.
///
/// # Panics
///
/// Panics in debug builds if `adjacencies.len() != k * n * n`.
pub fn batch_fiedler(adjacencies: &[u8], n: usize, k: usize) -> Vec<f64> {
    debug_assert_eq!(adjacencies.len(), k * n * n);
    let stride = n * n;
    (0..k)
        .into_par_iter()
        .map(|i| {
            let start = i * stride;
            let end = start + stride;
            fiedler_value(&adjacencies[start..end], n)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use std::f64::consts::PI;

    fn complete_graph(n: usize) -> Vec<u8> {
        let mut a = vec![0u8; n * n];
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    a[i * n + j] = 1;
                }
            }
        }
        a
    }

    fn cycle_graph(n: usize) -> Vec<u8> {
        let mut a = vec![0u8; n * n];
        for i in 0..n {
            let next = (i + 1) % n;
            a[i * n + next] = 1;
            a[next * n + i] = 1;
        }
        a
    }

    fn path_graph(n: usize) -> Vec<u8> {
        let mut a = vec![0u8; n * n];
        for i in 0..(n - 1) {
            a[i * n + (i + 1)] = 1;
            a[(i + 1) * n + i] = 1;
        }
        a
    }

    fn star_graph(n: usize) -> Vec<u8> {
        let mut a = vec![0u8; n * n];
        for i in 1..n {
            a[i] = 1; // (0, i)
            a[i * n] = 1; // (i, 0)
        }
        a
    }

    #[test]
    fn complete_graph_lambda2_equals_n() {
        for n in [3usize, 5, 8, 30] {
            let l2 = fiedler_value(&complete_graph(n), n);
            assert_relative_eq!(l2, n as f64, epsilon = 1e-9);
        }
    }

    #[test]
    fn cycle_graph_lambda2_matches_analytic() {
        for n in [4usize, 6, 8, 30] {
            let l2 = fiedler_value(&cycle_graph(n), n);
            let expected = 2.0 * (1.0 - (2.0 * PI / n as f64).cos());
            assert_relative_eq!(l2, expected, epsilon = 1e-9);
        }
    }

    #[test]
    fn path_graph_lambda2_matches_analytic() {
        for n in [4usize, 6, 8, 30] {
            let l2 = fiedler_value(&path_graph(n), n);
            let expected = 2.0 * (1.0 - (PI / n as f64).cos());
            assert_relative_eq!(l2, expected, epsilon = 1e-9);
        }
    }

    #[test]
    fn star_graph_lambda2_equals_one() {
        for n in [4usize, 6, 30] {
            let l2 = fiedler_value(&star_graph(n), n);
            assert_relative_eq!(l2, 1.0, epsilon = 1e-9);
        }
    }

    #[test]
    fn disconnected_graph_lambda2_is_zero() {
        // Two K_3 components on 6 nodes → λ₂ = 0 (multiplicity 2 of zero).
        let n = 6;
        let mut a = vec![0u8; n * n];
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    a[i * n + j] = 1;
                }
            }
        }
        for i in 3..6 {
            for j in 3..6 {
                if i != j {
                    a[i * n + j] = 1;
                }
            }
        }
        let l2 = fiedler_value(&a, n);
        assert_eq!(
            l2, 0.0,
            "expected λ₂ clamped to 0 for disconnected, got {l2}"
        );
    }

    #[test]
    fn empty_and_singleton_return_zero() {
        assert_eq!(fiedler_value(&[], 0), 0.0);
        assert_eq!(fiedler_value(&[0u8], 1), 0.0);
    }

    #[test]
    fn validate_rejects_asymmetric() {
        let mut a = vec![0u8; 9];
        a[1] = 1; // (0,1)=1, (1,0)=0
        let r = validate_adjacency(&a, 3);
        assert!(
            matches!(
                r,
                Err(SpectralError::Asymmetric {
                    i: 0,
                    j: 1,
                    a: 1,
                    b: 0
                })
            ),
            "got {r:?}"
        );
    }

    #[test]
    fn validate_rejects_self_loop() {
        let mut a = vec![0u8; 9];
        a[0] = 1; // diagonal
        let r = validate_adjacency(&a, 3);
        assert!(matches!(r, Err(SpectralError::SelfLoop { i: 0 })));
    }

    #[test]
    fn validate_rejects_wrong_shape() {
        let a = vec![0u8; 8];
        let r = validate_adjacency(&a, 3);
        assert!(matches!(
            r,
            Err(SpectralError::NotSquare {
                n: 3,
                got: 8,
                expected: 9
            })
        ));
    }

    #[test]
    fn validate_accepts_valid() {
        let a = cycle_graph(6);
        assert!(validate_adjacency(&a, 6).is_ok());
    }

    #[test]
    fn determinism_two_calls_bitwise_equal() {
        let a = cycle_graph(30);
        let l2_a = fiedler_value(&a, 30);
        let l2_b = fiedler_value(&a, 30);
        assert_eq!(
            l2_a.to_bits(),
            l2_b.to_bits(),
            "λ₂ not bitwise-deterministic"
        );
    }

    #[test]
    fn batch_matches_individual_bitwise() {
        let n = 30;
        let mut all = Vec::with_capacity(4 * n * n);
        all.extend(complete_graph(n));
        all.extend(cycle_graph(n));
        all.extend(path_graph(n));
        all.extend(star_graph(n));
        let batched = batch_fiedler(&all, n, 4);
        let individual = [
            fiedler_value(&complete_graph(n), n),
            fiedler_value(&cycle_graph(n), n),
            fiedler_value(&path_graph(n), n),
            fiedler_value(&star_graph(n), n),
        ];
        for (i, (a, b)) in batched.iter().zip(individual.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "batch[{i}] = {a} differs from individual = {b}"
            );
        }
    }

    #[test]
    fn lambda2_is_non_negative() {
        let l2 = fiedler_value(&cycle_graph(15), 15);
        assert!(l2 >= 0.0);
    }
}
