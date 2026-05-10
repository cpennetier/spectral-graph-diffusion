//! Head-to-head benchmark of the verifier's eigensolver against
//! alternatives: `faer` (pure-Rust SIMD-tuned) and `ndarray-linalg`
//! over a system LAPACK (homebrew OpenBLAS on macOS, apt OpenBLAS on
//! Linux).
//!
//! **Gated behind the `bench-alternatives` feature** (see Cargo.toml).
//! `cargo bench --no-default-features` does NOT compile this file;
//! `cargo bench --features bench-alternatives --no-default-features
//! --bench alternatives` is the canonical invocation.
//!
//! Drives `docs/DESIGN.md` §Verifier design's decision: keep `nalgebra::Matrix::symmetric_eigenvalues`
//! (Stage 2.5 default) vs. switch to `faer` or `ndarray-linalg`. The
//! decision rule is documented in the ADR; the bar is high.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use graph_verifier::spectral::fiedler_value as fiedler_nalgebra;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

// ---------------------------------------------------------------------------
// Random adjacency generator (mirrors verifier/benches/throughput.rs so the
// inputs are bit-identical across the two harnesses).
// ---------------------------------------------------------------------------

fn random_adj(n: usize, seed: u64, p: f64) -> Vec<u8> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut a = vec![0u8; n * n];
    use rand::Rng;
    for i in 0..n {
        for j in (i + 1)..n {
            let u: f64 = rng.gen();
            let e = if u < p { 1u8 } else { 0u8 };
            a[i * n + j] = e;
            a[j * n + i] = e;
        }
    }
    a
}

// ---------------------------------------------------------------------------
// faer: pure-Rust, SIMD-tuned. Eigenvalues-only via SelfAdjointEigen with
// `compute_eigenvectors = false` (or the `_eigenvalues_*` shortcut, depending
// on the API surface available in the pinned faer version).
// ---------------------------------------------------------------------------

fn fiedler_value_faer(adj: &[u8], n: usize) -> f64 {
    if n < 2 {
        return 0.0;
    }
    use faer::Mat;
    let mat = Mat::<f64>::from_fn(n, n, |i, j| {
        if i == j {
            let mut deg = 0.0_f64;
            for k in 0..n {
                if adj[i * n + k] != 0 {
                    deg += 1.0;
                }
            }
            deg
        } else if adj[i * n + j] != 0 {
            -1.0
        } else {
            0.0
        }
    });
    let eigs = mat
        .self_adjoint_eigenvalues(faer::Side::Lower)
        .expect("self-adjoint eigendecomposition failed");
    let mut v: Vec<f64> = eigs;
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v[1].max(0.0)
}

// ---------------------------------------------------------------------------
// ndarray-linalg + system LAPACK (Accelerate on macOS, OpenBLAS on Linux).
// ---------------------------------------------------------------------------

fn fiedler_value_ndlinalg(adj: &[u8], n: usize) -> f64 {
    if n < 2 {
        return 0.0;
    }
    use ndarray::Array2;
    use ndarray_linalg::{EigValsh, UPLO};
    let arr = Array2::<f64>::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            let mut deg = 0.0_f64;
            for k in 0..n {
                if adj[i * n + k] != 0 {
                    deg += 1.0;
                }
            }
            deg
        } else if adj[i * n + j] != 0 {
            -1.0
        } else {
            0.0
        }
    });
    let eigs = arr.eigvalsh(UPLO::Upper).expect("eigvalsh failed");
    let mut v: Vec<f64> = eigs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v[1].max(0.0)
}

// ---------------------------------------------------------------------------
// Bench
// ---------------------------------------------------------------------------

fn bench_alternatives_n30(c: &mut Criterion) {
    let mut group = c.benchmark_group("fiedler/single_alternatives_n30");
    let adj = random_adj(30, 0, 0.3);
    group.throughput(Throughput::Elements(1));

    group.bench_with_input(
        BenchmarkId::from_parameter("nalgebra"),
        &30usize,
        |b, &n| b.iter(|| fiedler_nalgebra(black_box(&adj), black_box(n))),
    );
    group.bench_with_input(BenchmarkId::from_parameter("faer"), &30usize, |b, &n| {
        b.iter(|| fiedler_value_faer(black_box(&adj), black_box(n)))
    });
    group.bench_with_input(
        BenchmarkId::from_parameter("ndarray-linalg"),
        &30usize,
        |b, &n| b.iter(|| fiedler_value_ndlinalg(black_box(&adj), black_box(n))),
    );

    group.finish();
}

// Sanity check: the three implementations agree on a fixed adjacency to
// ~1e-9 absolute. Not a proptest — one input, one assertion — but enough
// to catch a wrong-Laplacian or wrong-uplo bug before the bench numbers
// mean anything.
fn correctness_smoke() {
    let n = 30usize;
    let adj = random_adj(n, 0, 0.3);
    let l_nalgebra = fiedler_nalgebra(&adj, n);
    let l_faer = fiedler_value_faer(&adj, n);
    let l_ndlinalg = fiedler_value_ndlinalg(&adj, n);
    let tol = 1e-9;
    assert!(
        (l_nalgebra - l_faer).abs() < tol,
        "nalgebra={l_nalgebra} faer={l_faer}"
    );
    assert!(
        (l_nalgebra - l_ndlinalg).abs() < tol,
        "nalgebra={l_nalgebra} ndlinalg={l_ndlinalg}"
    );
}

fn run_smoke_then_benches(c: &mut Criterion) {
    correctness_smoke();
    bench_alternatives_n30(c);
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(20);
    targets = run_smoke_then_benches
}
criterion_main!(benches);
