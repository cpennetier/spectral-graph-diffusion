//! Throughput benchmarks for the spectral verifier.
//!
//! Run with `cargo bench --no-default-features` (or `make bench`). HTML
//! reports land in `verifier/target/criterion/`.
//!
//! Two benchmark groups:
//!
//! * `fiedler/single` — single-graph λ₂ at n ∈ {10, 30, 60, 100}. Reports
//!   `Throughput::Elements(1)` so criterion prints elements/s.
//! * `fiedler/batch_n30` — batched λ₂ at n=30 across k ∈ {100, 1_000,
//!   10_000, 50_000}. Reports `Throughput::Elements(k)` so criterion
//!   prints graphs/s.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use graph_verifier::spectral::{batch_fiedler, fiedler_value};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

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

fn random_batch(k: usize, n: usize, seed: u64, p: f64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(k * n * n);
    for s in 0..k as u64 {
        buf.extend(random_adj(n, seed.wrapping_add(s), p));
    }
    buf
}

fn bench_single_fiedler(c: &mut Criterion) {
    let mut group = c.benchmark_group("fiedler/single");
    for &n in &[10usize, 30, 60, 100] {
        let adj = random_adj(n, 0, 0.3);
        group.throughput(Throughput::Elements(1));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter(|| fiedler_value(black_box(&adj), black_box(n)))
        });
    }
    group.finish();
}

fn bench_batch_fiedler(c: &mut Criterion) {
    let mut group = c.benchmark_group("fiedler/batch_n30");
    for &k in &[100usize, 1_000, 10_000, 50_000] {
        let buf = random_batch(k, 30, 1234, 0.3);
        group.throughput(Throughput::Elements(k as u64));
        group.bench_with_input(BenchmarkId::from_parameter(k), &k, |b, &k| {
            b.iter(|| batch_fiedler(black_box(&buf), black_box(30), black_box(k)))
        });
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(20);
    targets = bench_single_fiedler, bench_batch_fiedler
}
criterion_main!(benches);
