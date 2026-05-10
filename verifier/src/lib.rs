//! Native Rust verifier for spectral graph properties.
//!
//! # Layers
//!
//! * [`graph`] — CSR construction, BFS, degree statistics. No external deps.
//! * [`spectral`] — Laplacian construction, eigenvalues-only Fiedler
//!   value via `nalgebra`'s `Matrix::symmetric_eigenvalues` (Householder
//!   tridiagonalization + implicit-shift symmetric QR with no eigenvector
//!   accumulation), batched evaluation via [`rayon`].
//! * [`properties`] — pure-Rust [`GraphProperties`] aggregator.
//! * `python` (private, feature-gated) — PyO3 bindings exposing the verifier
//!   to Python as the module `graph_verifier`.
//!
//! The pure-Rust API in `spectral`, `graph`, and `properties` is the contract
//! exercised by `cargo test --no-default-features` and `cargo bench`. The
//! PyO3 surface is exercised by `pytest` after `maturin develop`.

pub mod graph;
pub mod properties;
pub mod spectral;

#[cfg(feature = "extension-module")]
mod python;

#[cfg(feature = "extension-module")]
use pyo3::prelude::*;

/// Python module: graph_verifier
#[cfg(feature = "extension-module")]
#[pymodule]
fn graph_verifier(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(python::fiedler, m)?)?;
    m.add_function(wrap_pyfunction!(python::batch_fiedler, m)?)?;
    m.add_function(wrap_pyfunction!(python::analyze, m)?)?;
    m.add_function(wrap_pyfunction!(python::batch_analyze, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
