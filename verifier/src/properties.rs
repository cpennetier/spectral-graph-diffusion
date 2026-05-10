//! Aggregated graph properties: λ₂, edge count, connectivity, degree
//! statistics, score Φ.
//!
//! The struct [`GraphProperties`] is pure data with no PyO3 dependency.
//! Conversion to a Python `dict` lives in [`crate::python`] (feature-gated
//! on `extension-module`), so this module can be exercised by `cargo test
//! --no-default-features` without a Python interpreter.

use crate::graph::CSRGraph;
use crate::spectral::fiedler_value;

/// Aggregated graph properties for a single graph.
///
/// Field semantics:
///
/// * `n` — number of vertices.
/// * `n_edges` — number of undirected edges (each edge counted once).
/// * `is_connected` — `true` iff the graph has a single connected component
///   (or n ≤ 1).
/// * `fiedler_value` — λ₂ of the combinatorial Laplacian.
/// * `score_phi` — Φ = λ₂ · n / |E| if |E| > 0, else 0. Higher Φ means
///   the graph is "well-connected per edge."
/// * `min_degree` / `max_degree` — extremal vertex degrees.
/// * `mean_degree` — `2|E| / n` for n > 0, else 0.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphProperties {
    /// Number of vertices.
    pub n: usize,
    /// Number of undirected edges.
    pub n_edges: usize,
    /// `true` iff the graph is connected.
    pub is_connected: bool,
    /// Fiedler value λ₂ (algebraic connectivity).
    pub fiedler_value: f64,
    /// Spectral score Φ = λ₂ · n / |E|, or 0 if |E| = 0.
    pub score_phi: f64,
    /// Minimum vertex degree.
    pub min_degree: usize,
    /// Maximum vertex degree.
    pub max_degree: usize,
    /// Mean vertex degree (= 2|E|/n for n > 0).
    pub mean_degree: f64,
}

/// Compute all properties for a single graph in one pass.
///
/// Caller is responsible for symmetry / shape validation. See
/// [`crate::spectral::validate_adjacency`].
///
/// # Complexity
///
/// O(n³) dominated by the eigendecomposition; structural fields are O(n²).
pub fn analyze_graph(adj: &[u8], n: usize) -> GraphProperties {
    let csr = CSRGraph::from_adjacency(adj, n);
    let n_edges = csr.num_edges();
    let is_connected = csr.is_connected();
    let (min_degree, max_degree, mean_degree) = csr.degree_stats();
    let fv = fiedler_value(adj, n);
    let score_phi = if n_edges > 0 {
        fv * (n as f64) / (n_edges as f64)
    } else {
        0.0
    };
    GraphProperties {
        n,
        n_edges,
        is_connected,
        fiedler_value: fv,
        score_phi,
        min_degree,
        max_degree,
        mean_degree,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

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

    #[test]
    fn properties_of_k4() {
        let p = analyze_graph(&complete_graph(4), 4);
        assert_eq!(p.n, 4);
        assert_eq!(p.n_edges, 6);
        assert!(p.is_connected);
        assert_relative_eq!(p.fiedler_value, 4.0, epsilon = 1e-9);
        // Φ = 4 · 4 / 6.
        assert_relative_eq!(p.score_phi, 4.0 * 4.0 / 6.0, epsilon = 1e-12);
        assert_eq!(p.min_degree, 3);
        assert_eq!(p.max_degree, 3);
        assert_relative_eq!(p.mean_degree, 3.0, epsilon = 1e-12);
    }

    #[test]
    fn properties_of_empty_yields_zero_score() {
        let p = analyze_graph(&[0u8; 9], 3);
        assert_eq!(p.n, 3);
        assert_eq!(p.n_edges, 0);
        assert_eq!(p.score_phi, 0.0);
        assert!(!p.is_connected);
        assert_eq!(p.fiedler_value, 0.0);
    }
}
