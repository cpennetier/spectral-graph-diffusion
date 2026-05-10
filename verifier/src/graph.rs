//! Compressed-sparse-row graph representation, connectivity, and degree
//! statistics.
//!
//! Pure Rust, no external dependencies. Used by [`crate::properties`] and
//! exercised through the PyO3 surface in [`crate::python`] (when the
//! `extension-module` feature is enabled).

/// Compressed-sparse-row (CSR) representation of an undirected graph.
///
/// `offsets[i]` is the start index in `neighbors` for vertex `i`'s adjacency
/// list; `offsets[n] == neighbors.len()`. For an undirected graph each edge
/// {i, j} contributes two entries (one in each row).
#[derive(Debug, Clone)]
pub struct CSRGraph {
    offsets: Vec<usize>,
    neighbors: Vec<usize>,
    n: usize,
}

impl CSRGraph {
    /// Build a CSR from a row-major dense adjacency `adj[i*n + j]`.
    ///
    /// Treats any nonzero u8 as an edge of weight 1. Caller is responsible
    /// for symmetry — validated upstream by
    /// [`crate::spectral::validate_adjacency`].
    ///
    /// # Panics
    ///
    /// Panics if `adj.len() != n*n`.
    pub fn from_adjacency(adj: &[u8], n: usize) -> Self {
        assert_eq!(adj.len(), n * n, "adjacency must be n*n");
        let mut offsets = Vec::with_capacity(n + 1);
        // Conservative capacity: dense graphs have up to n*(n-1) directed entries.
        let mut neighbors = Vec::with_capacity(n.saturating_mul(n.saturating_sub(1)));
        for i in 0..n {
            offsets.push(neighbors.len());
            for j in 0..n {
                if adj[i * n + j] != 0 {
                    neighbors.push(j);
                }
            }
        }
        offsets.push(neighbors.len());
        CSRGraph {
            offsets,
            neighbors,
            n,
        }
    }

    /// Number of vertices.
    #[inline]
    pub fn n(&self) -> usize {
        self.n
    }

    /// Slice of neighbors of vertex `v`.
    #[inline]
    pub fn neighbors_of(&self, v: usize) -> &[usize] {
        &self.neighbors[self.offsets[v]..self.offsets[v + 1]]
    }

    /// Degree of vertex `v`.
    #[inline]
    pub fn degree(&self, v: usize) -> usize {
        self.offsets[v + 1] - self.offsets[v]
    }

    /// Number of undirected edges. Assumes input was symmetric (validated
    /// upstream): `|E| = (Σ_v deg(v)) / 2`.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.neighbors.len() / 2
    }

    /// `true` iff the graph is connected (or has 0 or 1 vertices).
    pub fn is_connected(&self) -> bool {
        if self.n <= 1 {
            return true;
        }
        let mut visited = vec![false; self.n];
        let mut stack = Vec::with_capacity(self.n);
        stack.push(0usize);
        visited[0] = true;
        let mut count = 1usize;
        while let Some(v) = stack.pop() {
            for &u in self.neighbors_of(v) {
                if !visited[u] {
                    visited[u] = true;
                    count += 1;
                    stack.push(u);
                }
            }
        }
        count == self.n
    }

    /// `(min_degree, max_degree, mean_degree)` over all vertices. For
    /// `n = 0` returns `(0, 0, 0.0)`.
    pub fn degree_stats(&self) -> (usize, usize, f64) {
        if self.n == 0 {
            return (0, 0, 0.0);
        }
        let mut min_d = usize::MAX;
        let mut max_d = 0usize;
        let mut sum_d = 0usize;
        for v in 0..self.n {
            let d = self.degree(v);
            if d < min_d {
                min_d = d;
            }
            if d > max_d {
                max_d = d;
            }
            sum_d += d;
        }
        let mean = sum_d as f64 / self.n as f64;
        (min_d, max_d, mean)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn k4_has_six_edges_connected_regular() {
        let g = CSRGraph::from_adjacency(&complete_graph(4), 4);
        assert_eq!(g.n(), 4);
        assert_eq!(g.num_edges(), 6);
        assert!(g.is_connected());
        let (mn, mx, mean) = g.degree_stats();
        assert_eq!(mn, 3);
        assert_eq!(mx, 3);
        assert!((mean - 3.0).abs() < 1e-12);
    }

    #[test]
    fn two_components_of_k3_disconnected_six_edges() {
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
        let g = CSRGraph::from_adjacency(&a, n);
        assert_eq!(g.num_edges(), 6);
        assert!(!g.is_connected());
    }

    #[test]
    fn empty_graph_is_connected_zero_edges() {
        let g = CSRGraph::from_adjacency(&[], 0);
        assert!(g.is_connected());
        assert_eq!(g.num_edges(), 0);
        assert_eq!(g.degree_stats(), (0, 0, 0.0));
    }

    #[test]
    fn singleton_is_connected_zero_edges() {
        let g = CSRGraph::from_adjacency(&[0u8], 1);
        assert!(g.is_connected());
        assert_eq!(g.num_edges(), 0);
        let (mn, mx, mean) = g.degree_stats();
        assert_eq!(mn, 0);
        assert_eq!(mx, 0);
        assert!((mean - 0.0).abs() < 1e-12);
    }

    #[test]
    fn star_graph_min_max_degree() {
        // S_5: vertex 0 is the hub; vertices 1..4 are leaves.
        let n = 5;
        let mut a = vec![0u8; n * n];
        for i in 1..n {
            a[i] = 1; // (0, i): row 0, col i
            a[i * n] = 1; // (i, 0): row i, col 0
        }
        let g = CSRGraph::from_adjacency(&a, n);
        assert!(g.is_connected());
        assert_eq!(g.num_edges(), 4);
        let (mn, mx, mean) = g.degree_stats();
        assert_eq!(mn, 1);
        assert_eq!(mx, 4);
        // sum of degrees = 2|E| = 8; mean = 8/5
        assert!((mean - 1.6).abs() < 1e-12);
    }

    #[test]
    fn cycle_c4_is_2_regular() {
        // C_4: 0-1-2-3-0
        let n = 4;
        let mut a = vec![0u8; n * n];
        for i in 0..n {
            let next = (i + 1) % n;
            a[i * n + next] = 1;
            a[next * n + i] = 1;
        }
        let g = CSRGraph::from_adjacency(&a, n);
        assert!(g.is_connected());
        assert_eq!(g.num_edges(), 4);
        let (mn, mx, mean) = g.degree_stats();
        assert_eq!(mn, 2);
        assert_eq!(mx, 2);
        assert!((mean - 2.0).abs() < 1e-12);
    }

    #[test]
    fn neighbors_of_lists_correct_indices() {
        // K_4 vertex 0 should have neighbors {1, 2, 3}.
        let g = CSRGraph::from_adjacency(&complete_graph(4), 4);
        let mut nb = g.neighbors_of(0).to_vec();
        nb.sort_unstable();
        assert_eq!(nb, vec![1, 2, 3]);
        assert_eq!(g.degree(0), 3);
    }
}
