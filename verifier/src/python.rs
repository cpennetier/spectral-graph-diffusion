//! PyO3 bindings exposing the verifier to Python as `graph_verifier`.
//!
//! Feature-gated behind `extension-module` so `cargo test
//! --no-default-features` does not try to link against libpython.
//!
//! All four functions (`fiedler`, `batch_fiedler`, `analyze`, `batch_analyze`):
//!
//! * accept zero-copy numpy arrays via `PyReadonlyArray2<u8>` (single) or
//!   `PyReadonlyArray2<u8>` flat-batch view in commit 4; commit 5 switches
//!   the batched surfaces to `PyReadonlyArray3<u8>`,
//! * validate shape / symmetry / self-loops via
//!   [`crate::spectral::validate_adjacency`],
//! * map [`SpectralError`] to `PyValueError` with the typed `Display`
//!   message,
//! * release the GIL via `py.allow_threads(...)` for the math.

use crate::properties::{analyze_graph, GraphProperties};
use crate::spectral::{
    batch_fiedler as batch_fiedler_native, fiedler_value, validate_adjacency, SpectralError,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

#[inline]
fn map_err(e: SpectralError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn check_square_2d(shape: &[usize]) -> PyResult<usize> {
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(PyValueError::new_err(format!(
            "adjacency must be a square 2-D u8 array; got shape {shape:?}"
        )));
    }
    Ok(shape[0])
}

fn check_square_3d(shape: &[usize]) -> PyResult<(usize, usize)> {
    if shape.len() != 3 || shape[1] != shape[2] {
        return Err(PyValueError::new_err(format!(
            "batched adjacency must be a (k, n, n) u8 array; got shape {shape:?}"
        )));
    }
    Ok((shape[0], shape[1]))
}

fn properties_to_dict<'py>(py: Python<'py>, p: &GraphProperties) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("n", p.n)?;
    dict.set_item("n_edges", p.n_edges)?;
    dict.set_item("is_connected", p.is_connected)?;
    dict.set_item("fiedler_value", p.fiedler_value)?;
    dict.set_item("score_phi", p.score_phi)?;
    dict.set_item("min_degree", p.min_degree)?;
    dict.set_item("max_degree", p.max_degree)?;
    dict.set_item("mean_degree", p.mean_degree)?;
    Ok(dict)
}

/// Compute the Fiedler value λ₂ for a single adjacency matrix.
///
/// Args:
///     adj: numpy uint8 array of shape (n, n). Symmetric, zero diagonal.
///
/// Returns:
///     λ₂ as f64.
///
/// Raises:
///     ValueError: shape, symmetry, or self-loop violation.
#[pyfunction]
pub fn fiedler(py: Python<'_>, adj: PyReadonlyArray2<'_, u8>) -> PyResult<f64> {
    let n = check_square_2d(adj.shape())?;
    let slice = adj
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("Cannot read array: {e}")))?;
    py.allow_threads(|| -> Result<f64, SpectralError> {
        validate_adjacency(slice, n)?;
        Ok(fiedler_value(slice, n))
    })
    .map_err(map_err)
}

/// Compute Fiedler values for a batch of adjacency matrices.
///
/// See `docs/DESIGN.md` §Verifier design for the choice of the `(k, n, n)` 3-D shape over a
/// flattened representation. Single FFI call dispatches to a rayon
/// `par_iter` over the batch axis; both validation and math run inside
/// `py.allow_threads(...)`.
///
/// Args:
///     adjacencies: numpy uint8 array of shape (k, n, n). Each (n, n)
///         slice is a symmetric adjacency with zero diagonal.
///
/// Returns:
///     numpy float64 array of shape (k,).
///
/// Raises:
///     ValueError: shape, symmetry, or self-loop violation in any graph.
#[pyfunction]
pub fn batch_fiedler<'py>(
    py: Python<'py>,
    adjacencies: PyReadonlyArray3<'_, u8>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (k, n) = check_square_3d(adjacencies.shape())?;
    let slice = adjacencies
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("Cannot read array: {e}")))?;
    let stride = n * n;

    py.allow_threads(|| -> Result<(), SpectralError> {
        (0..k)
            .into_par_iter()
            .try_for_each(|i| validate_adjacency(&slice[i * stride..(i + 1) * stride], n))
    })
    .map_err(map_err)?;

    let values = py.allow_threads(|| batch_fiedler_native(slice, n, k));
    Ok(values.into_pyarray(py))
}

/// Compute aggregated graph properties for a single adjacency matrix.
///
/// Args:
///     adj: numpy uint8 array of shape (n, n).
///
/// Returns:
///     dict with keys: n, n_edges, is_connected, fiedler_value, score_phi,
///     min_degree, max_degree, mean_degree.
#[pyfunction]
pub fn analyze<'py>(
    py: Python<'py>,
    adj: PyReadonlyArray2<'_, u8>,
) -> PyResult<Bound<'py, PyDict>> {
    let n = check_square_2d(adj.shape())?;
    let slice = adj
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("Cannot read array: {e}")))?;

    let props = py
        .allow_threads(|| -> Result<GraphProperties, SpectralError> {
            validate_adjacency(slice, n)?;
            Ok(analyze_graph(slice, n))
        })
        .map_err(map_err)?;

    properties_to_dict(py, &props)
}

/// Compute aggregated graph properties for a batch of graphs.
///
/// See `docs/DESIGN.md` §Verifier design for the choice of the `(k, n, n)` 3-D shape.
///
/// Args:
///     adjacencies: numpy uint8 array of shape (k, n, n).
///
/// Returns:
///     list of k dicts with the same keys as analyze().
#[pyfunction]
pub fn batch_analyze<'py>(
    py: Python<'py>,
    adjacencies: PyReadonlyArray3<'_, u8>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let (k, n) = check_square_3d(adjacencies.shape())?;
    let slice = adjacencies
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("Cannot read array: {e}")))?;
    let stride = n * n;

    let props: Result<Vec<GraphProperties>, SpectralError> = py.allow_threads(|| {
        (0..k)
            .into_par_iter()
            .map(|i| {
                let g = &slice[i * stride..(i + 1) * stride];
                validate_adjacency(g, n)?;
                Ok(analyze_graph(g, n))
            })
            .collect()
    });
    let props = props.map_err(map_err)?;

    props.iter().map(|p| properties_to_dict(py, p)).collect()
}
