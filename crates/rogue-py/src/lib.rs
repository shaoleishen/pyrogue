//! Python bindings for ROGUE via PyO3

use numpy::{PyReadonlyArray2, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::exceptions::PyValueError;
use pyo3::types::PyList;

/// Convert a numpy 2D array (rows × cols) to Vec<Vec<f64>> (row-major)
fn ndarray_to_vec2(arr: &PyReadonlyArray2<'_, f64>) -> Vec<Vec<f64>> {
    let array = arr.as_array();
    let shape = array.shape();
    let n_rows = shape[0];
    let n_cols = shape[1];
    let mut result = Vec::with_capacity(n_rows);
    for i in 0..n_rows {
        let row: Vec<f64> = (0..n_cols).map(|j| array[[i, j]]).collect();
        result.push(row);
    }
    result
}

fn str_to_err(msg: rogue_core::RogueError) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

/// Compute expression entropy for each gene.
///
/// Parameters
/// ----------
/// expr : numpy.ndarray, shape (n_genes, n_cells)
///     Expression matrix (dense, float64).
/// gene_names : list[str]
///     Gene names (length = n_genes).
/// r : float
///     Small constant to avoid log(0), default 1.0.
///
/// Returns
/// -------
/// dict with keys: "gene_names", "mean_expr", "entropy"
#[pyfunction]
#[pyo3(signature = (expr, gene_names, r=1.0))]
fn entropy(
    expr: PyReadonlyArray2<'_, f64>,
    gene_names: &Bound<'_, PyList>,
    r: f64,
) -> PyResult<PyObject> {
    let expr_data = ndarray_to_vec2(&expr);
    let names: Vec<String> = gene_names
        .iter()
        .map(|item| item.extract::<String>())
        .collect::<Result<_, _>>()?;

    let result = rogue_core::entropy(&expr_data, &names, r).map_err(str_to_err)?;

    Python::with_gil(|py| {
        let dict = pyo3::types::PyDict::new_bound(py);
        let names_list = pyo3::types::PyList::new_bound(py, &result.gene_names);
        let mean_arr = numpy::PyArray1::from_vec_bound(py, result.mean_expr);
        let ent_arr = numpy::PyArray1::from_vec_bound(py, result.entropy);
        dict.set_item("gene_names", names_list)?;
        dict.set_item("mean_expr", mean_arr)?;
        dict.set_item("entropy", ent_arr)?;
        Ok(dict.into_any().unbind())
    })
}

/// Full S-E pipeline: compute entropy and fit the S-E model.
///
/// Parameters
/// ----------
/// expr : numpy.ndarray, shape (n_genes, n_cells)
/// gene_names : list[str]
/// span : float
///     LOESS smoothing parameter (default 0.5).
/// r : float
///     Small constant (default 1.0).
///
/// Returns
/// -------
/// dict with keys: "gene_names", "mean_expr", "entropy", "fit", "ds", "p_value", "p_adj"
#[pyfunction]
#[pyo3(signature = (expr, gene_names, span=0.5, r=1.0))]
fn se_fun(
    expr: PyReadonlyArray2<'_, f64>,
    gene_names: &Bound<'_, PyList>,
    span: f64,
    r: f64,
) -> PyResult<PyObject> {
    let expr_data = ndarray_to_vec2(&expr);
    let names: Vec<String> = gene_names
        .iter()
        .map(|item| item.extract::<String>())
        .collect::<Result<_, _>>()?;

    let result = rogue_core::se_fun(&expr_data, &names, span, r).map_err(str_to_err)?;

    Python::with_gil(|py| {
        let dict = pyo3::types::PyDict::new_bound(py);
        dict.set_item("gene_names", pyo3::types::PyList::new_bound(py, &result.gene_names))?;
        dict.set_item("mean_expr", numpy::PyArray1::from_vec_bound(py, result.mean_expr))?;
        dict.set_item("entropy", numpy::PyArray1::from_vec_bound(py, result.entropy))?;
        dict.set_item("fit", numpy::PyArray1::from_vec_bound(py, result.fit))?;
        dict.set_item("ds", numpy::PyArray1::from_vec_bound(py, result.ds))?;
        dict.set_item("p_value", numpy::PyArray1::from_vec_bound(py, result.p_value))?;
        dict.set_item("p_adj", numpy::PyArray1::from_vec_bound(py, result.p_adj))?;
        Ok(dict.into_any().unbind())
    })
}

/// Remove outlier cells and refit the S-E model.
///
/// For significantly variable genes (p.adj < 0.05), removes the top `n` cells
/// by expression, recomputes entropy, and refits.
///
/// Parameters
/// ----------
/// se_result : dict
///     Result from `se_fun()`.
/// expr : numpy.ndarray, shape (n_genes, n_cells)
/// gene_names : list[str]
/// n : int
///     Number of outlier cells to remove (default 2).
/// span : float
/// r : float
#[pyfunction]
#[pyo3(signature = (se_result, expr, gene_names, n=2, span=0.5, r=1.0))]
fn ent_toli(
    se_result: &Bound<'_, pyo3::types::PyDict>,
    expr: PyReadonlyArray2<'_, f64>,
    gene_names: &Bound<'_, PyList>,
    n: usize,
    span: f64,
    r: f64,
) -> PyResult<PyObject> {
    // Extract SEFitResult from the dict
    let se = extract_se_result(se_result)?;
    let expr_data = ndarray_to_vec2(&expr);
    let names: Vec<String> = gene_names
        .iter()
        .map(|item| item.extract::<String>())
        .collect::<Result<_, _>>()?;

    let result = rogue_core::ent_toli(&se, &expr_data, &names, n, span, r).map_err(str_to_err)?;

    Python::with_gil(|py| se_result_to_dict(py, &result))
}

/// Calculate ROGUE purity score.
///
/// Parameters
/// ----------
/// se_result : dict
///     Result from `se_fun()` or `ent_toli()`.
/// platform : str or None
///     "UMI" (K=45) or "full-length" (K=500).
/// k : float or None
///     Custom K value (overrides platform).
/// cutoff : float
///     p-value cutoff for significance (default 0.05).
/// features : list[str] or None
///     Specific gene names to use instead of significance filtering.
#[pyfunction]
#[pyo3(signature = (se_result, platform=None, k=None, cutoff=0.05, features=None))]
fn calculate_rogue(
    se_result: &Bound<'_, pyo3::types::PyDict>,
    platform: Option<&str>,
    k: Option<f64>,
    cutoff: f64,
    features: Option<&Bound<'_, PyList>>,
) -> PyResult<f64> {
    let se = extract_se_result(se_result)?;

    let feature_vec: Option<Vec<String>> = if let Some(f) = features {
        let v: Vec<String> = f
            .iter()
            .map(|item| item.extract::<String>())
            .collect::<Result<_, _>>()?;
        Some(v)
    } else {
        None
    };

    let feature_refs = feature_vec.as_deref();
    rogue_core::calculate_rogue(&se, platform, k, cutoff, feature_refs).map_err(str_to_err)
}

/// Full ROGUE computation for multiple clusters and samples.
///
/// Parameters
/// ----------
/// expr : numpy.ndarray, shape (n_genes, n_cells)
/// gene_names : list[str]
/// labels : list[str]
///     Cluster assignment for each cell.
/// samples : list[str]
///     Sample ID for each cell.
/// platform : str or None
///     "UMI" (K=45) or "full-length" (K=500).
/// k : float or None
/// min_cell_n : int
///     Minimum cells per cluster-sample (default 10).
/// remove_outlier_n : int
///     Outlier cells to remove (default 2).
/// span : float
///     LOESS smoothing parameter (default 0.5).
/// r : float
/// cutoff : float
///
/// Returns
/// -------
/// dict with keys: "samples", "clusters", "rogues"
///     rogues is a 2D numpy array of shape (n_samples, n_clusters).
#[pyfunction]
#[pyo3(signature = (expr, gene_names, labels, samples, platform=None, k=None, min_cell_n=10, remove_outlier_n=2, span=0.5, r=1.0, cutoff=0.05))]
fn rogue(
    expr: PyReadonlyArray2<'_, f64>,
    gene_names: &Bound<'_, PyList>,
    labels: &Bound<'_, PyList>,
    samples: &Bound<'_, PyList>,
    platform: Option<&str>,
    k: Option<f64>,
    min_cell_n: usize,
    remove_outlier_n: usize,
    span: f64,
    r: f64,
    cutoff: f64,
) -> PyResult<PyObject> {
    let expr_data = ndarray_to_vec2(&expr);
    let names: Vec<String> = gene_names
        .iter()
        .map(|item| item.extract::<String>())
        .collect::<Result<_, _>>()?;
    let label_vec: Vec<String> = labels
        .iter()
        .map(|item| item.extract::<String>())
        .collect::<Result<_, _>>()?;
    let sample_vec: Vec<String> = samples
        .iter()
        .map(|item| item.extract::<String>())
        .collect::<Result<_, _>>()?;

    let (out_samples, out_clusters, rogues) = rogue_core::rogue(
        &expr_data,
        &names,
        &label_vec,
        &sample_vec,
        platform,
        k,
        min_cell_n,
        remove_outlier_n,
        span,
        r,
        cutoff,
    )
    .map_err(str_to_err)?;

    Python::with_gil(|py| {
        let dict = pyo3::types::PyDict::new_bound(py);
        dict.set_item("samples", pyo3::types::PyList::new_bound(py, &out_samples))?;
        dict.set_item("clusters", pyo3::types::PyList::new_bound(py, &out_clusters))?;

        // Convert rogues Vec<Vec<f64>> to numpy 2D array
        let n_samples = rogues.len();
        let n_clusters = rogues.first().map_or(0, |r| r.len());
        let arr = numpy::PyArray2::<f64>::zeros_bound(py, [n_samples, n_clusters], false);
        {
            let mut arr_mut = unsafe { arr.as_array_mut() };
            for (i, row) in rogues.iter().enumerate() {
                for (j, &val) in row.iter().enumerate() {
                    arr_mut[[i, j]] = val;
                }
            }
        }
        dict.set_item("rogues", arr)?;
        Ok(dict.into_any().unbind())
    })
}

/// Determine the K scaling factor for a new platform.
///
/// Run the S-E pipeline on a highly heterogeneous dataset,
/// then K = sum(|significant ds|) / 2.
///
/// Parameters
/// ----------
/// expr : numpy.ndarray, shape (n_genes, n_cells)
/// gene_names : list[str]
/// span : float
/// r : float
#[pyfunction]
#[pyo3(signature = (expr, gene_names, span=0.5, r=1.0))]
fn determine_k(
    expr: PyReadonlyArray2<'_, f64>,
    gene_names: &Bound<'_, PyList>,
    span: f64,
    r: f64,
) -> PyResult<f64> {
    let expr_data = ndarray_to_vec2(&expr);
    let names: Vec<String> = gene_names
        .iter()
        .map(|item| item.extract::<String>())
        .collect::<Result<_, _>>()?;

    rogue_core::determine_k(&expr_data, &names, span, r).map_err(str_to_err)
}

/// Filter expression matrix.
///
/// Keep genes detected in >= min.cells cells, and cells with >= min.genes genes.
///
/// Returns
/// -------
/// dict with keys: "expr" (filtered numpy array), "kept_genes" (list[int]), "kept_cells" (list[int])
#[pyfunction]
#[pyo3(signature = (expr, min_cells=10, min_genes=10))]
fn matr_filter(
    expr: PyReadonlyArray2<'_, f64>,
    min_cells: usize,
    min_genes: usize,
) -> PyResult<PyObject> {
    let expr_data = ndarray_to_vec2(&expr);
    let (filtered, kept_genes, kept_cells) = rogue_core::matr_filter(&expr_data, min_cells, min_genes);

    Python::with_gil(|py| {
        let dict = pyo3::types::PyDict::new_bound(py);

        let n_genes = filtered.len();
        let n_cells = filtered.first().map_or(0, |r| r.len());
        let arr = numpy::PyArray2::<f64>::zeros_bound(py, [n_genes, n_cells], false);
        {
            let mut arr_mut = unsafe { arr.as_array_mut() };
            for (i, row) in filtered.iter().enumerate() {
                for (j, &val) in row.iter().enumerate() {
                    arr_mut[[i, j]] = val;
                }
            }
        }
        dict.set_item("expr", arr)?;
        dict.set_item("kept_genes", kept_genes)?;
        dict.set_item("kept_cells", kept_cells)?;
        Ok(dict.into_any().unbind())
    })
}

// ─── Helper functions ────────────────────────────────────────────────────────

fn extract_se_result(dict: &Bound<'_, pyo3::types::PyDict>) -> PyResult<rogue_core::SEFitResult> {
    let gene_names: Vec<String> = dict
        .get_item("gene_names")?
        .ok_or_else(|| PyValueError::new_err("Missing 'gene_names' key"))?
        .downcast::<pyo3::types::PyList>()?
        .iter()
        .map(|item| item.extract::<String>())
        .collect::<Result<_, _>>()?;

    let extract_f64_vec = |key: &str| -> PyResult<Vec<f64>> {
        let arr = dict
            .get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("Missing '{}' key", key)))?
            .downcast::<numpy::PyArray1<f64>>()?
            .readonly();
        Ok(arr.as_slice()?.to_vec())
    };

    Ok(rogue_core::SEFitResult {
        gene_names,
        mean_expr: extract_f64_vec("mean_expr")?,
        entropy: extract_f64_vec("entropy")?,
        fit: extract_f64_vec("fit")?,
        ds: extract_f64_vec("ds")?,
        p_value: extract_f64_vec("p_value")?,
        p_adj: extract_f64_vec("p_adj")?,
    })
}

fn se_result_to_dict(py: Python<'_>, se: &rogue_core::SEFitResult) -> PyResult<PyObject> {
    let dict = pyo3::types::PyDict::new_bound(py);
    dict.set_item("gene_names", pyo3::types::PyList::new_bound(py, &se.gene_names))?;
    dict.set_item("mean_expr", numpy::PyArray1::from_vec_bound(py, se.mean_expr.clone()))?;
    dict.set_item("entropy", numpy::PyArray1::from_vec_bound(py, se.entropy.clone()))?;
    dict.set_item("fit", numpy::PyArray1::from_vec_bound(py, se.fit.clone()))?;
    dict.set_item("ds", numpy::PyArray1::from_vec_bound(py, se.ds.clone()))?;
    dict.set_item("p_value", numpy::PyArray1::from_vec_bound(py, se.p_value.clone()))?;
    dict.set_item("p_adj", numpy::PyArray1::from_vec_bound(py, se.p_adj.clone()))?;
    Ok(dict.into_any().unbind())
}

/// Python module definition
#[pymodule]
fn _rogue(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(entropy, m)?)?;
    m.add_function(wrap_pyfunction!(se_fun, m)?)?;
    m.add_function(wrap_pyfunction!(ent_toli, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_rogue, m)?)?;
    m.add_function(wrap_pyfunction!(rogue, m)?)?;
    m.add_function(wrap_pyfunction!(determine_k, m)?)?;
    m.add_function(wrap_pyfunction!(matr_filter, m)?)?;
    Ok(())
}
