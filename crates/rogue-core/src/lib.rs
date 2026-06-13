//! ROGUE: Ratio of Global Unshifted Entropy
//!
//! An entropy-based metric for assessing the purity of scRNA-seq cell populations.
//! Rust implementation of the R package by Pauling Liu (Nature Communications 2020).

use rayon::prelude::*;

// ─── Result & Error ──────────────────────────────────────────────────────────

pub type RogueResult<T> = Result<T, RogueError>;

#[derive(Debug)]
pub enum RogueError {
    EmptyMatrix,
    DimensionMismatch(String),
    ConvergenceError(String),
    InvalidInput(String),
}

impl std::fmt::Display for RogueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RogueError::EmptyMatrix => write!(f, "Expression matrix is empty"),
            RogueError::DimensionMismatch(msg) => write!(f, "Dimension mismatch: {}", msg),
            RogueError::ConvergenceError(msg) => write!(f, "Convergence error: {}", msg),
            RogueError::InvalidInput(msg) => write!(f, "Invalid input: {}", msg),
        }
    }
}

impl std::error::Error for RogueError {}

// ─── Data Structures ─────────────────────────────────────────────────────────

/// Per-gene entropy result
#[derive(Debug, Clone)]
pub struct GeneEntropy {
    pub gene_names: Vec<String>,
    pub mean_expr: Vec<f64>,
    pub entropy: Vec<f64>,
}

/// Full S-E model fit result
#[derive(Debug, Clone)]
pub struct SEFitResult {
    pub gene_names: Vec<String>,
    pub mean_expr: Vec<f64>,
    pub entropy: Vec<f64>,
    pub fit: Vec<f64>,
    pub ds: Vec<f64>,
    pub p_value: Vec<f64>,
    pub p_adj: Vec<f64>,
}

// ─── Statistical Helpers ─────────────────────────────────────────────────────

/// Standard normal CDF using Abramowitz & Stegun approximation (|error| < 7.5e-8)
fn norm_cdf(x: f64) -> f64 {
    let z = x / std::f64::consts::SQRT_2;
    0.5 * (1.0 + erf(z))
}

/// Error function approximation (Abramowitz & Stegun 7.1.26, p.299)
fn erf(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 - erfc_approx(x)
    } else {
        erfc_approx(-x) - 1.0
    }
}

fn erfc_approx(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let t2 = t * t;
    let t3 = t2 * t;
    let t4 = t3 * t;
    let t5 = t4 * t;
    let poly = 0.254_829_592 * t - 0.284_496_736 * t2 + 1.421_413_741 * t3
        - 1.453_152_027 * t4
        + 1.061_405_429 * t5;
    (-x * x).exp() * poly
}

/// Benjamini-Hochberg FDR correction
fn p_adjust_fdr(p_values: &[f64]) -> Vec<f64> {
    let n = p_values.len();
    if n == 0 {
        return vec![];
    }

    // Create (original_index, p_value) pairs and sort by p_value descending
    let mut indexed: Vec<(usize, f64)> = p_values.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut adjusted = vec![0.0f64; n];
    let n_f64 = n as f64;

    // Process from largest to smallest p-value
    // adjusted[i] = min(p[i] * n/rank, 1) with cumulative min
    let mut cummin = 1.0f64;
    for (rank, &(idx, pv)) in indexed.iter().enumerate() {
        let r = (rank + 1) as f64; // rank from 1..n (largest p gets rank 1)
        // BH formula: p * n / (n - rank + 1)  but since we go descending,
        // rank 1 = largest p, so denominator = n - rank + 1
        let denom = n_f64 - r + 1.0;
        let adj = (pv * n_f64 / denom).min(1.0);
        cummin = cummin.min(adj);
        adjusted[idx] = cummin;
    }

    adjusted
}

/// Mean of a slice
fn mean(data: &[f64]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    data.iter().sum::<f64>() / data.len() as f64
}

/// Standard deviation (population) of a slice
fn std_dev(data: &[f64]) -> f64 {
    if data.len() < 2 {
        return 0.0;
    }
    let m = mean(data);
    let var = data.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (data.len() - 1) as f64;
    var.sqrt()
}

// ─── LOESS Implementation ────────────────────────────────────────────────────

/// Tricube weight function for LOESS
fn tricube(u: f64) -> f64 {
    let au = u.abs();
    if au >= 1.0 {
        0.0
    } else {
        let u3 = au * au * au;
        (1.0 - u3).powi(3)
    }
}

/// Fit LOESS (locally estimated scatterplot smoothing) with degree-1 polynomial
///
/// # Arguments
/// * `x` - Predictor variable (e.g., mean expression)
/// * `y` - Response variable (e.g., entropy)
/// * `x_predict` - Points at which to predict
/// * `span` - Smoothing parameter (fraction of points used in each local fit)
///
/// # Returns
/// Predicted y values at each `x_predict` point
fn loess_fit(x: &[f64], y: &[f64], x_predict: &[f64], span: f64) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return vec![];
    }

    // Number of neighbors to use
    let k = ((span * n as f64).ceil() as usize).max(2).min(n);

    // Sort x with indices for efficient neighbor search
    let mut x_sorted: Vec<(f64, usize)> = x.iter().copied().enumerate().map(|(i, v)| (v, i)).collect();
    x_sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let x_sort_vals: Vec<f64> = x_sorted.iter().map(|&(v, _)| v).collect();

    x_predict
        .iter()
        .map(|&xq| {
            // Find the k nearest neighbors of xq in x_sorted
            // Use binary search to find the starting point
            let pos = x_sort_vals
                .binary_search_by(|v| v.partial_cmp(&xq).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or_else(|p| p);

            // Expand a window around pos to find k nearest neighbors
            let mut lo = pos;
            let mut hi = pos;
            while hi - lo < k {
                if lo == 0 {
                    hi = (hi + 1).min(n);
                } else if hi >= n {
                    lo = lo.saturating_sub(1);
                } else {
                    let dist_lo = (xq - x_sort_vals[lo - 1]).abs();
                    let dist_hi = (x_sort_vals[hi] - xq).abs();
                    if dist_lo <= dist_hi {
                        lo -= 1;
                    } else {
                        hi += 1;
                    }
                }
                if lo == 0 && hi >= n {
                    break;
                }
            }
            // Clamp
            if hi > n {
                hi = n;
            }
            if lo > hi {
                lo = hi;
            }

            // Max distance in the window
            let max_dist = if hi > lo + 1 {
                let d_lo = (xq - x_sort_vals[lo]).abs();
                let d_hi = (x_sort_vals[hi - 1] - xq).abs();
                d_lo.max(d_hi)
            } else {
                1.0 // fallback
            };

            // Weighted least squares (degree 1) with tricube weights
            let mut sw = 0.0f64;
            let mut swx = 0.0f64;
            let mut swy = 0.0f64;
            let mut swxx = 0.0f64;
            let mut swxy = 0.0f64;

            for &(_, orig_idx) in &x_sorted[lo..hi] {
                let xi = x[orig_idx];
                let yi = y[orig_idx];
                let dist = if max_dist > 0.0 {
                    (xi - xq).abs() / max_dist
                } else {
                    0.0
                };
                let w = tricube(dist);

                let dx = xi - xq; // center at xq for numerical stability
                sw += w;
                swx += w * dx;
                swy += w * yi;
                swxx += w * dx * dx;
                swxy += w * dx * yi;
            }

            if sw < 1e-15 {
                return mean(y); // fallback
            }

            // Solve 2x2 weighted normal equations:
            // [sw   swx ] [b0]   [swy ]
            // [swx  swxx] [b1] = [swxy]
            let det = sw * swxx - swx * swx;
            if det.abs() < 1e-15 {
                // Fallback: weighted mean
                return swy / sw;
            }

            let b0 = (swxx * swy - swx * swxy) / det;
            // Prediction at xq (where dx = 0): y_pred = b0
            b0
        })
        .collect()
}

// ─── Core ROGUE Algorithm ────────────────────────────────────────────────────

/// Compute expression entropy for each gene
///
/// For each gene across all cells:
/// - entropy = mean(log(expr + 1))
/// - mean_expr = log(mean(expr) + r)
///
/// # Arguments
/// * `expr` - Expression matrix, genes × cells (row-major: each inner vec is one gene)
/// * `gene_names` - Gene names (length = number of rows)
/// * `r` - Small constant to avoid log(0), default 1.0
pub fn entropy(expr: &[Vec<f64>], gene_names: &[String], r: f64) -> RogueResult<GeneEntropy> {
    if expr.is_empty() {
        return Err(RogueError::EmptyMatrix);
    }

    let n_genes = expr.len();
    let n_cells = expr[0].len();

    if n_cells == 0 {
        return Err(RogueError::EmptyMatrix);
    }

    let mut mean_expr = Vec::with_capacity(n_genes);
    let mut entropy_vals = Vec::with_capacity(n_genes);

    for gene_row in expr.iter() {
        // entropy = mean(log(expr + 1))
        let ent: f64 = gene_row.iter().map(|&v| (v + 1.0).ln()).sum::<f64>() / n_cells as f64;
        // mean_expr = log(mean(expr) + r)
        let m: f64 = gene_row.iter().sum::<f64>() / n_cells as f64;
        mean_expr.push((m + r).ln());
        entropy_vals.push(ent);
    }

    Ok(GeneEntropy {
        gene_names: gene_names.to_vec(),
        mean_expr,
        entropy: entropy_vals,
    })
}

/// Iterative LOESS fit of the S-E (entropy vs. mean expression) model
///
/// Performs 3 rounds of LOESS fitting with outlier removal at each step.
///
/// # Arguments
/// * `ent` - Result from `entropy()`
/// * `span` - LOESS smoothing parameter (default 0.5)
fn entropy_fit(ent: &GeneEntropy, span: f64) -> RogueResult<SEFitResult> {
    let n = ent.gene_names.len();
    if n == 0 {
        return Err(RogueError::EmptyMatrix);
    }

    // Filter genes with finite mean_expr and entropy > 0
    let indices: Vec<usize> = (0..n)
        .filter(|&i| ent.mean_expr[i].is_finite() && ent.entropy[i] > 0.0)
        .collect();

    if indices.len() < 3 {
        return Err(RogueError::ConvergenceError(
            "Too few valid genes for LOESS fitting".to_string(),
        ));
    }

    // Extract filtered data
    let get_x = |idxs: &[usize]| -> Vec<f64> { idxs.iter().map(|&i| ent.mean_expr[i]).collect() };
    let get_y = |idxs: &[usize]| -> Vec<f64> { idxs.iter().map(|&i| ent.entropy[i]).collect() };

    let all_x = get_x(&indices);
    let all_y = get_y(&indices);

    // Round 1: fit loess on all genes, filter by p > 0.1
    let fit1 = loess_fit(&all_x, &all_y, &all_x, span);
    let ds1: Vec<f64> = fit1.iter().zip(all_y.iter()).map(|(f, e)| f - e).collect();
    let m1 = mean(&ds1);
    let s1 = std_dev(&ds1);

    let mut round2_indices: Vec<usize> = Vec::new();
    if s1 > 0.0 {
        for (i, &d) in ds1.iter().enumerate() {
            let pv = 1.0 - norm_cdf((d - m1) / s1);
            if pv > 0.1 {
                round2_indices.push(indices[i]);
            }
        }
    }
    if round2_indices.len() < 3 {
        round2_indices = indices.clone();
    }

    // Round 2: refit on filtered genes, filter again
    let x2 = get_x(&round2_indices);
    let y2 = get_y(&round2_indices);
    let fit2 = loess_fit(&x2, &y2, &x2, span);
    let ds2: Vec<f64> = fit2.iter().zip(y2.iter()).map(|(f, e)| f - e).collect();
    let m2 = mean(&ds2);
    let s2 = std_dev(&ds2);

    let mut round3_indices: Vec<usize> = Vec::new();
    if s2 > 0.0 {
        for (i, &d) in ds2.iter().enumerate() {
            let pv = 1.0 - norm_cdf((d - m2) / s2);
            if pv > 0.1 && d.is_finite() {
                round3_indices.push(round2_indices[i]);
            }
        }
    }
    if round3_indices.len() < 3 {
        round3_indices = round2_indices.clone();
    }

    // Round 3: final fit on round-2 filtered, predict on ALL original genes
    let x3 = get_x(&round3_indices);
    let y3 = get_y(&round3_indices);
    let final_pred = loess_fit(&x3, &y3, &all_x, span);

    // Compute ds for all original genes
    let ds_final: Vec<f64> = final_pred
        .iter()
        .zip(all_y.iter())
        .map(|(f, e)| f - e)
        .collect();

    // Filter out non-finite ds values
    let valid: Vec<usize> = (0..indices.len())
        .filter(|&i| ds_final[i].is_finite())
        .collect();

    // Compute p-values
    let ds_valid: Vec<f64> = valid.iter().map(|&i| ds_final[i]).collect();
    let m_final = mean(&ds_valid);
    let s_final = std_dev(&ds_valid);

    let p_values: Vec<f64> = if s_final > 0.0 {
        ds_valid
            .iter()
            .map(|&d| 1.0 - norm_cdf((d - m_final) / s_final))
            .collect()
    } else {
        vec![1.0; ds_valid.len()]
    };

    // BH FDR correction
    let p_adj = p_adjust_fdr(&p_values);

    // Build output
    let out_genes: Vec<String> = valid.iter().map(|&i| ent.gene_names[indices[i]].clone()).collect();
    let out_mean: Vec<f64> = valid.iter().map(|&i| ent.mean_expr[indices[i]]).collect();
    let out_ent: Vec<f64> = valid.iter().map(|&i| ent.entropy[indices[i]]).collect();
    let out_fit: Vec<f64> = valid.iter().map(|&i| final_pred[i]).collect();
    let out_ds: Vec<f64> = ds_valid.clone();
    let out_pv = p_values.clone();
    let out_pa = p_adj.clone();

    // Sort by descending ds
    let mut sort_idx: Vec<usize> = (0..out_genes.len()).collect();
    sort_idx.sort_by(|&a, &b| out_ds[b].partial_cmp(&out_ds[a]).unwrap_or(std::cmp::Ordering::Equal));

    Ok(SEFitResult {
        gene_names: sort_idx.iter().map(|&i| out_genes[i].clone()).collect(),
        mean_expr: sort_idx.iter().map(|&i| out_mean[i]).collect(),
        entropy: sort_idx.iter().map(|&i| out_ent[i]).collect(),
        fit: sort_idx.iter().map(|&i| out_fit[i]).collect(),
        ds: sort_idx.iter().map(|&i| out_ds[i]).collect(),
        p_value: sort_idx.iter().map(|&i| out_pv[i]).collect(),
        p_adj: sort_idx.iter().map(|&i| out_pa[i]).collect(),
    })
}

/// Full S-E pipeline: compute entropy then fit the model
///
/// # Arguments
/// * `expr` - Expression matrix, genes × cells (row-major)
/// * `gene_names` - Gene names
/// * `span` - LOESS smoothing parameter (default 0.5)
/// * `r` - Small constant to avoid log(0) (default 1.0)
pub fn se_fun(
    expr: &[Vec<f64>],
    gene_names: &[String],
    span: f64,
    r: f64,
) -> RogueResult<SEFitResult> {
    let ent = entropy(expr, gene_names, r)?;
    entropy_fit(&ent, span)
}

/// Remove outlier cells before calculating ROGUE
///
/// For significantly variable genes (p.adj < 0.05), remove the top `n` cells
/// by expression, recompute entropy, and refit the S-E model.
///
/// # Arguments
/// * `ent` - Result from a previous `se_fun()` call
/// * `expr` - Expression matrix, genes × cells (row-major)
/// * `gene_names` - Gene names (must match `ent.gene_names` order)
/// * `n` - Number of outlier cells to remove (default 2)
/// * `span` - LOESS smoothing parameter
/// * `r` - Small constant
pub fn ent_toli(
    ent: &SEFitResult,
    expr: &[Vec<f64>],
    gene_names: &[String],
    n: usize,
    span: f64,
    r: f64,
) -> RogueResult<SEFitResult> {
    // Build gene name -> row index map for expr
    let gene_to_row: std::collections::HashMap<&str, usize> = gene_names
        .iter()
        .enumerate()
        .map(|(i, name)| (name.as_str(), i))
        .collect();

    // Find significant genes (p.adj < 0.05)
    let sig_genes: Vec<&str> = ent
        .gene_names
        .iter()
        .zip(ent.p_adj.iter())
        .filter(|(_, pa)| **pa < 0.05)
        .map(|(name, _)| name.as_str())
        .collect();

    if sig_genes.is_empty() {
        // No significant genes, return as-is
        return Ok(ent.clone());
    }

    let _ng = sig_genes.len();
    let mean_cut = ent
        .mean_expr
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);

    // Build modified entropy table for significant genes
    let mut new_mean_expr = ent.mean_expr.clone();
    let mut new_entropy = ent.entropy.clone();

    for (i, gene_name) in sig_genes.iter().enumerate() {
        if let Some(&row_idx) = gene_to_row.get(gene_name) {
            let mut values: Vec<f64> = expr[row_idx].clone();
            values.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            // Remove top n values
            let remaining = if values.len() > n {
                &values[n..]
            } else {
                &values[..0]
            };

            if !remaining.is_empty() {
                let m: f64 = remaining.iter().sum::<f64>() / remaining.len() as f64;
                let e: f64 =
                    remaining.iter().map(|&v| (v + 1.0).ln()).sum::<f64>() / remaining.len() as f64;
                new_mean_expr[i] = (m + r).ln();
                new_entropy[i] = e;
            }
        }
    }

    // Build new GeneEntropy with all original genes, filtering by mean_cut
    let filtered_ent = GeneEntropy {
        gene_names: ent.gene_names.clone(),
        mean_expr: new_mean_expr,
        entropy: new_entropy,
    };

    // Refit
    let refit = entropy_fit(&filtered_ent, span)?;

    // Filter by mean_cut
    let keep: Vec<usize> = (0..refit.mean_expr.len())
        .filter(|&i| refit.mean_expr[i] > mean_cut)
        .collect();

    Ok(SEFitResult {
        gene_names: keep.iter().map(|&i| refit.gene_names[i].clone()).collect(),
        mean_expr: keep.iter().map(|&i| refit.mean_expr[i]).collect(),
        entropy: keep.iter().map(|&i| refit.entropy[i]).collect(),
        fit: keep.iter().map(|&i| refit.fit[i]).collect(),
        ds: keep.iter().map(|&i| refit.ds[i]).collect(),
        p_value: keep.iter().map(|&i| refit.p_value[i]).collect(),
        p_adj: keep.iter().map(|&i| refit.p_adj[i]).collect(),
    })
}

/// Calculate the ROGUE purity score from an S-E model fit
///
/// ROGUE = 1 - Σ|sig.ds| / (Σ|sig.ds| + K)
///
/// # Arguments
/// * `se` - S-E model fit result
/// * `platform` - "UMI" (K=45) or "full-length" (K=500)
/// * `k` - Custom K value (overrides platform)
/// * `cutoff` - p-value cutoff for significant genes (default 0.05)
/// * `features` - Optional list of gene names to use instead of significance filtering
pub fn calculate_rogue(
    se: &SEFitResult,
    platform: Option<&str>,
    k: Option<f64>,
    cutoff: f64,
    features: Option<&[String]>,
) -> RogueResult<f64> {
    let k_val = if let Some(k) = k {
        k
    } else {
        match platform {
            Some("UMI") => 45.0,
            Some("full-length") => 500.0,
            _ => {
                return Err(RogueError::InvalidInput(
                    "Provide either 'platform' (\"UMI\" or \"full-length\") or 'k' value"
                        .to_string(),
                ))
            }
        }
    };

    let sig_sum: f64 = if let Some(feats) = features {
        // Use specified features
        let feat_set: std::collections::HashSet<&str> =
            feats.iter().map(|s| s.as_str()).collect();
        se.gene_names
            .iter()
            .zip(se.ds.iter())
            .filter(|(name, _)| feat_set.contains(name.as_str()))
            .map(|(_, ds)| ds.abs())
            .sum()
    } else {
        // Use significance filtering
        let mut sig_sum = 0.0f64;
        for i in 0..se.gene_names.len() {
            if se.p_adj[i] < cutoff && se.p_value[i] < cutoff {
                sig_sum += se.ds[i].abs();
            }
        }
        sig_sum
    };

    let rogue = 1.0 - sig_sum / (sig_sum + k_val);
    Ok(rogue)
}

/// Full ROGUE pipeline for a single cluster-sample subset
///
/// Runs: entropy → entropy_fit → ent_toli → calculate_rogue
///
/// # Arguments
/// * `expr` - Expression matrix, genes × cells (row-major)
/// * `gene_names` - Gene names
/// * `platform` - "UMI" or "full-length"
/// * `k` - Custom K value
/// * `span` - LOESS smoothing parameter
/// * `r` - Small constant for log(0)
/// * `remove_outlier_n` - Number of outlier cells to remove
/// * `cutoff` - p-value cutoff
pub fn rogue_single(
    expr: &[Vec<f64>],
    gene_names: &[String],
    platform: Option<&str>,
    k: Option<f64>,
    span: f64,
    r: f64,
    remove_outlier_n: usize,
    cutoff: f64,
) -> RogueResult<f64> {
    if expr.is_empty() || expr[0].is_empty() {
        return Err(RogueError::EmptyMatrix);
    }

    let se = se_fun(expr, gene_names, span, r)?;
    let se_clean = ent_toli(&se, expr, gene_names, remove_outlier_n, span, r)?;
    calculate_rogue(&se_clean, platform, k, cutoff, None)
}

/// Full ROGUE computation for multiple clusters and samples
///
/// # Arguments
/// * `expr` - Expression matrix, genes × cells (row-major)
/// * `gene_names` - Gene names
/// * `cell_labels` - Cluster label for each cell (length = n_cells)
/// * `cell_samples` - Sample ID for each cell (length = n_cells)
/// * `platform` - "UMI" or "full-length"
/// * `k` - Custom K value
/// * `min_cell_n` - Minimum cells per cluster-sample to compute ROGUE
/// * `remove_outlier_n` - Number of outlier cells to remove
/// * `span` - LOESS smoothing parameter
/// * `r` - Small constant
/// * `cutoff` - p-value cutoff
///
/// # Returns
/// (unique_samples, unique_clusters, rogues) where rogues is a 2D Vec [samples][clusters]
pub fn rogue(
    expr: &[Vec<f64>],
    gene_names: &[String],
    cell_labels: &[String],
    cell_samples: &[String],
    platform: Option<&str>,
    k: Option<f64>,
    min_cell_n: usize,
    remove_outlier_n: usize,
    span: f64,
    r: f64,
    cutoff: f64,
) -> RogueResult<(Vec<String>, Vec<String>, Vec<Vec<f64>>)> {
    let n_cells = expr.first().map_or(0, |row| row.len());

    if cell_labels.len() != n_cells || cell_samples.len() != n_cells {
        return Err(RogueError::DimensionMismatch(
            format!(
                "expr has {} cells, but labels has {} and samples has {}",
                n_cells,
                cell_labels.len(),
                cell_samples.len()
            ),
        ));
    }

    // Get unique clusters and samples preserving order
    let mut clusters: Vec<String> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for label in cell_labels {
        if seen.insert(label.clone()) {
            clusters.push(label.clone());
        }
    }

    let mut samples: Vec<String> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for s in cell_samples {
        if seen.insert(s.clone()) {
            samples.push(s.clone());
        }
    }

    let n_clusters = clusters.len();
    let n_samples = samples.len();

    // Build sample -> cell indices map
    let mut sample_indices: std::collections::HashMap<&str, Vec<usize>> =
        std::collections::HashMap::new();
    for (i, s) in cell_samples.iter().enumerate() {
        sample_indices.entry(s.as_str()).or_default().push(i);
    }

    // Build (cluster, sample) -> cell indices
    let mut cluster_sample_indices: std::collections::HashMap<(&str, &str), Vec<usize>> =
        std::collections::HashMap::new();
    for (i, (label, sample)) in cell_labels.iter().zip(cell_samples.iter()).enumerate() {
        cluster_sample_indices
            .entry((label.as_str(), sample.as_str()))
            .or_default()
            .push(i);
    }

    // Compute ROGUE for each (sample, cluster) pair
    // Result matrix: rogues[sample_idx][cluster_idx]
    let mut rogues: Vec<Vec<f64>> = vec![vec![f64::NAN; n_clusters]; n_samples];

    // Collect all tasks for parallel execution
    let tasks: Vec<(usize, usize, &str, &str)> = {
        let mut t = Vec::new();
        for (si, sample) in samples.iter().enumerate() {
            for (ci, cluster) in clusters.iter().enumerate() {
                t.push((si, ci, sample.as_str(), cluster.as_str()));
            }
        }
        t
    };

    // Process in parallel using rayon
    let results: Vec<(usize, usize, f64)> = tasks
        .par_iter()
        .filter_map(|&(si, ci, sample, cluster)| {
            let indices = cluster_sample_indices.get(&(cluster, sample))?;
            if indices.len() < min_cell_n {
                return None;
            }

            // Extract sub-matrix: genes × subset of cells
            let sub_expr: Vec<Vec<f64>> = expr
                .iter()
                .map(|row| indices.iter().map(|&i| row[i]).collect())
                .collect();

            let score =
                rogue_single(&sub_expr, gene_names, platform, k, span, r, remove_outlier_n, cutoff)
                    .ok()?;
            Some((si, ci, score))
        })
        .collect();

    for (si, ci, score) in results {
        rogues[si][ci] = score;
    }

    Ok((samples, clusters, rogues))
}

/// Determine the K scaling factor for a new platform
///
/// Run the S-E pipeline on a highly heterogeneous dataset and compute K = sum(sig_ds) / 2
pub fn determine_k(
    expr: &[Vec<f64>],
    gene_names: &[String],
    span: f64,
    r: f64,
) -> RogueResult<f64> {
    let se = se_fun(expr, gene_names, span, r)?;
    let sig_sum: f64 = se
        .p_adj
        .iter()
        .zip(se.ds.iter())
        .filter(|(pa, _)| **pa < 0.05)
        .map(|(_, ds)| ds.abs())
        .sum();
    Ok(sig_sum / 2.0)
}

/// Filter expression matrix: keep genes detected in >= min.cells cells,
/// and cells with >= min.genes detected genes
///
/// # Returns
/// (filtered_expr, kept_gene_indices, kept_cell_indices)
pub fn matr_filter(
    expr: &[Vec<f64>],
    min_cells: usize,
    min_genes: usize,
) -> (Vec<Vec<f64>>, Vec<usize>, Vec<usize>) {
    let n_genes = expr.len();
    if n_genes == 0 {
        return (vec![], vec![], vec![]);
    }
    let n_cells = expr[0].len();

    // Count cells with expression > 0 per gene
    let gene_cell_count: Vec<usize> = expr
        .iter()
        .map(|row| row.iter().filter(|&&v| v > 0.0).count())
        .collect();

    // Count genes with expression > 0 per cell
    let cell_gene_count: Vec<usize> = (0..n_cells)
        .map(|ci| expr.iter().filter(|row| row[ci] > 0.0).count())
        .collect();

    let kept_genes: Vec<usize> = (0..n_genes)
        .filter(|&gi| gene_cell_count[gi] >= min_cells)
        .collect();

    let kept_cells: Vec<usize> = (0..n_cells)
        .filter(|&ci| cell_gene_count[ci] >= min_genes)
        .collect();

    let filtered: Vec<Vec<f64>> = kept_genes
        .iter()
        .map(|&gi| kept_cells.iter().map(|&ci| expr[gi][ci]).collect())
        .collect();

    (filtered, kept_genes, kept_cells)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_norm_cdf() {
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-6);
        assert!((norm_cdf(1.96) - 0.975).abs() < 1e-4);
        assert!((norm_cdf(-1.96) - 0.025).abs() < 1e-4);
    }

    #[test]
    fn test_p_adjust_fdr() {
        let p = vec![0.001, 0.01, 0.03, 0.05, 0.1];
        let adj = p_adjust_fdr(&p);
        // All adjusted p-values should be <= 1.0
        for a in &adj {
            assert!(*a <= 1.0 + 1e-10);
        }
        // Smallest adjusted should be close to p[0] * 5 / 5 = p[0]
        assert!(adj[0] <= 0.01);
    }

    #[test]
    fn test_tricube() {
        assert!((tricube(0.0) - 1.0).abs() < 1e-10);
        assert!((tricube(1.0)).abs() < 1e-10);
        assert!((tricube(-1.0)).abs() < 1e-10);
        assert!(tricube(0.5) > 0.0);
        assert!(tricube(0.5) < 1.0);
    }

    #[test]
    fn test_entropy_basic() {
        let expr = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.0, 0.0, 1.0, 1.0, 2.0],
        ];
        let names = vec!["Gene1".to_string(), "Gene2".to_string()];
        let ent = entropy(&expr, &names, 1.0).unwrap();
        assert_eq!(ent.gene_names.len(), 2);
        assert!(ent.entropy[0] > ent.entropy[1]); // Gene1 has higher entropy
    }

    #[test]
    fn test_rogue_formula() {
        // Test that ROGUE formula is correct
        let se = SEFitResult {
            gene_names: vec!["A".to_string(), "B".to_string()],
            mean_expr: vec![1.0, 2.0],
            entropy: vec![0.5, 0.8],
            fit: vec![0.6, 0.9],
            ds: vec![0.1, 0.1],
            p_value: vec![0.01, 0.01],
            p_adj: vec![0.01, 0.01],
        };

        // sig_sum = |0.1| + |0.1| = 0.2, K = 45
        // ROGUE = 1 - 0.2 / (0.2 + 45) = 1 - 0.2/45.2 ≈ 0.995575
        let r = calculate_rogue(&se, Some("UMI"), None, 0.05, None).unwrap();
        let expected = 1.0 - 0.2 / (0.2 + 45.0);
        assert!(
            (r - expected).abs() < 1e-10,
            "ROGUE = {}, expected = {}",
            r,
            expected
        );

        // Test with no significant genes → ROGUE = 1.0
        let se_nonsig = SEFitResult {
            gene_names: vec!["A".to_string()],
            mean_expr: vec![1.0],
            entropy: vec![0.5],
            fit: vec![0.5],
            ds: vec![0.0],
            p_value: vec![0.5],
            p_adj: vec![0.5],
        };
        let r2 = calculate_rogue(&se_nonsig, Some("UMI"), None, 0.05, None).unwrap();
        assert!((r2 - 1.0).abs() < 1e-10, "No sig genes → ROGUE = 1.0, got {}", r2);

        // Test with full-length platform (K=500)
        let r3 = calculate_rogue(&se, Some("full-length"), None, 0.05, None).unwrap();
        let expected3 = 1.0 - 0.2 / (0.2 + 500.0);
        assert!((r3 - expected3).abs() < 1e-10);
    }
}
