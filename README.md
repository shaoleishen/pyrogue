# pyrogue

**ROGUE** (Ratio of Global Unshifted Entropy) — Rust-powered scRNA-seq cluster purity metric.

A high-performance reimplementation of the [ROGUE R package](https://github.com/PaulingLiu/ROGUE) (Liu & Zhang, *Nature Communications* 2020) using Rust + PyO3.

## Installation

```bash
cd pyrogue
maturin develop --release
```

## Usage

```python
import numpy as np
import pyrogue

# expr: genes × cells expression matrix (numpy float64)
# gene_names: list of gene names
# labels: cluster assignment per cell
# samples: sample ID per cell

# Full pipeline: returns dict with samples, clusters, rogues matrix
result = pyrogue.rogue(
    expr, gene_names, labels, samples,
    platform="UMI",       # or "full-length" (K=500)
    span=0.5,             # LOESS smoothing parameter
    r=1.0,                # constant for log(0) avoidance
    min_cell_n=10,        # minimum cells per cluster-sample
    remove_outlier_n=2,   # outlier cells to remove
    cutoff=0.05,          # p-value cutoff
)

# Single cluster analysis
se_result = pyrogue.se_fun(expr, gene_names, span=0.1, r=1.0)
rogue_score = pyrogue.calculate_rogue(se_result, platform="UMI")
```

## API

| Function | Description |
|---|---|
| `entropy(expr, gene_names, r=1.0)` | Compute per-gene expression entropy |
| `se_fun(expr, gene_names, span=0.5, r=1.0)` | Full S-E model fit (entropy + iterative LOESS) |
| `ent_toli(se_result, expr, gene_names, n=2, span=0.5, r=1.0)` | Remove outlier cells and refit |
| `calculate_rogue(se_result, platform=None, k=None, cutoff=0.05)` | Compute ROGUE score |
| `rogue(expr, gene_names, labels, samples, ...)` | Full multi-cluster, multi-sample pipeline |
| `determine_k(expr, gene_names, span=0.5, r=1.0)` | Calibrate K for a new platform |
| `matr_filter(expr, min_cells=10, min_genes=10)` | Filter low-abundance genes/cells |

## Algorithm

ROGUE measures cell population purity using the S-E (entropy vs. expression) model:

1. **Entropy**: For each gene, compute mean of log-transformed expression across cells
2. **S-E Model**: Fit LOESS regression of entropy ~ mean expression (3 iterations with outlier removal)
3. **Deviation**: Genes with entropy significantly below the expected curve are informative/variable
4. **ROGUE Score**: `1 - Σ|sig.ds| / (Σ|sig.ds| + K)`, where K=45 (UMI) or K=500 (full-length)

Score ranges from 0 (heterogeneous) to 1 (pure).
