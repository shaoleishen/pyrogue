"""pyrogue: ROGUE (Ratio of Global Unshifted Entropy) — Rust-powered scRNA-seq cluster purity metric.

This is a high-performance Rust reimplementation of the ROGUE R package
(Liu & Zhang, Nature Communications 2020).

Example usage:
    import pyrogue
    import numpy as np

    # expr: genes × cells expression matrix (dense numpy array)
    # labels: cluster assignment per cell
    # samples: sample ID per cell

    rogue_scores = pyrogue.rogue(expr, gene_names, labels, samples, platform="UMI")
"""

from pyrogue._rogue import (
    entropy,
    se_fun,
    ent_toli,
    calculate_rogue,
    rogue,
    determine_k,
    matr_filter,
)

__all__ = [
    "entropy",
    "se_fun",
    "ent_toli",
    "calculate_rogue",
    "rogue",
    "determine_k",
    "matr_filter",
]

__version__ = "0.1.0"
