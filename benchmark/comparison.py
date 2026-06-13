#!/usr/bin/env python3
"""Compare pyrogue (Rust) with R ROGUE on identical synthetic data."""
import time
import numpy as np
import pyrogue

np.random.seed(42)

n_genes = 200
n_cells = 60

# --- Test 1: Pure cluster ---
pure = np.random.exponential(2.0, (n_genes, n_cells))  # rexp(rate=0.5) → mean=2.0
genes = [f"G{i+1}" for i in range(n_genes)]

t0 = time.perf_counter()
se_pure = pyrogue.se_fun(pure, genes, span=0.5, r=1.0)
rogue_pure = pyrogue.calculate_rogue(se_pure, platform="UMI")
t_pure = time.perf_counter() - t0
n_sig_pure = sum(1 for p in se_pure["p_adj"] if p < 0.05)
print(f"Pure cluster:  ROGUE={rogue_pure:.6f}, time={t_pure:.3f}s, genes={len(se_pure['gene_names'])}, sig_genes={n_sig_pure}")

# --- Test 2: Mixed cluster ---
np.random.seed(42)
mixed = np.random.exponential(2.0, (n_genes, n_cells))
# DE genes: first 40 genes high in first 30 cells
mixed[:40, :30] += np.random.exponential(20.0, (40, 30))  # rexp(rate=0.05) → mean=20
# genes 41-80 high in last 30 cells
mixed[40:80, 30:] += np.random.exponential(20.0, (40, 30))

t0 = time.perf_counter()
se_mixed = pyrogue.se_fun(mixed, genes, span=0.5, r=1.0)
rogue_mixed = pyrogue.calculate_rogue(se_mixed, platform="UMI")
t_mixed = time.perf_counter() - t0
n_sig_mixed = sum(1 for p in se_mixed["p_adj"] if p < 0.05)
print(f"Mixed cluster: ROGUE={rogue_mixed:.6f}, time={t_mixed:.3f}s, genes={len(se_mixed['gene_names'])}, sig_genes={n_sig_mixed}")

# --- Test 3: With ent.toli ---
t0 = time.perf_counter()
se_clean = pyrogue.ent_toli(se_mixed, mixed, genes, n=2, span=0.5, r=1.0)
rogue_clean = pyrogue.calculate_rogue(se_clean, platform="UMI")
t_clean = time.perf_counter() - t0
n_sig_clean = sum(1 for p in se_clean["p_adj"] if p < 0.05)
print(f"With ent.toli: ROGUE={rogue_clean:.6f}, time={t_clean:.3f}s, sig_genes={n_sig_clean}")

# --- Test 4: Performance with larger data ---
np.random.seed(123)
large = np.random.exponential(2.0, (1000, 500))
large_genes = [f"G{i+1}" for i in range(1000)]

t0 = time.perf_counter()
se_large = pyrogue.se_fun(large, large_genes, span=0.5, r=1.0)
rogue_large = pyrogue.calculate_rogue(se_large, platform="UMI")
t_large = time.perf_counter() - t0
n_sig_large = sum(1 for p in se_large["p_adj"] if p < 0.05)
print(f"\nLarge data:    ROGUE={rogue_large:.6f}, time={t_large:.3f}s, sig_genes={n_sig_large}")

# --- Top 10 genes by ds (mixed cluster) ---
print("\n--- Top 10 genes by ds (mixed cluster) ---")
ds = se_mixed["ds"]
top_idx = np.argsort(ds)[::-1][:10]
for i in top_idx:
    print(f"  {se_mixed['gene_names'][i]}: ds={ds[i]:.6f}, p.adj={se_mixed['p_adj'][i]:.6f}")
