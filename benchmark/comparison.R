#!/usr/bin/env Rscript
# Compare R ROGUE implementation with synthetic test data
# Output results as JSON for Python comparison

library(ROGUE)
library(tibble)
library(Matrix)

set.seed(42)

# --- Test 1: Pure cluster ---
n_genes <- 200
n_cells <- 60
pure <- matrix(rexp(n_genes * n_cells, rate = 0.5), nrow = n_genes, ncol = n_cells)
rownames(pure) <- paste0("G", 1:n_genes)

# Run SE_fun on pure data
t1 <- system.time({
  se_pure <- SE_fun(pure, span = 0.5, r = 1)
})
rogue_pure <- CalculateRogue(se_pure, platform = "UMI")

cat(sprintf("Pure cluster: ROGUE=%.6f, time=%.3fs, genes=%d, sig_genes=%d\n",
            rogue_pure, t1["elapsed"], nrow(se_pure), sum(se_pure$p.adj < 0.05)))

# --- Test 2: Mixed cluster (two subpopulations) ---
mixed <- matrix(rexp(n_genes * n_cells, rate = 0.5), nrow = n_genes, ncol = n_cells)
rownames(mixed) <- paste0("G", 1:n_genes)
# Add DE genes: first 40 genes high in first 30 cells
mixed[1:40, 1:30] <- mixed[1:40, 1:30] + rexp(40 * 30, rate = 0.05)
# genes 41-80 high in last 30 cells
mixed[41:80, 31:60] <- mixed[41:80, 31:60] + rexp(40 * 30, rate = 0.05)

t2 <- system.time({
  se_mixed <- SE_fun(mixed, span = 0.5, r = 1)
})
rogue_mixed <- CalculateRogue(se_mixed, platform = "UMI")

cat(sprintf("Mixed cluster: ROGUE=%.6f, time=%.3fs, genes=%d, sig_genes=%d\n",
            rogue_mixed, t2["elapsed"], nrow(se_mixed), sum(se_mixed$p.adj < 0.05)))

# --- Test 3: ROGUE with ent.toli (manual pipeline) ---
t3 <- system.time({
  se_mixed2 <- SE_fun(mixed, span = 0.5, r = 1)
  se_clean <- ent.toli(se_mixed2, mixed, span = 0.5, r = 1, n = 2)
  rogue_mixed_clean <- CalculateRogue(se_clean, platform = "UMI")
})
cat(sprintf("\nWith ent.toli: ROGUE=%.6f, time=%.3fs, sig_genes=%d\n",
            rogue_mixed_clean, t3["elapsed"], sum(se_clean$p.adj < 0.05)))

# --- Test 4: Performance with larger data ---
cat("\n--- Performance test (1000 genes x 500 cells) ---\n")
set.seed(123)
large <- matrix(rexp(1000 * 500, rate = 0.5), nrow = 1000, ncol = 500)
rownames(large) <- paste0("G", 1:1000)

t4 <- system.time({
  se_large <- SE_fun(large, span = 0.5, r = 1)
})
rogue_large <- CalculateRogue(se_large, platform = "UMI")
cat(sprintf("Large data: ROGUE=%.6f, time=%.3fs, sig_genes=%d\n",
            rogue_large, t4["elapsed"], sum(se_large$p.adj < 0.05)))

# --- Output top genes for comparison ---
cat("\n--- Top 10 genes by ds (mixed cluster) ---\n")
top_genes <- se_mixed[order(-se_mixed$ds), ][1:10, ]
for (i in 1:nrow(top_genes)) {
  cat(sprintf("  %s: ds=%.6f, p.adj=%.6f\n", top_genes$Gene[i], top_genes$ds[i], top_genes$p.adj[i]))
}
