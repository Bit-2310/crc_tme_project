#!/usr/bin/env python3
"""
01_sc_ingest_qc.py — CRC scRNA-seq ingestion, QC, and normalization
Auto-parallelized, GPU/Numba-safe version (2025)
"""

import os, sys, multiprocessing

# ---------------------------------------------------------------------
# 0. Adaptive parallel control (Numba-safe)
# ---------------------------------------------------------------------
def configure_threads():
    n_cores = multiprocessing.cpu_count()
    n_use = min(max(1, int(n_cores * 0.7)), 12)
    for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]:
        os.environ[var] = str(n_use)
    print(f"[INFO] Detected {n_cores} cores → locking {n_use} threads.")
    return n_use

THREADS = configure_threads()

# ---- lock Numba BEFORE Scanpy loads it ------------------------------
import numba
try:
    numba.set_num_threads(int(os.environ.get("NUMBA_NUM_THREADS", "8")))
except Exception as e:
    print(f"[WARN] Could not lock Numba threads: {e}")

# ---------------------------------------------------------------------
# 1. Imports (safe after Numba lock)
# ---------------------------------------------------------------------
import time
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from datetime import datetime

# ---------------------------------------------------------------------
# 2. Locate Data
# ---------------------------------------------------------------------
def detect_data_dir():
    for path in ["data/scRNAseq", "data/raw/scRNAseq"]:
        if os.path.exists(path):
            return path
    sys.exit("ERROR: Could not find scRNAseq data folder (data/ or data/raw/).")

RAW_DIR = detect_data_dir()
OUT_DIR, FIG_DIR = "data/processed", "results/figs"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
print(f"[INFO] Using input directory: {RAW_DIR}")

def get_path(fname):
    p = os.path.join(RAW_DIR, fname)
    if not os.path.exists(p):
        sys.exit(f"ERROR: Missing file: {p}")
    return p

UMI_FILE = get_path("GSE132465_GEO_processed_CRC_10X_raw_UMI_count_matrix.txt")
ANNOT_FILE = get_path("GSE132465_GEO_processed_CRC_10X_cell_annotation.txt")

# ---------------------------------------------------------------------
# 3. Memory-safe sparse loader
# ---------------------------------------------------------------------
def load_sparse_matrix(txt_path):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading sparse matrix from {txt_path} ...")
    with open(txt_path, "r") as f:
        header = f.readline().strip().split("\t")[1:]
        genes, data, row_idx, col_idx = [], [], [], []
        for g, line in enumerate(f):
            parts = line.strip().split("\t")
            genes.append(parts[0])
            vals = [float(x) for x in parts[1:]]
            for c, v in enumerate(vals):
                if v != 0.0:
                    data.append(v)
                    row_idx.append(g)
                    col_idx.append(c)
    mat = sp.csr_matrix((data, (row_idx, col_idx)),
                        shape=(len(genes), len(header)),
                        dtype=np.float32)
    df = pd.DataFrame.sparse.from_spmatrix(mat, index=genes, columns=header)
    print(f"[INFO] Sparse matrix shape: {df.shape} (genes × cells)")
    return df

t0 = time.time()
counts = load_sparse_matrix(UMI_FILE)

print(f"[{datetime.now().strftime('%H:%M:%S')}] Reading metadata ...")
meta = pd.read_csv(ANNOT_FILE, sep="\t", index_col=0)
print(f"[INFO] Metadata shape: {meta.shape}")

# ---------------------------------------------------------------------
# 4. Match cells
# ---------------------------------------------------------------------
common_cells = meta.index.intersection(counts.columns)
if len(common_cells) == 0:
    sys.exit("ERROR: No overlapping barcodes between metadata and count matrix.")
if len(common_cells) < 0.8 * len(meta):
    print(f"[WARN] Only {len(common_cells)} matched ({len(common_cells)/len(meta):.1%}).")

counts = counts[common_cells]
meta = meta.loc[common_cells]
print(f"[INFO] Matched {len(common_cells)} cells successfully.")

# ---------------------------------------------------------------------
# 5. Build AnnData
# ---------------------------------------------------------------------
print("[INFO] Creating AnnData object ...")
adata = sc.AnnData(X=sp.csr_matrix(counts.transpose().astype(np.float32)))
adata.obs = meta
adata.var_names = counts.index
adata.var_names_make_unique()
adata.uns["dataset"] = "GSE132465 — CRC scRNA-seq (Zhang et al., Nat Med 2020)"
adata.uns["ingest_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# ---------------------------------------------------------------------
# 6. QC metrics
# ---------------------------------------------------------------------
print("[INFO] Computing QC metrics ...")
adata.obs["n_counts"] = np.array(adata.X.sum(axis=1)).flatten()
adata.obs["n_genes"] = (adata.X > 0).sum(axis=1).A1
adata.var["mt"] = adata.var_names.str.startswith(("MT-", "mt-"))
adata.obs["percent_mito"] = (
    np.sum(adata[:, adata.var["mt"]].X, axis=1).A1 / adata.obs["n_counts"] * 100
)
qc_out = os.path.join(OUT_DIR, "qc_metrics_raw.tsv")
adata.obs[["n_counts", "n_genes", "percent_mito"]].to_csv(qc_out, sep="\t")
print(f"[INFO] QC metrics saved → {qc_out}")

# ---------------------------------------------------------------------
# 7. Filtering + normalization
# ---------------------------------------------------------------------
initial = adata.n_obs
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)
print(f"[INFO] Retained {adata.n_obs}/{initial} cells ({adata.n_obs/initial:.1%}).")

print("[DEBUG] adata.obs.head():")
print(adata.obs.head())

print("[DEBUG] adata.var.head():")
print(adata.var.head())

print("[INFO] Normalizing and selecting highly variable genes ...")
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000, subset=True)
sc.pp.scale(adata, max_value=10)

# ---------------------------------------------------------------------
# 8. Dimensionality reduction and neighbors
# ---------------------------------------------------------------------
print(f"[INFO] Running PCA and computing neighbors (threads={THREADS}) ...")
sc.tl.pca(adata, svd_solver="arpack")
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30, method="umap")

# ---------------------------------------------------------------------
# 9. UMAP and save
# ---------------------------------------------------------------------
print("[INFO] Computing UMAP ...")
sc.tl.umap(adata)
out_h5ad = os.path.join(OUT_DIR, "scRNA_crc_qc.h5ad")
adata.write(out_h5ad)
print(f"[INFO] Saved AnnData file → {out_h5ad}")

# ---------------------------------------------------------------------
# 10. Plots
# ---------------------------------------------------------------------
sc.pl.umap(
    adata,
    color=["n_counts", "n_genes", "percent_mito"],
    show=False,
    save="_qc_umap.png"
)
sc.pl.violin(
    adata,
    ["n_counts", "n_genes", "percent_mito"],
    jitter=0.4,
    multi_panel=True,
    show=False,
    save="_qc_violin.png"
)
print("[INFO] QC plots generated.")

# ---------------------------------------------------------------------
# 11. Summary
# ---------------------------------------------------------------------
elapsed = (time.time() - t0) / 60
print("\n===== SUMMARY =====")
print(f"Runtime: {elapsed:.1f} min | Threads used: {THREADS}")
print(f"Cells retained: {adata.n_obs}")
print(f"Genes retained: {adata.n_vars}")
print(f"Mean genes per cell: {adata.obs['n_genes'].mean():.0f}")
print(f"Mean counts per cell: {adata.obs['n_counts'].mean():.0f}")
print("===================")

