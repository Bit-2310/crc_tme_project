#!/usr/bin/env python3
"""
02_sc_integrate_states.py — Integration, clustering, and marker detection
CRC scRNA-seq (GSE132465)
- Auto-parallelized, Numba-safe
- Optional GPU/scVI integration if a batch key exists (patient/sample)
- CPU fallbacks when GPU or scVI not available
- Outputs: integrated .h5ad, clusters, markers, and figures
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

# Lock Numba BEFORE importing scanpy/scvi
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

# Optional GPU/scVI
_gpu_available = False
_scvi_available = False
try:
    import cupy as cp
    _gpu_available = cp.cuda.runtime.getDeviceCount() > 0
    if _gpu_available:
        dev = cp.cuda.Device(0)
        print(f"[INFO] GPU detected: {dev.name} with {dev.total_memory/1e9:.1f} GB VRAM.")
except Exception as e:
    print(f"[INFO] GPU not available or CuPy missing: {e}")

try:
    import scvi
    _scvi_available = True
    print(f"[INFO] scvi-tools detected: {scvi.__version__}")
except Exception as e:
    print(f"[INFO] scvi-tools not available: {e}")

sc.settings.verbosity = 2
sc.settings.set_figure_params(dpi=90, facecolor="white")

# ---------------------------------------------------------------------
# 2. Paths and I/O
# ---------------------------------------------------------------------
IN_H5AD = "data/processed/scRNA_crc_qc.h5ad"
OUT_DIR = "data/processed"
FIG_DIR = "results/figs"
TAB_DIR = "results/tables"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

if not os.path.exists(IN_H5AD):
    sys.exit(f"ERROR: Input file not found: {IN_H5AD}")

t0 = time.time()
print(f"[INFO] Loading AnnData: {IN_H5AD}")
adata = sc.read(IN_H5AD)
print(f"[INFO] AnnData loaded: {adata.n_obs} cells x {adata.n_vars} genes")

# ---------------------------------------------------------------------
# 3. Determine batch key (if any)
# ---------------------------------------------------------------------
batch_key_candidates = ["patient", "sample", "batch", "subject", "donor"]
batch_key = None
for k in batch_key_candidates:
    if k in adata.obs.columns and adata.obs[k].nunique() > 1:
        batch_key = k
        break

if batch_key:
    print(f"[INFO] Batch variable detected: '{batch_key}' with {adata.obs[batch_key].nunique()} levels.")
else:
    print("[INFO] No batch variable detected. Proceeding without batch integration.")

# ---------------------------------------------------------------------
# 4. Optional integration with scVI (if batch exists and scVI available)
# ---------------------------------------------------------------------
used_scvi = False
if batch_key and _scvi_available:
    try:
        print("[INFO] Setting up scVI integration.")
        scvi.settings.dl_num_workers = max(2, THREADS // 2)
        scvi.model.SCVI.setup_anndata(adata, batch_key=batch_key)
        model = scvi.model.SCVI(adata)
        use_gpu = bool(_gpu_available)
        print(f"[INFO] Training scVI model (use_gpu={use_gpu}).")
        # Heuristic epochs based on dataset size
        max_epochs = 200 if adata.n_obs > 40000 else 400
        model.train(max_epochs=max_epochs, use_gpu=use_gpu, plan_kwargs={"batch_size": 2048})
        adata.obsm["X_scVI"] = model.get_latent_representation()
        used_scvi = True
        print("[INFO] scVI latent representation computed and stored in adata.obsm['X_scVI'].")
    except Exception as e:
        used_scvi = False
        print(f"[WARN] scVI integration failed, falling back to PCA-based workflow: {e}")

# ---------------------------------------------------------------------
# 5. Dimensionality reduction, neighbors, UMAP
# ---------------------------------------------------------------------
print("[INFO] Computing dimensionality reduction and neighborhood graph.")
if used_scvi:
    # Use scVI latent space for neighbors/UMAP
    sc.pp.neighbors(adata, use_rep="X_scVI", n_neighbors=15)
else:
    # CPU path: PCA on existing normalized data
    # Note: 01 produced normalized/log1p/HVGs selected and scaled data
    sc.tl.pca(adata, svd_solver="arpack")
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=min(30, adata.var.shape[0] // 2), method="umap")

sc.tl.umap(adata)
print("[INFO] UMAP computed.")

# ---------------------------------------------------------------------
# 6. Clustering at multiple resolutions
# ---------------------------------------------------------------------
resolutions = [0.4, 0.8, 1.2]
default_res = 0.8
print(f"[INFO] Performing Leiden clustering at resolutions: {resolutions}")
for r in resolutions:
    key = f"leiden_r{str(r).replace('.', '')}"
    sc.tl.leiden(adata, resolution=r, key_added=key)
    print(f"[INFO] Leiden completed at res={r} -> key: {key}")

# Also set a primary cluster label
primary_key = f"leiden_r{str(default_res).replace('.', '')}"
adata.obs["cluster"] = adata.obs[primary_key].astype("category")
print(f"[INFO] Primary clustering key set to '{primary_key}' and copied to 'cluster'.")

# ---------------------------------------------------------------------
# 7. Marker genes (Wilcoxon)
# ---------------------------------------------------------------------
print("[INFO] Ranking marker genes per cluster (Wilcoxon).")
sc.tl.rank_genes_groups(
    adata,
    groupby="cluster",
    method="wilcoxon",
    n_genes=min(50, adata.n_vars)
)

# Export markers to TSV
def export_markers(adata, out_path):
    rg = adata.uns["rank_genes_groups"]
    groups = rg["names"].dtype.names
    rows = []
    for g in groups:
        names = pd.Index(rg["names"][g]).astype(str)
        scores = pd.Series(rg["scores"][g], index=names, name="score")
        pvals = pd.Series(rg["pvals_adj"][g], index=names, name="pval_adj") if "pvals_adj" in rg else pd.Series(np.nan, index=names, name="pval_adj")
        logfc = pd.Series(rg.get("logfoldchanges", {}).get(g, [np.nan]*len(names)), index=names, name="logFC")
        cluster = pd.Series([g]*len(names), index=names, name="cluster")
        df = pd.concat([cluster, scores, logfc, pvals], axis=1).reset_index(names=True).rename(columns={"index":"gene"})
        rows.append(df)
    all_markers = pd.concat(rows, axis=0, ignore_index=True)
    all_markers.to_csv(out_path, sep="\t", index=False)

markers_tsv = os.path.join(TAB_DIR, "markers_leiden_wilcoxon.tsv")
export_markers(adata, markers_tsv)
print(f"[INFO] Marker table written: {markers_tsv}")

# ---------------------------------------------------------------------
# 8. Figures
# ---------------------------------------------------------------------
print("[INFO] Generating figures.")
# UMAP by cluster
sc.pl.umap(
    adata,
    color=["cluster"],
    legend_loc="on data",
    legend_fontsize=8,
    frameon=False,
    show=False,
    save="_clusters.png"
)

# UMAP by batch (if available)
if batch_key:
    sc.pl.umap(
        adata,
        color=[batch_key],
        frameon=False,
        show=False,
        save=f"_by_{batch_key}.png"
    )

# Top-5 marker genes per cluster (dotplot)
try:
    sc.pl.rank_genes_groups_dotplot(
        adata,
        n_genes=5,
        groupby="cluster",
        standard_scale="var",
        show=False,
        save="_markers_top5.png"
    )
except Exception as e:
    print(f"[WARN] Dotplot failed: {e}")

# ---------------------------------------------------------------------
# 9. Save integrated object
# ---------------------------------------------------------------------
OUT_H5AD = os.path.join(OUT_DIR, "scRNA_crc_integrated.h5ad")
adata.write(OUT_H5AD)
print(f"[INFO] Integrated AnnData saved: {OUT_H5AD}")

# ---------------------------------------------------------------------
# 10. Debug heads and summary
# ---------------------------------------------------------------------
print("[DEBUG] adata.obs.head():")
print(adata.obs.head())

print("[DEBUG] adata.var.head():")
print(adata.var.head())

elapsed = (time.time() - t0) / 60
print("\n===== SUMMARY =====")
print(f"Runtime: {elapsed:.1f} min | Threads used: {THREADS}")
print(f"Cells: {adata.n_obs} | Genes: {adata.n_vars}")
if batch_key:
    print(f"Batch key: {batch_key} ({adata.obs[batch_key].nunique()} levels)")
else:
    print("Batch key: None")
print(f"Primary clustering key: {primary_key}")
print(f"Markers TSV: {markers_tsv}")
print("===================")

