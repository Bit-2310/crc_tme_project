#!/usr/bin/env python3
"""
03_sc_annotation.py — Cell type annotation (CellTypist + marker fallback)
CRC scRNA-seq (GSE132465)
"""

import os, sys, multiprocessing, time
import numpy as np, pandas as pd, scanpy as sc
from datetime import datetime

# ---------------------------------------------------------------------
# 0. Adaptive parallel control
# ---------------------------------------------------------------------
def configure_threads():
    n_cores = multiprocessing.cpu_count()
    n_use = min(max(1, int(n_cores * 0.7)), 12)
    for var in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"]:
        os.environ[var] = str(n_use)
    print(f"[INFO] Detected {n_cores} cores → locking {n_use} threads.")
    return n_use

THREADS = configure_threads()

# ---------------------------------------------------------------------
# 1. Paths and data
# ---------------------------------------------------------------------
IN_H5AD = "data/processed/scRNA_crc_integrated.h5ad"
OUT_H5AD = "data/processed/scRNA_crc_annotated.h5ad"
FIG_DIR, TAB_DIR = "results/figs", "results/tables"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

if not os.path.exists(IN_H5AD):
    sys.exit(f"ERROR: Input file not found: {IN_H5AD}")

print(f"[INFO] Loading AnnData: {IN_H5AD}")
adata = sc.read_h5ad(IN_H5AD)
print(f"[INFO] Loaded {adata.n_obs} cells × {adata.n_vars} genes")

# ---------------------------------------------------------------------
# 2. CellTypist annotation
# ---------------------------------------------------------------------
used_celltypist = False
try:
    import celltypist
    print(f"[INFO] CellTypist detected: {celltypist.__version__}")

    # Ensure model is downloaded
    from celltypist.models import download_models, Model
    model_name = "Immune_All_High.pkl"
    download_models(model=model_name)
    model = Model.load(model=model_name)
    print(f"[INFO] Model loaded: {model_name}")

    # Run annotation (v1.7 syntax)
    print("[INFO] Running CellTypist prediction.")
    predictions = celltypist.annotate(
        adata,
        model=model,
        majority_voting=True,
        threads=THREADS
    )
    adata.obs["cell_type_pred"] = predictions.predicted_labels
    used_celltypist = True
    print("[INFO] CellTypist annotation completed successfully.")

except Exception as e:
    print(f"[WARN] CellTypist failed or model unavailable: {e}")
    used_celltypist = False

# ---------------------------------------------------------------------
# 3. Fallback annotation (if CellTypist fails)
# ---------------------------------------------------------------------
if "cell_type_pred" not in adata.obs.columns:
    print("[INFO] Using marker-based heuristic annotation.")
    adata.obs["cell_type_pred"] = "Unknown"

    # Basic heuristic detection (simple example)
    markers = {
        "Epithelial": ["EPCAM"],
        "T_cell": ["CD3D","CD3E"],
        "B_cell": ["MS4A1","CD79A"],
        "Myeloid": ["LYZ","CD68"],
        "Stromal": ["COL1A1","ACTA2"]
    }
    adata.obs["cell_type_pred"] = "Unknown"
    for label, genes in markers.items():
        found = [g for g in genes if g in adata.var_names]
        if found:
            expr = np.asarray(adata[:, found].X.mean(axis=1)).flatten()
            adata.obs.loc[expr > np.percentile(expr, 90), "cell_type_pred"] = label
    print("[INFO] Heuristic annotation complete.")

# ---------------------------------------------------------------------
# 4. Plots
# ---------------------------------------------------------------------
print("[INFO] Generating annotation plots.")
sc.pl.umap(
    adata,
    color=["cell_type_pred"],
    legend_loc="on data",
    legend_fontsize=7,
    frameon=False,
    show=False,
    save="_celltypes.png"
)
sc.pl.umap(
    adata,
    color=["cluster"],
    frameon=False,
    show=False,
    save="_clusters_recap.png"
)

# ---------------------------------------------------------------------
# 5. Save outputs
# ---------------------------------------------------------------------
summary_tsv = os.path.join(TAB_DIR, "celltype_summary.tsv")
adata.obs["cell_type_pred"].value_counts().to_csv(summary_tsv, sep="\t")
adata.write(OUT_H5AD)
print(f"[INFO] Annotated AnnData saved: {OUT_H5AD}")
print(f"[INFO] Annotation summary written: {summary_tsv}")

# ---------------------------------------------------------------------
# 6. Debug + summary
# ---------------------------------------------------------------------
print("[DEBUG] adata.obs[['cluster','cell_type_pred']].head():")
print(adata.obs[["cluster","cell_type_pred"]].head())

elapsed = (time.time() - os.path.getmtime(IN_H5AD)) / 60
print("\n===== SUMMARY =====")
print(f"Threads used: {THREADS}")
print(f"Cells: {adata.n_obs} | Genes: {adata.n_vars}")
print(f"CellTypist used: {used_celltypist}")
print(f"Output: {OUT_H5AD}")
print(f"Summary TSV: {summary_tsv}")
print("===================")

