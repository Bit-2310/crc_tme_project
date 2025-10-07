
# Data Directory Structure

Welcome to the **CRC scRNA-seq** project. Below is an explanation of the directory structure for the data used in this project.

## Directory Overview

- **data/**: This folder contains the raw and processed data used in the analysis.
  - **raw/**: Raw data files that were downloaded and processed.
  - **processed/**: Data files after preprocessing (e.g., normalization, QC).
- **results/**: This folder will store all the generated results such as plots, tables, and final output files.

## Data Files

### 1. Raw Data (Located in `data/raw/scRNAseq`)
These files were obtained from the Gene Expression Omnibus (GEO) repository and contain the raw UMI counts and annotations.

- `GSE132465_GEO_processed_CRC_10X_raw_UMI_count_matrix.txt`: This file contains the raw UMI count matrix.
- `GSE132465_GEO_processed_CRC_10X_cell_annotation.txt`: This file contains metadata for the cells in the UMI count matrix.

### 2. Processed Data (Located in `data/processed`)
After preprocessing, this folder contains data files ready for analysis.

- `qc_metrics_raw.tsv`: This file contains the QC metrics for the raw data after filtering.
- `scRNA_crc_qc.h5ad`: This is the AnnData object with QC applied, including gene normalization and HVGs.
