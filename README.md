# MELC Melanoma Graph Classification

Code implementation for cell-level classification of melanoma Multi-Epitope-Ligand Cartography (MELC) tissue samples using graph representations and Graph Random Neural Networks (GRAND).

Paper: **Employing Graph Representations for Cell-Level Characterization of Melanoma MELC Samples** (IEEE ISBI 2023)
- IEEE Xplore: https://ieeexplore.ieee.org/document/10230519
- DOI: `10.1109/ISBI53787.2023.10230519`

## Overview

The pipeline follows the workflow described in the paper:
1. **Cell instance segmentation** on the nuclei channel (Cellpose wrapper with a lightweight watershed fallback).
2. **Tabular cell profiling** by computing mean reactivity per antigen stain (`80-85` channels) and spatial cell centroids (`0.45 um/px`), labeled against the melanoma ROI mask.
3. **Graph construction** (`k = 10` neighbours) using either:
   - feature similarity via Kendall's tau, or
   - spatial proximity from cell coordinates.
4. **Dimensionality reduction** of node features (`none`, `UMAP`, `t-SNE`).
5. **Node classification** with **GRAND** (`dropnode_rate=0.45`, `lr=0.003`, `patience=100`, `epochs=2500`) compared against **XGBoost** and **Random Forest** tabular baselines on a stratified `70% / 10% / 20%` patient-level split.

Because clinical MELC patient data cannot be distributed publicly, this repository includes a dummy MELC array generator matching the dataset structure (27 cases: 20 melanoma, 7 healthy; 80-85 stain channels + ROI mask) so the full pipeline can be executed end-to-end.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Optional dependencies (`xgboost`, `umap-learn`, `cellpose`, `scanpy`, `squidpy`, `optuna`) can be installed with:

```bash
pip install -e ".[full]"
```

## Usage

Generate placeholder patient arrays:

```bash
python3 scripts/generate_dummy_data.py --output-dir data/dummy_melc
```

Run the benchmark pipeline on placeholder data:

```bash
python3 scripts/run_experiments.py --config configs/default.yaml --epochs 50
```

Run tests:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
