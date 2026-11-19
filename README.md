# MELC Melanoma Graph Classification

Public code release for the cell-level melanoma classification pipeline on Multi-Epitope-Ligand Cartography (MELC) tissue samples using graph representations and Graph Random Neural Networks (GRAND).

**Paper:** *Employing Graph Representations for Cell-Level Characterization of Melanoma MELC Samples* (IEEE ISBI 2023)
- IEEE Xplore: https://ieeexplore.ieee.org/document/10230519
- DOI: `10.1109/ISBI53787.2023.10230519`

> **Note:** This repository contains the public version of the experimental codebase prepared without clinical patient data or trained weights. Synthetic placeholder arrays are included so the full pipeline can be executed and verified end-to-end.

## Pipeline Overview

1. **Cell instance segmentation** (`src/melc_graph/segmentation.py`): segments cell nuclei from the nuclei stain channel (`Propidium_iodide`) using Cellpose or a lightweight watershed fallback.
2. **Tabular cell profiling** (`src/melc_graph/profiling.py`): extracts each cell's mean reactivity across the shared antigen panel (`80-85` stains), spatial coordinates (`0.45 um/pixel`), and binary tumor label from the specialist ROI mask.
3. **Graph construction** (`src/melc_graph/graph_builder.py`): builds per-sample `k = 10` neighbourhood graphs using either:
   - feature similarity (Kendall's tau), or
   - spatial proximity from cell coordinates.
4. **Dimensionality reduction** (`src/melc_graph/dim_reduction.py`): evaluates raw features (`-`), `UMAP`, and `t-SNE`.
5. **Classification** (`src/melc_graph/models/`): trains **GRAND** (`dropnode_rate=0.45`, `lr=0.003`, `patience=100`, `epochs=2500`) alongside **XGBoost** and **Random Forest** tabular baselines on a stratified `70% / 10% / 20%` patient-level split.

## Data and Synthetic Input

The clinical MELC dataset used in the paper consists of human skin tissue samples archived under ethics approval (Application no.: `43_18 B`) and cannot be shared publicly due to patient privacy and institutional data restrictions. The original dataset and saved models can be made available upon request, subject to compliance with data privacy requirements and strictly for non-commercial research use.

To make the repository runnable out of the box, `src/melc_graph/dummy_data.py` generates synthetic placeholder arrays matching the structure of the original cohort:
- **27 cases**: 20 positive melanoma cases and 7 healthy tissue cases.
- **80–85 stain channels** per sample (including `Propidium_iodide`, `CD43`, `Collagen_IV`, `Phospho_Connexin`, and `CD63`) plus a binary melanoma ROI mask.
- **Configurable resolution**: real MELC scans are `2018 x 2018` px (`0.45 um/px`); `configs/default.yaml` defaults to `256 x 256` px for fast local execution.

Synthetic inputs are strictly placeholders to verify that the full pipeline executes end-to-end and are not meant to reproduce the quantitative metrics reported in the paper.

### Using Your Own MELC Data

Place one `.npz` file per patient inside a folder and pass `--data-dir <folder>` to `scripts/run_experiments.py`. Each `.npz` file should contain:
- `stains`: `float32` array of shape `(n_stains, H, W)`
- `stain_names`: 1D string array of length `n_stains`
- `roi_mask`: `uint8` binary mask of shape `(H, W)` (`0` healthy, `1` melanoma ROI)
- `is_melanoma_case`: scalar boolean (`True` for melanoma case, `False` for healthy)
- `pixel_size_um`: scalar `float32` (default `0.45`)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

To install the optional packages from the full paper setup (`xgboost`, `umap-learn`, `cellpose`, `scanpy`, `squidpy`, `optuna`):

```bash
pip install -e ".[full]"
```

When optional packages are not installed, the pipeline falls back to scikit-learn equivalents (`HistGradientBoostingClassifier`, `SpectralEmbedding`, watershed segmentation, and GP-based Bayesian search) so all scripts still run cleanly.

## How to Run

### 1. Quick end-to-end run (synthetic data generated on the fly)

```bash
python3 scripts/run_experiments.py --config configs/default.yaml --epochs 50
```

For a faster smoke run on CPU:

```bash
python3 scripts/run_experiments.py --config configs/default.yaml --image-size 128 --cells-per-sample 20 --epochs 20 --device cpu
```

### 2. Generate placeholder `.npz` files first, then run from disk

```bash
python3 scripts/generate_dummy_data.py --config configs/default.yaml --output-dir data/dummy_melc
python3 scripts/run_experiments.py --config configs/default.yaml --data-dir data/dummy_melc --epochs 50 --output-csv outputs/results.csv
```

### 3. Optional flags and configuration

- `--hpo`: enable Bayesian hyperparameter search on GRAND (up to 50 iterations without improvement).
- `--device cpu|cuda`: select PyTorch device.
- `--output-csv <path>`: export the summary table to CSV.
- Edit `configs/default.yaml` to change `segmentation.backend` (`watershed` or `cellpose`), `graph.n_neighbors`, `grand.epochs`, or dataset settings.

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Project Structure

```text
configs/default.yaml           Default cohort, graph, and GRAND hyperparameters
scripts/generate_dummy_data.py Generate placeholder per-patient .npz stacks
scripts/run_experiments.py     Run tabular baselines and GRAND across all Table 1 configs
src/melc_graph/                Core pipeline modules (data, segmentation, graphs, models, HPO)
tests/                         Unit and end-to-end integration tests
```
