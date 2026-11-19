from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .dim_reduction import reduce_node_features
from .dummy_data import MELCSample, generate_dummy_cohort, load_sample_npz
from .graph_builder import build_cohort_graph
from .hpo import SearchBound, bayesian_search
from .metrics import compute_classification_metrics
from .models.baselines import train_random_forest, train_xgboost
from .models.grand import train_grand
from .profiling import build_dataset_table
from .segmentation import segment_cells
from .splits import stratified_patient_split


def load_or_generate_cohort(
    cfg: ExperimentConfig,
    data_dir: Optional[str | Path] = None,
) -> list[MELCSample]:
    """Load saved .npz MELC stacks from data_dir or generate placeholder arrays."""
    if data_dir is not None:
        folder = Path(data_dir)
        files = sorted(folder.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No .npz MELC sample files found in {folder}")
        return [load_sample_npz(f) for f in files]

    return generate_dummy_cohort(cfg.dataset, seed=cfg.seed)


def prepare_cohort_table(
    cfg: ExperimentConfig,
    data_dir: Optional[str | Path] = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Run cell segmentation and stain reactivity profiling across all samples."""
    samples = load_or_generate_cohort(cfg, data_dir=data_dir)
    masks = [
        segment_cells(
            sample.stains[cfg.segmentation.nuclei_channel],
            backend=cfg.segmentation.backend,
            model_type=cfg.segmentation.cellpose_model_type,
            diameter=cfg.segmentation.diameter,
        )
        for sample in samples
    ]
    return build_dataset_table(samples, masks)


def _tune_grand_config(
    features: np.ndarray,
    adjacency,
    labels: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    cfg: ExperimentConfig,
    device: Optional[str],
):
    bounds = [
        SearchBound("dropnode_rate", 0.2, 0.7),
        SearchBound("lr", 5e-4, 2e-2, log_scale=True),
        SearchBound("hidden_dim", 16, 64, is_int=True),
    ]

    def objective(params: dict[str, float | int]) -> float:
        cand = replace(
            cfg.grand,
            dropnode_rate=float(params["dropnode_rate"]),
            lr=float(params["lr"]),
            hidden_dim=int(params["hidden_dim"]),
        )
        _, probs, _ = train_grand(
            features,
            adjacency,
            labels,
            train_mask,
            val_mask,
            cfg=cand,
            seed=cfg.seed,
            device=device,
        )
        val_metrics = compute_classification_metrics(labels[val_mask], probs[val_mask])
        return val_metrics["f1"]

    best_params, _ = bayesian_search(
        objective=objective,
        bounds=bounds,
        max_no_improve=cfg.hpo.max_no_improve,
        max_trials=cfg.hpo.max_trials,
        seed=cfg.seed,
    )
    return replace(
        cfg.grand,
        dropnode_rate=float(best_params["dropnode_rate"]),
        lr=float(best_params["lr"]),
        hidden_dim=int(best_params["hidden_dim"]),
    )


def run_benchmark(
    cfg: ExperimentConfig,
    data_dir: Optional[str | Path] = None,
    device: Optional[str] = None,
) -> pd.DataFrame:
    """Execute all Table 1 experimental configurations (tabular baselines + GRAND variants)."""
    table, feature_cols = prepare_cohort_table(cfg, data_dir=data_dir)
    split = stratified_patient_split(
        table,
        train_ratio=cfg.split.train_ratio,
        val_ratio=cfg.split.val_ratio,
        test_ratio=cfg.split.test_ratio,
        seed=cfg.seed,
    )

    x_all = table[feature_cols].to_numpy(dtype=np.float32)
    y_all = table["label"].to_numpy(dtype=np.int64)

    x_train, y_train = x_all[split.train_mask], y_all[split.train_mask]
    x_test, y_test = x_all[split.test_mask], y_all[split.test_mask]

    rows: list[dict[str, str | float | int]] = []

    # 1. Tabular baselines: XGBoost & Random Forest
    _, xgb_probs = train_xgboost(x_train, y_train, x_test, seed=cfg.seed)
    xgb_metrics = compute_classification_metrics(y_test, xgb_probs)
    rows.append(
        {
            "embedding": "Tabular - XGBoost",
            "dimension_reduction": "-",
            "accuracy": xgb_metrics["accuracy"],
            "f1_score": xgb_metrics["f1"],
            "auroc": xgb_metrics["auroc"],
            "n_train_cells": int(split.train_mask.sum()),
            "n_val_cells": int(split.val_mask.sum()),
            "n_test_cells": int(split.test_mask.sum()),
        }
    )

    _, rf_probs = train_random_forest(x_train, y_train, x_test, seed=cfg.seed)
    rf_metrics = compute_classification_metrics(y_test, rf_probs)
    rows.append(
        {
            "embedding": "Tabular - Random Forest",
            "dimension_reduction": "-",
            "accuracy": rf_metrics["accuracy"],
            "f1_score": rf_metrics["f1"],
            "auroc": rf_metrics["auroc"],
            "n_train_cells": int(split.train_mask.sum()),
            "n_val_cells": int(split.val_mask.sum()),
            "n_test_cells": int(split.test_mask.sum()),
        }
    )

    # 2. Graph representations (Feature Neighbourhood & Spatial Neighbourhood) x Dim Reduction
    graph_specs = [
        ("feature", "Graph - Feature Neighbourhood"),
        ("spatial", "Graph - Spatial Neighbourhood"),
    ]
    dim_specs = [
        ("none", "-"),
        ("umap", "UMAP"),
        ("tsne", "tSNE"),
    ]

    for graph_type, graph_label in graph_specs:
        graph = build_cohort_graph(
            table=table,
            feature_cols=feature_cols,
            graph_type=graph_type,
            n_neighbors=cfg.graph.n_neighbors,
            feature_metric=cfg.graph.feature_metric,
        )
        g_train_mask = np.isin(graph.patient_ids, split.train_patients)
        g_val_mask = np.isin(graph.patient_ids, split.val_patients)
        g_test_mask = np.isin(graph.patient_ids, split.test_patients)

        for dr_key, dr_label in dim_specs:
            node_features = reduce_node_features(
                graph.features,
                method=dr_key,
                n_components=cfg.dim_reduction.n_components,
                umap_n_neighbors=cfg.dim_reduction.umap_n_neighbors,
                tsne_perplexity=cfg.dim_reduction.tsne_perplexity,
                seed=cfg.seed,
            )

            grand_cfg = cfg.grand
            if cfg.hpo.enabled:
                grand_cfg = _tune_grand_config(
                    node_features,
                    graph.adjacency,
                    graph.labels,
                    g_train_mask,
                    g_val_mask,
                    cfg,
                    device=device,
                )

            _, probs, _ = train_grand(
                features=node_features,
                adjacency=graph.adjacency,
                labels=graph.labels,
                train_mask=g_train_mask,
                val_mask=g_val_mask,
                cfg=grand_cfg,
                seed=cfg.seed,
                device=device,
            )
            metrics = compute_classification_metrics(graph.labels[g_test_mask], probs[g_test_mask])
            rows.append(
                {
                    "embedding": graph_label,
                    "dimension_reduction": dr_label,
                    "accuracy": metrics["accuracy"],
                    "f1_score": metrics["f1"],
                    "auroc": metrics["auroc"],
                    "n_train_cells": int(g_train_mask.sum()),
                    "n_val_cells": int(g_val_mask.sum()),
                    "n_test_cells": int(g_test_mask.sum()),
                }
            )

    return pd.DataFrame(rows)
