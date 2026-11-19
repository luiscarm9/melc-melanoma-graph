from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import kendalltau


@dataclass
class CellGraph:
    """Graph representation of cell instances across one or more tissue samples."""

    features: np.ndarray
    adjacency: sparse.csr_matrix
    labels: np.ndarray
    patient_ids: np.ndarray
    coords: np.ndarray
    graph_type: str


def _kendall_distance_matrix(features: np.ndarray) -> np.ndarray:
    """Pairwise distance matrix using 1 - Kendall's tau between cell stain profiles."""
    n = features.shape[0]
    dist = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            tau, _ = kendalltau(features[i], features[j])
            d = 1.0 - (0.0 if np.isnan(tau) else float(tau))
            dist[i, j] = d
            dist[j, i] = d
    return dist


def _knn_adjacency_from_distances(dist: np.ndarray, n_neighbors: int) -> sparse.csr_matrix:
    n = dist.shape[0]
    if n <= 1:
        return sparse.csr_matrix((n, n), dtype=np.float32)

    k = min(n_neighbors, n - 1)
    rows: list[int] = []
    cols: list[int] = []
    for i in range(n):
        row_d = dist[i].copy()
        row_d[i] = np.inf
        nbrs = np.argpartition(row_d, k)[:k]
        for j in nbrs:
            rows.append(i)
            cols.append(int(j))

    data = np.ones(len(rows), dtype=np.float32)
    adj = sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float32)
    # Symmetrize k-NN graph
    adj = adj.maximum(adj.T).tocsr()
    adj.setdiag(0.0)
    adj.eliminate_zeros()
    return adj


def build_feature_adjacency(
    features: np.ndarray,
    n_neighbors: int = 10,
    metric: str = "kendall",
) -> sparse.csr_matrix:
    """Connect cells via feature similarity (Wolf et al. / Scanpy neighbourhood graph)."""
    n = features.shape[0]
    if n <= 1:
        return sparse.csr_matrix((n, n), dtype=np.float32)

    if metric == "kendall":
        dist = _kendall_distance_matrix(features)
        return _knn_adjacency_from_distances(dist, n_neighbors=n_neighbors)

    if metric == "euclidean":
        diff = features[:, None, :] - features[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        return _knn_adjacency_from_distances(dist, n_neighbors=n_neighbors)

    raise ValueError(f"Unsupported feature similarity metric: {metric!r}")


def build_spatial_adjacency(
    coords: np.ndarray,
    n_neighbors: int = 10,
) -> sparse.csr_matrix:
    """Connect cells via spatial proximity (Palla et al. / Squidpy spatial k-NN graph)."""
    n = coords.shape[0]
    if n <= 1:
        return sparse.csr_matrix((n, n), dtype=np.float32)

    k = min(n_neighbors, n - 1)
    tree = cKDTree(coords)
    _, indices = tree.query(coords, k=k + 1)

    rows = np.repeat(np.arange(n), k)
    cols = indices[:, 1:].reshape(-1)
    data = np.ones(rows.shape[0], dtype=np.float32)
    adj = sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float32)
    adj = adj.maximum(adj.T).tocsr()
    adj.setdiag(0.0)
    adj.eliminate_zeros()
    return adj


def build_cohort_graph(
    table: pd.DataFrame,
    feature_cols: list[str],
    graph_type: str = "spatial",
    n_neighbors: int = 10,
    feature_metric: str = "kendall",
) -> CellGraph:
    """Construct a block-diagonal cell graph across patients so edges stay within each tissue sample."""
    if graph_type not in {"feature", "spatial"}:
        raise ValueError(f"graph_type must be 'feature' or 'spatial', got {graph_type!r}")

    ordered = table.reset_index(drop=True)
    blocks: list[sparse.csr_matrix] = []
    row_order: list[np.ndarray] = []

    for _, group in ordered.groupby("patient_id", sort=False):
        idx = group.index.to_numpy()
        row_order.append(idx)
        if graph_type == "feature":
            x_patient = group[feature_cols].to_numpy(dtype=np.float32)
            adj_p = build_feature_adjacency(
                x_patient,
                n_neighbors=n_neighbors,
                metric=feature_metric,
            )
        else:
            coords_p = group[["x_um", "y_um"]].to_numpy(dtype=np.float32)
            adj_p = build_spatial_adjacency(coords_p, n_neighbors=n_neighbors)
        blocks.append(adj_p)

    concat_idx = np.concatenate(row_order)
    reordered = ordered.iloc[concat_idx].reset_index(drop=True)
    full_adj = sparse.block_diag(blocks, format="csr", dtype=np.float32)

    return CellGraph(
        features=reordered[feature_cols].to_numpy(dtype=np.float32),
        adjacency=full_adj,
        labels=reordered["label"].to_numpy(dtype=np.int64),
        patient_ids=reordered["patient_id"].to_numpy(),
        coords=reordered[["x_um", "y_um"]].to_numpy(dtype=np.float32),
        graph_type=graph_type,
    )
