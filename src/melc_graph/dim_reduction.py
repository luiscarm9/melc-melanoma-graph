from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
from sklearn.manifold import SpectralEmbedding, TSNE
from sklearn.preprocessing import StandardScaler


def reduce_node_features(
    features: np.ndarray,
    method: Optional[str] = "none",
    n_components: int = 8,
    umap_n_neighbors: int = 15,
    tsne_perplexity: float = 15.0,
    seed: int = 42,
) -> np.ndarray:
    """Apply node-level feature dimensionality reduction (none, UMAP, or t-SNE)."""
    x = np.asarray(features, dtype=np.float32)
    x_scaled = StandardScaler().fit_transform(x).astype(np.float32)

    key = "none" if method is None else method.strip().lower()
    if key in {"none", "-", ""}:
        return x_scaled

    n_samples, n_features = x_scaled.shape
    target_dim = max(2, min(n_components, n_samples - 1, n_features))

    if key == "umap":
        try:
            import umap  # type: ignore[import-untyped]

            n_nbrs = max(2, min(umap_n_neighbors, n_samples - 1))
            reducer = umap.UMAP(
                n_components=target_dim,
                n_neighbors=n_nbrs,
                random_state=seed,
            )
            return np.asarray(reducer.fit_transform(x_scaled), dtype=np.float32)
        except ImportError:
            warnings.warn(
                "umap-learn is not installed; using SpectralEmbedding as a manifold fallback.",
                RuntimeWarning,
                stacklevel=2,
            )
            n_nbrs = max(2, min(umap_n_neighbors, n_samples - 1))
            fallback = SpectralEmbedding(
                n_components=target_dim,
                n_neighbors=n_nbrs,
                random_state=seed,
            )
            return np.asarray(fallback.fit_transform(x_scaled), dtype=np.float32)

    if key == "tsne":
        # Barnes-Hut supports up to 3 dimensions; use exact solver when n_components > 3
        tsne_dim = min(target_dim, 3) if n_samples > 300 else target_dim
        tsne_method = "barnes_hut" if tsne_dim <= 3 else "exact"
        perplexity = float(min(tsne_perplexity, max(2.0, (n_samples - 1) / 3.0)))
        reducer = TSNE(
            n_components=tsne_dim,
            perplexity=perplexity,
            method=tsne_method,
            init="pca",
            learning_rate="auto",
            random_state=seed,
        )
        return np.asarray(reducer.fit_transform(x_scaled), dtype=np.float32)

    raise ValueError(f"Unsupported dimensionality reduction method: {method!r}")
