from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class DatasetConfig:
    n_patients: int = 27
    n_melanoma: int = 20
    n_healthy: int = 7
    min_stains: int = 80
    max_stains: int = 85
    pixel_size_um: float = 0.45
    image_size: int = 256
    cells_per_sample: int = 40


@dataclass
class SegmentationConfig:
    backend: str = "watershed"
    nuclei_channel: int = 0
    cellpose_model_type: str = "nuclei"
    diameter: Optional[float] = None


@dataclass
class GraphConfig:
    n_neighbors: int = 10
    feature_metric: str = "kendall"


@dataclass
class DimReductionConfig:
    n_components: int = 8
    umap_n_neighbors: int = 15
    tsne_perplexity: float = 15.0


@dataclass
class SplitConfig:
    train_ratio: float = 0.70
    val_ratio: float = 0.10
    test_ratio: float = 0.20


@dataclass
class GrandConfig:
    hidden_dim: int = 32
    dropnode_rate: float = 0.45
    order: int = 8
    sample: int = 4
    temperature: float = 0.5
    lam: float = 1.0
    dropout: float = 0.5
    lr: float = 0.003
    weight_decay: float = 5e-4
    epochs: int = 2500
    patience: int = 100


@dataclass
class HPOConfig:
    enabled: bool = False
    max_no_improve: int = 50
    max_trials: int = 100


@dataclass
class ExperimentConfig:
    seed: int = 42
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    dim_reduction: DimReductionConfig = field(default_factory=DimReductionConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    grand: GrandConfig = field(default_factory=GrandConfig)
    hpo: HPOConfig = field(default_factory=HPOConfig)


def _merge_dataclass(cls: type, data: Optional[dict[str, Any]]) -> Any:
    if not data:
        return cls()
    valid_keys = {f for f in cls.__dataclass_fields__}
    filtered = {k: v for k, v in data.items() if k in valid_keys}
    return cls(**filtered)


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    return ExperimentConfig(
        seed=raw.get("seed", 42),
        dataset=_merge_dataclass(DatasetConfig, raw.get("dataset")),
        segmentation=_merge_dataclass(SegmentationConfig, raw.get("segmentation")),
        graph=_merge_dataclass(GraphConfig, raw.get("graph")),
        dim_reduction=_merge_dataclass(DimReductionConfig, raw.get("dim_reduction")),
        split=_merge_dataclass(SplitConfig, raw.get("split")),
        grand=_merge_dataclass(GrandConfig, raw.get("grand")),
        hpo=_merge_dataclass(HPOConfig, raw.get("hpo")),
    )
