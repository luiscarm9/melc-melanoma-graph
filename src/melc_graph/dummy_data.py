from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .config import DatasetConfig

CANONICAL_STAINS = [
    "Propidium_iodide",  # Cell nuclei
    "CD43",              # Immune cells
    "Collagen_IV",       # Vascular cells
    "Phospho_Connexin",  # Epithelial cells
    "CD63",              # Melanoma-associated antigen
]


@dataclass
class MELCSample:
    """Container for a single patient's MELC multiplex image stack and ROI mask."""

    patient_id: str
    is_melanoma_case: bool
    stains: np.ndarray        # shape: (n_stains, H, W), float32 in [0, 1]
    stain_names: list[str]
    roi_mask: np.ndarray      # shape: (H, W), uint8 in {0, 1}
    pixel_size_um: float = 0.45


def make_stain_names(n_stains: int) -> list[str]:
    if n_stains < len(CANONICAL_STAINS):
        return CANONICAL_STAINS[:n_stains]
    extras = [f"Antigen_{i:02d}" for i in range(len(CANONICAL_STAINS), n_stains)]
    return CANONICAL_STAINS + extras


def _place_non_overlapping_centers(
    rng: np.random.Generator,
    n_cells: int,
    image_size: int,
    min_dist: float,
    margin: int,
) -> np.ndarray:
    centers: list[tuple[float, float]] = []
    max_attempts = n_cells * 50
    for _ in range(max_attempts):
        if len(centers) >= n_cells:
            break
        cy = float(rng.uniform(margin, image_size - margin))
        cx = float(rng.uniform(margin, image_size - margin))
        if all((cy - y) ** 2 + (cx - x) ** 2 >= min_dist ** 2 for y, x in centers):
            centers.append((cy, cx))
    return np.asarray(centers, dtype=np.float32)


def generate_dummy_sample(
    patient_id: str,
    is_melanoma_case: bool,
    n_stains: int = 80,
    image_size: int = 256,
    cells_per_sample: int = 40,
    pixel_size_um: float = 0.45,
    rng: Optional[np.random.Generator] = None,
) -> MELCSample:
    """Generate a synthetic placeholder MELC stack with cell blobs and a tumor ROI mask."""
    rng = rng or np.random.default_rng()
    stain_names = make_stain_names(n_stains)

    # Create a spatial melanoma ROI on positive cases (off-center circular/elliptical lesion)
    yy, xx = np.ogrid[:image_size, :image_size]
    roi_mask = np.zeros((image_size, image_size), dtype=np.uint8)
    if is_melanoma_case:
        roi_cy = rng.uniform(0.3 * image_size, 0.7 * image_size)
        roi_cx = rng.uniform(0.3 * image_size, 0.7 * image_size)
        ry = rng.uniform(0.22 * image_size, 0.35 * image_size)
        rx = rng.uniform(0.22 * image_size, 0.35 * image_size)
        ellipse = ((yy - roi_cy) / ry) ** 2 + ((xx - roi_cx) / rx) ** 2 <= 1.0
        roi_mask[ellipse] = 1

    cell_radius = max(3, int(round(image_size * 0.025)))
    min_dist = max(2.6 * cell_radius, 8.0)
    margin = cell_radius + 4
    centers = _place_non_overlapping_centers(
        rng=rng,
        n_cells=cells_per_sample,
        image_size=image_size,
        min_dist=min_dist,
        margin=margin,
    )

    stains = rng.normal(loc=0.05, scale=0.015, size=(n_stains, image_size, image_size)).astype(
        np.float32
    )
    np.clip(stains, 0.0, 1.0, out=stains)

    # Stain reactivity profile templates for healthy vs melanoma cells
    base_profile = rng.uniform(0.20, 0.55, size=n_stains).astype(np.float32)
    melanoma_shift = np.zeros(n_stains, dtype=np.float32)
    melanoma_channels = [4] + list(range(5, min(18, n_stains)))
    melanoma_shift[melanoma_channels] = rng.uniform(0.15, 0.30, size=len(melanoma_channels))

    for cy, cx in centers:
        iy, ix = int(round(cy)), int(round(cx))
        y0 = max(0, iy - cell_radius - 1)
        y1 = min(image_size, iy + cell_radius + 2)
        x0 = max(0, ix - cell_radius - 1)
        x1 = min(image_size, ix + cell_radius + 2)

        sub_y, sub_x = np.ogrid[y0:y1, x0:x1]
        dist_sq = (sub_y - cy) ** 2 + (sub_x - cx) ** 2
        cell_mask = dist_sq <= cell_radius ** 2

        in_roi = bool(roi_mask[iy, ix] > 0)
        cell_profile = base_profile + rng.normal(0.0, 0.08, size=n_stains).astype(np.float32)
        if in_roi:
            cell_profile = cell_profile + melanoma_shift
        cell_profile = np.clip(cell_profile, 0.05, 0.98)

        # Channel 0 (Propidium iodide / nuclei) gets strong foreground intensity for segmentation
        stains[0, y0:y1, x0:x1][cell_mask] = float(rng.uniform(0.75, 0.98))
        for c in range(1, n_stains):
            stains[c, y0:y1, x0:x1][cell_mask] = cell_profile[c]

    return MELCSample(
        patient_id=patient_id,
        is_melanoma_case=is_melanoma_case,
        stains=stains,
        stain_names=stain_names,
        roi_mask=roi_mask,
        pixel_size_um=pixel_size_um,
    )


def generate_dummy_cohort(
    cfg: Optional[DatasetConfig] = None,
    seed: int = 42,
) -> list[MELCSample]:
    """Generate a full placeholder cohort mirroring the 27-patient dataset (20 melanoma, 7 healthy)."""
    cfg = cfg or DatasetConfig()
    if cfg.n_melanoma + cfg.n_healthy != cfg.n_patients:
        raise ValueError(
            f"n_melanoma ({cfg.n_melanoma}) + n_healthy ({cfg.n_healthy}) "
            f"must equal n_patients ({cfg.n_patients})."
        )

    rng = np.random.default_rng(seed)
    samples: list[MELCSample] = []

    case_flags = [True] * cfg.n_melanoma + [False] * cfg.n_healthy
    for idx, is_melanoma in enumerate(case_flags, start=1):
        n_stains = int(rng.integers(cfg.min_stains, cfg.max_stains + 1))
        patient_id = f"P{idx:02d}_{'melanoma' if is_melanoma else 'healthy'}"
        sample = generate_dummy_sample(
            patient_id=patient_id,
            is_melanoma_case=is_melanoma,
            n_stains=n_stains,
            image_size=cfg.image_size,
            cells_per_sample=cfg.cells_per_sample,
            pixel_size_um=cfg.pixel_size_um,
            rng=rng,
        )
        samples.append(sample)

    return samples


def save_sample_npz(sample: MELCSample, output_dir: str | Path) -> Path:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    file_path = out_path / f"{sample.patient_id}.npz"
    np.savez_compressed(
        file_path,
        stains=sample.stains,
        stain_names=np.asarray(sample.stain_names),
        roi_mask=sample.roi_mask,
        is_melanoma_case=np.asarray(sample.is_melanoma_case),
        pixel_size_um=np.asarray(sample.pixel_size_um, dtype=np.float32),
    )
    return file_path


def load_sample_npz(file_path: str | Path) -> MELCSample:
    path = Path(file_path)
    with np.load(path, allow_pickle=False) as data:
        return MELCSample(
            patient_id=path.stem,
            is_melanoma_case=bool(data["is_melanoma_case"].item()),
            stains=data["stains"].astype(np.float32),
            stain_names=[str(s) for s in data["stain_names"].tolist()],
            roi_mask=data["roi_mask"].astype(np.uint8),
            pixel_size_um=float(data["pixel_size_um"].item()),
        )
