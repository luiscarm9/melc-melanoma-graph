from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .dummy_data import MELCSample


def extract_cell_profiles(
    sample: MELCSample,
    instance_mask: np.ndarray,
    selected_stains: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Build cell-wise tabular stain reactivity profiles and spatial centroids.

    Each detected cell instance is profiled by its mean intensity across every
    stain channel, assigned spatial coordinates (px and um), and labeled as
    melanoma (1) or healthy (0) from the manual ROI mask.
    """
    if instance_mask.shape != sample.roi_mask.shape:
        raise ValueError(
            f"Mask shape {instance_mask.shape} does not match sample shape {sample.roi_mask.shape}"
        )

    stain_to_idx = {name: i for i, name in enumerate(sample.stain_names)}
    if selected_stains is None:
        stains_to_use = list(sample.stain_names)
    else:
        missing = [s for s in selected_stains if s not in stain_to_idx]
        if missing:
            raise ValueError(f"Sample {sample.patient_id} missing stains: {missing[:5]}")
        stains_to_use = list(selected_stains)

    channel_indices = [stain_to_idx[name] for name in stains_to_use]
    stain_stack = sample.stains[channel_indices]  # (M, H, W)

    cell_ids = np.unique(instance_mask)
    cell_ids = cell_ids[cell_ids > 0]

    rows: list[dict[str, float | int | str]] = []
    for cid in cell_ids:
        ys, xs = np.nonzero(instance_mask == cid)
        if ys.size == 0:
            continue

        mean_reactivities = stain_stack[:, ys, xs].mean(axis=1)
        cy = float(ys.mean())
        cx = float(xs.mean())
        roi_overlap = float(sample.roi_mask[ys, xs].mean())
        label = int(roi_overlap >= 0.5)

        row: dict[str, float | int | str] = {
            "patient_id": sample.patient_id,
            "is_melanoma_case": int(sample.is_melanoma_case),
            "cell_id": int(cid),
            "x_px": cx,
            "y_px": cy,
            "x_um": cx * sample.pixel_size_um,
            "y_um": cy * sample.pixel_size_um,
            "label": label,
        }
        for name, val in zip(stains_to_use, mean_reactivities):
            row[name] = float(val)
        rows.append(row)

    return pd.DataFrame(rows)


def find_common_stains(samples: list[MELCSample]) -> list[str]:
    """Return stain names present across all samples, preserving order from the first sample."""
    if not samples:
        return []
    common = set(samples[0].stain_names)
    for sample in samples[1:]:
        common &= set(sample.stain_names)
    return [s for s in samples[0].stain_names if s in common]


def build_dataset_table(
    samples: list[MELCSample],
    masks: list[np.ndarray],
) -> tuple[pd.DataFrame, list[str]]:
    """Profile all samples on their shared stain panel and concatenate into one table."""
    if len(samples) != len(masks):
        raise ValueError("samples and masks must have the same length")

    common_stains = find_common_stains(samples)
    frames = [
        extract_cell_profiles(sample, mask, selected_stains=common_stains)
        for sample, mask in zip(samples, masks)
    ]
    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        raise RuntimeError("No cells were detected across the provided samples.")

    table = pd.concat(non_empty, ignore_index=True)
    return table, common_stains
