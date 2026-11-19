from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import gaussian, threshold_otsu
from skimage.segmentation import watershed


def _segment_watershed(nuclei_image: np.ndarray, min_distance: int = 4) -> np.ndarray:
    """Lightweight watershed instance segmentation for cell nuclei channels."""
    img = np.asarray(nuclei_image, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError(f"Expected a 2D nuclei image, got shape {img.shape}")

    smoothed = gaussian(img, sigma=1.0, preserve_range=True)
    if float(smoothed.max() - smoothed.min()) < 1e-6:
        return np.zeros(img.shape, dtype=np.int32)

    thresh = threshold_otsu(smoothed)
    binary = smoothed > thresh
    binary = ndi.binary_fill_holes(binary)

    distance = ndi.distance_transform_edt(binary)
    coords = peak_local_max(distance, min_distance=min_distance, labels=binary)

    markers = np.zeros(img.shape, dtype=np.int32)
    for idx, (r, c) in enumerate(coords, start=1):
        markers[r, c] = idx

    if markers.max() == 0:
        labeled, _ = ndi.label(binary)
        return labeled.astype(np.int32)

    labels = watershed(-distance, markers, mask=binary)
    return labels.astype(np.int32)


def _segment_cellpose(
    nuclei_image: np.ndarray,
    model_type: str = "nuclei",
    diameter: Optional[float] = None,
) -> np.ndarray:
    """Run Cellpose instance segmentation when cellpose is installed."""
    try:
        from cellpose import models
    except ImportError as exc:
        raise ImportError(
            "Cellpose is not installed. Install with `pip install cellpose` "
            "or use backend='watershed'."
        ) from exc

    img = np.asarray(nuclei_image, dtype=np.float32)
    if hasattr(models, "Cellpose"):
        model = models.Cellpose(model_type=model_type)
        masks, _, _, _ = model.eval(img, diameter=diameter, channels=[0, 0])
    else:
        model = models.CellposeModel(pretrained_model=model_type)
        out = model.eval(img, diameter=diameter)
        masks = out[0]
    return np.asarray(masks, dtype=np.int32)


def segment_cells(
    nuclei_image: np.ndarray,
    backend: str = "watershed",
    model_type: str = "nuclei",
    diameter: Optional[float] = None,
) -> np.ndarray:
    """Segment individual cell instances from a 2D MELC nuclei stain image.

    Returns an int32 label array of shape (H, W) where 0 is background and
    positive integers correspond to cell instances.
    """
    if backend == "watershed":
        return _segment_watershed(nuclei_image)
    if backend == "cellpose":
        return _segment_cellpose(nuclei_image, model_type=model_type, diameter=diameter)
    raise ValueError(f"Unknown segmentation backend: {backend!r}")
