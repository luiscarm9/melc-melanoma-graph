from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute Accuracy, F1-Score, and AUROC for binary cell classification."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_p >= threshold).astype(np.int64)

    acc = float(accuracy_score(y_t, y_pred))
    f1 = float(f1_score(y_t, y_pred, zero_division=0))

    if np.unique(y_t).size < 2:
        auroc = float("nan")
    else:
        auroc = float(roc_auc_score(y_t, y_p))

    return {
        "accuracy": acc,
        "f1": f1,
        "auroc": auroc,
    }
