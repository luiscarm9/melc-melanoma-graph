from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PatientSplit:
    train_patients: list[str]
    val_patients: list[str]
    test_patients: list[str]
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray


def _split_group(
    ids: list[str],
    train_ratio: float,
    val_ratio: float,
    rng: np.random.Generator,
) -> tuple[list[str], list[str], list[str]]:
    shuffled = list(ids)
    rng.shuffle(shuffled)
    n = len(shuffled)
    if n < 3:
        raise ValueError(
            f"Need at least 3 patients per class to guarantee healthy and melanoma "
            f"samples in every split, got {n}."
        )

    n_val = max(1, int(round(n * val_ratio)))
    n_test = max(1, int(round(n * (1.0 - train_ratio - val_ratio))))
    n_train = n - n_val - n_test
    if n_train < 1:
        n_train = 1
        remaining = n - 1
        n_val = max(1, remaining // 2)
        n_test = remaining - n_val

    train_ids = shuffled[:n_train]
    val_ids = shuffled[n_train : n_train + n_val]
    test_ids = shuffled[n_train + n_val :]
    return train_ids, val_ids, test_ids


def stratified_patient_split(
    table: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> PatientSplit:
    """Split patients 70/10/20 ensuring at least one healthy and one melanoma sample per split."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-3):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    patient_meta = (
        table[["patient_id", "is_melanoma_case"]]
        .drop_duplicates(subset=["patient_id"])
        .reset_index(drop=True)
    )

    melanoma_ids = patient_meta.loc[patient_meta["is_melanoma_case"] == 1, "patient_id"].tolist()
    healthy_ids = patient_meta.loc[patient_meta["is_melanoma_case"] == 0, "patient_id"].tolist()

    rng = np.random.default_rng(seed)
    m_train, m_val, m_test = _split_group(melanoma_ids, train_ratio, val_ratio, rng)
    h_train, h_val, h_test = _split_group(healthy_ids, train_ratio, val_ratio, rng)

    train_patients = sorted(m_train + h_train)
    val_patients = sorted(m_val + h_val)
    test_patients = sorted(m_test + h_test)

    pids = table["patient_id"].to_numpy()
    train_mask = np.isin(pids, train_patients)
    val_mask = np.isin(pids, val_patients)
    test_mask = np.isin(pids, test_patients)

    return PatientSplit(
        train_patients=train_patients,
        val_patients=val_patients,
        test_patients=test_patients,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )
