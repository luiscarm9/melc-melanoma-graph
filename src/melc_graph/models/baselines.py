from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier


def train_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> tuple[RandomForestClassifier, np.ndarray]:
    """Train a Random Forest baseline on tabular cell profiles."""
    rf_params: dict[str, Any] = {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_split": 2,
        "random_state": seed,
        "n_jobs": -1,
    }
    if params:
        rf_params.update(params)

    model = RandomForestClassifier(**rf_params)
    model.fit(x_train, y_train)
    probs = model.predict_proba(x_eval)[:, 1]
    return model, np.asarray(probs, dtype=np.float32)


def train_xgboost(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> tuple[Any, np.ndarray]:
    """Train an XGBoost baseline on tabular cell profiles (with sklearn fallback)."""
    try:
        from xgboost import XGBClassifier  # type: ignore[import-untyped]

        xgb_params: dict[str, Any] = {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "logloss",
            "random_state": seed,
            "n_jobs": -1,
        }
        if params:
            xgb_params.update(params)

        model = XGBClassifier(**xgb_params)
        model.fit(x_train, y_train)
        probs = model.predict_proba(x_eval)[:, 1]
        return model, np.asarray(probs, dtype=np.float32)
    except ImportError:
        warnings.warn(
            "xgboost is not installed; falling back to scikit-learn HistGradientBoostingClassifier.",
            RuntimeWarning,
            stacklevel=2,
        )
        gb_params: dict[str, Any] = {
            "max_iter": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "random_state": seed,
        }
        if params:
            for k in ("max_depth", "learning_rate", "max_iter"):
                if k in params:
                    gb_params[k] = params[k]
        model = HistGradientBoostingClassifier(**gb_params)
        model.fit(x_train, y_train)
        probs = model.predict_proba(x_eval)[:, 1]
        return model, np.asarray(probs, dtype=np.float32)
