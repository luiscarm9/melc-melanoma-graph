from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import warnings

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern


@dataclass
class SearchBound:
    name: str
    low: float
    high: float
    log_scale: bool = False
    is_int: bool = False


def _decode_point(unit_vec: np.ndarray, bounds: list[SearchBound]) -> dict[str, float | int]:
    params: dict[str, float | int] = {}
    for u, b in zip(unit_vec, bounds):
        u_clamped = float(np.clip(u, 0.0, 1.0))
        if b.log_scale:
            val = float(np.exp(np.log(b.low) + u_clamped * (np.log(b.high) - np.log(b.low))))
        else:
            val = float(b.low + u_clamped * (b.high - b.low))
        params[b.name] = int(round(val)) if b.is_int else val
    return params


def bayesian_search(
    objective: Callable[[dict[str, float | int]], float],
    bounds: list[SearchBound],
    max_no_improve: int = 50,
    max_trials: int = 100,
    n_init: int = 5,
    seed: int = 42,
) -> tuple[dict[str, float | int], float]:
    """Maximize an objective using Bayesian optimization with no-improvement early stopping.

    Uses Optuna (TPE) when installed, and falls back to a Gaussian Process Expected
    Improvement loop otherwise.
    """
    try:
        import optuna  # type: ignore[import-untyped]

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)

        best_score = -float("inf")
        no_improve = 0

        for _ in range(max_trials):
            trial = study.ask()
            params: dict[str, float | int] = {}
            for b in bounds:
                if b.is_int:
                    params[b.name] = trial.suggest_int(b.name, int(b.low), int(b.high))
                else:
                    params[b.name] = trial.suggest_float(b.name, b.low, b.high, log=b.log_scale)
            score = float(objective(params))
            study.tell(trial, score)

            if score > best_score + 1e-6:
                best_score = score
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= max_no_improve:
                    break

        return dict(study.best_params), float(study.best_value)
    except ImportError:
        pass

    rng = np.random.default_rng(seed)
    dim = len(bounds)
    observed_x: list[np.ndarray] = []
    observed_y: list[float] = []

    best_score = -float("inf")
    best_params: dict[str, float | int] = {}
    no_improve = 0

    for step in range(max_trials):
        if step < max(1, n_init) or len(observed_x) < 2:
            candidate = rng.uniform(0.0, 1.0, size=dim)
        else:
            gp = GaussianProcessRegressor(
                kernel=Matern(nu=2.5, length_scale=1.0, length_scale_bounds=(1e-2, 1e2)),
                alpha=1e-3,
                normalize_y=True,
                random_state=seed,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp.fit(np.vstack(observed_x), np.asarray(observed_y))
            pool = rng.uniform(0.0, 1.0, size=(256, dim))
            mu, sigma = gp.predict(pool, return_std=True)
            sigma = np.maximum(sigma, 1e-9)
            z = (mu - best_score) / sigma
            ei = (mu - best_score) * norm.cdf(z) + sigma * norm.pdf(z)
            candidate = pool[int(np.argmax(ei))]

        params = _decode_point(candidate, bounds)
        score = float(objective(params))
        observed_x.append(candidate)
        observed_y.append(score)

        if score > best_score + 1e-6:
            best_score = score
            best_params = params
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= max_no_improve:
                break

    return best_params, best_score
