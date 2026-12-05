"""Scikit-learn-style estimator wrappers for U-ESDT."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .ola import OverlapAddResult, fit_overlap_add
from .python_engine import UESDTResult, fit, predict_tree


def _coerce_1d_input(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2 and arr.shape[1] == 1:
        return arr[:, 0]
    raise ValueError(f"Expected 1D array or 2D array with 1 column, got shape {arr.shape}")


def _target_scale(y: np.ndarray) -> tuple[np.ndarray, float]:
    """Match the benchmark's sub-1e-8 target scaling protocol."""
    scale = float(np.max(np.abs(y)))
    return (y / scale, scale) if 0.0 < scale < 1e-8 else (y, 1.0)


class UESDTRegressor:
    """One-dimensional symbolic regressor based on MCTS and Basin-Hopping over EML trees."""

    def __init__(
        self,
        max_nfe: int = 20000,
        max_depth: int = 5,
        c_puct: float = 1.0,
        temperature: float = 1.0,
        ridge_lambda: float = 1e-4,
        fast_nfe: int = 32,
        heavy_fraction: float = 0.20,
        use_affine: bool = True,
        schedule: str = "dual",
        heavy_rollout_nfe: int = 256,
        auto_scale: bool = True,
        random_state: Optional[int] = 42,
    ) -> None:
        self.max_nfe = max_nfe
        self.max_depth = max_depth
        self.c_puct = c_puct
        self.temperature = temperature
        self.ridge_lambda = ridge_lambda
        self.fast_nfe = fast_nfe
        self.heavy_fraction = heavy_fraction
        self.use_affine = use_affine
        self.schedule = schedule
        self.heavy_rollout_nfe = heavy_rollout_nfe
        self.auto_scale = auto_scale
        self.random_state = random_state

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {
            "max_nfe": self.max_nfe,
            "max_depth": self.max_depth,
            "c_puct": self.c_puct,
            "temperature": self.temperature,
            "ridge_lambda": self.ridge_lambda,
            "fast_nfe": self.fast_nfe,
            "heavy_fraction": self.heavy_fraction,
            "use_affine": self.use_affine,
            "schedule": self.schedule,
            "heavy_rollout_nfe": self.heavy_rollout_nfe,
            "auto_scale": self.auto_scale,
            "random_state": self.random_state,
        }

    def set_params(self, **params: Any) -> "UESDTRegressor":
        valid = self.get_params()
        for key, value in params.items():
            if key not in valid:
                raise ValueError(f"Invalid parameter {key!r} for {type(self).__name__}")
            setattr(self, key, value)
        return self

    def fit(self, X: np.ndarray, y: np.ndarray) -> "UESDTRegressor":
        t = _coerce_1d_input(X)
        y_arr = np.asarray(y, dtype=float).ravel()
        if len(t) != len(y_arr):
            raise ValueError(f"X and y must have the same length ({len(t)} != {len(y_arr)})")

        if self.auto_scale:
            y_train, scale = _target_scale(y_arr)
        else:
            y_train, scale = y_arr, 1.0

        seed = 0 if self.random_state is None else int(self.random_state)
        result: UESDTResult = fit(
            t,
            y_train,
            seed=seed,
            max_nfe=self.max_nfe,
            max_depth=self.max_depth,
            c_puct=self.c_puct,
            temperature=self.temperature,
            ridge_lambda=self.ridge_lambda,
            fast_nfe=self.fast_nfe,
            heavy_fraction=self.heavy_fraction,
            use_affine=self.use_affine,
            schedule=self.schedule,
            heavy_rollout_nfe=self.heavy_rollout_nfe,
        )

        self.result_ = result
        self.scale_ = scale
        self.predictions_ = np.asarray(result.predictions, dtype=float) * scale
        self.expression_ = (
            result.expression if scale == 1.0 else f"({scale:.8g}*({result.expression}))"
        )
        self.unscaled_expression_ = result.expression
        self.complexity_ = int(result.complexity)
        self.observed_nfe_ = int(result.observed_nfe)
        self.diagnostics_ = dict(result.diagnostics)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "result_"):
            raise RuntimeError("This UESDTRegressor instance is not fitted yet. Call 'fit' first.")
        t = _coerce_1d_input(X)
        pred = predict_tree(
            self.result_.tree,
            self.result_.theta,
            self.result_.alpha,
            self.result_.beta,
            t,
            use_affine=self.result_.use_affine,
        )
        return pred * self.scale_

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        y_arr = np.asarray(y, dtype=float).ravel()
        pred = self.predict(X)
        ss_res = float(np.sum((y_arr - pred) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return 1.0 - ss_res / ss_tot


class UESDTOverlapAdd:
    """Overlap-Add sliding-window U-ESDT transformer for non-stationary signals."""

    def __init__(
        self,
        window_size: int = 16,
        overlap: int = 8,
        nfe_per_window: int = 12000,
        max_depth: int = 4,
        c_puct: float = 1.0,
        temperature: float = 1.0,
        ridge_lambda: float = 1e-4,
        fast_nfe: int = 32,
        heavy_fraction: float = 0.20,
        use_affine: bool = True,
        random_state: Optional[int] = 42,
    ) -> None:
        self.window_size = window_size
        self.overlap = overlap
        self.nfe_per_window = nfe_per_window
        self.max_depth = max_depth
        self.c_puct = c_puct
        self.temperature = temperature
        self.ridge_lambda = ridge_lambda
        self.fast_nfe = fast_nfe
        self.heavy_fraction = heavy_fraction
        self.use_affine = use_affine
        self.random_state = random_state

    def fit_predict(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        t = _coerce_1d_input(X)
        y_arr = np.asarray(y, dtype=float).ravel()
        seed = 0 if self.random_state is None else int(self.random_state)
        result: OverlapAddResult = fit_overlap_add(
            t,
            y_arr,
            seed=seed,
            window_size=self.window_size,
            overlap=self.overlap,
            nfe_per_window=self.nfe_per_window,
            max_depth=self.max_depth,
            c_puct=self.c_puct,
            temperature=self.temperature,
            ridge_lambda=self.ridge_lambda,
            fast_nfe=self.fast_nfe,
            heavy_fraction=self.heavy_fraction,
            use_affine=self.use_affine,
        )
        self.result_ = result
        self.predictions_ = result.predictions
        self.expressions_ = list(result.expressions)
        self.mean_complexity_ = float(result.mean_complexity)
        self.observed_nfe_ = int(result.observed_nfe)
        self.diagnostics_ = dict(result.diagnostics)
        return self.predictions_
