"""Combinations of forecasting models: equal weight averaging and stacking.

Stacking follows Breiman's stacked regression: the combination weights are non-negative, have no intercept,
and are estimated on out of sample predictions. The out of sample predictions come from time ordered splits
of the training days only, so a forecast is never combined with weights learned from its own period.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

COMBINATIONS = ("average", "stacking")


@dataclass
class ModelCombination:
    """Combines the GWh forecasts of several models, each given as a zero argument factory."""

    members: Mapping[str, Callable[[], object]]
    method: str = "stacking"
    inner_splits: int = 3
    weights_: pd.Series | None = field(default=None, init=False)
    fitted_: dict[str, object] = field(default_factory=dict, init=False)
    fallback_mask_: np.ndarray | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.method not in COMBINATIONS:
            raise ValueError(f"method must be one of {COMBINATIONS}, got {self.method!r}")
        if len(self.members) < 2:
            raise ValueError("a combination needs at least two members")

    def _member_forecasts(self, models: Mapping[str, object], X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        columns, fallback = [], np.zeros(len(X), dtype=bool)
        for name in self.members:
            columns.append(np.asarray(models[name].predict(X), dtype=float))
            mask = getattr(models[name], "fallback_mask_", None)
            if mask is not None:
                fallback |= np.asarray(mask, dtype=bool)
        return np.column_stack(columns), fallback

    def _out_of_sample(self, X: pd.DataFrame, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        if not X.index.is_monotonic_increasing:
            raise ValueError("training rows must be in time order")
        rows, forecasts = [], []
        for fit_idx, pred_idx in TimeSeriesSplit(n_splits=self.inner_splits).split(X):
            models = {name: make().fit(X.iloc[fit_idx], y.iloc[fit_idx]) for name, make in self.members.items()}
            forecasts.append(self._member_forecasts(models, X.iloc[pred_idx])[0])
            rows.append(pred_idx)
        return np.concatenate(rows), np.vstack(forecasts)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ModelCombination:
        names = list(self.members)
        if self.method == "stacking":
            rows, forecasts = self._out_of_sample(X, y)
            meta = LinearRegression(positive=True, fit_intercept=False).fit(forecasts, y.iloc[rows].to_numpy())
            if meta.coef_.sum() <= 0:
                raise RuntimeError("stacking assigned zero weight to every member")
            self.weights_ = pd.Series(meta.coef_, index=names, name="weight")
        else:
            self.weights_ = pd.Series(1.0 / len(names), index=names, name="weight")
        self.fitted_ = {name: make().fit(X, y) for name, make in self.members.items()}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("fit must be called before predict")
        forecasts, self.fallback_mask_ = self._member_forecasts(self.fitted_, X)
        return forecasts @ self.weights_.to_numpy()
