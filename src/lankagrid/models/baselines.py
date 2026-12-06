"""Reference forecasts and a wrapper that fits any scikit-learn regressor on a transformed target.

All models share one interface, fit(X, y) and predict(X), so the cross validation runner treats a
baseline and a learned model in the same way.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone

from lankagrid.models.preprocess import TargetTransform

# When a history column is empty (after a long data gap), the next column in the chain is used.
NAIVE_FALLBACK = ("same_weekday_mean", "roll_mean_7", "lag_2")


def _with_fallback(X: pd.DataFrame, columns: tuple[str, ...], default: float) -> np.ndarray:
    values = X[columns[0]]
    for column in columns[1:]:
        values = values.fillna(X[column])
    return values.fillna(default).to_numpy(dtype=float)


@dataclass
class HistoryBaseline:
    """Forecast equal to one history column, for example lag_7 (weekly naive) or same_weekday_mean."""

    column: str
    name: str = ""
    default_: float = field(default=np.nan, init=False)
    fallback_mask_: np.ndarray | None = field(default=None, init=False)  # rows without self.column, last predict

    def fit(self, X: pd.DataFrame, y: pd.Series) -> HistoryBaseline:
        self.default_ = float(y.median())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if np.isnan(self.default_):
            raise RuntimeError("fit must be called before predict")
        chain = (self.column,) + tuple(c for c in NAIVE_FALLBACK if c != self.column)
        self.fallback_mask_ = X[self.column].isna().to_numpy()
        return _with_fallback(X, chain, self.default_)


@dataclass
class TransformedTargetModel:
    """Fits a regressor on a transformed target (raw, ratio to the recent level or log) and maps back to GWh.

    Rows whose transformed target cannot be computed (no recent level after a long gap) are left out of
    the fit. At prediction time such rows receive the weekly naive forecast.
    """

    estimator: object
    target: TargetTransform
    columns: list[str] | None = None
    estimator_: object = field(default=None, init=False)
    fallback_: HistoryBaseline | None = field(default=None, init=False)
    fallback_mask_: np.ndarray | None = field(default=None, init=False)  # rows given the naive forecast, last predict

    def _inputs(self, X: pd.DataFrame) -> pd.DataFrame:
        return X if self.columns is None else X[self.columns]

    def fit(self, X: pd.DataFrame, y: pd.Series, sample_weight=None) -> TransformedTargetModel:
        z = self.target.forward(y, X)
        keep = z.notna().to_numpy() & np.isfinite(z.to_numpy())
        params = {}
        if sample_weight is not None:
            weights = np.asarray(sample_weight, dtype=float)[keep]
            # a pipeline routes the weights to its final step
            steps = getattr(self.estimator, "steps", None)
            params = {f"{steps[-1][0]}__sample_weight": weights} if steps else {"sample_weight": weights}
        self.estimator_ = clone(self.estimator).fit(self._inputs(X)[keep], z[keep], **params)
        self.fallback_ = HistoryBaseline("lag_7").fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.estimator_ is None:
            raise RuntimeError("fit must be called before predict")
        pred = self.target.inverse(self.estimator_.predict(self._inputs(X)), X)
        self.fallback_mask_ = ~np.isfinite(pred)
        return np.where(self.fallback_mask_, self.fallback_.predict(X), pred)
