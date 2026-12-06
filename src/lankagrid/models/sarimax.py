"""Seasonal ARIMA with calendar regressors, as a classical time series baseline.

The model is a regression on calendar indicators with seasonal ARIMA errors, fitted to the natural log of
the past only history. Days that the history had to fill are passed as missing values, which the Kalman
filter skips. For a forecast day t the model uses observations up to t - min_lag only: the forecast is the
min_lag step ahead prediction from the filtered state, computed from the state space form.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Candidate orders, chosen within each fold's training days by the Akaike information criterion.
ORDERS = (((1, 1, 1), (1, 0, 1, 7)), ((2, 1, 1), (1, 0, 1, 7)), ((1, 1, 2), (1, 0, 1, 7)), ((1, 1, 1), (0, 1, 1, 7)))
AVURUDU_OFFSETS = range(-4, 6)


def calendar_regressors(X: pd.DataFrame) -> pd.DataFrame:
    """Indicators for each holiday type, each day of the Avurudu window, election days and holiday neighbours."""
    holiday = pd.get_dummies(X["holiday_type"].astype(str), prefix="holiday", dtype=float).drop(
        columns="holiday_none", errors="ignore")
    offsets = X["days_from_new_year"]
    avurudu = pd.DataFrame({f"avurudu_{k}": (offsets == k).astype(float) for k in AVURUDU_OFFSETS}, index=X.index)
    flags = X[["is_election_day", "is_day_before_holiday", "is_day_after_holiday"]].astype(float)
    return pd.concat([holiday, avurudu, flags], axis=1)


def usable_history(history: pd.DataFrame) -> pd.Series:
    """Log of the past only history, with filled days set to missing."""
    values = history["history_gwh"].where(~history["is_filled"].astype(bool))
    return np.log(values.where(values > 0))


@dataclass
class SarimaxForecaster:
    """Day ahead forecasts from a seasonal ARIMA model with calendar regressors.

    log_history and regressors cover every calendar day. fit uses the span of the training dates.
    """

    log_history: pd.Series
    regressors: pd.DataFrame
    min_lag: int = 2
    orders: tuple = ORDERS
    columns_: list[str] = field(default_factory=list, init=False)
    result_: object = field(default=None, init=False)
    order_: tuple | None = field(default=None, init=False)
    start_: pd.Timestamp | None = field(default=None, init=False)
    fallback_mask_: np.ndarray | None = field(default=None, init=False)

    def _span(self, start, end):
        days = pd.date_range(start, end, freq="D")
        return self.log_history.reindex(days), self.regressors.reindex(days)[self.columns_]

    def fit(self, X: pd.DataFrame, y: pd.Series) -> SarimaxForecaster:
        self.start_ = X.index.min()
        regs = self.regressors.loc[self.start_:X.index.max()]
        self.columns_ = [c for c in regs.columns if regs[c].std() > 0]
        endog, exog = self._span(self.start_, X.index.max())
        best = None
        for order, seasonal in self.orders:
            result = SARIMAX(endog, exog=exog, order=order, seasonal_order=seasonal).fit(disp=False, maxiter=200)
            if best is None or result.aic < best[0].aic:
                best = (result, (order, seasonal))
        self.result_, self.order_ = best
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.result_ is None:
            raise RuntimeError("fit must be called before predict")
        endog, exog = self._span(self.start_, X.index.max())
        applied = self.result_.apply(endog, exog=exog, refit=False)
        positions = (X.index - self.start_).days.to_numpy()
        forecast = np.exp(self._ahead(applied, positions))
        self.fallback_mask_ = np.zeros(len(forecast), dtype=bool)
        return forecast

    def _ahead(self, applied, positions: np.ndarray) -> np.ndarray:
        """Mean of y_t given observations up to t - min_lag, from the one step predicted states."""
        fr = applied.filter_results
        transition = fr.transition[:, :, 0]
        design = fr.design[:, :, 0]
        intercept = fr.obs_intercept
        out = np.empty(len(positions))
        for k, t in enumerate(positions):
            state = fr.predicted_state[:, t - self.min_lag + 1]  # predicted from data up to t - min_lag
            for _ in range(self.min_lag - 1):
                state = transition @ state
            out[k] = (design @ state)[0] + intercept[0, t if intercept.shape[1] > 1 else 0]
        return out
