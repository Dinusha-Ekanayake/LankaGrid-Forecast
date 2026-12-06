"""Statistical diagnostics of validation forecasts: fit, residual autocorrelation, calibration and the
correction of p values for multiple comparisons.

Validation days are not a gap free calendar, because days without a trusted target are left out. The
autocorrelation statistics therefore place the errors on a daily calendar, so that lag k always means k days,
and only use pairs of days that are both present. On a gap free series they equal the textbook statistics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

LJUNG_BOX_LAGS = 14  # two weeks: daily errors can carry a weekly pattern
HAC_MAX_LAG = 28  # as in the Diebold Mariano test


def _checked(errors: pd.Series) -> pd.Series:
    errors = errors.astype(float)
    if not np.isfinite(errors.to_numpy()).all():
        raise ValueError("errors contain missing or infinite values")
    if not isinstance(errors.index, pd.DatetimeIndex) or not errors.index.is_monotonic_increasing:
        raise ValueError("errors must be indexed by increasing dates")
    return errors


def r_squared(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Share of the variance of the actual values explained by the forecasts (1 - SSE / SST)."""
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    total = np.sum((actual - actual.mean()) ** 2)
    if total == 0:
        raise ValueError("actual values are constant")
    return float(1 - np.sum((actual - forecast) ** 2) / total)


def durbin_watson(errors: pd.Series) -> float:
    """Durbin Watson statistic of daily errors: near 2 without lag 1 autocorrelation, below 2 with positive.

    Squared changes are taken between consecutive calendar days only and scaled to the number of changes that
    a gap free series of the same length would have.
    """
    errors = _checked(errors)
    changes = errors.asfreq("D").diff().dropna()
    if changes.empty:
        raise ValueError("no two consecutive days")
    return float(np.sum(changes ** 2) * (len(errors) - 1) / len(changes) / np.sum(errors ** 2))


def autocorrelation(errors: pd.Series, lag: int) -> float:
    """Autocorrelation of the errors at a lag in days, from the pairs of days that are both present.

    The sum over pairs is scaled to the n - lag pairs of a gap free series, as in the textbook estimator.
    """
    errors = _checked(errors)
    centred = (errors - errors.mean()).asfreq("D")
    pairs = (centred * centred.shift(lag)).dropna()
    if pairs.empty:
        return np.nan
    return float(pairs.sum() * (len(errors) - lag) / len(pairs) / np.sum(errors.sub(errors.mean()) ** 2))


def ljung_box(errors: pd.Series, lags: int = LJUNG_BOX_LAGS) -> dict[str, float]:
    """Ljung Box test of no autocorrelation up to the given lag (in days)."""
    errors = _checked(errors)
    n = len(errors)
    if n <= lags + 1:
        raise ValueError("too few errors for the chosen lag")
    rho = np.array([autocorrelation(errors, k) for k in range(1, lags + 1)])
    statistic = n * (n + 2) * np.sum(rho ** 2 / (n - np.arange(1, lags + 1)))
    return {"statistic": float(statistic), "p_value": float(stats.chi2.sf(statistic, lags)), "lags": lags,
            "lag_1": float(rho[0])}


def mincer_zarnowitz(actual: pd.Series, forecast: pd.Series, max_lag: int = HAC_MAX_LAG) -> dict[str, float]:
    """Regression of the actual values on the forecasts. An unbiased, well calibrated forecast has intercept 0
    and slope 1. The joint Wald test uses Newey West (HAC) standard errors, since daily errors are correlated."""
    actual, forecast = actual.astype(float), forecast.astype(float)
    if not (np.isfinite(actual.to_numpy()).all() and np.isfinite(forecast.to_numpy()).all()):
        raise ValueError("actual values or forecasts contain missing or infinite values")
    fit = sm.OLS(actual.to_numpy(), sm.add_constant(forecast.to_numpy())).fit(
        cov_type="HAC", cov_kwds={"maxlags": max_lag})
    wald = fit.wald_test((np.eye(2), np.array([0.0, 1.0])), use_f=False, scalar=True)  # intercept 0, slope 1
    return {"intercept": float(fit.params[0]), "slope": float(fit.params[1]),
            "slope_se": float(fit.bse[1]), "statistic": float(wald.statistic), "p_value": float(wald.pvalue)}


def holm(p_values: pd.Series) -> pd.Series:
    """Holm adjustment of p values for a family of tests, which controls the family wise error rate."""
    adjusted = multipletests(p_values.to_numpy(dtype=float), method="holm")[1]
    return pd.Series(adjusted, index=p_values.index, name="p value (Holm)")
