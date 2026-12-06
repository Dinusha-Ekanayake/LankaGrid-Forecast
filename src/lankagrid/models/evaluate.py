"""Metrics, cross validation runner, model selection rule and significance tests.

Errors are measured in GWh on trusted days only. MASE divides the MAE by the in sample error of the weekly
naive forecast on the fold's own training days, so a value below 1 means better than repeating last week.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
from scipy import stats

from lankagrid.models.split import Fold

SEASON = 7
DM_MAX_LAG = 28  # four weeks: daily loss differences carry a weekly pattern


def metrics(actual: np.ndarray, forecast: np.ndarray, scale: float = np.nan) -> dict[str, float]:
    """MAE, RMSE, MAPE (%), bias (mean forecast minus actual) and MASE for one set of forecasts."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if actual.shape != forecast.shape or actual.size == 0:
        raise ValueError("actual and forecast must be non empty and of the same length")
    if not np.isfinite(forecast).all():
        raise ValueError("forecasts contain missing or infinite values")
    if not np.isfinite(actual).all():
        raise ValueError("actual values contain missing or infinite values")
    error = forecast - actual
    mae = float(np.mean(np.abs(error)))
    return {"MAE": mae, "RMSE": float(np.sqrt(np.mean(error ** 2))),
            "MAPE": float(np.mean(np.abs(error) / actual) * 100), "bias": float(np.mean(error)),
            "MASE": mae / scale if scale > 0 else np.nan}


def mase_scale(y: pd.Series, train_dates: pd.DatetimeIndex, season: int = SEASON) -> float:
    """Mean absolute weekly change of the target over training days whose day one season earlier is trusted."""
    full = y.asfreq("D")
    change = (full - full.shift(season)).abs()
    change = change.reindex(train_dates).dropna()
    if change.empty:
        raise ValueError("no training day has a trusted day one season earlier")
    return float(change.mean())


def cross_validate(make_model: Callable[[], object], X: pd.DataFrame, y: pd.Series,
                   folds: list[Fold]) -> pd.DataFrame:
    """Fit a fresh model on each fold's training days and forecast its validation days.

    The column "fallback" marks validation days on which the model could not use its own inputs (an empty
    history value after a long data gap) and returned a simpler forecast instead.
    """
    parts = []
    for i, fold in enumerate(folds, start=1):
        if y.loc[fold.train].isna().any() or y.loc[fold.valid].isna().any():
            raise ValueError(f"fold {i} contains days without a trusted target")
        model = make_model().fit(X.loc[fold.train], y.loc[fold.train])
        forecast = np.asarray(model.predict(X.loc[fold.valid]), dtype=float)
        fallback = getattr(model, "fallback_mask_", np.zeros(len(forecast), dtype=bool))
        parts.append(pd.DataFrame({"fold": i, "actual": y.loc[fold.valid].to_numpy(), "forecast": forecast,
                                   "fallback": fallback}, index=fold.valid))
    out = pd.concat(parts)
    out.index.name = "date"
    return out


def fold_scales(y: pd.Series, folds: list[Fold]) -> pd.Series:
    return pd.Series({i: mase_scale(y, f.train) for i, f in enumerate(folds, start=1)}, name="scale")


def fold_metrics(preds: pd.DataFrame, scales: pd.Series) -> pd.DataFrame:
    rows = {fold: metrics(g["actual"], g["forecast"], scales[fold]) for fold, g in preds.groupby("fold")}
    return pd.DataFrame(rows).T.rename_axis("fold")


def leaderboard(results: Mapping[str, pd.DataFrame], scales: pd.Series, baseline: str) -> pd.DataFrame:
    """Unweighted mean of each metric over folds, the between fold standard error of the MAE, the folds won
    against the baseline and the number of validation days that used a fallback forecast."""
    base = fold_metrics(results[baseline], scales)["MAE"]
    rows = {}
    for name, preds in results.items():
        per_fold = fold_metrics(preds, scales)
        if not per_fold.index.equals(base.index):
            raise ValueError(f"{name} does not cover the same folds as the baseline")
        rows[name] = {**per_fold.mean().to_dict(),
                      "MAE_se": float(per_fold["MAE"].std(ddof=1) / np.sqrt(len(per_fold))),
                      "folds_beating_baseline": int((per_fold["MAE"] < base).sum()),
                      "folds": len(per_fold),
                      "fallback_days": int(preds["fallback"].sum()) if "fallback" in preds else 0}
    board = pd.DataFrame(rows).T.sort_values("MAE")
    return board[["MAE", "MAE_se", "RMSE", "MAPE", "MASE", "bias", "folds_beating_baseline", "folds", "fallback_days"]]


def fold_mae_table(results: Mapping[str, pd.DataFrame], scales: pd.Series) -> pd.DataFrame:
    """Validation MAE of every model (rows) in every fold (columns)."""
    return pd.DataFrame({name: fold_metrics(p, scales)["MAE"] for name, p in results.items()}).T


def select_model(per_fold: pd.DataFrame, baseline: str, complexity: Mapping[str, int], min_rank: int = 1) -> str:
    """Selection rule, fixed before any candidate model was compared.

    Complexity ranks: 0 rule based forecasts, 1 linear models, 2 single trees, 3 single complex models
    (ensembles, kernel and Gaussian process models), 4 combinations of models (voting and stacking).
    Models below min_rank are baselines only and cannot be selected. The project uses min_rank 3, so the final
    model is a complex model and the linear model and the single tree serve as baselines.

    1. Keep candidate models (rank min_rank or above) whose MAE is below the baseline in every fold.
    2. Find the eligible model with the lowest mean MAE. Keep every eligible model whose mean MAE exceeds it by
       no more than one standard error of the paired fold differences to that model.
    3. Choose the simplest of those (lowest complexity rank), then the lowest mean MAE.
    """
    missing = set(per_fold.index) - set(complexity)
    if missing:
        raise ValueError(f"no complexity rank for {sorted(missing)}")
    learned = [n for n in per_fold.index if complexity[n] >= max(min_rank, 1)]
    beats = (per_fold.loc[learned] < per_fold.loc[baseline]).all(axis=1)
    eligible = per_fold.loc[beats[beats].index]
    if eligible.empty:
        raise ValueError("no candidate model beats the baseline in every fold")
    best = eligible.mean(axis=1).idxmin()
    diff = eligible.sub(eligible.loc[best], axis=1)
    band = diff.std(axis=1, ddof=1) / np.sqrt(diff.shape[1])
    close = diff.index[diff.mean(axis=1) <= band.fillna(0)]
    ranked = pd.DataFrame({"rank": [complexity[n] for n in close], "MAE": eligible.loc[close].mean(axis=1)},
                          index=close).sort_values(["rank", "MAE"])
    return str(ranked.index[0])


def diebold_mariano(actual: pd.Series, f1: pd.Series, f2: pd.Series, max_lag: int = DM_MAX_LAG) -> dict[str, float]:
    """Test of equal absolute error. A negative statistic means forecast 1 is more accurate.

    Inputs are indexed by date. The loss difference is placed on a daily calendar so that lag k always means
    k days, with untrusted days left empty. Its variance uses Newey West (Bartlett) weights up to max_lag days,
    and the statistic is compared with a t distribution with n - 1 degrees of freedom.
    """
    d = ((f1 - actual).abs() - (f2 - actual).abs()).astype(float)
    if not np.isfinite(d.to_numpy()).all():
        raise ValueError("forecasts or actual values contain missing or infinite values")
    n = d.size
    if n <= max_lag + 1:
        raise ValueError("too few forecasts for the chosen lag")
    centred = (d - d.mean()).asfreq("D").to_numpy()
    filled = np.nan_to_num(centred)
    variance = np.dot(filled, filled) / n
    for k in range(1, max_lag + 1):
        weight = 1 - k / (max_lag + 1)
        variance += 2 * weight * np.dot(filled[k:], filled[:-k]) / n
    if variance <= 0:  # identical losses on every day
        return {"mean_difference": float(d.mean()), "statistic": 0.0, "p_value": 1.0, "n": n}
    statistic = d.mean() / np.sqrt(variance / n)
    p_value = 2 * stats.t.sf(abs(statistic), df=n - 1)
    return {"mean_difference": float(d.mean()), "statistic": float(statistic), "p_value": float(p_value), "n": n,
            "max_lag": max_lag}


def block_bootstrap_ci(values: np.ndarray, block: int = SEASON, n_boot: int = 2000, level: float = 0.95,
                       seed: int = 0) -> tuple[float, float]:
    """Moving block bootstrap interval for the mean of a serially correlated series."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("values contain missing or infinite values")
    n = values.size
    if n < block:
        raise ValueError("series shorter than one block")
    rng = np.random.default_rng(seed)
    blocks_needed = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, blocks_needed))
    index = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    means = values[index].mean(axis=1)
    tail = (1 - level) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def segment_errors(preds: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    """MAE and bias in each segment (boolean columns indexed by date) of the pooled validation forecasts."""
    error = preds["forecast"] - preds["actual"]
    rows = {}
    for name in segments.columns:
        mask = segments[name].reindex(preds.index, fill_value=False).to_numpy(dtype=bool)
        if mask.any():
            rows[name] = {"days": int(mask.sum()), "MAE": float(error[mask].abs().mean()),
                          "bias": float(error[mask].mean())}
    return pd.DataFrame(rows).T
