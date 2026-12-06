"""Combinations of forecasting models, from fixed rules to weights learned on out of sample forecasts.

Methods:
- average: equal weights (simple forecast combination, Bates and Granger 1969).
- weighted average: weights proportional to the inverse out of sample MAE of each member.
- stacking: Breiman's stacked regression, non-negative weights without an intercept.
- greedy selection: ensemble selection of Caruana et al. (2004). Members are added one at a time, with
  replacement, choosing the member that most lowers the MAE of the running average.
- special day stacking: feature weighted stacking (Sill et al. 2009) with one set of stacking weights for
  ordinary days and one for special days (holidays, the Avurudu window and elections).

Every learned weight comes from out of sample forecasts of time ordered splits of the training days only,
so a forecast is never combined with weights learned from its own period. Several combinations of the same
members can share a cache, so the members are fitted once per training set for all methods.

MeanOfModels averages several versions of one model: seed bagging (the same parameters with different random
seeds) and the mean of the best tuning trials (the parameters of the best few Optuna trials).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

from lankagrid.models.weighting import special_days

COMBINATIONS = ("average", "weighted average", "stacking", "greedy selection", "special day stacking")
GREEDY_ROUNDS = 50       # members added by greedy selection, so weights are multiples of 1/50
MIN_SPECIAL_ROWS = 30    # fewer out of sample special days than this: special days use the shared weights
DAY_KINDS = ("ordinary", "special")


def _stacking_weights(forecasts: np.ndarray, target: np.ndarray) -> np.ndarray:
    meta = LinearRegression(positive=True, fit_intercept=False).fit(forecasts, target)
    if meta.coef_.sum() <= 0:
        raise RuntimeError("stacking assigned zero weight to every member")
    return meta.coef_


def _greedy_weights(forecasts: np.ndarray, target: np.ndarray, rounds: int = GREEDY_ROUNDS) -> np.ndarray:
    counts, total = np.zeros(forecasts.shape[1]), np.zeros(len(target))
    for step in range(1, rounds + 1):
        errors = np.abs((total[:, None] + forecasts) / step - target[:, None]).mean(axis=0)
        best = int(np.argmin(errors))  # ties go to the first member, so the result is deterministic
        counts[best] += 1
        total += forecasts[:, best]
    return counts / rounds


def _inverse_mae_weights(forecasts: np.ndarray, target: np.ndarray) -> np.ndarray:
    inverse = 1.0 / np.maximum(np.abs(forecasts - target[:, None]).mean(axis=0), 1e-9)
    return inverse / inverse.sum()


@dataclass
class MeanOfModels:
    """Equal weight mean of several versions of one model: different random seeds (seed bagging) or the
    parameters of the best tuning trials. Each version is given as a zero argument factory."""

    versions: list[Callable[[], object]]
    fitted_: list[object] = field(default_factory=list, init=False)
    fallback_mask_: np.ndarray | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if len(self.versions) < 2:
            raise ValueError("a mean needs at least two versions")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> MeanOfModels:
        self.fitted_ = [make().fit(X, y) for make in self.versions]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("fit must be called before predict")
        forecasts = np.column_stack([np.asarray(m.predict(X), dtype=float) for m in self.fitted_])
        masks = [getattr(m, "fallback_mask_", None) for m in self.fitted_]
        self.fallback_mask_ = np.logical_or.reduce([np.zeros(len(X), dtype=bool)]
                                                   + [np.asarray(k, dtype=bool) for k in masks if k is not None])
        return forecasts.mean(axis=1)


@dataclass
class ModelCombination:
    """Combines the GWh forecasts of several models, each given as a zero argument factory."""

    members: Mapping[str, Callable[[], object]]
    method: str = "stacking"
    inner_splits: int = 3
    cache: dict | None = None  # shared between combinations of the same members to fit them only once
    weights_: pd.Series | pd.DataFrame | None = field(default=None, init=False)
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
        rows, forecasts = [], []
        for fit_idx, pred_idx in TimeSeriesSplit(n_splits=self.inner_splits).split(X):
            models = {name: make().fit(X.iloc[fit_idx], y.iloc[fit_idx]) for name, make in self.members.items()}
            forecasts.append(self._member_forecasts(models, X.iloc[pred_idx])[0])
            rows.append(pred_idx)
        return np.concatenate(rows), np.vstack(forecasts)

    def _shared(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """Out of sample forecasts and fully fitted members for this training set, computed once per cache."""
        cache = self.cache if self.cache is not None else {}
        key = (X.index[0], X.index[-1], len(X), tuple(self.members), self.inner_splits)
        if key not in cache:
            cache[key] = {"oos": self._out_of_sample(X, y),
                          "fitted": {name: make().fit(X, y) for name, make in self.members.items()}}
        return cache[key]

    def _learn_weights(self, X: pd.DataFrame, y: pd.Series, rows: np.ndarray, forecasts: np.ndarray):
        names, target = list(self.members), y.iloc[rows].to_numpy()
        if self.method == "average":
            return pd.Series(1.0 / len(names), index=names, name="weight")
        if self.method == "special day stacking":
            shared = _stacking_weights(forecasts, target)
            special = special_days(X.iloc[rows])
            if min(special.sum(), (~special).sum()) < MIN_SPECIAL_ROWS:  # too few days: plain stacking
                return pd.DataFrame({kind: shared for kind in DAY_KINDS}, index=names)
            return pd.DataFrame({kind: _stacking_weights(forecasts[mask], target[mask])
                                 for kind, mask in zip(DAY_KINDS, (~special, special))}, index=names)
        learn = {"weighted average": _inverse_mae_weights, "stacking": _stacking_weights,
                 "greedy selection": _greedy_weights}[self.method]
        return pd.Series(learn(forecasts, target), index=names, name="weight")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ModelCombination:
        if not X.index.is_monotonic_increasing:
            raise ValueError("training rows must be in time order")
        shared = self._shared(X, y)
        self.weights_ = self._learn_weights(X, y, *shared["oos"])
        self.fitted_ = shared["fitted"]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("fit must be called before predict")
        forecasts, self.fallback_mask_ = self._member_forecasts(self.fitted_, X)
        if isinstance(self.weights_, pd.DataFrame):
            special = special_days(X)
            weights = np.where(special[:, None], self.weights_["special"].to_numpy(),
                               self.weights_["ordinary"].to_numpy())
            return (forecasts * weights).sum(axis=1)
        return forecasts @ self.weights_.to_numpy()


@dataclass
class FrozenCombination:
    """A fitted combination with only what predict needs, so it can be saved and loaded without the factories."""
    fitted: dict
    weights: pd.Series | pd.DataFrame
    fallback_mask_: np.ndarray | None = field(default=None, init=False)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        columns, fallback = [], np.zeros(len(X), dtype=bool)
        for name, model in self.fitted.items():
            columns.append(np.asarray(model.predict(X), dtype=float))
            mask = getattr(model, "fallback_mask_", None)
            if mask is not None:
                fallback |= np.asarray(mask, dtype=bool)
        self.fallback_mask_ = fallback
        forecasts = np.column_stack(columns)
        if isinstance(self.weights, pd.DataFrame):
            special = special_days(X)
            weights = np.where(special[:, None], self.weights["special"].to_numpy(), self.weights["ordinary"].to_numpy())
            return (forecasts * weights).sum(axis=1)
        return forecasts @ self.weights.reindex(list(self.fitted)).to_numpy()


def freeze(combination: ModelCombination) -> FrozenCombination:
    """The fitted combination without its member factories and without members whose weight is exactly zero.

    A member with no weight does not change any forecast, so dropping it keeps the predictions identical.
    """
    if not combination.fitted_:
        raise RuntimeError("fit must be called before freeze")
    return drop_unused(FrozenCombination(dict(combination.fitted_), combination.weights_.copy()))


def drop_unused(frozen: FrozenCombination) -> FrozenCombination:
    weights = frozen.weights
    used = (weights != 0).any(axis=1) if isinstance(weights, pd.DataFrame) else (weights != 0)
    names = [name for name in frozen.fitted if used[name]]
    return FrozenCombination({name: frozen.fitted[name] for name in names}, weights.loc[names].copy())
