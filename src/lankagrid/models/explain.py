"""Model agnostic explanations of the final model, in GWh.

Both methods only call model.predict, so they explain any final model the same way, a single model or a
combination of models.

* Global: grouped permutation importance. The columns of one feature group are shuffled together across days
  and the rise in mean absolute error is measured. Related features (for example the lags of the recent
  level) are permuted as one group, so their shared information is not split between them.
* Local: the drivers of one forecast. Each group of the explained day is replaced by its values on reference
  days, and the average change of the forecast is that group's contribution. A positive value means the
  group raised the forecast above what an ordinary day would give.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

GROUPS: dict[str, list[str]] = {
    "Recent level (last 2 to 28 days)": ["lag_2", "lag_2_rel", "lag_14_rel", "lag_21_rel", "lag_28_rel",
                                         "roll_mean_7_rel"],
    "Same weekday in recent weeks": ["lag_7", "lag_7_rel", "same_weekday_mean_rel", "same_weekday_median_rel"],
    "Same day last year": ["lag_364", "lag_364_rel"],
    "Day of the week": ["day_of_week"],
    "Season of the year": ["doy_sin", "doy_cos", "doy_sin2", "doy_cos2"],
    "Holidays and New Year": ["holiday_type", "days_from_new_year", "is_day_before_holiday",
                              "is_day_after_holiday"],
    "Election day": ["is_election_day"],
    "Unusual days in the lags": ["lag_2_unusual", "same_weekday_unusual_count"],
}


def groups_for(features: list[str], groups: Mapping[str, list[str]] = GROUPS) -> dict[str, list[str]]:
    """The groups restricted to the model's features. Every feature must belong to exactly one group."""
    out = {name: [f for f in cols if f in features] for name, cols in groups.items()}
    out = {name: cols for name, cols in out.items() if cols}
    grouped = [f for cols in out.values() for f in cols]
    missing = sorted(set(features) - set(grouped))
    if missing or len(grouped) != len(set(grouped)):
        raise ValueError(f"features without exactly one group: {missing or 'duplicates'}")
    return out


def _mae(model, X: pd.DataFrame, y: pd.Series) -> float:
    return float(np.mean(np.abs(np.asarray(model.predict(X), dtype=float) - y.to_numpy())))


def permutation_importance(model, X: pd.DataFrame, y: pd.Series, groups: Mapping[str, list[str]],
                           repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """Rise in MAE (GWh) when each group is shuffled, with its spread over the repeats, largest first."""
    rng = np.random.default_rng(seed)
    base = _mae(model, X, y)
    rows = []
    for name, cols in groups.items():
        rises = []
        for _ in range(repeats):
            shuffled = X.copy()
            order = rng.permutation(len(X))
            shuffled[cols] = X[cols].iloc[order].to_numpy()
            rises.append(_mae(model, shuffled, y) - base)
        rows.append({"group": name, "mae_rise_gwh": np.mean(rises), "std_gwh": np.std(rises, ddof=1)})
    out = pd.DataFrame(rows).set_index("group").sort_values("mae_rise_gwh", ascending=False)
    out.attrs["base_mae_gwh"] = base
    return out


def drivers(model, row: pd.DataFrame, reference: pd.DataFrame, groups: Mapping[str, list[str]]) -> pd.Series:
    """Contribution of each group to the forecast of one day (GWh), against the reference days."""
    if len(row) != 1:
        raise ValueError("row must hold exactly one day")
    forecast = float(np.asarray(model.predict(row), dtype=float)[0])
    out = {}
    for name, cols in groups.items():
        swapped = pd.concat([row] * len(reference))
        swapped[cols] = reference[cols].to_numpy()
        out[name] = forecast - float(np.mean(np.asarray(model.predict(swapped), dtype=float)))
    series = pd.Series(out, name="contribution_gwh")
    return series.reindex(series.abs().sort_values(ascending=False).index)


def describe(contributions: pd.Series, top: int = 3) -> list[str]:
    """Plain language sentences for the largest contributions."""
    lines = []
    for name, value in contributions.head(top).items():
        direction = "raised" if value > 0 else "lowered"
        lines.append(f"{name} {direction} the forecast by {abs(value):.2f} GWh.")
    return lines
