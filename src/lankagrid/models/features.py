"""Feature engineering for the day ahead model.

The forecast for day t is made during day t-1. PUCSL publishes a day only after it ends, so the newest
complete day is t-2 (FeatureConfig.min_lag). Every history feature therefore uses days up to t-min_lag,
and calendar features use only what is known in advance.

History comes from a past only cleaned series (causal_history). It is rebuilt here instead of reusing
generation_filled_mwh, because that column masks days with the centred 31 day anomaly rule, which looks
at later days. Every function returns new objects and leaves its inputs unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lankagrid.data import build, calendar_lk, quality
from lankagrid.models.config import FeatureConfig

# PUCSL publishes a day only after it ends (measured in notebook 04, section 1.2). The leakage test always
# uses this real delay, whatever min_lag a configuration asks for.
PUBLICATION_LAG = 2

# Day level flags that can be decided from the day itself or earlier days.
# flag_supply_disruption and flag_demand_disruption come from curated event lists, but a blackout or a curfew
# is visible on the day it happens. flag_implausible_value uses each plant's 90th percentile over all years
# plus a curated list of values shown to be wrong. Notebook 04 shows that a percentile from pre test years only
# gives exactly the same 321 rule flags, and that a past only percentile wrongly rejects 7 values of a new wind
# farm, so the rule is kept as it is.
PAST_FLAGS = ["flag_no_data", "flag_supply_disruption", "flag_demand_disruption", "flag_implausible_value"]
EVENT_EXEMPT = ["is_load_shedding", "is_covid_lockdown", "is_fuel_crisis_restriction"]
CONTEXT = ["is_load_shedding", "is_covid_lockdown", "is_fuel_crisis_restriction"]
HOLIDAY_TYPES = ["none", "avurudu_new_year", "avurudu_eve", "vesak", "day_after_vesak", "christmas",
                 "poya", "national_day", "other_public", "special"]
# Independence Day and May Day close most workplaces (about -16 and -19 percent in notebook 04), while
# the other public holidays are observed by part of the population (-9 to +4 percent).
NATIONAL_DAYS = ("Independence Day", "International Workers' Day")
MONSOONS = ["northeast_monsoon", "first_intermonsoon", "southwest_monsoon", "second_intermonsoon"]


@dataclass(frozen=True)
class FeatureSet:
    features: pd.DataFrame   # one row per date, model inputs only
    target: pd.Series        # GWh on trusted days, empty elsewhere
    history: pd.DataFrame    # the past only history the features were built from
    spec: pd.DataFrame       # one row per feature: group, data used, description


def load_elections(path: Path) -> pd.DatetimeIndex:
    """National polling days. The list must be extended when a new election is announced, otherwise
    is_election_day is silently 0 on that day."""
    table = pd.read_csv(path, parse_dates=["date"])
    if table["date"].duplicated().any():
        raise ValueError("duplicate election dates")
    return pd.DatetimeIndex(table["date"]).sort_values()


def trailing_anomalies(series: pd.Series, exempt: pd.Series, window: int, band: float) -> pd.Series:
    """True where a value is outside +/- band of the median of the previous `window` days.

    Unlike quality.flag_anomalies, the median ends the day before, so the flag uses no later day. As there,
    exempt days are spared only for drops.
    """
    median = series.shift(1).rolling(window, min_periods=window // 3).median()
    ratio = series / median
    outside = (ratio > 1 + band) | ((ratio < 1 - band) & ~exempt)
    return (outside & median.notna() & series.notna()).rename("is_trailing_anomaly")


def causal_history(df: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Daily core total in GWh, cleaned and filled using only each day and earlier days."""
    raw = df["core_raw_mwh"] / 1000
    known_bad = df[PAST_FLAGS].any(axis=1) | (df["firm_plants_missing_past"] > 0)
    exempt = df[build.EXEMPT_CALENDAR + EVENT_EXEMPT].any(axis=1)
    candidate = raw.where(~known_bad)
    anomaly = trailing_anomalies(candidate, exempt, cfg.anomaly_window, cfg.anomaly_band)
    filled, was_filled = quality.past_only_fill(candidate.where(~anomaly), cfg.max_fill_gap)
    return pd.DataFrame({"history_gwh": filled, "is_filled": was_filled,
                         "is_excluded_bad": known_bad, "is_trailing_anomaly": anomaly})


def history_features(history: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Lags, same weekday summaries, rolling statistics and their ratio to the recent level."""
    h = history["history_gwh"]
    newest = h.shift(cfg.min_lag)
    out = {f"lag_{lag}": h.shift(lag) for lag in cfg.lags}
    same_wd = pd.concat([h.shift(7 * k) for k in range(1, cfg.same_weekday_weeks + 1)], axis=1)
    out["same_weekday_mean"] = same_wd.mean(axis=1)
    out["same_weekday_median"] = same_wd.median(axis=1)
    for w in cfg.rolling_windows:
        out[f"roll_mean_{w}"] = newest.rolling(w, min_periods=int(np.ceil(0.7 * w))).mean()
    out["roll_median_28"] = newest.rolling(28, min_periods=20).median()
    out["roll_std_28"] = newest.rolling(28, min_periods=20).std()
    level = out["roll_mean_28"]
    for name in [f"lag_{lag}" for lag in cfg.lags if lag < 364] + ["same_weekday_mean", "same_weekday_median",
                                                                    "roll_mean_7"]:
        out[f"{name}_rel"] = out[name] / level
    if 364 in cfg.lags:
        # A year ago is compared with the level a year ago (28 days ending at t-364), not with today's level,
        # so the ratio describes that day's shape rather than a year of growth.
        out["lag_364_rel"] = out["lag_364"] / h.shift(364).rolling(28, min_periods=20).mean()
    out["filled_share_28"] = history["is_filled"].astype(float).shift(cfg.min_lag).rolling(28, min_periods=1).mean()
    return pd.DataFrame(out, index=h.index)


def holiday_type(df: pd.DataFrame) -> pd.Series:
    """One label per day. A day with several holidays takes the first match in HOLIDAY_TYPES order."""
    name = df["holiday_name"].fillna("")
    parts = name.str.split("; ")
    has = lambda test: parts.map(lambda ps: any(test(p) for p in ps))  # noqa: E731
    conditions = [
        has(lambda p: p.startswith("Sinhala and Tamil New Year")),
        has(lambda p: p.startswith("Day Before Sinhala and Tamil New Year")),
        has(lambda p: p.startswith("Vesak Full Moon Poya Day")),
        has(lambda p: p.startswith("Day Following Vesak")),
        has(lambda p: p.startswith("Christmas")),
        df["is_poya"].astype(bool),
        has(lambda p: p.startswith(NATIONAL_DAYS)),
        df["is_public_holiday"].astype(bool) & ~df["is_special_holiday"].astype(bool),
        df["is_special_holiday"].astype(bool),
    ]
    labels = np.select(conditions, HOLIDAY_TYPES[1:], default="none")
    return pd.Series(pd.Categorical(labels, categories=HOLIDAY_TYPES), index=df.index, name="holiday_type")


def days_from_new_year(index: pd.DatetimeIndex, cfg: FeatureConfig) -> pd.Series:
    """Days from the nearest Sinhala and Tamil New Year day, empty outside the Avurudu window."""
    # Neighbouring years only help near 1 January, so they may be missing without harm (strict=False).
    table = calendar_lk.holiday_table(index.min() - pd.Timedelta(days=366), index.max() + pd.Timedelta(days=366),
                                      strict=False)
    new_year = table.loc[table["holiday_name"].str.split("; ").map(
        lambda ps: any(p.startswith("Sinhala and Tamil New Year") for p in ps)), "date"]
    new_year = pd.DatetimeIndex(new_year.drop_duplicates()).sort_values()
    position = new_year.searchsorted(index)
    offsets = []
    for day, pos in zip(index, position):
        near = [(day - new_year[i]).days for i in (pos - 1, pos) if 0 <= i < len(new_year)]
        offsets.append(min(near, key=abs) if near else np.nan)
    out = pd.Series(offsets, index=index, dtype=float, name="days_from_new_year")
    inside = (out >= -cfg.avurudu_days_before) & (out <= cfg.avurudu_days_after)
    return out.where(inside)


def calendar_features(df: pd.DataFrame, elections: pd.DatetimeIndex, cfg: FeatureConfig) -> pd.DataFrame:
    """Everything known in advance for the forecast day, plus whether its same weekday lags were unusual."""
    idx = df.index
    # Position in the year as a fraction of that year's length, so 29 February in a leap year and
    # 31 December to 1 January move smoothly.
    year_pos = (idx.dayofyear.to_numpy() - 1) / np.where(idx.is_leap_year, 366, 365)
    htype = holiday_type(df)
    from_ny = days_from_new_year(idx, cfg)
    election = pd.Series(idx.isin(elections), index=idx)
    out = pd.DataFrame({
        "day_of_week": idx.dayofweek, "month": idx.month,
        "holiday_type": htype, "days_from_new_year": from_ny,
        "is_election_day": election,
        "is_bridge_day": df["is_bridge_day"], "is_day_before_holiday": df["is_day_before_holiday"],
        "is_day_after_holiday": df["is_day_after_holiday"], "is_year_end_period": df["is_year_end_period"],
        "monsoon_season": pd.Categorical(df["monsoon_season"], categories=MONSOONS),
    }, index=idx)
    for k in range(1, cfg.yearly_harmonics + 1):
        suffix = "" if k == 1 else str(k)
        out.insert(2 * k, f"doy_sin{suffix}", np.sin(2 * np.pi * k * year_pos))
        out.insert(2 * k + 1, f"doy_cos{suffix}", np.cos(2 * np.pi * k * year_pos))
    unusual = (htype != "none") | from_ny.notna() | election | df["is_year_end_period"].astype(bool)
    out["lag_2_unusual"] = unusual.shift(cfg.min_lag, fill_value=False)
    out["lag_7_unusual"] = unusual.shift(7, fill_value=False)
    weeks = [unusual.shift(7 * k, fill_value=False) for k in range(1, cfg.same_weekday_weeks + 1)]
    out["same_weekday_unusual_count"] = pd.concat(weeks, axis=1).sum(axis=1)
    # Avurudu moves between 13 and 14 April and Poya days move every year, so a year back is often unusual
    out["lag_364_unusual"] = unusual.shift(364, fill_value=False)
    bools = out.columns[out.dtypes == bool]
    return out.astype({c: "int64" for c in bools})


def context_features(df: pd.DataFrame) -> pd.DataFrame:
    return df[CONTEXT].astype("int64")


def feature_spec(features: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Group, newest data used and meaning of every feature."""
    def describe(name: str) -> tuple[str, str, str]:
        if name in ("lag_2_unusual", "lag_7_unusual", "lag_364_unusual", "same_weekday_unusual_count"):
            return "calendar", "calendar", "Whether the lagged days were holidays, Avurudu, elections or year end"
        if name.startswith("lag_") and name.split("_")[1].isdigit():
            lag = int(name.split("_")[1])
            ratio = " divided by roll_mean_28" if name.endswith("_rel") else ""
            if name == "lag_364_rel":
                ratio = " divided by the 28 day mean ending that day"
            return "history", f"t-{lag}", f"Core generation {lag} days before{ratio}"
        if name.startswith("same_weekday_m"):
            ratio = " divided by roll_mean_28" if name.endswith("_rel") else ""
            stat = "mean" if "mean" in name else "median"
            return "history", "t-7", f"{stat.title()} of the same weekday over the last {cfg.same_weekday_weeks} weeks{ratio}"
        if name.startswith("roll_"):
            stat, w = name.split("_")[1], name.split("_")[2]
            ratio = " divided by roll_mean_28" if name.endswith("_rel") else ""
            return "history", f"t-{cfg.min_lag}", f"Rolling {w} day {stat} ending at t-{cfg.min_lag}{ratio}"
        if name == "filled_share_28":
            return "history", f"t-{cfg.min_lag}", "Share of filled days in the 28 days of history"
        if name in CONTEXT:
            return "context", "announcement", "Event in force on the forecast day (training context, none in the test year)"
        text = {"day_of_week": "0 Monday to 6 Sunday", "month": "Month 1 to 12",
                "doy_sin": "Position in the year (sine)", "doy_cos": "Position in the year (cosine)",
                **{f"doy_{f}{k}": f"Yearly cycle, harmonic {k} ({'sine' if f == 'sin' else 'cosine'})"
                   for k in range(2, cfg.yearly_harmonics + 1) for f in ("sin", "cos")},
                "holiday_type": "Kind of holiday, see HOLIDAY_TYPES",
                "days_from_new_year": f"Days from Avurudu New Year day, empty outside -{cfg.avurudu_days_before} to +{cfg.avurudu_days_after}",
                "is_election_day": "National election polling day",
                "monsoon_season": "Monsoon season of the month"}.get(name, name.replace("_", " ").capitalize())
        return "calendar", "calendar", text

    rows = [(n, *describe(n), str(features[n].dtype)) for n in features.columns]
    return pd.DataFrame(rows, columns=["feature", "group", "newest data used", "description", "dtype"])


def build_features(df: pd.DataFrame, elections: pd.DatetimeIndex, cfg: FeatureConfig) -> FeatureSet:
    """All model inputs for every date in df. Rows with an empty target are kept for history only.

    Lags are row shifts, so df must hold every calendar day once, in order (leap days included).
    """
    expected = pd.date_range(df.index.min(), df.index.max(), freq="D")
    if not df.index.equals(expected):
        raise ValueError("df must have one row for every calendar day, in order, for lags to be correct")
    history = causal_history(df, cfg)
    features = pd.concat([history_features(history, cfg), calendar_features(df, elections, cfg),
                          context_features(df)], axis=1)
    target = (df["generation_mwh"] / 1000).rename("generation_gwh")
    return FeatureSet(features=features, target=target, history=history, spec=feature_spec(features, cfg))


def lookahead_violations(df: pd.DataFrame, elections: pd.DatetimeIndex, cfg: FeatureConfig,
                         dates: pd.DatetimeIndex, available_lag: int = PUBLICATION_LAG,
                         seed: int = 0) -> pd.DataFrame:
    """Perturbation test: corrupt every measured value and data flag newer than t-available_lag, then
    rebuild the features.

    Any feature of day t that changes depended on data that is not available when the forecast is made.
    Measured values are scaled by random factors and every flag the history reads is randomly set, so both
    the values and the cleaning decisions of those days change. Calendar and announced event columns are
    left alone because they are known in advance.
    Returns one row per changed feature and date (empty when there is no look ahead).
    """
    rng = np.random.default_rng(seed)
    base = build_features(df, elections, cfg).features
    measured = ["core_raw_mwh", "generation_mwh", "generation_filled_mwh"]
    found = []
    for t in dates:
        newer = df.index > t - pd.Timedelta(days=available_lag)
        n = int(newer.sum())
        corrupt = df.copy()
        corrupt.loc[newer, measured] = corrupt.loc[newer, measured].mul(rng.uniform(0.2, 3.0, n), axis=0)
        for flag in PAST_FLAGS:
            corrupt.loc[newer, flag] = rng.random(n) < 0.3
        corrupt.loc[newer, "firm_plants_missing_past"] = rng.integers(0, 2, n)
        row = build_features(corrupt, elections, cfg).features.loc[t]
        changed = [c for c in base.columns if not _same(base.at[t, c], row[c])]
        found += [{"date": t, "feature": c} for c in changed]
    return pd.DataFrame(found, columns=["date", "feature"])


def _same(a: object, b: object) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        return bool(np.isclose(a, b, rtol=1e-12, atol=1e-12))
    return a == b


def level_features(spec: pd.DataFrame) -> list[str]:
    """History features measured in GWh (lags, rolling statistics), as opposed to ratios to the recent level."""
    history = spec[spec["group"] == "history"]["feature"]
    return [f for f in history if not f.endswith("_rel") and f != "filled_share_28"]


def scale_free_features(spec: pd.DataFrame) -> list[str]:
    """Inputs for models of the ratio target: everything except the history features measured in GWh.

    The ratio target removes the level, so inputs in GWh would let a model learn a level dependence that
    does not carry over to a test year above every training year (notebook 04, section 5).
    """
    level = set(level_features(spec))
    return [f for f in spec["feature"] if f not in level]
