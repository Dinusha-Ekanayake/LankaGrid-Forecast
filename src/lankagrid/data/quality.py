"""Data quality rules for the PUCSL daily generation data.

Each function returns a new object and never edits its input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Energy types reported by PUCSL grouped into the columns we keep.
SOURCE_GROUPS = {
    "Coal": "coal",
    "Major Hydro": "major_hydro",
    "Oil (CEB)": "oil",
    "Oil (IPP)": "oil",
    "Wind": "wind",
    "Solar": "solar",
    "Mini Hydro (Telemetered)": "mini_hydro",
    "Mini Hydro (Estimated)": "mini_hydro_est",
    "Biomass and Waste Heat": "biomass",
    "Solar (Estimated)": "solar_est",
    "Rooftop Solar (Est.)": "solar_est",
    "BESS": "battery",
}
# Metered sources reported continuously since 2014-04-21. The target is built from these only,
# so that sources added later (2021, 2025) do not create artificial jumps.
CORE_GROUPS = ["coal", "major_hydro", "oil", "wind", "solar"]
ESTIMATED_GROUPS = ["mini_hydro_est", "solar_est"]
FIRM_TYPES = ["Coal", "Major Hydro"]


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop rows repeated with the same date, plant and value."""
    key = ["date", "plant_id", "energy_mwh", "available_capacity_mwh"]
    out = df.drop_duplicates(subset=key, keep="first")
    conflicting = out.duplicated(["date", "plant_id"], keep=False).sum()
    if conflicting:
        raise ValueError(f"{conflicting} rows share date and plant but differ in value")
    return out.reset_index(drop=True), len(df) - len(out)


def capacity_is_reliable(df: pd.DataFrame, margin: float = 1.05) -> pd.Series:
    """Per row: True when the plant's listed capacity agrees with how it normally runs.

    The metadata holds today's capacity only, and some plants are listed lower than they really
    run. Capacity is trusted when the plant's 90th percentile output fits inside it.
    """
    positive = df["energy_mwh"].where(df["energy_mwh"] > 0)
    p90 = positive.groupby(df["plant_id"]).transform(lambda s: s.quantile(0.9))
    full_day = df["capacity_mw"].where(df["capacity_mw"] > 0) * 24
    return (p90 <= full_day * margin).fillna(False)


def flag_implausible(df: pd.DataFrame, history_factor: float = 5.0,
                     capacity_factor: float = 1.5) -> pd.Series:
    """True where a plant value cannot be real.

    A value is implausible when it is
      * negative (except batteries, which charge),
      * more than history_factor times the plant's normal level (90th percentile), or
      * more than capacity_factor times a full day at nameplate capacity, for plants whose
        capacity is reliable (see capacity_is_reliable).
    The 90th percentile is used because a long run of bad values can inflate higher percentiles.
    """
    positive = df["energy_mwh"].where(df["energy_mwh"] > 0)
    p90 = positive.groupby(df["plant_id"]).transform(lambda s: s.quantile(0.9))
    full_day = df["capacity_mw"].where(df["capacity_mw"] > 0) * 24
    negative = (df["energy_mwh"] < 0) & (df["energy_type"] != "BESS")
    above_history = df["energy_mwh"] > history_factor * p90
    above_capacity = capacity_is_reliable(df) & (df["energy_mwh"] > capacity_factor * full_day)
    return (negative | above_history | above_capacity).fillna(False)


def flag_missing_firm_reports(df: pd.DataFrame, window_days: int = 7, centred: bool = True) -> pd.Series:
    """Per day count of coal or major hydro plants with a blank value while active nearby.

    centred=True: a plant is active when it reported within window_days on either side. This is the
    quality label, which may look ahead. centred=False: active means it reported within the previous
    window_days, so the count for a day uses nothing after that day. Model history uses this one.
    A blank from an active plant means the report for that day is incomplete.
    """
    firm = df[df["energy_type"].isin(FIRM_TYPES)]
    wide = firm.pivot_table(index="date", columns="plant_id", values="energy_mwh", aggfunc="first",
                            dropna=False)
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))
    reported = wide.notna()
    span = 2 * window_days + 1 if centred else window_days + 1
    active = reported.astype(int).rolling(span, center=centred, min_periods=1).max().astype(bool)
    return (active & ~reported).sum(axis=1).rename("firm_plants_missing")


def daily_source_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Daily MWh per source group. Implausible values are left out of the sums.

    Raises if a row with a value has an energy type outside SOURCE_GROUPS, so that a new kind of plant in a
    future download is never dropped from the totals without notice.
    """
    unmapped = df.loc[df["energy_mwh"].notna() & ~df["energy_type"].isin(list(SOURCE_GROUPS)), "energy_type"]
    if not unmapped.empty:
        raise ValueError(f"energy types without a source group: {sorted(unmapped.unique())}")
    usable = df[~df["is_implausible"]].assign(group=df["energy_type"].map(SOURCE_GROUPS))
    wide = usable.pivot_table(index="date", columns="group", values="energy_mwh", aggfunc="sum",
                              fill_value=0.0)
    for col in sorted(set(SOURCE_GROUPS.values()) - set(wide.columns)):
        wide[col] = 0.0
    wide = wide[sorted(set(SOURCE_GROUPS.values()))].add_suffix("_mwh")
    wide.columns.name = None
    return wide


def flag_anomalies(series: pd.Series, exempt: pd.Series, window: int = 31,
                   band: float = 0.30) -> pd.Series:
    """True where a value is outside +/- band of its centred rolling median.

    The median is computed on the series as given (already cleaned days are NaN). Days in exempt
    (holidays, festivals, known demand events) may be low, so they are not flagged for a drop. They are
    still flagged when they are far above normal, because those events never raise generation.
    """
    median = series.rolling(window, center=True, min_periods=window // 3).median()
    ratio = series / median
    exempt = exempt.reindex(series.index, fill_value=False)
    return ((ratio > 1 + band) | ((ratio < 1 - band) & ~exempt)).fillna(False)


def past_only_fill(series: pd.Series, max_gap: int = 14,
                   lags: tuple[int, ...] = (7, 14)) -> tuple[pd.Series, pd.Series]:
    """Fill gaps for use as model history (lags), never as a training target.

    Only earlier days are used, so a filled value never contains information from the day it is
    later used to predict. A missing day takes the mean of the same weekday one and two weeks
    before (earlier filled values count, so a gap can be bridged step by step). Only the first
    max_gap days of a gap are filled, which can be decided on the day itself without knowing how
    long the gap will last.
    Returns the filled series and a boolean mask of the filled days.
    """
    values = series.to_numpy(dtype=float, copy=True)
    was_filled = np.zeros(len(values), dtype=bool)
    run = 0
    for i, value in enumerate(values):
        if not np.isnan(value):
            run = 0
            continue
        run += 1
        if run > max_gap:
            continue
        past = [values[i - lag] for lag in lags if i - lag >= 0 and not np.isnan(values[i - lag])]
        if past:
            values[i] = float(np.mean(past))
            was_filled[i] = True
    return (pd.Series(values, index=series.index, name=series.name),
            pd.Series(was_filled, index=series.index, name="is_filled"))


def bool_runs(mask: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """List (start, end, length) of consecutive True runs in a date indexed boolean series."""
    runs = []
    group = (mask != mask.shift()).cumsum()
    for _, block in mask[mask].groupby(group[mask]):
        runs.append((block.index[0], block.index[-1], len(block)))
    return runs


def safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return num / den.replace(0, np.nan)
