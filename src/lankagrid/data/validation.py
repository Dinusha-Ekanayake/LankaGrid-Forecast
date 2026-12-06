"""Checks the processed table must pass before it is saved for modelling.

Several checks recompute results independently of build.py (from the raw JSON or from first
principles), so a bug in the pipeline cannot confirm itself.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa

from lankagrid.data import build, quality, raw_loader

MAX_DAILY_MWH = 80_000  # well above the record day, far below any typing error
STATUSES = ["ok", *build.REASONS]

SCHEMA = pa.DataFrameSchema(
    {
        "generation_mwh": pa.Column(float, pa.Check.in_range(1, MAX_DAILY_MWH), nullable=True),
        "generation_filled_mwh": pa.Column(float, pa.Check.in_range(1, MAX_DAILY_MWH), nullable=True),
        "is_filled": pa.Column(bool),
        "status": pa.Column(str, pa.Check.isin(STATUSES)),
        **{f"flag_{r}": pa.Column(bool) for r in build.REASONS},
        "core_raw_mwh": pa.Column(float, pa.Check.ge(0)),
        "metered_total_mwh": pa.Column(float, pa.Check.ge(0)),
        "plants_reporting": pa.Column(int, pa.Check.ge(0)),
        "firm_plants_missing_past": pa.Column(int, pa.Check.ge(0)),
        "coal_units_running": pa.Column(int, pa.Check.in_range(0, 3)),
        "day_of_week": pa.Column(int, pa.Check.in_range(0, 6)),
        "month": pa.Column(int, pa.Check.in_range(1, 12)),
        "monsoon_season": pa.Column(str, pa.Check.isin(["northeast_monsoon", "first_intermonsoon",
                                                        "southwest_monsoon", "second_intermonsoon"])),
    },
    index=pa.Index("datetime64[ns]", unique=True, coerce=True),
    strict=False,
)


def schema_errors(df: pd.DataFrame) -> str:
    try:
        SCHEMA.validate(df, lazy=True)
        return ""
    except pa.errors.SchemaErrors as err:
        return str(err.failure_cases[["column", "check"]].drop_duplicates().head(5).to_dict("records"))


def fill_is_past_only(processed: pd.DataFrame, cfg: build.PreprocessConfig, n_days: int = 25) -> bool:
    """Change the target on random later days and confirm no earlier filled value moves."""
    rng = np.random.default_rng(7)
    target = processed["generation_mwh"]
    base, _ = quality.past_only_fill(target, cfg.max_fill_gap)
    for pos in rng.choice(np.arange(30, len(target)), size=n_days, replace=False):
        changed = target.copy()
        changed.iloc[pos:] = changed.iloc[pos:] * 3
        again, _ = quality.past_only_fill(changed, cfg.max_fill_gap)
        if not np.allclose(base.iloc[:pos], again.iloc[:pos], equal_nan=True):
            return False
    return True


def lag_leaks(processed: pd.DataFrame, cfg: build.PreprocessConfig, n_days: int = 300,
              max_lag: int = 14) -> int:
    """Target days whose own value reaches their lag 1 to max_lag history (the leak found in review).

    For random ok days t, only the target of day t is changed and the history is rebuilt. Any change
    in the history from t - max_lag to t - 1 means a lag feature for t would contain t itself.
    """
    rng = np.random.default_rng(11)
    target = processed["generation_mwh"]
    base, _ = quality.past_only_fill(target, cfg.max_fill_gap)
    ok_positions = np.flatnonzero(processed["status"].to_numpy() == "ok")
    leaks = 0
    for t in rng.choice(ok_positions[ok_positions >= max_lag], size=n_days, replace=False):
        changed = target.copy()
        changed.iloc[t] = changed.iloc[t] * 10
        again, _ = quality.past_only_fill(changed, cfg.max_fill_gap)
        window = slice(t - max_lag, t)
        leaks += int(not np.allclose(base.iloc[window], again.iloc[window], equal_nan=True))
    return leaks


def fill_rule_mismatches(processed: pd.DataFrame) -> int:
    """Filled days whose value is not the mean of the history 7 and 14 days earlier."""
    history = processed["generation_filled_mwh"].to_numpy()
    mismatches = 0
    for s in np.flatnonzero(processed["is_filled"].to_numpy()):
        past = [history[s - k] for k in (7, 14) if s - k >= 0 and not np.isnan(history[s - k])]
        mismatches += int(not past or not np.isclose(history[s], np.mean(past), atol=0.01))
    return mismatches


def independent_recompute(pucsl_dir: Path, saved: pd.DataFrame, n_days: int = 30) -> bool:
    """Core total of random ok days, summed straight from the raw JSON."""
    rng = np.random.default_rng(42)
    days = pd.DatetimeIndex(rng.choice(saved.index[saved["status"] == "ok"], size=n_days, replace=False))
    plants = raw_loader.load_plants(pucsl_dir)
    core_types = [t for t, g in quality.SOURCE_GROUPS.items() if g in quality.CORE_GROUPS]
    core_ids = plants.loc[plants["energy_type"].isin(core_types), "plant_id"]
    raw = raw_loader.load_daily_generation(pucsl_dir)
    sums = raw[raw["plant_id"].isin(core_ids) & raw["date"].isin(days)].groupby("date")["energy_mwh"].sum()
    return bool(np.allclose(sums.sort_index(), saved.loc[sums.sort_index().index, "generation_mwh"]))


def blackout_drops(saved: pd.DataFrame, grid_events: pd.DataFrame) -> list[float]:
    """Ratio of each single day blackout to the median of the same weekday 1 to 4 weeks before."""
    ratios = []
    for day in grid_events.loc[grid_events["event_type"] == "blackout", "start_date"]:
        if day in saved.index:
            before = [saved["core_raw_mwh"].get(day - pd.Timedelta(weeks=k)) for k in (1, 2, 3, 4)]
            ratios.append(saved.at[day, "core_raw_mwh"] / np.nanmedian(before))
    return ratios


def full_calendar_years(saved: pd.DataFrame) -> pd.DataFrame:
    """Select complete calendar years for annual holiday-count checks."""
    calendar = saved.loc["2015":]
    complete_years = [year for year, group in calendar.groupby(calendar.index.year)
                      if group.index.min() == pd.Timestamp(year, 1, 1)
                      and group.index.max() == pd.Timestamp(year, 12, 31)
                      and len(group) == len(pd.date_range(f"{year}-01-01", f"{year}-12-31"))]
    return calendar[calendar.index.year.isin(complete_years)]


def run_checks(saved: pd.DataFrame, processed: pd.DataFrame, dictionary: pd.DataFrame,
               matched: pd.DataFrame, grid_events: pd.DataFrame, cfg: build.PreprocessConfig,
               pucsl_dir: Path) -> pd.DataFrame:
    ok = saved["status"] == "ok"
    core_cols = [f"{g}_mwh" for g in quality.CORE_GROUPS]
    flag_cols = [f"flag_{r}" for r in build.REASONS]
    first_flag = saved[flag_cols].idxmax(axis=1).str.removeprefix("flag_").where(saved[flag_cols].any(axis=1), "ok")
    by_year = full_calendar_years(saved).groupby("year")
    drops = blackout_drops(saved, grid_events)
    errors = schema_errors(saved)
    checks = [
        ("schema (types, ranges, allowed values)", errors == "", errors or "all columns valid"),
        ("dates unique and continuous", saved.index.is_unique and saved.index.equals(
            pd.date_range(saved.index.min(), saved.index.max())), f"{len(saved)} days"),
        ("saved file equals the table in memory", saved.shape == processed.shape and np.allclose(
            saved["generation_mwh"].fillna(-1), processed["generation_mwh"].fillna(-1)), "shape and target"),
        ("target empty exactly when status is not ok", (saved["generation_mwh"].notna() == ok).all(),
         f"{int(ok.sum())} target days"),
        ("status equals the first flag that applies", (first_flag == saved["status"]).all(), "recomputed"),
        ("core total equals the sum of core groups",
         np.allclose(saved["core_raw_mwh"], saved[core_cols].sum(axis=1), atol=0.01), ", ".join(core_cols)),
        ("filled values only where the target is empty", saved.loc[saved["is_filled"], "generation_mwh"].isna().all(),
         f"{int(saved['is_filled'].sum())} filled days"),
        ("filled history equals the target on ok days",
         np.allclose(saved.loc[ok, "generation_filled_mwh"], saved.loc[ok, "generation_mwh"]), ""),
        ("filled history uses past days only", fill_is_past_only(saved, cfg), "25 random cut points"),
        ("filled values follow the past only rule", (n_rule := fill_rule_mismatches(saved)) == 0,
         f"{n_rule} mismatches"),
        ("no target day reaches its own lag 1 to 14 history", (n_leak := lag_leaks(saved, cfg)) == 0,
         f"{n_leak} leaks in 300 random ok days"),
        ("every supply disruption day masked", (saved.loc[saved["is_supply_disruption"], "status"]
                                                 == "supply_disruption").all(), ""),
        ("every one off demand event day masked", saved.loc[saved["is_demand_disruption"], "generation_mwh"].isna().all(),
         f"{int(saved['is_demand_disruption'].sum())} days"),
        ("every listed event falls in the date range", (matched["days_in_data"] > 0).all(),
         f"{len(matched)} events"),
        ("22 to 32 public holidays per full year", by_year["is_public_holiday"].sum().between(22, 32).all(), ""),
        ("12 or 13 Poya days per full year", by_year["is_poya"].sum().isin([12, 13]).all(), ""),
        ("Avurudu period present every year", by_year["is_avurudu_period"].sum().ge(6).all(), ""),
        ("data dictionary covers every column with a use label",
         set(dictionary["column"]) == set(saved.reset_index().columns) and dictionary["use"].notna().all(), ""),
        ("30 random days match a recomputation from raw JSON", independent_recompute(pucsl_dir, saved), ""),
        ("every single day blackout is at least 15% below normal", all(r < 0.85 for r in drops),
         ", ".join(f"{r - 1:+.0%}" for r in drops)),
    ]
    return pd.DataFrame(checks, columns=["check", "passed", "detail"]).assign(
        result=lambda d: d["passed"].map({True: "PASS", False: "FAIL"})).drop(columns="passed")
