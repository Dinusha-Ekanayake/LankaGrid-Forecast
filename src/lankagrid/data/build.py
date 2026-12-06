"""Preprocessing pipeline: raw PUCSL plant rows to one clean daily table.

Notebook 02 runs these stages one by one and shows each result. scripts/build_dataset.py runs
the same stages through build_dataset(), so the dataset can be rebuilt without Jupyter.
Every function returns new objects and leaves its inputs unchanged.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from lankagrid.data import calendar_lk, events, quality

# Quality reasons in order of precedence: the first that applies becomes the day's status.
REASONS = ["supply_disruption", "demand_disruption", "no_data", "implausible_value", "incomplete_report", "unexplained_anomaly"]
# Days exempt from the anomaly rule because they are really low. The days before and after a holiday
# and bridge days are not exempt: notebook 03 measured them at only 0 to 3 percent below normal.
EXEMPT_CALENDAR = ["is_public_holiday", "is_avurudu_period", "is_vesak_period", "is_year_end_period"]


@dataclass(frozen=True)
class PreprocessConfig:
    """Every threshold the pipeline uses. Defaults come from the findings in notebook 01."""
    start_date: pd.Timestamp = pd.Timestamp("2014-04-21")  # first day coal and wind are reported
    last_day_min_share: float = 0.8      # a day counts as published when 80% of the usual plants report
    implausible_history_factor: float = 5.0
    implausible_capacity_factor: float = 1.5
    firm_window_days: int = 7            # a firm plant is active if it reported within this many days
    anomaly_window: int = 31
    anomaly_band: float = 0.30
    max_fill_gap: int = 14

    def __post_init__(self) -> None:
        object.__setattr__(self, "start_date", pd.Timestamp(self.start_date))
        if not 0 < self.anomaly_band < 1 or not 0 < self.last_day_min_share <= 1:
            raise ValueError("anomaly_band and last_day_min_share must be fractions")
        if self.anomaly_window < 3 or self.anomaly_window % 2 == 0:
            raise ValueError("anomaly_window must be an odd number of days, at least 3")
        if min(self.implausible_history_factor, self.implausible_capacity_factor) <= 1:
            raise ValueError("implausible factors must be above 1")
        if self.max_fill_gap < 0 or self.firm_window_days < 1:
            raise ValueError("max_fill_gap must be >= 0 and firm_window_days >= 1")

    @classmethod
    def from_json(cls, path: Path) -> "PreprocessConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(values) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**values)

    def as_dict(self) -> dict:
        out = dataclasses.asdict(self)
        out["start_date"] = str(self.start_date.date())
        return out


@dataclass(frozen=True)
class BuildResult:
    processed: pd.DataFrame
    removed_values: pd.DataFrame
    funnel: pd.DataFrame
    events_matched: pd.DataFrame
    end_date: pd.Timestamp
    duplicates_removed: int
    log: list = field(default_factory=list)


def screen_plant_values(raw: pd.DataFrame, cfg: PreprocessConfig,
                        exclusions: pd.DataFrame | None = None) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicates and add the is_implausible column.

    A value is implausible if the statistical rule flags it or if it is listed in the curated exclusions
    (data/external/pucsl_value_exclusions.csv). Every listed exclusion must match exactly one value.
    """
    deduped, n_dupes = quality.drop_exact_duplicates(raw)
    flags = quality.flag_implausible(deduped, cfg.implausible_history_factor, cfg.implausible_capacity_factor)
    if exclusions is not None and not exclusions.empty:
        keys = pd.MultiIndex.from_frame(deduped[["date", "plant_id"]])
        listed = pd.MultiIndex.from_frame(exclusions[["date", "plant_id"]])
        unmatched = listed.difference(keys)
        if len(unmatched):
            raise ValueError(f"exclusions that match no plant value: {list(unmatched)}")
        flags = flags | keys.isin(listed)
    return deduped.assign(is_implausible=flags), n_dupes


def select_dates(df: pd.DataFrame, cfg: PreprocessConfig) -> pd.DatetimeIndex:
    """From cfg.start_date to the last day PUCSL had fully published."""
    reporting = df.groupby("date")["energy_mwh"].apply(lambda s: s.notna().sum())
    usual = reporting.rolling(30, min_periods=1).median().shift(1)
    published = reporting >= cfg.last_day_min_share * usual
    return pd.date_range(cfg.start_date, published[published].index.max(), freq="D")


def daily_totals(df: pd.DataFrame, dates: pd.DatetimeIndex, cfg: PreprocessConfig) -> pd.DataFrame:
    """Daily source totals, the three combined totals and the reporting counts."""
    df = df[df["date"].isin(dates)]
    groups = quality.daily_source_totals(df).reindex(dates, fill_value=0.0)
    core = groups[[f"{g}_mwh" for g in quality.CORE_GROUPS]].sum(axis=1)
    core_types = [t for t, g in quality.SOURCE_GROUPS.items() if g in quality.CORE_GROUPS]
    bad_core = df[df["is_implausible"] & df["energy_type"].isin(core_types)].groupby("date").size()
    coal = df[df["energy_type"] == "Coal"].pivot_table(index="date", columns="plant_id", values="energy_mwh")
    reporting = df.groupby("date")["energy_mwh"].apply(lambda s: s.notna().sum())
    missing = quality.flag_missing_firm_reports(df, cfg.firm_window_days)
    missing_past = quality.flag_missing_firm_reports(df, cfg.firm_window_days, centred=False)
    counts = pd.DataFrame({
        "core_raw_mwh": core,
        "metered_total_mwh": core + groups["mini_hydro_mwh"] + groups["biomass_mwh"],
        "all_sources_mwh": groups.sum(axis=1),
        "plants_reporting": reporting.reindex(dates).fillna(0).astype(int),
        "firm_plants_missing": missing.reindex(dates).fillna(0).astype(int),
        "firm_plants_missing_past": missing_past.reindex(dates).fillna(0).astype(int),
        "implausible_core_values": bad_core.reindex(dates).fillna(0).astype(int),
        "coal_units_running": (coal.reindex(dates) > 0).sum(axis=1).astype(int),
    }, index=dates)
    return pd.concat([counts.iloc[:, :3], groups, counts.iloc[:, 3:]], axis=1)


def event_context(grid_events: pd.DataFrame, demand_events: pd.DataFrame,
                  dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Event flag columns and a table of how many days of each event fall in the date range."""
    flags = pd.concat([events.supply_flags(grid_events, dates), events.demand_flags(demand_events, dates)], axis=1)
    matched = pd.DataFrame([{
        "event": ev.event_id, "type": ev.event_type, "start": ev.start_date.date(), "end": ev.end_date.date(),
        "days_in_data": int(((dates >= ev.start_date) & (dates <= ev.end_date)).sum()),
        "confidence": ev.confidence,
    } for ev in pd.concat([grid_events, demand_events]).itertuples()])
    return flags, matched


def quality_flags(daily: pd.DataFrame, calendar: pd.DataFrame, event_flags: pd.DataFrame,
                  cfg: PreprocessConfig) -> pd.DataFrame:
    """One boolean column per reason. A day can have several reasons."""
    flags = pd.DataFrame({
        "flag_supply_disruption": event_flags["is_supply_disruption"],
        "flag_demand_disruption": event_flags["is_demand_disruption"],
        "flag_no_data": daily["core_raw_mwh"] <= 0,
        "flag_implausible_value": daily["implausible_core_values"] > 0,
        "flag_incomplete_report": daily["firm_plants_missing"] > 0,
    }, index=daily.index)
    exempt = (calendar[EXEMPT_CALENDAR].any(axis=1) | event_flags["is_load_shedding"]
              | event_flags["is_covid_lockdown"] | event_flags["is_fuel_crisis_restriction"])
    candidate = daily["core_raw_mwh"].where(~flags.any(axis=1))
    anomaly = quality.flag_anomalies(candidate, exempt, cfg.anomaly_window, cfg.anomaly_band)
    return flags.assign(flag_unexplained_anomaly=anomaly & candidate.notna())


def status_from_flags(flags: pd.DataFrame) -> pd.Series:
    """The first reason in REASONS that applies, or ok."""
    status = pd.Series("ok", index=flags.index, name="status")
    for reason in reversed(REASONS):
        status = status.mask(flags[f"flag_{reason}"], reason)
    return status


def target_columns(daily: pd.DataFrame, status: pd.Series, cfg: PreprocessConfig) -> pd.DataFrame:
    generation = daily["core_raw_mwh"].where(status == "ok").rename("generation_mwh")
    filled, was_filled = quality.past_only_fill(generation, cfg.max_fill_gap)
    return pd.DataFrame({"generation_mwh": generation, "generation_filled_mwh": filled,
                         "is_filled": was_filled})


def funnel_row(step: str, rows: int, days: int, core_mwh: float, target_days: int | None = None) -> dict:
    return {"step": step, "plant_rows": rows, "days": days, "core_TWh": round(core_mwh / 1e6, 3),
            "target_days": target_days}


def build_dataset(raw: pd.DataFrame, grid_events: pd.DataFrame, demand_events: pd.DataFrame,
                  cfg: PreprocessConfig, exclusions: pd.DataFrame | None = None) -> BuildResult:
    """Run every stage. raw is the daily plant table joined with the plant metadata."""
    core_types = [t for t, g in quality.SOURCE_GROUPS.items() if g in quality.CORE_GROUPS]
    core_sum = lambda d: d.loc[d["energy_type"].isin(core_types), "energy_mwh"].sum()  # noqa: E731
    funnel = [funnel_row("loaded", len(raw), raw["date"].nunique(), core_sum(raw))]
    screened, n_dupes = screen_plant_values(raw, cfg, exclusions)
    funnel.append(funnel_row("duplicates dropped", len(screened), screened["date"].nunique(), core_sum(screened)))
    kept = screened[~screened["is_implausible"]]
    funnel.append(funnel_row("implausible values excluded", len(kept), kept["date"].nunique(), core_sum(kept)))
    dates = select_dates(screened, cfg)
    in_range = kept[kept["date"].isin(dates)]
    funnel.append(funnel_row("date range applied", len(in_range), len(dates), core_sum(in_range)))

    daily = daily_totals(screened, dates, cfg)
    calendar = calendar_lk.build_calendar(dates)
    event_flags, matched = event_context(grid_events, demand_events, dates)
    flags = quality_flags(daily, calendar, event_flags, cfg)
    status = status_from_flags(flags)
    target = target_columns(daily, status, cfg)
    funnel.append(funnel_row("bad days masked (target)", len(in_range), len(dates),
                             target["generation_mwh"].sum(), int(target["generation_mwh"].notna().sum())))

    processed = pd.concat([target, status, flags, daily, calendar, event_flags], axis=1).round(3)
    processed.index.name = "date"
    return BuildResult(processed=processed, removed_values=screened[screened["is_implausible"]],
                       funnel=pd.DataFrame(funnel), events_matched=matched, end_date=dates.max(),
                       duplicates_removed=n_dupes)


def write_csv(df: pd.DataFrame, path: Path, index: bool = True) -> str:
    """Write with LF line endings on every platform and return the SHA-256 of the bytes written."""
    df.to_csv(path, index=index, lineterminator="\n")
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
