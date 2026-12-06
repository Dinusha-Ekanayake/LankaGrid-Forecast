"""Turn the curated Sri Lankan event lists into daily flags."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# Supply events where the recorded generation does not reflect demand at all, so the day is
# removed from the target. Load shedding lasted for months, so those days are kept and flagged.
MASK_EVENT_TYPES = {"blackout", "blackout_then_rationing", "natural_disaster"}
FLAG_EVENT_TYPES = {"load_shedding"}
# One off demand events that last days and do not recur in a learnable form. Like a blackout, the day is
# removed from the target and its history value is filled from earlier days. Lockdowns and the fuel crisis
# restrictions lasted weeks, so those days are kept and flagged.
DEMAND_MASK_EVENT_TYPES = {"curfew"}


def load_events(path: Path) -> pd.DataFrame:
    events = pd.read_csv(path, parse_dates=["start_date", "end_date"])
    bad = events[events["end_date"] < events["start_date"]]
    if not bad.empty:
        raise ValueError(f"events with end before start: {bad['event_id'].tolist()}")
    return events


def expand_events(events: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per date listing the active event id and type ('' when none)."""
    out = pd.DataFrame({"event_id": "", "event_type": ""}, index=index)
    for ev in events.itertuples(index=False):
        days = (index >= ev.start_date) & (index <= ev.end_date)
        if (out.loc[days, "event_id"] != "").any():
            raise ValueError(f"event {ev.event_id} overlaps another event")
        out.loc[days, "event_id"] = ev.event_id
        out.loc[days, "event_type"] = ev.event_type
    return out


def supply_flags(events: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    daily = expand_events(events, index)
    return pd.DataFrame({
        "supply_event_id": daily["event_id"],
        "is_supply_disruption": daily["event_type"].isin(MASK_EVENT_TYPES),
        "is_load_shedding": daily["event_type"].isin(FLAG_EVENT_TYPES),
    }, index=index)


def demand_flags(events: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    daily = expand_events(events, index)
    return pd.DataFrame({
        "demand_event_id": daily["event_id"],
        "is_covid_lockdown": daily["event_type"] == "covid_lockdown",
        "is_fuel_crisis_restriction": daily["event_type"] == "fuel_crisis_restriction",
        "is_curfew": daily["event_type"] == "curfew",
        "is_demand_disruption": daily["event_type"].isin(DEMAND_MASK_EVENT_TYPES),
    }, index=index)


def load_value_exclusions(path: Path) -> pd.DataFrame:
    """Curated plant values known to be wrong (for example a report that combines several days)."""
    table = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "plant_id", "reason", "evidence"}
    if not required <= set(table.columns):
        raise ValueError(f"{path.name} needs the columns {sorted(required)}")
    if table.duplicated(["date", "plant_id"]).any():
        raise ValueError(f"{path.name} lists a plant value twice")
    return table
