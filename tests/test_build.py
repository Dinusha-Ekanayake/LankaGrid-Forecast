import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from lankagrid.data import build


def test_config_defaults_and_overrides(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"anomaly_band": 0.25}), encoding="utf-8")
    cfg = build.PreprocessConfig.from_json(path)
    assert cfg.anomaly_band == 0.25 and cfg.max_fill_gap == 14
    assert cfg.start_date == pd.Timestamp("2014-04-21")


def test_config_rejects_unknown_keys_and_bad_values(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"anomaly_bandd": 0.25}), encoding="utf-8")
    with pytest.raises(ValueError):
        build.PreprocessConfig.from_json(path)
    with pytest.raises(ValueError):
        build.PreprocessConfig(anomaly_band=1.5)


def test_status_follows_precedence_and_keeps_every_reason():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    flags = pd.DataFrame(False, index=idx, columns=[f"flag_{r}" for r in build.REASONS])
    flags.iloc[0, flags.columns.get_loc("flag_incomplete_report")] = True
    flags.iloc[0, flags.columns.get_loc("flag_no_data")] = True
    flags.iloc[1, flags.columns.get_loc("flag_unexplained_anomaly")] = True
    status = build.status_from_flags(flags)
    assert status.tolist() == ["no_data", "unexplained_anomaly", "ok"]
    assert flags.iloc[0].sum() == 2  # both reasons stay visible in the flag columns


def test_write_csv_uses_lf_and_hash_matches_bytes(tmp_path):
    df = pd.DataFrame({"a": [1.0, np.nan]}, index=pd.date_range("2024-01-01", periods=2, name="date"))
    path = tmp_path / "out.csv"
    digest = build.write_csv(df, path)
    data = path.read_bytes()
    assert b"\r\n" not in data
    assert digest == hashlib.sha256(data).hexdigest()


def synthetic_raw(days=120):
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    rows = []
    for d in dates:
        rows.append({"date": d, "plant_id": 1, "plant_name": "Coal A", "energy_type": "Coal",
                     "capacity_mw": 300.0, "energy_mwh": 6000.0, "available_capacity_mwh": 300.0})
        rows.append({"date": d, "plant_id": 2, "plant_name": "Hydro B", "energy_type": "Major Hydro",
                     "capacity_mw": 100.0, "energy_mwh": 1500.0, "available_capacity_mwh": 100.0})
    raw = pd.DataFrame(rows)
    raw.loc[(raw["date"] == dates[60]) & (raw["plant_id"] == 2), "energy_mwh"] = np.nan  # incomplete report
    raw.loc[(raw["date"] == dates[80]) & (raw["plant_id"] == 1), "energy_mwh"] = 9e6     # typing error
    return raw


def one_event(event_id, start, end, event_type):
    return pd.DataFrame([{"event_id": event_id, "start_date": pd.Timestamp(start), "end_date": pd.Timestamp(end),
                          "event_type": event_type, "confidence": "high"}])


def test_build_dataset_end_to_end_on_synthetic_data():
    cfg = build.PreprocessConfig(start_date="2024-01-01")
    result = build.build_dataset(synthetic_raw(), one_event("E1", "2024-03-15", "2024-03-15", "blackout"),
                                 one_event("D1", "2024-02-10", "2024-02-11", "covid_lockdown"), cfg)
    out = result.processed
    assert len(out) == 120 and out.index.is_unique
    assert out.at[pd.Timestamp("2024-03-15"), "status"] == "supply_disruption"
    assert out.at[pd.Timestamp("2024-03-15"), "flag_supply_disruption"]
    assert out.loc["2024-03-15":"2024-03-15", "generation_mwh"].isna().all()
    assert out.iloc[60]["status"] == "incomplete_report" and out.iloc[80]["status"] == "implausible_value"
    assert out.iloc[80]["core_raw_mwh"] == 1500.0  # the typing error is left out of the total
    assert out.loc[out["status"] == "ok", "generation_mwh"].eq(7500.0).all()
    assert out["is_filled"].sum() == 3 and out.loc[out["is_filled"], "generation_filled_mwh"].eq(7500.0).all()
    assert result.funnel["step"].iloc[0] == "loaded" and result.funnel["target_days"].iloc[-1] == 117
    assert len(result.removed_values) == 1


def test_anomaly_rule_exempts_holidays_but_not_the_days_around_them():
    # Notebook 03 measured the day before or after a holiday and bridge days at only 0 to 3 percent
    # below normal, so they must not shield a broken report (for example 2015-06-03).
    idx = pd.date_range("2024-01-01", periods=60, freq="D")
    daily = pd.DataFrame({"core_raw_mwh": 40000.0, "implausible_core_values": 0, "firm_plants_missing": 0}, index=idx)
    daily.iloc[30, 0] = 15000.0
    daily.iloc[40, 0] = 15000.0
    calendar = pd.DataFrame(False, index=idx, columns=build.EXEMPT_CALENDAR + ["is_day_after_holiday", "is_bridge_day"])
    calendar.iloc[30, calendar.columns.get_loc("is_day_after_holiday")] = True
    calendar.iloc[40, calendar.columns.get_loc("is_public_holiday")] = True
    event_flags = pd.DataFrame(False, index=idx, columns=["is_supply_disruption", "is_load_shedding",
                                                          "is_demand_disruption", "is_covid_lockdown",
                                                          "is_fuel_crisis_restriction"])
    flags = build.quality_flags(daily, calendar, event_flags, build.PreprocessConfig(start_date="2024-01-01"))
    assert flags["flag_unexplained_anomaly"].iloc[30] and not flags["flag_unexplained_anomaly"].iloc[40]


def test_curated_exclusions_remove_listed_values_and_flag_the_day():
    cfg = build.PreprocessConfig(start_date="2024-01-01")
    exclusions = pd.DataFrame({"date": [pd.Timestamp("2024-02-20")], "plant_id": [1],
                               "reason": ["combined report"], "evidence": ["test"]})
    result = build.build_dataset(synthetic_raw(), one_event("E1", "2024-03-15", "2024-03-15", "blackout"),
                                 one_event("D1", "2024-04-01", "2024-04-02", "curfew"), cfg, exclusions)
    out = result.processed
    day = pd.Timestamp("2024-02-20")
    assert out.at[day, "status"] == "implausible_value" and out.at[day, "core_raw_mwh"] == 1500.0
    assert out.loc["2024-04-01":"2024-04-02", "is_curfew"].all() and out["is_curfew"].sum() == 2
    curfew = out.loc["2024-04-01":"2024-04-02"]
    assert (curfew["status"] == "demand_disruption").all() and curfew["generation_mwh"].isna().all()
    assert curfew["is_filled"].all()  # the history is filled from earlier weeks
    assert len(result.removed_values) == 2


def test_curated_exclusion_that_matches_nothing_is_an_error():
    missing = pd.DataFrame({"date": [pd.Timestamp("2030-01-01")], "plant_id": [1], "reason": ["x"], "evidence": ["x"]})
    with pytest.raises(ValueError):
        build.screen_plant_values(synthetic_raw(), build.PreprocessConfig(start_date="2024-01-01"), missing)
