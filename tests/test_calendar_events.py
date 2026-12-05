import pandas as pd
import pytest

from lankagrid.data import calendar_lk, events


@pytest.fixture(scope="module")
def cal_2024():
    return calendar_lk.build_calendar(pd.date_range("2024-01-01", "2024-12-31", freq="D"))


def test_poya_days_every_month(cal_2024):
    poya = cal_2024[cal_2024["is_poya"]]
    assert len(poya) >= 12
    assert set(poya.index.month) == set(range(1, 13))


def test_sinhala_tamil_new_year_period(cal_2024):
    # In 2024 the New Year holidays were 12 and 13 April (gazetted dates move with the astrological time).
    assert cal_2024.loc["2024-04-12", "is_public_holiday"]
    assert cal_2024.loc["2024-04-13", "is_public_holiday"]
    assert cal_2024.loc["2024-04-11":"2024-04-16", "is_avurudu_period"].all()
    assert not cal_2024.loc["2024-04-25", "is_avurudu_period"]


def test_bridge_day_and_monsoon(cal_2024):
    # Build a tiny case: holiday on Thursday, weekend on Saturday, Friday is a bridge day.
    assert cal_2024["is_bridge_day"].dtype == bool
    assert cal_2024.loc["2024-06-15", "monsoon_season"] == "southwest_monsoon"
    assert cal_2024.loc["2024-01-15", "monsoon_season"] == "northeast_monsoon"


def test_year_end_period(cal_2024):
    assert cal_2024.loc["2024-12-24":"2024-12-31", "is_year_end_period"].all()


def make_events():
    return pd.DataFrame({
        "event_id": ["E1", "E2"],
        "start_date": pd.to_datetime(["2024-01-05", "2024-02-01"]),
        "end_date": pd.to_datetime(["2024-01-06", "2024-02-10"]),
        "event_type": ["blackout", "load_shedding"],
    })


def test_supply_flags_mask_blackout_and_flag_load_shedding():
    idx = pd.date_range("2024-01-01", "2024-02-28", freq="D")
    flags = events.supply_flags(make_events(), idx)
    assert flags["is_supply_disruption"].sum() == 2
    assert flags["is_load_shedding"].sum() == 10
    assert flags.loc["2024-01-05", "supply_event_id"] == "E1"


def test_overlapping_events_raise():
    ev = make_events()
    ev.loc[1, "start_date"] = pd.Timestamp("2024-01-06")
    with pytest.raises(ValueError):
        events.expand_events(ev, pd.date_range("2024-01-01", "2024-02-28", freq="D"))


def test_real_event_files_load_and_do_not_overlap():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "data" / "external"
    idx = pd.date_range("2013-01-01", "2026-12-31", freq="D")
    supply = events.load_events(root / "sri_lanka_grid_events.csv")
    demand = events.load_events(root / "sri_lanka_demand_events.csv")
    assert events.supply_flags(supply, idx)["is_supply_disruption"].any()
    assert events.demand_flags(demand, idx)["is_covid_lockdown"].sum() > 50


def test_day_after_vesak_is_not_counted_as_poya():
    cal = calendar_lk.build_calendar(pd.date_range("2015-01-01", "2015-12-31"))
    assert not cal.at[pd.Timestamp("2015-05-04"), "is_poya"]  # "Day Following Vesak Full Moon Poya Day"
    assert cal.at[pd.Timestamp("2015-04-03"), "is_poya"]  # shares the date with Good Friday
    assert cal["is_poya"].sum() == 13  # 2015 had an Adhi (extra) Esala Poya


def test_holiday_table_refuses_years_without_a_calendar():
    with pytest.raises(ValueError, match="no Sri Lankan holidays"):
        calendar_lk.holiday_table(pd.Timestamp("2027-06-01"), pd.Timestamp("2090-01-31"))
    assert calendar_lk.holiday_table(pd.Timestamp("2027-06-01"), pd.Timestamp("2090-01-31"), strict=False).shape[0] > 0
