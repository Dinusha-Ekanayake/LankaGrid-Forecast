import numpy as np
import pandas as pd
import pytest

from lankagrid.data import quality


def plant_rows(values, plant_id=1, energy_type="Coal", capacity=300.0, start="2024-01-01"):
    dates = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame({"date": dates, "plant_id": plant_id, "energy_type": energy_type,
                         "capacity_mw": capacity, "energy_mwh": values,
                         "available_capacity_mwh": 0.0})


def test_drop_exact_duplicates_removes_copies_only():
    df = plant_rows([100.0, 200.0])
    out, removed = quality.drop_exact_duplicates(pd.concat([df, df.iloc[[0]]]))
    assert removed == 1 and len(out) == 2


def test_drop_exact_duplicates_raises_on_conflicting_values():
    df = plant_rows([100.0])
    clash = df.assign(energy_mwh=999.0)
    with pytest.raises(ValueError):
        quality.drop_exact_duplicates(pd.concat([df, clash]))


def test_flag_implausible_catches_typos_and_negatives_but_not_battery():
    normal = [5000.0] * 50
    df = pd.concat([
        plant_rows(normal + [7_000_000.0, -5.0]),
        plant_rows([-3.0], plant_id=2, energy_type="BESS", capacity=10.0),
    ], ignore_index=True)
    flags = quality.flag_implausible(df)
    assert flags.tolist() == [False] * 50 + [True, True, False]


def test_flag_implausible_uses_capacity_limit_when_capacity_is_reliable():
    df = plant_rows([1000.0] * 30 + [2000.0], capacity=50.0)  # 50 MW makes at most 1200 MWh/day
    assert quality.flag_implausible(df).iloc[-1]


def test_flag_implausible_ignores_understated_capacity():
    # Listed at 30 MW (720 MWh/day) but it normally runs at about 900, so capacity is not trusted.
    df = plant_rows([900.0] * 30 + [1100.0], capacity=30.0)
    assert not quality.flag_implausible(df).any()


def test_flag_implausible_catches_long_run_of_wrong_values():
    # A 3.2 MW plant with a block of another plant's numbers (about 5% of its history, as in the data).
    df = plant_rows([30.0] * 1000 + [4800.0] * 50, capacity=3.2)
    flags = quality.flag_implausible(df)
    assert flags.iloc[1000:].all() and not flags.iloc[:1000].any()


def test_missing_firm_reports_counts_blank_from_active_plant():
    values = [100.0] * 10 + [np.nan] + [100.0] * 10
    df = plant_rows(values)
    missing = quality.flag_missing_firm_reports(df, window_days=3)
    assert missing.sum() == 1 and missing.iloc[10] == 1


def test_missing_firm_reports_ignores_plant_not_yet_operating():
    values = [np.nan] * 20 + [100.0] * 10
    missing = quality.flag_missing_firm_reports(plant_rows(values), window_days=3)
    assert missing.sum() == 3  # only the 3 days just before it starts count as active


def test_missing_firm_reports_past_only_never_looks_ahead():
    values = [np.nan] * 20 + [100.0] * 10
    past = quality.flag_missing_firm_reports(plant_rows(values), window_days=3, centred=False)
    assert past.sum() == 0  # the start date cannot be known before it happens
    stopped = [100.0] * 10 + [np.nan] * 10
    past = quality.flag_missing_firm_reports(plant_rows(stopped), window_days=3, centred=False)
    assert past.iloc[10:13].tolist() == [1, 1, 1] and past.iloc[13:].sum() == 0


def test_daily_source_totals_skips_implausible_and_groups_oil():
    df = pd.concat([
        plant_rows([100.0, 100.0], plant_id=1, energy_type="Oil (CEB)"),
        plant_rows([50.0, 9e9], plant_id=2, energy_type="Oil (IPP)"),
    ], ignore_index=True)
    df["is_implausible"] = df["energy_mwh"] > 1e6
    totals = quality.daily_source_totals(df)
    assert totals["oil_mwh"].tolist() == [150.0, 100.0]
    assert "coal_mwh" in totals and totals["coal_mwh"].sum() == 0


def test_flag_anomalies_respects_exemptions():
    idx = pd.date_range("2024-01-01", periods=60, freq="D")
    s = pd.Series(100.0, index=idx)
    s.iloc[20] = 40.0
    s.iloc[40] = 40.0
    exempt = pd.Series(False, index=idx)
    exempt.iloc[40] = True
    flags = quality.flag_anomalies(s, exempt)
    assert flags.iloc[20] and not flags.iloc[40] and flags.sum() == 1


def test_flag_anomalies_still_flags_exempt_days_far_above_normal():
    idx = pd.date_range("2024-01-01", periods=60, freq="D")
    s = pd.Series(100.0, index=idx)
    s.iloc[30] = 150.0  # a holiday or lockdown cannot raise generation by half
    exempt = pd.Series(True, index=idx)
    assert quality.flag_anomalies(s, exempt).iloc[30]


def test_past_only_fill_uses_same_weekday_in_earlier_weeks():
    idx = pd.date_range("2024-01-01", periods=40, freq="D")
    s = pd.Series(100.0, index=idx)
    s.iloc[20] = np.nan
    s.iloc[13], s.iloc[6] = 70.0, 90.0  # same weekday 1 and 2 weeks earlier
    filled, was_filled = quality.past_only_fill(s, max_gap=14)
    assert filled.iloc[20] == pytest.approx(80.0)
    assert was_filled.sum() == 1 and was_filled.iloc[20]
    assert s.isna().sum() == 1  # input not modified


def test_past_only_fill_never_looks_at_later_days():
    idx = pd.date_range("2024-01-01", periods=60, freq="D")
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(100, 10, 60), index=idx)
    s.iloc[[20, 21, 35]] = np.nan
    changed_future = s.copy()
    changed_future.iloc[22:] += 1000  # rewrite everything after day 21
    a, _ = quality.past_only_fill(s)
    b, _ = quality.past_only_fill(changed_future)
    assert np.allclose(a.iloc[:22], b.iloc[:22])


def test_past_only_fill_stops_after_max_gap_days_of_a_gap():
    idx = pd.date_range("2024-01-01", periods=60, freq="D")
    s = pd.Series(100.0, index=idx)
    s.iloc[20:50] = np.nan  # a 30 day gap
    filled, was_filled = quality.past_only_fill(s, max_gap=14)
    assert was_filled.iloc[20:34].all() and not was_filled.iloc[34:50].any()
    assert filled.iloc[50:].eq(100.0).all()


def test_bool_runs():
    idx = pd.date_range("2024-01-01", periods=6, freq="D")
    runs = quality.bool_runs(pd.Series([False, True, True, False, True, False], index=idx))
    assert [r[2] for r in runs] == [2, 1]


def test_daily_source_totals_rejects_an_unknown_energy_type():
    df = plant_rows([100.0], energy_type="Tidal")
    df["is_implausible"] = False
    with pytest.raises(ValueError):
        quality.daily_source_totals(df)
