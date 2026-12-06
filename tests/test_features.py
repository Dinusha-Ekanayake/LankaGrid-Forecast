import json

import numpy as np
import pandas as pd
import pytest

from lankagrid.data import calendar_lk
from lankagrid.models import features as F
from lankagrid.models.config import FeatureConfig, SplitConfig, TrainingConfig
from lankagrid.models.split import development_and_test, expanding_folds

CFG = FeatureConfig()


def processed_frame(start="2023-01-01", days=500, seed=0):
    """A small processed table with the columns the feature code reads."""
    idx = pd.date_range(start, periods=days, freq="D")
    rng = np.random.default_rng(seed)
    weekly = np.where(idx.dayofweek == 6, 0.86, 1.0)
    core = 40000 * weekly * (1 + 0.02 * rng.standard_normal(days))
    cal = calendar_lk.build_calendar(idx)
    df = pd.DataFrame({
        "generation_mwh": core, "generation_filled_mwh": core, "core_raw_mwh": core,
        "flag_no_data": False, "flag_supply_disruption": False, "flag_demand_disruption": False, "flag_implausible_value": False,
        "firm_plants_missing_past": 0, "is_load_shedding": False, "is_covid_lockdown": False,
        "is_fuel_crisis_restriction": False,
    }, index=idx)
    return pd.concat([df, cal], axis=1)


def messy_frame():
    """Like processed_frame, with gaps, broken reports, an outlier and flagged days."""
    df = processed_frame(days=900, seed=1)
    df.loc[df.index[200:230], "core_raw_mwh"] = 0.0           # a month of no data
    df.loc[df.index[200:230], "flag_no_data"] = True
    df.loc[df.index[[310, 311, 500]], "flag_implausible_value"] = True
    df.loc[df.index[[450, 451, 452]], "firm_plants_missing_past"] = 1
    df.loc[df.index[600], "core_raw_mwh"] *= 0.4               # an unexplained drop
    df.loc[df.index[650:655], "flag_supply_disruption"] = True
    return df


def test_config_rejects_lags_newer_than_min_lag():
    with pytest.raises(ValueError, match="newer than min_lag"):
        FeatureConfig(min_lag=2, lags=(1, 7))
    FeatureConfig(min_lag=1, lags=(1, 7))  # allowed when the data is assumed available


def test_training_config_reads_project_file_and_rejects_unknown_keys(tmp_path):
    cfg = TrainingConfig.from_json("configs/training.json")
    assert cfg.features.min_lag == 2 and cfg.split.test_end == pd.Timestamp("2026-12-03")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"features": {"min_lags": 2}}))
    with pytest.raises(ValueError, match="unknown FeatureConfig keys"):
        TrainingConfig.from_json(bad)


def test_trailing_anomalies_use_no_later_day():
    s = pd.Series(40.0, index=pd.date_range("2024-01-01", periods=60))
    s.iloc[40] = 20.0
    exempt = pd.Series(False, index=s.index)
    flags = F.trailing_anomalies(s, exempt, window=31, band=0.3)
    later = s.copy()
    later.iloc[41:] = 5.0  # change every later day
    assert flags.iloc[40] and F.trailing_anomalies(later, exempt, 31, 0.3).iloc[:41].equals(flags.iloc[:41])
    assert not F.trailing_anomalies(s, ~exempt, 31, 0.3).any()  # exempt days are not flagged for a drop
    high = s.copy()
    high.iloc[40] = 60.0
    assert F.trailing_anomalies(high, ~exempt, 31, 0.3).iloc[40]  # but are flagged far above normal


def test_causal_history_drops_bad_days_and_fills_from_the_past():
    df = processed_frame()
    bad = df.index[100]
    df.loc[bad, "flag_no_data"] = True
    df.loc[bad, "core_raw_mwh"] = 0.0
    hist = F.causal_history(df, CFG)
    expected = np.mean([df["core_raw_mwh"].iloc[93], df["core_raw_mwh"].iloc[86]]) / 1000
    assert hist.loc[bad, "is_filled"] and hist.loc[bad, "history_gwh"] == pytest.approx(expected)


def test_history_features_take_the_right_days():
    df = processed_frame()
    fs = F.build_features(df, pd.DatetimeIndex([]), CFG)
    h, t = fs.history["history_gwh"], df.index[400]
    assert fs.features.at[t, "lag_2"] == h.iloc[398] and fs.features.at[t, "lag_364"] == h.iloc[36]
    assert fs.features.at[t, "same_weekday_mean"] == pytest.approx(h.iloc[[393, 386, 379, 372]].mean())
    assert fs.features.at[t, "roll_mean_7"] == pytest.approx(h.iloc[392:399].mean())
    assert fs.features.at[t, "lag_7_rel"] == pytest.approx(h.iloc[393] / h.iloc[371:399].mean())
    # a year ago is compared with the level a year ago, the 28 days ending at t-364
    assert fs.features.at[t, "lag_364_rel"] == pytest.approx(h.iloc[36] / h.iloc[9:37].mean())


def test_no_feature_uses_data_newer_than_min_lag():
    df = messy_frame()
    dates = df.index[[205, 232, 245, 312, 453, 601, 602, 656, 700, 880]]  # inside and just after the problems
    assert F.lookahead_violations(df, pd.DatetimeIndex(["2024-03-01"]), CFG, dates).empty


def test_lookahead_check_uses_the_real_publication_delay_not_the_config():
    df = processed_frame()
    leaky = FeatureConfig(min_lag=1, lags=(1, 7))
    found = F.lookahead_violations(df, pd.DatetimeIndex([]), leaky, df.index[[420]])  # no available_lag given
    assert F.PUBLICATION_LAG == 2 and "lag_1" in set(found["feature"])


def test_lookahead_check_catches_a_lag_one_feature():
    df = processed_frame()
    leaky = FeatureConfig(min_lag=1, lags=(1, 7))
    found = F.lookahead_violations(df, pd.DatetimeIndex([]), leaky, df.index[[420]], available_lag=2)
    assert "lag_1" in set(found["feature"])


def test_holiday_type_and_days_from_new_year():
    df = processed_frame(start="2024-03-01", days=320)
    htype = F.holiday_type(df)
    # In 2024 the New Year fell on 13 April (it moves between 13 and 14 April)
    assert htype[pd.Timestamp("2024-04-12")] == "avurudu_eve"
    assert htype[pd.Timestamp("2024-04-13")] == "avurudu_new_year"
    assert htype[pd.Timestamp("2024-05-23")] == "vesak" and htype[pd.Timestamp("2024-05-24")] == "day_after_vesak"
    assert htype[pd.Timestamp("2024-12-25")] == "christmas" and htype[pd.Timestamp("2024-03-05")] == "none"
    assert htype[pd.Timestamp("2024-05-01")] == "national_day"
    offsets = F.days_from_new_year(df.index, CFG)
    assert offsets[pd.Timestamp("2024-04-13")] == 0 and offsets[pd.Timestamp("2024-04-23")] == 10
    assert np.isnan(offsets[pd.Timestamp("2024-04-24")]) and offsets[pd.Timestamp("2024-04-06")] == -7


def test_calendar_marks_elections_and_unusual_lag_days():
    df = processed_frame(start="2024-10-01", days=60)
    election = pd.DatetimeIndex(["2024-11-14"])
    cal = F.calendar_features(df, election, CFG)
    assert cal.at[pd.Timestamp("2024-11-14"), "is_election_day"] == 1
    assert cal.at[pd.Timestamp("2024-11-21"), "lag_7_unusual"] == 1
    assert cal.at[pd.Timestamp("2024-11-16"), "lag_2_unusual"] == 1
    year_on = processed_frame(start="2023-06-01", days=600)
    later = F.calendar_features(year_on, pd.DatetimeIndex([]), CFG)
    assert later.at[pd.Timestamp("2023-12-25") + pd.Timedelta(days=364), "lag_364_unusual"] == 1


def test_feature_spec_covers_every_feature_once():
    fs = F.build_features(processed_frame(), pd.DatetimeIndex([]), CFG)
    assert fs.spec["feature"].tolist() == fs.features.columns.tolist()
    assert fs.spec.set_index("feature").at["lag_2_unusual", "group"] == "calendar"
    history = fs.spec[fs.spec["group"] == "history"]
    assert history["newest data used"].map(lambda s: int(s.split("-")[1]) >= CFG.min_lag).all()


def test_build_features_refuses_a_gap_in_the_daily_index():
    df = processed_frame()
    with pytest.raises(ValueError, match="every calendar day"):
        F.build_features(df.drop(df.index[50]), pd.DatetimeIndex([]), CFG)


def test_yearly_terms_are_smooth_over_leap_day_and_new_year():
    df = processed_frame(start="2023-12-25", days=440)
    cal = F.calendar_features(df, pd.DatetimeIndex([]), CFG)
    pos = np.arctan2(cal["doy_sin"], cal["doy_cos"])
    step = np.angle(np.exp(1j * pos.diff().dropna()))  # daily step around the circle
    assert np.allclose(step, 2 * np.pi / 365, rtol=0.01, atol=2 * np.pi * (1 / 365 - 1 / 366) + 1e-9)
    assert cal.at[pd.Timestamp("2024-02-29"), "doy_sin"] > cal.at[pd.Timestamp("2024-02-28"), "doy_sin"]
    assert {"doy_sin2", "doy_cos2"} <= set(cal.columns) and "doy_sin3" not in cal.columns
    lag = F.build_features(df, pd.DatetimeIndex([]), CFG)
    assert lag.features.at[pd.Timestamp("2024-03-05"), "lag_7"] == lag.history.at[pd.Timestamp("2024-02-27"), "history_gwh"]


def test_folds_expand_and_never_touch_the_test_year():
    dates = pd.date_range("2016-01-01", "2026-12-03")
    cfg = SplitConfig()
    dev, test = development_and_test(dates, cfg)
    folds = expanding_folds(dates, cfg)
    assert len(folds) == 5 and test.min() == cfg.test_start and dev.max() < cfg.test_start
    for a, b in zip(folds, folds[1:]):
        assert len(b.train) > len(a.train) and a.valid.max() < b.valid.min()
    for f in folds:
        assert f.train.max() < f.valid.min() and f.train.min() == cfg.train_start
        assert not f.valid.isin(test).any()
    assert folds[-1].valid.max() == cfg.test_start - pd.Timedelta(days=1)


def test_folds_fail_loudly_when_a_fold_is_empty():
    dates = pd.date_range("2017-01-01", "2026-12-03")
    gap = dates[(dates < "2022-01-01") | (dates >= "2023-01-01")]  # no trusted day in 2022
    with pytest.raises(ValueError, match="no training or no validation"):
        expanding_folds(gap, SplitConfig())


def test_split_config_rejects_folds_inside_the_test_year():
    with pytest.raises(ValueError):
        SplitConfig(cv_validation_starts=("2021-01-01", "2026-01-01"))


def test_scale_free_features_drop_gwh_history_only():
    spec = F.build_features(processed_frame(), pd.DatetimeIndex([]), CFG).spec
    level = F.level_features(spec)
    free = F.scale_free_features(spec)
    assert {"lag_7", "roll_mean_28", "roll_std_28", "same_weekday_median", "lag_364"} <= set(level)
    assert {"lag_7_rel", "lag_364_rel", "filled_share_28", "holiday_type", "is_load_shedding"} <= set(free)
    assert not set(level) & set(free) and len(level) + len(free) == len(spec)
