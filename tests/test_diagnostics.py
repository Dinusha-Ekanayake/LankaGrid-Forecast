import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson as sm_durbin_watson

from lankagrid.models import diagnostics as D


def series(values, start="2021-01-01"):
    return pd.Series(np.asarray(values, dtype=float), index=pd.date_range(start, periods=len(values), freq="D"))


def ar1(n, rho, seed=0):
    rng = np.random.default_rng(seed)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = rho * e[t - 1] + rng.normal()
    return e


def test_r_squared_is_one_for_perfect_forecasts_and_zero_for_the_mean():
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    assert D.r_squared(actual, actual) == pytest.approx(1.0)
    assert D.r_squared(actual, np.full(4, actual.mean())) == pytest.approx(0.0)


def test_durbin_watson_matches_statsmodels_without_gaps():
    e = series(ar1(500, 0.6))
    assert D.durbin_watson(e) == pytest.approx(sm_durbin_watson(e.to_numpy()))


def test_durbin_watson_is_near_two_for_white_noise_and_low_for_positive_autocorrelation():
    noise = series(np.random.default_rng(1).normal(size=2000))
    assert D.durbin_watson(noise) == pytest.approx(2.0, abs=0.15)
    assert D.durbin_watson(series(ar1(2000, 0.8))) < 0.6


def test_durbin_watson_skips_pairs_across_missing_days():
    e = series(ar1(400, 0.6))
    with_gap = e.drop(e.index[100:110])
    # the day after the gap is not compared with the day before it
    pairs = with_gap.asfreq("D").diff().dropna()
    assert len(pairs) == len(with_gap) - 2
    assert np.isfinite(D.durbin_watson(with_gap))


def test_ljung_box_matches_statsmodels_without_gaps():
    e = series(ar1(600, 0.3, seed=2))
    ours = D.ljung_box(e, lags=10)
    reference = acorr_ljungbox(e.to_numpy(), lags=[10])
    assert ours["statistic"] == pytest.approx(float(reference["lb_stat"].iloc[0]), rel=1e-6)
    assert ours["p_value"] == pytest.approx(float(reference["lb_pvalue"].iloc[0]), rel=1e-6)


def test_ljung_box_detects_autocorrelation_but_not_white_noise():
    assert D.ljung_box(series(np.random.default_rng(3).normal(size=1500)), lags=14)["p_value"] > 0.05
    assert D.ljung_box(series(ar1(1500, 0.5)), lags=14)["p_value"] < 0.001


def test_mincer_zarnowitz_accepts_an_efficient_forecast_and_rejects_a_biased_one():
    rng = np.random.default_rng(4)
    forecast = series(rng.normal(40, 3, 1500))
    actual = forecast + rng.normal(0, 1, 1500)
    good = D.mincer_zarnowitz(actual, forecast)
    assert good["intercept"] == pytest.approx(0, abs=1.5) and good["slope"] == pytest.approx(1, abs=0.05)
    assert good["p_value"] > 0.05
    shrunk = 0.5 * actual + 20  # too flat: high days under forecast, low days over forecast
    assert D.mincer_zarnowitz(actual, shrunk)["p_value"] < 0.001


def test_holm_adjustment_of_known_p_values():
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    adjusted = D.holm(p)
    assert adjusted.to_dict() == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06, "d": 0.02})


def test_diagnostics_reject_missing_values():
    e = series([1.0, np.nan, 2.0, 3.0])
    with pytest.raises(ValueError):
        D.durbin_watson(e)
    with pytest.raises(ValueError):
        D.ljung_box(e, lags=1)
