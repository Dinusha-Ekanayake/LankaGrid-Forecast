import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor

from lankagrid.models import evaluate as E
from lankagrid.models.baselines import HistoryBaseline, TransformedTargetModel
from lankagrid.models.preprocess import (TargetTransform, linear_preprocessor, recent_level,
                                         tree_preprocessor)
from lankagrid.models.split import Fold


def weekly_series(days=140, seed=0):
    idx = pd.date_range("2024-01-01", periods=days, freq="D")
    rng = np.random.default_rng(seed)
    y = pd.Series(40 + 3 * np.sin(2 * np.pi * idx.dayofweek / 7) + rng.normal(0, 0.5, days), index=idx)
    return y


def frame(y):
    X = pd.DataFrame({
        "lag_2": y.shift(2), "lag_7": y.shift(7),
        "same_weekday_mean": pd.concat([y.shift(7 * k) for k in range(1, 5)], axis=1).mean(axis=1),
        "roll_mean_7": y.shift(2).rolling(7).mean(), "roll_mean_28": y.shift(2).rolling(28).mean(),
        "day_of_week": y.index.dayofweek.astype("int32"),
        "holiday_type": pd.Categorical(["none"] * len(y), categories=["none", "poya"]),
        "days_from_new_year": np.nan,
    }, index=y.index)
    return X


def test_metrics_values():
    m = E.metrics(np.array([10.0, 20.0]), np.array([12.0, 18.0]), scale=4.0)
    assert m["MAE"] == 2 and m["RMSE"] == 2 and m["bias"] == 0
    assert m["MAPE"] == pytest.approx(15.0) and m["MASE"] == 0.5


def test_metrics_rejects_missing_forecasts():
    with pytest.raises(ValueError):
        E.metrics(np.array([1.0, 2.0]), np.array([1.0, np.nan]))


def test_mase_scale_uses_trusted_pairs_in_training_days_only():
    idx = pd.date_range("2024-01-01", periods=21, freq="D")
    y = pd.Series(np.arange(21.0), index=idx)  # every weekly change is 7
    y.iloc[16] = 1000.0                          # outside the training days below
    y = y.drop(idx[3])                           # an untrusted day breaks one pair
    assert E.mase_scale(y, idx[:14].drop(idx[3])) == 7.0


def test_cross_validate_fits_on_training_days_only():
    y = weekly_series()
    X = frame(y)
    dates = y.index[35:]
    folds = [Fold("a", dates[:60], dates[60:80], dates[60], dates[79]),
             Fold("b", dates[:80], dates[80:], dates[80], dates[-1])]
    seen = []

    class Spy(HistoryBaseline):
        def fit(self, X, y):
            seen.append(y.index.max())
            return super().fit(X, y)

    preds = E.cross_validate(lambda: Spy("lag_7"), X, y, folds)
    assert seen == [dates[59], dates[79]]
    assert preds.index.equals(dates[60:]) and preds["fold"].tolist() == [1] * 20 + [2] * (len(dates) - 80)


def preds_for(errors_by_fold, days=10):
    fold = np.repeat(np.arange(1, len(errors_by_fold) + 1), days)
    idx = pd.date_range("2024-01-01", periods=len(fold), freq="D")
    actual = np.full(len(fold), 10.0)
    return pd.DataFrame({"fold": fold, "actual": actual, "forecast": actual + np.repeat(errors_by_fold, days)},
                        index=idx)


def test_leaderboard_reports_fold_wins_and_fallbacks():
    results = {"base": preds_for([2.0, 2.0]), "lucky": preds_for([0.1, 3.0])}
    results["base"]["fallback"] = [True] + [False] * 19
    board = E.leaderboard(results, pd.Series({1: 1.0, 2: 1.0}), baseline="base")
    assert board.loc["lucky", "folds_beating_baseline"] == 1
    assert board.loc["base", "fallback_days"] == 1 and board.loc["lucky", "fallback_days"] == 0


def test_leaderboard_rejects_a_model_missing_a_fold():
    results = {"base": preds_for([2.0, 2.0]), "short": preds_for([1.0])}
    with pytest.raises(ValueError):
        E.leaderboard(results, pd.Series({1: 1.0, 2: 1.0}), baseline="base")


def test_selection_prefers_simpler_model_within_paired_band():
    per_fold = pd.DataFrame({1: [2.0, 1.00, 0.98, 0.1], 2: [2.0, 1.20, 1.21, 3.0], 3: [2.0, 1.10, 1.09, 1.0]},
                            index=["base", "simple", "complex", "lucky"])
    ranks = {"base": 0, "simple": 1, "complex": 2, "lucky": 1}
    # complex is best on average, simple differs by less than one paired standard error, lucky fails a fold
    assert E.select_model(per_fold, "base", ranks) == "simple"


def test_selection_rejects_simpler_model_that_loses_every_fold():
    # Large differences between years but a consistent loss of 0.15 GWh: the paired band excludes it.
    best = np.array([1.0, 1.4, 2.0, 1.2, 1.8])
    per_fold = pd.DataFrame([best + 2, best + 0.15, best], index=["base", "simple", "complex"],
                            columns=range(1, 6))
    assert E.select_model(per_fold, "base", {"base": 0, "simple": 1, "complex": 2}) == "complex"


def test_selection_never_returns_a_baseline_and_checks_ranks():
    per_fold = pd.DataFrame({1: [2.0, 1.0, 1.5], 2: [2.0, 1.0, 1.5]}, index=["base", "other base", "m"])
    assert E.select_model(per_fold, "base", {"base": 0, "other base": 0, "m": 1}) == "m"
    with pytest.raises(ValueError):
        E.select_model(per_fold, "base", {"base": 0, "m": 1})
    with pytest.raises(ValueError):
        E.select_model(per_fold.replace(1.5, 3.0), "base", {"base": 0, "other base": 0, "m": 1})


def test_metrics_and_cross_validate_reject_missing_actuals():
    with pytest.raises(ValueError):
        E.metrics(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    y = weekly_series()
    X = frame(y)
    dates = y.index[35:]
    y_gap = y.copy()
    y_gap.iloc[100] = np.nan
    folds = [Fold("a", dates[:60], dates[60:], dates[60], dates[-1])]
    with pytest.raises(ValueError):
        E.cross_validate(lambda: HistoryBaseline("lag_7"), X, y_gap, folds)


def test_diebold_mariano_detects_a_better_forecast():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-01-01", periods=400, freq="D")
    actual = pd.Series(rng.normal(40, 2, 400), index=idx)
    good = actual + rng.normal(0, 0.5, 400)
    bad = actual + rng.normal(0, 2.0, 400)
    result = E.diebold_mariano(actual.drop(idx[50:60]), good.drop(idx[50:60]), bad.drop(idx[50:60]))
    assert result["statistic"] < 0 and result["p_value"] < 0.001 and result["n"] == 390
    same = E.diebold_mariano(actual, good, good)
    assert same["mean_difference"] == 0 and same["p_value"] == 1.0


def test_diebold_mariano_size_with_weekly_correlated_losses():
    # Equally accurate forecasts whose loss difference follows d_t = 0.5 d_(t-1) + 0.1 d_(t-7) + noise,
    # close to the autocorrelation measured in notebook 04 (0.55 at lag 1, below 0.1 from lag 7).
    from scipy.signal import lfilter
    rng = np.random.default_rng(3)
    idx = pd.date_range("2020-01-01", periods=1700, freq="D")
    actual = pd.Series(0.0, index=idx)
    rejections = 0
    for _ in range(300):
        d = lfilter([1.0], [1.0, -0.5, 0, 0, 0, 0, 0, -0.1], rng.normal(0, 1, 1900))[200:]
        f1 = pd.Series(np.maximum(d, 0), index=idx)
        f2 = pd.Series(np.maximum(-d, 0), index=idx)
        rejections += E.diebold_mariano(actual, f1, f2)["p_value"] < 0.05
    assert rejections / 300 < 0.09


def test_block_bootstrap_interval_contains_the_mean():
    values = np.random.default_rng(2).normal(1.0, 1.0, 300)
    low, high = E.block_bootstrap_ci(values, seed=0)
    assert low < values.mean() < high and high - low < 0.6
    assert E.block_bootstrap_ci(values, seed=0) == (low, high)


def test_segment_errors():
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    preds = pd.DataFrame({"fold": 1, "actual": [10.0] * 4, "forecast": [11.0, 9.0, 12.0, 10.0]}, index=idx)
    seg = pd.DataFrame({"holiday": [False, False, True, False], "never": False}, index=idx)
    table = E.segment_errors(preds, seg)
    assert table.loc["holiday", "MAE"] == 2 and "never" not in table.index


def test_target_transforms_round_trip():
    y = weekly_series()
    X = frame(y)
    for kind in ("raw", "ratio", "log"):
        t = TargetTransform(kind)
        z = t.forward(y, X)
        back = t.inverse(z.to_numpy(), X)
        ok = z.notna().to_numpy()
        assert np.allclose(back[ok], y.to_numpy()[ok])
    with pytest.raises(ValueError):
        TargetTransform("sqrt")


def test_recent_level_falls_back_to_shorter_windows():
    X = pd.DataFrame({"roll_mean_28": [np.nan, 40.0], "roll_mean_7": [38.0, 1.0], "same_weekday_mean": [1.0, 1.0]})
    assert recent_level(X).tolist() == [38.0, 40.0]


def test_baseline_uses_fallback_chain_and_needs_fit():
    X = pd.DataFrame({"lag_7": [41.0, np.nan, np.nan], "same_weekday_mean": [0.0, 39.0, np.nan],
                      "roll_mean_7": [0.0, 0.0, np.nan], "lag_2": [0.0, 0.0, np.nan]})
    model = HistoryBaseline("lag_7")
    with pytest.raises(RuntimeError):
        model.predict(X)
    model.fit(X, pd.Series([30.0, 40.0, 50.0]))
    assert model.predict(X).tolist() == [41.0, 39.0, 40.0]


def test_transformed_model_learns_weekly_shape_and_is_fold_fitted():
    y = weekly_series(200)
    X = frame(y)
    train, valid = y.index[40:150], y.index[150:]
    for kind, est, prep in (("ratio", Ridge(alpha=1.0), linear_preprocessor),
                            ("log", DecisionTreeRegressor(min_samples_leaf=5, random_state=0), tree_preprocessor)):
        model = TransformedTargetModel(make_pipeline(prep(X), est), TargetTransform(kind))
        model.fit(X.loc[train], y.loc[train])
        pred = model.predict(X.loc[valid])
        assert np.isfinite(pred).all()
        assert np.mean(np.abs(pred - y.loc[valid])) < 1.5
        assert model.estimator_ is not model.estimator  # the template estimator is never fitted


def test_transformed_model_skips_rows_without_level_and_falls_back():
    y = weekly_series(120)
    X = frame(y)
    model = TransformedTargetModel(make_pipeline(linear_preprocessor(X), Ridge()), TargetTransform("ratio"))
    model.fit(X.iloc[10:100], y.iloc[10:100])  # the first rows have no roll_mean_28 and are skipped
    gap = X.iloc[100:110].assign(roll_mean_28=np.nan, roll_mean_7=np.nan, same_weekday_mean=np.nan)
    assert np.allclose(model.predict(gap), gap["lag_7"])
    assert model.fallback_mask_.all()
    model.predict(X.iloc[100:110])
    assert not model.fallback_mask_.any()


def test_linear_preprocessor_one_hot_encodes_calendar_and_new_year_window():
    y = weekly_series(60)
    X = frame(y).iloc[30:].copy()
    X.loc[X.index[:3], "days_from_new_year"] = [-1.0, 0.0, 1.0]
    out = linear_preprocessor(X).fit(X).get_feature_names_out()
    assert "day_of_week_0" in out and "days_from_new_year_outside" in out and "days_from_new_year_0" in out


def test_selection_restricted_to_complex_models_ignores_better_simple_models():
    per_fold = pd.DataFrame({1: [2.0, 1.0, 1.3, 1.2], 2: [2.0, 1.0, 1.4, 1.25]},
                            index=["base", "ridge", "boosting", "stacking"])
    ranks = {"base": 0, "ridge": 1, "boosting": 3, "stacking": 4}
    assert E.select_model(per_fold, "base", ranks) == "ridge"
    assert E.select_model(per_fold, "base", ranks, min_rank=3) == "stacking"
    with pytest.raises(ValueError):
        E.select_model(per_fold, "base", ranks, min_rank=0)


def test_selection_restricted_to_complex_models_prefers_simpler_class_within_band_and_fails_cleanly():
    per_fold = pd.DataFrame({1: [2.0, 1.20, 1.19], 2: [2.0, 1.25, 1.27], 3: [2.0, 1.1, 1.08]},
                            index=["base", "boosting", "stacking"])
    ranks = {"base": 0, "boosting": 3, "stacking": 4}
    assert E.select_model(per_fold, "base", ranks, min_rank=3) == "boosting"
    with pytest.raises(ValueError):
        E.select_model(per_fold.replace(1.1, 2.5).replace(1.08, 2.5), "base", ranks, min_rank=3)
