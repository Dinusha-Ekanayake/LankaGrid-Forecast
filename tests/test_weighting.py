import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lankagrid.models.baselines import TransformedTargetModel
from lankagrid.models.preprocess import TargetTransform
from lankagrid.models.weighting import RareDayWeighting, rare_day_weights, special_days


def calendar(days=40):
    idx = pd.date_range("2024-01-01", periods=days, freq="D")
    holiday = np.where(np.arange(days) % 10 == 0, "poya", "none")
    X = pd.DataFrame({"holiday_type": pd.Categorical(holiday), "days_from_new_year": np.nan,
                      "is_election_day": 0, "roll_mean_28": 40.0, "roll_mean_7": 40.0,
                      "same_weekday_mean": 40.0, "lag_7": 40.0, "lag_2": 40.0, "x": np.arange(days, dtype=float)}, index=idx)
    X.loc[idx[5], "days_from_new_year"] = 1.0
    X.loc[idx[7], "is_election_day"] = 1
    return X


def test_special_days_cover_holidays_avurudu_and_elections():
    X = calendar()
    assert special_days(X).sum() == 6  # four Poya days, one Avurudu day, one election day


def test_balanced_weights_give_both_groups_equal_total_weight_with_mean_one():
    X = calendar()
    w, special = rare_day_weights(X, "balanced"), special_days(X)
    assert w.mean() == pytest.approx(1.0)
    assert w[special].sum() == pytest.approx(w[~special].sum())


def test_square_root_weights_are_milder_than_balanced():
    X = calendar()
    special = special_days(X)
    ratio = lambda w: w[special][0] / w[~special][0]
    assert ratio(rare_day_weights(X, "square root")) == pytest.approx(np.sqrt(34 / 6))
    assert 1 < ratio(rare_day_weights(X, "square root")) < ratio(rare_day_weights(X, "balanced"))


def test_weights_are_uniform_without_special_days_and_unknown_schemes_fail():
    X = calendar().assign(holiday_type="none", days_from_new_year=np.nan, is_election_day=0)
    assert np.allclose(rare_day_weights(X, "balanced"), 1.0)
    with pytest.raises(ValueError):
        rare_day_weights(X, "inverse")


def ridge_model():
    return TransformedTargetModel(make_pipeline(StandardScaler(), Ridge(alpha=1.0)), TargetTransform("ratio"), ["x"])


def test_weighting_reaches_the_final_pipeline_step_and_changes_the_fit():
    X = calendar()
    y = pd.Series(40.0 + np.where(special_days(X), -8.0, 0.0) + 0.05 * X["x"], index=X.index)
    plain = ridge_model().fit(X, y).predict(X)
    weighted = RareDayWeighting(ridge_model(), "balanced").fit(X, y)
    assert not np.allclose(weighted.predict(X), plain)
    assert weighted.fallback_mask_ is not None and not weighted.fallback_mask_.any()


def test_uniform_weights_reproduce_the_unweighted_fit():
    X = calendar()
    y = pd.Series(40.0 + 0.05 * X["x"], index=X.index)
    plain = ridge_model().fit(X, y).predict(X)
    assert np.allclose(ridge_model().fit(X, y, sample_weight=np.ones(len(X))).predict(X), plain)
