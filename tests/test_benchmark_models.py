import numpy as np
import optuna
import pandas as pd
import pytest

from lankagrid.models import candidates as C
from lankagrid.models.ensemble import ModelCombination

optuna.logging.set_verbosity(optuna.logging.WARNING)


def frame(days=400, seed=0):
    idx = pd.date_range("2020-01-01", periods=days, freq="D")
    rng = np.random.default_rng(seed)
    level = 40 + rng.normal(0, 0.3, days).cumsum() * 0.1
    weekly = np.where(idx.dayofweek == 6, -4.0, 0.0)
    holiday = pd.Categorical(np.where(rng.random(days) < 0.04, "poya", "none"), categories=["none", "poya"])
    y = pd.Series(level + weekly - 5 * (holiday == "poya") + rng.normal(0, 0.5, days), index=idx)
    X = pd.DataFrame({
        "roll_mean_28": pd.Series(level, index=idx).shift(2),
        "lag_7": y.shift(7),
        "day_of_week": idx.dayofweek.astype("int32"),
        "holiday_type": holiday,
        "days_from_new_year": np.nan,
        "is_election_day": 0, "is_day_before_holiday": 0, "is_day_after_holiday": 0,
    }, index=idx)
    for column in ("roll_mean_7", "same_weekday_mean", "same_weekday_median", "lag_2"):
        X[column] = X["roll_mean_28"] if column.startswith("roll") or column == "lag_2" else X["lag_7"]
    return X, y


@pytest.mark.parametrize("name", list(C.SPECS))
def test_every_specification_samples_parameters_fits_and_predicts(name):
    X, y = frame(days=300)
    spec = C.SPECS[name]
    params = spec.space(optuna.create_study().ask())
    columns = ["lag_7", "day_of_week", "holiday_type", "days_from_new_year"]
    model = C.model_factory(name, params, X, columns, seed=0)().fit(X.iloc[30:250], y.iloc[30:250])
    forecast = model.predict(X.iloc[250:])
    assert forecast.shape == (50,) and np.isfinite(forecast).all()
    assert 1 <= spec.rank <= 3


def test_gaussian_process_space_is_enumerated():
    assert C.SPECS["gaussian process"].grid == {"kernel": list(C.GP_KERNELS)}


class Fixed:
    """A model that returns a fixed function of the target, for testing combinations."""

    def __init__(self, noise, seed):
        self.noise, self.seed = noise, seed

    def fit(self, X, y):
        return self

    def predict(self, X):
        rng = np.random.default_rng(self.seed + len(X))
        return X["truth"].to_numpy() + rng.normal(0, self.noise, len(X))


def test_stacking_weights_the_accurate_member_and_averaging_is_equal():
    idx = pd.date_range("2020-01-01", periods=600, freq="D")
    truth = pd.Series(np.random.default_rng(1).normal(40, 3, 600), index=idx)
    X = pd.DataFrame({"truth": truth})
    members = {"good": lambda: Fixed(0.1, 1), "poor": lambda: Fixed(3.0, 2)}
    stack = ModelCombination(members, "stacking").fit(X, truth)
    assert stack.weights_["good"] > 0.9 and stack.weights_["poor"] < 0.1
    assert np.mean(np.abs(stack.predict(X) - truth)) < 0.2
    average = ModelCombination(members, "average").fit(X, truth)
    assert average.weights_.tolist() == [0.5, 0.5]


def test_combination_rejects_unordered_rows_and_bad_methods():
    idx = pd.date_range("2020-01-01", periods=60, freq="D")
    X = pd.DataFrame({"truth": np.arange(60.0)}, index=idx)
    members = {"a": lambda: Fixed(0.1, 1), "b": lambda: Fixed(0.1, 2)}
    with pytest.raises(ValueError):
        ModelCombination(members, "stacking").fit(X.iloc[::-1], X["truth"].iloc[::-1])
    with pytest.raises(ValueError):
        ModelCombination(members, "median")
    with pytest.raises(ValueError):
        ModelCombination({"a": members["a"]}, "average")


def test_model_factory_rejects_unknown_devices_and_lists_gpu_models():
    X, _ = frame(days=60)
    with pytest.raises(ValueError):
        C.model_factory("xgboost", {}, X, ["lag_7"], seed=0, device="tpu")
    assert set(C.GPU_MODELS) <= set(C.SPECS)


@pytest.mark.parametrize("name", [n for n, s in C.SPECS.items() if s.rank == 3 and n != "gaussian process"])
def test_every_weighted_complex_model_accepts_rare_day_weights(name):
    from lankagrid.models.weighting import RareDayWeighting

    X, y = frame(days=300)
    X["is_election_day"] = 0
    params = C.SPECS[name].space(optuna.create_study().ask())
    columns = ["lag_7", "day_of_week", "holiday_type", "days_from_new_year"]
    model = RareDayWeighting(C.model_factory(name, params, X, columns, seed=0)(), "balanced")
    forecast = model.fit(X.iloc[30:250], y.iloc[30:250]).predict(X.iloc[250:])
    assert forecast.shape == (50,) and np.isfinite(forecast).all()
