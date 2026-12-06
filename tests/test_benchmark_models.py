import numpy as np
import optuna
import pandas as pd
import pytest
from statsmodels.tsa.statespace.sarimax import SARIMAX

from lankagrid.models import candidates as C
from lankagrid.models.ensemble import ModelCombination
from lankagrid.models.sarimax import SarimaxForecaster, calendar_regressors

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


def sarimax_inputs(days=200):
    X, y = frame(days=days, seed=3)
    return X, y, np.log(y), calendar_regressors(X)


def test_sarimax_two_step_forecast_matches_statsmodels():
    X, y, log_y, regs = sarimax_inputs()
    model = SarimaxForecaster(log_y, regs, orders=(((1, 1, 1), (0, 0, 0, 7)),)).fit(X.iloc[:150], y.iloc[:150])
    target_day = X.index[160]
    ours = model.predict(X.loc[[target_day]])[0]
    # Reference: statsmodels forecast two steps beyond the last observation it is given (day 158).
    endog = log_y.iloc[:159]
    reference = model.result_.apply(endog, exog=regs.iloc[:159][model.columns_], refit=False)
    expected = np.exp(reference.get_forecast(2, exog=regs.iloc[159:161][model.columns_]).predicted_mean.iloc[-1])
    assert ours == pytest.approx(expected, rel=1e-6)


def test_sarimax_forecast_ignores_data_after_t_minus_two():
    X, y, log_y, regs = sarimax_inputs()
    model = SarimaxForecaster(log_y, regs, orders=(((1, 1, 1), (0, 0, 0, 7)),)).fit(X.iloc[:150], y.iloc[:150])
    day = X.index[170]
    before = model.predict(X.loc[[day]])[0]
    corrupted = log_y.copy()
    corrupted.loc[day - pd.Timedelta(days=1):] += 5.0
    model.log_history = corrupted
    assert model.predict(X.loc[[day]])[0] == pytest.approx(before, rel=1e-9)


def test_model_factory_rejects_unknown_devices_and_lists_gpu_models():
    X, _ = frame(days=60)
    with pytest.raises(ValueError):
        C.model_factory("xgboost", {}, X, ["lag_7"], seed=0, device="tpu")
    assert set(C.GPU_MODELS) <= set(C.SPECS)
