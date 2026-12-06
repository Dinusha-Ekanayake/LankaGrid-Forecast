import numpy as np
import pandas as pd
import pytest

from lankagrid.models.ensemble import COMBINATIONS, GREEDY_ROUNDS, ModelCombination
from lankagrid.models.weighting import special_days


class Member:
    """Forecasts the truth with noise. The noise can differ on special days, and every fit is counted."""

    fits = 0

    def __init__(self, ordinary_noise, special_noise, seed):
        self.ordinary_noise, self.special_noise, self.seed = ordinary_noise, special_noise, seed

    def fit(self, X, y):
        Member.fits += 1
        return self

    def predict(self, X):
        rng = np.random.default_rng(self.seed + len(X))
        noise = np.where(special_days(X), self.special_noise, self.ordinary_noise)
        return X["truth"].to_numpy() + rng.normal(0, 1, len(X)) * noise


def calendar(days=900, special_every=5):
    idx = pd.date_range("2020-01-01", periods=days, freq="D")
    truth = pd.Series(np.random.default_rng(3).normal(40, 3, days), index=idx)
    holiday = np.where(np.arange(days) % special_every == 0, "poya", "none")
    X = pd.DataFrame({"truth": truth, "holiday_type": pd.Categorical(holiday), "days_from_new_year": np.nan,
                      "is_election_day": 0}, index=idx)
    return X, truth


def members():
    return {"good": lambda: Member(0.2, 0.2, 1), "poor": lambda: Member(3.0, 3.0, 2)}


def test_every_method_gives_non_negative_weights_that_sum_to_about_one():
    X, y = calendar()
    for method in COMBINATIONS:
        weights = ModelCombination(members(), method).fit(X, y).weights_
        values = np.asarray(weights, dtype=float)
        assert (values >= 0).all()
        assert np.allclose(np.atleast_2d(values.T).sum(axis=-1), 1.0, atol=0.05)


def test_greedy_selection_picks_the_accurate_member_in_steps_of_one_round():
    X, y = calendar()
    weights = ModelCombination(members(), "greedy selection").fit(X, y).weights_
    assert weights["good"] > 0.9
    assert np.allclose(weights * GREEDY_ROUNDS, np.round(weights * GREEDY_ROUNDS))


def test_weighted_average_favours_the_accurate_member_but_keeps_both():
    X, y = calendar()
    weights = ModelCombination(members(), "weighted average").fit(X, y).weights_
    assert weights["good"] > weights["poor"] > 0


def test_special_day_stacking_learns_separate_weights_for_each_kind_of_day():
    X, y = calendar()
    swap = {"ordinary expert": lambda: Member(0.2, 3.0, 1), "special expert": lambda: Member(3.0, 0.2, 2)}
    model = ModelCombination(swap, "special day stacking").fit(X, y)
    assert model.weights_.loc["ordinary expert", "ordinary"] > 0.9
    assert model.weights_.loc["special expert", "special"] > 0.9
    forecast = model.predict(X)
    assert np.mean(np.abs(forecast - y)) < 0.4  # each day is forecast by its expert


def test_special_day_stacking_uses_shared_weights_when_special_days_are_too_few():
    X, y = calendar(special_every=400)
    model = ModelCombination(members(), "special day stacking").fit(X, y)
    assert np.allclose(model.weights_["ordinary"], model.weights_["special"])


def test_a_shared_cache_fits_the_members_once_for_all_methods():
    X, y = calendar()
    cache = {}
    Member.fits = 0
    forecasts = [ModelCombination(members(), method, cache=cache).fit(X, y).predict(X) for method in COMBINATIONS]
    assert Member.fits == 2 * (3 + 1)  # three inner splits and one full fit, per member, once
    assert all(np.isfinite(f).all() for f in forecasts)


def test_unknown_methods_are_rejected():
    with pytest.raises(ValueError):
        ModelCombination(members(), "median")


def test_mean_of_models_averages_versions_and_needs_two():
    from lankagrid.models.ensemble import MeanOfModels

    X, y = calendar(days=60)
    versions = [lambda: Member(1.0, 1.0, 1), lambda: Member(1.0, 1.0, 2)]
    mean = MeanOfModels(versions).fit(X, y)
    expected = (mean.fitted_[0].predict(X) + mean.fitted_[1].predict(X)) / 2
    assert np.allclose(mean.predict(X), expected)
    assert mean.fallback_mask_.shape == (60,) and not mean.fallback_mask_.any()
    with pytest.raises(ValueError):
        MeanOfModels(versions[:1])


def test_best_trials_reads_the_best_complete_trials_with_python_types(tmp_path, monkeypatch):
    from lankagrid.models import benchmark as B

    (tmp_path / "trials").mkdir()
    pd.DataFrame({"number": range(7), "value": [1.5, 1.2, 1.1, 1.4, 1.3, 1.6, 0.9],
                  "params_n_estimators": [100, 200, 300, 400, 500, 600, 700],
                  "params_loss": ["linear"] * 7,
                  "state": ["COMPLETE"] * 6 + ["PRUNED"]}).to_csv(tmp_path / "trials" / "toy_model.csv", index=False)
    monkeypatch.setattr(B, "OUT", tmp_path)
    best = B.best_trials("toy model", count=3)
    assert [b["n_estimators"] for b in best] == [300, 200, 500]  # the pruned trial is ignored
    assert type(best[0]["n_estimators"]) is int and best[0]["loss"] == "linear"
    with pytest.raises(RuntimeError):
        B.best_trials("toy model", count=7)


def test_best_trials_keeps_integer_parameters_when_every_parameter_is_numeric(tmp_path, monkeypatch):
    from lankagrid.models import benchmark as B

    (tmp_path / "trials").mkdir()
    pd.DataFrame({"number": range(3), "value": [1.3, 1.1, 1.2], "params_max_depth": [16, 12, 8],
                  "params_max_features": [0.5, 0.7, 0.9],
                  "state": ["COMPLETE"] * 3}).to_csv(tmp_path / "trials" / "forest.csv", index=False)
    monkeypatch.setattr(B, "OUT", tmp_path)
    best = B.best_trials("forest", count=2)
    assert [b["max_depth"] for b in best] == [12, 8]
    assert all(type(b["max_depth"]) is int and type(b["max_features"]) is float for b in best)
