import pandas as pd

from lankagrid.models.comparison import comparison_table


def test_table_ranks_models_by_error_and_reports_skill_over_the_baseline():
    rows = [(m, f, a, a + e) for m, e in (("weekday mean", 2.0), ("good", 1.0)) for f in (1, 2) for a in (10.0, 20.0, 30.0)]
    table = comparison_table(pd.DataFrame(rows, columns=["model", "fold", "actual", "forecast"]),
                             {"weekday mean": 0, "good": 3})
    assert list(table["model"]) == ["good", "weekday mean"]
    assert table.loc[0, "MAE"] == 1.0 and table.loc[0, "skill"] == 0.5 and table.loc[1, "skill"] == 0.0
    assert {"RMSE", "MAPE", "R2", "rank"} <= set(table.columns)


def test_a_frozen_combination_predicts_like_the_fitted_one():
    import numpy as np

    from lankagrid.models.ensemble import ModelCombination, freeze

    class Scaled:
        def __init__(self, k):
            self.k = k

        def fit(self, X, y):
            return self

        def predict(self, X):
            return X["a"].to_numpy() * self.k

    index = pd.date_range("2020-01-01", periods=80)
    X = pd.DataFrame({"a": np.arange(80.0)}, index=index)
    y = pd.Series(np.arange(80.0) * 1.5, index=index)
    model = ModelCombination({"one": lambda: Scaled(1.0), "two": lambda: Scaled(2.0)}, "stacking").fit(X, y)
    frozen = freeze(model)
    assert np.allclose(frozen.predict(X), model.predict(X))


def test_freezing_drops_members_without_weight_and_keeps_the_forecasts():
    import numpy as np

    from lankagrid.models.ensemble import ModelCombination, freeze

    class Scaled:
        def __init__(self, k):
            self.k = k

        def fit(self, X, y):
            return self

        def predict(self, X):
            return X["a"].to_numpy() * self.k

    index = pd.date_range("2020-01-01", periods=80)
    X = pd.DataFrame({"a": np.arange(80.0)}, index=index)
    y = pd.Series(np.arange(80.0) * 1.5, index=index)
    model = ModelCombination({"one": lambda: Scaled(1.0), "two": lambda: Scaled(2.0)}, "stacking").fit(X, y)
    model.weights_ = pd.Series({"one": 0.25, "two": 0.0})
    frozen = freeze(model)
    assert list(frozen.fitted) == ["one"] and np.allclose(frozen.predict(X), model.predict(X))
