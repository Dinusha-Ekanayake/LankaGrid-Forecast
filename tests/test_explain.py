import json

import numpy as np
import pandas as pd
import pytest

from lankagrid.models import explain as E
from lankagrid.serving import ROOT


class UsesOnlyA:
    def predict(self, X):
        return 2.0 * X["a"].to_numpy()


def frame(n=200, seed=1):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    return X, pd.Series(2.0 * X["a"].to_numpy())


def test_every_selected_feature_belongs_to_one_group():
    features = json.loads((ROOT / "models" / "selected_features.json").read_text())["features"]
    groups = E.groups_for(features)
    assert sorted(f for cols in groups.values() for f in cols) == sorted(features)


def test_a_feature_without_a_group_is_refused():
    with pytest.raises(ValueError):
        E.groups_for(["lag_2", "new_feature"])


def test_only_the_used_feature_matters_globally():
    X, y = frame()
    out = E.permutation_importance(UsesOnlyA(), X, y, {"A": ["a"], "B": ["b"]}, repeats=5)
    assert out.index[0] == "A" and out.loc["A", "mae_rise_gwh"] > 1 and out.loc["B", "mae_rise_gwh"] == 0
    assert out.attrs["base_mae_gwh"] == 0


def test_local_drivers_measure_the_change_against_reference_days():
    X, _ = frame()
    row = pd.DataFrame({"a": [3.0], "b": [5.0]})
    out = E.drivers(UsesOnlyA(), row, X, {"A": ["a"], "B": ["b"]})
    assert out["A"] == pytest.approx(6.0 - 2.0 * X["a"].mean()) and out["B"] == 0
    assert E.describe(out, top=1) == [f"A raised the forecast by {out['A']:.2f} GWh."]
