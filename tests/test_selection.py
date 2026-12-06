import numpy as np
import pandas as pd
import pytest

from lankagrid.models import selection as S


def synthetic(days=900, seed=0):
    idx = pd.date_range("2020-01-01", periods=days, freq="D")
    rng = np.random.default_rng(seed)
    signal = rng.normal(0, 1, days)
    X = pd.DataFrame({
        "signal": signal,
        "signal_copy": signal + rng.normal(0, 0.01, days),
        "noise": rng.normal(0, 1, days),
        "day_of_week": idx.dayofweek.astype("int32"),
        "holiday_type": pd.Categorical(np.where(rng.random(days) < 0.05, "poya", "none"), categories=["none", "poya"]),
        "rare_flag": (np.arange(days) == 5).astype(int),
        "days_from_new_year": np.where(rng.random(days) < 0.05, 1.0, np.nan),
    }, index=idx)
    z = pd.Series(1 + 0.1 * signal - 0.2 * (X["holiday_type"] == "poya") + 0.03 * (X["day_of_week"] == 6)
                  + rng.normal(0, 0.02, days), index=idx)
    return X, z


def test_quality_screen_flags_near_constant_and_missing_but_respects_design():
    X, _ = synthetic()
    table = S.quality_screen(X, S.SelectionConfig(), missing_by_design=("days_from_new_year",))
    assert table.loc["rare_flag", "near constant"] and not table.loc["signal", "near constant"]
    assert not table.loc["days_from_new_year", "too many missing"]
    assert S.quality_screen(X, S.SelectionConfig()).loc["days_from_new_year", "too many missing"]


def test_redundancy_pairs_and_resolution_keep_the_more_relevant_feature():
    X, z = synthetic()
    pairs = S.spearman_pairs(X[["signal", "signal_copy", "noise"]], 0.95)
    assert len(pairs) == 1
    dropped = S.resolve_redundancy(pairs, pd.Series({"signal": 0.9, "signal_copy": 0.5}))
    assert dropped == {"signal_copy": "signal"}


def test_vif_is_high_for_collinear_features():
    X, _ = synthetic()
    v = S.vif(X[["signal", "signal_copy", "noise"]])
    assert v["signal"] > 100 and v["noise"] < 2


def test_mutual_information_ranks_signal_above_noise():
    X, z = synthetic()
    mi = S.mutual_information(X[["signal", "noise", "holiday_type"]], z, seed=0)
    assert mi["signal"] > mi["noise"] and mi["holiday_type"] > mi["noise"]


def test_source_feature_maps_encoded_names():
    features = ["day_of_week", "days_from_new_year", "lag_7", "lag_7_rel"]
    assert S.source_feature("day_of_week_6", features) == "day_of_week"
    assert S.source_feature("missingindicator_lag_7_rel", features) == "lag_7_rel"
    assert S.source_feature("lag_7", features) == "lag_7"
    with pytest.raises(ValueError):
        S.source_feature("unknown", features)


def test_fold_selection_keeps_signal_and_holiday_and_drops_noise():
    X, z = synthetic()
    table = S.fold_selection(X[["signal", "noise", "holiday_type", "day_of_week"]], z, S.SelectionConfig(), seed=0)
    assert table.loc["signal", "selected"] and table.loc["holiday_type", "selected"]
    assert table.loc["signal", "significant"]
    assert not table.loc["noise", "significant"]


def test_permutation_scores_need_enough_rows():
    X, z = synthetic(days=200)
    with pytest.raises(ValueError):
        S.permutation_scores(X[["signal"]], z, S.SelectionConfig(), seed=0)


def test_stability_requires_four_of_five_folds():
    def fold(lasso, perm):
        return pd.DataFrame({"selected by Lasso": lasso, "significant": perm,
                             "selected": [a or b for a, b in zip(lasso, perm)]}, index=["a", "b"])
    selections = {i: fold([i < 4, i < 3], [False, False]) for i in range(5)}
    table = S.stability(selections, S.SelectionConfig())
    assert table.loc["a", "stable"] and not table.loc["b", "stable"]
    assert table.loc["a", "selected share"] == 0.8


def test_population_stability_detects_a_level_shift_only():
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(0, 1, 2000))
    assert S.population_stability(base, pd.Series(rng.normal(0, 1, 500))) < 0.05
    assert S.population_stability(base, pd.Series(rng.normal(1.5, 1, 500))) > 0.25
    flags = pd.Series((rng.random(2000) < 0.1).astype(int))
    assert S.population_stability(flags, pd.Series((rng.random(500) < 0.1).astype(int))) < 0.05


def test_drift_screen_compares_last_holdout_with_earlier_rows():
    X, _ = synthetic()
    X = X.assign(trend=np.arange(len(X), dtype=float))
    psi = S.drift_screen(X[["signal", "trend"]], S.SelectionConfig())
    assert psi["trend"] > 1 and psi["signal"] < 0.1


def test_decision_table_applies_rules_in_order_and_keeps_units():
    names = ["good", "drifting", "dup", "dup_weak", "weak", "doy_sin", "doy_cos", "gappy"]
    quality = pd.DataFrame({"missing share": 0.0, "too many missing": False}, index=names)
    quality.loc["gappy", ["missing share", "too many missing"]] = [0.5, True]
    psi = pd.DataFrame(0.01, index=names, columns=range(1, 6))
    psi.loc["drifting"] = 0.5
    pairs = pd.Series({("dup", "dup_weak"): 5, ("good", "weak"): 2})
    relevance = pd.Series({"good": 0.5, "dup": 0.4, "dup_weak": 0.1, "weak": 0.01, "doy_sin": 0.1, "doy_cos": 0.0})
    stable = pd.DataFrame({"selected share": [1.0, 1.0, 1.0, 1.0, 0.2, 1.0, 0.4, 1.0]}, index=names)
    table = S.decision_table(quality, psi, pairs, relevance, stable, 5, S.SelectionConfig())
    assert table.loc["good", "decision"] == "keep" and table.loc["dup", "decision"] == "keep"
    assert table.loc["drifting", "reason"].startswith("drift")
    assert table.loc["dup_weak", "reason"] == "redundant with dup"
    assert table.loc["weak", "reason"].startswith("not stable")
    assert table.loc["gappy", "reason"].startswith("quality")
    assert table.loc["doy_cos", "decision"] == "keep" and table.loc["doy_cos", "note"] == "kept with its pair"


def test_redundancy_counts_over_folds():
    p = pd.DataFrame({"feature a": ["a"], "feature b": ["b"], "abs Spearman": [0.99]})
    counts = S.redundancy_counts({1: p, 2: p, 3: p.iloc[0:0]})
    assert counts[("a", "b")] == 2


def test_backward_group_elimination_removes_only_groups_that_help_every_model():
    harmful, neutral = ["h1", "h2"], ["n1"]

    def score(columns):
        penalty = 0.1 * len(set(harmful) & set(columns))
        noise = pd.Series([0.01, -0.01, 0.01, -0.01, 0.0]) if "n1" in columns else 0.0
        return {"ridge": pd.Series(1.0 + penalty, index=range(5)) + noise,
                "gbm": pd.Series(2.0 + penalty, index=range(5))}

    final, history = S.backward_group_elimination(["a", "h1", "h2", "n1"], {"harmful": harmful, "neutral": neutral,
                                                                            "core": ["a"]}, score, min_folds=4)
    assert final == ["a", "n1"]
    assert history.loc[(history["round"] == 1) & (history["group"] == "harmful"), "qualifies"].item()
    assert not history.loc[history["group"] == "neutral", "qualifies"].any()


def test_decision_table_resolves_redundancy_among_stable_features_and_keeps_units_whole():
    names = ["a", "b", "c", "doy_sin", "doy_cos"]
    quality = pd.DataFrame({"missing share": 0.0, "too many missing": False}, index=names)
    psi = pd.DataFrame(0.01, index=names, columns=range(1, 6))
    psi.loc["doy_sin"] = 0.5
    # a is more relevant than b but unstable, so b must survive its redundant pair with a
    pairs = pd.Series({("a", "b"): 5, ("b", "c"): 5})
    relevance = pd.Series({"a": 0.9, "b": 0.5, "c": 0.4, "doy_sin": 0.1, "doy_cos": 0.1})
    stable = pd.DataFrame({"selected share": [0.2, 1.0, 1.0, 1.0, 1.0]}, index=names)
    table = S.decision_table(quality, psi, pairs, relevance, stable, 5, S.SelectionConfig())
    assert table.loc["a", "reason"].startswith("not stable")
    assert table.loc["b", "decision"] == "keep" and table.loc["c", "reason"] == "redundant with b"
    assert table.loc["doy_sin", "reason"].startswith("drift")
    assert table.loc["doy_cos", "reason"] == "removed with its pair doy_sin"
    reversed_pairs = pd.Series({("b", "c"): 5, ("a", "b"): 5})
    again = S.decision_table(quality, psi, reversed_pairs, relevance, stable, 5, S.SelectionConfig())
    assert again["reason"].equals(table["reason"])


def test_backward_group_elimination_never_empties_the_set_and_respects_min_gain():
    def score(columns):
        return {"m": pd.Series(1.0 - 0.001 * ("x" not in columns), index=range(5))}

    final, history = S.backward_group_elimination(["x"], {"all": ["x"]}, score, min_folds=4)
    assert final == ["x"] and history.empty
    final, _ = S.backward_group_elimination(["x", "y"], {"x": ["x"]}, score, min_folds=4, min_gain=0.01)
    assert final == ["x", "y"]
    final, _ = S.backward_group_elimination(["x", "y"], {"x": ["x"]}, score, min_folds=4)
    assert final == ["y"]
