import json

from lankagrid.models import benchmark as B


def tuned_models():
    complex_models = ["random forest", "extra trees", "bagged trees", "adaboost", "xgboost", "lightgbm", "catboost",
                      "svr", "gaussian process"]
    models = {name: {"rank": 3, "params": {"a": 1}} for name in complex_models}
    models.update({"ridge": {"rank": 1, "params": {"alpha": 1.0}}, "weekday mean": {"rank": 0},
                   "stacking of complex models": {"rank": 4, "members": complex_models}})
    return models


def test_experiments_cover_only_variants_of_the_tuned_complex_models():
    jobs = B.experiment_jobs(tuned_models())
    names = [label for label, _, _ in jobs]
    assert len(names) == len(set(names)) == 16 + 3 + 8  # weighting, seed bagging, best trials
    assert {model for _, _, model in jobs} <= set(tuned_models()) - {"ridge", "weekday mean",
                                                                      "stacking of complex models"}
    assert not any(model in B.UNWEIGHTED for _, kind, model in jobs if kind in ("balanced", "square root"))
    assert {model for _, kind, model in jobs if kind == "seeds"} == set(B.SEED_BAGGED)
    assert "gaussian process (best 5 trials)" not in names


def test_a_run_record_is_added_only_when_models_were_trained(tmp_path):
    path = tmp_path / "run.json"
    info = {"cpu_threads": 2, "gpu": None, "platform": "linux", "total_seconds": 12.0, "models": {}}
    B._record(path, dict(info), ["svr"], workers=2)
    B._record(path, dict(info, total_seconds=0.4), [], workers=2)
    saved = json.loads(path.read_text())
    assert len(saved["runs"]) == 1 and saved["runs"][0]["models_trained"] == ["svr"]
    assert saved["total_seconds"] == 12.0  # an empty run does not overwrite the duration of the last training


def test_variants_and_candidates_are_saved_in_separate_folders():
    assert B.EXPERIMENTS != B.OUT and B.EXPERIMENTS.parent == B.OUT.parent
