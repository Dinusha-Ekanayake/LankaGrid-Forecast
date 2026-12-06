"""Benchmark of every forecasting model under one protocol.

Protocol, identical for every learned model:
- the five expanding folds of configs/training.json, the ratio target and the features saved in
  models/selected_features.json by the feature selection;
- hyperparameters searched by Optuna (TPE sampler, fixed seed, 10 random start trials) with the same number
  of trials per model, minimising the mean validation MAE over the five folds. A model whose search space is
  small and discrete (the Gaussian process kernel) is enumerated exhaustively instead;
- the best parameters are refitted on each fold and their validation forecasts saved.
Model combinations (equal weight average and stacking) use the tuned single complex models as members. The
seasonal ARIMA baseline selects its order by AIC within each fold. Rule based baselines need no fit.
Models are tuned in parallel processes on the CPU. The locked test year is never read.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import metadata
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports" / "benchmark"
# Most expensive first, so the slowest studies do not run alone at the end of the benchmark.
COST_ORDER = ("gaussian process", "adaboost", "random forest", "catboost", "extra trees", "lightgbm", "xgboost",
              "svr", "decision tree", "ridge")
# Identifies the tuning protocol. A saved result is reused only when it was produced under the same protocol.
PROTOCOL = "tpe-10-start, median pruning after fold 2, gpu boosting"
RULE_BASED = {"weekly naive": "lag_7", "weekday mean": "same_weekday_mean", "weekday median": "same_weekday_median"}


def load():
    import pandas as pd

    from lankagrid.models import evaluate as E
    from lankagrid.models import features as F
    from lankagrid.models import split as S
    from lankagrid.models.config import TrainingConfig

    cfg = TrainingConfig.from_json(ROOT / "configs" / "training.json")
    csv = ROOT / "data" / "processed" / "lka_daily_generation.csv"
    selection = json.loads((ROOT / "models" / "selected_features.json").read_text())
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    if digest != selection["dataset_sha256"]:
        raise RuntimeError("the dataset differs from the one the features were selected on")
    df = pd.read_csv(csv, parse_dates=["date"], index_col="date")
    fs = F.build_features(df, F.load_elections(ROOT / "data" / "external" / "sri_lanka_elections.csv"), cfg.features)
    trusted = fs.target.dropna().index
    folds = S.expanding_folds(trusted, cfg.split)
    return dict(cfg=cfg, X=fs.features, y=fs.target, history=fs.history, folds=folds,
                scales=E.fold_scales(fs.target, folds), features=selection["features"], digest=digest)


def save_forecasts(name: str, preds) -> None:
    path = OUT / "forecasts" / f"{name.replace(' ', '_')}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    preds.assign(model=name).to_csv(path, float_format="%.6f")


def gpu_name() -> str | None:
    """Name of the NVIDIA GPU visible to CUDA, or None when there is none."""
    if shutil.which("nvidia-smi") is None:
        return None
    query = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    name = query.stdout.strip().splitlines()[0] if query.returncode == 0 and query.stdout.strip() else None
    return name


def _slug(name: str) -> str:
    return name.replace(" ", "_")


def save_summary(item: dict, budget: int) -> dict:
    """Record a finished model at once, so that an interrupted run can resume without repeating it."""
    path = OUT / "summaries" / f"{_slug(item['model'])}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**item, "trial_budget": budget, "protocol": PROTOCOL}, indent=1, default=str) + "\n")
    return item


def completed(budget: int) -> dict:
    """Summaries of models already finished under the same trial budget, with their forecasts on disk."""
    done = {}
    for path in sorted((OUT / "summaries").glob("*.json")):
        item = json.loads(path.read_text())
        same = item.get("trial_budget") == budget and item.get("protocol") == PROTOCOL
        if (same or item["rank"] == 0) and (OUT / "forecasts" / f"{path.stem}.csv").exists():
            done[item["model"]] = item
    return done


def tune(name: str, trials: int, threads: int, device: str = "cpu") -> dict:
    """Run one Optuna study for one model, then refit its best parameters and save the forecasts.

    Each trial is scored fold by fold. After the second fold a trial whose running mean MAE is worse than the
    median of earlier trials at the same fold is stopped (median pruning), which saves computation without
    changing how the best trial is chosen: only trials scored on all folds can be best.
    """
    import numpy as np
    import optuna

    from lankagrid.models import evaluate as E
    from lankagrid.models.candidates import SPECS, model_factory

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = load()
    spec, seed = SPECS[name], data["cfg"].seed
    if spec.grid:
        sampler = optuna.samplers.GridSampler(spec.grid, seed=seed)
        n_trials = len(list(product(*spec.grid.values())))
    else:
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=10)
        n_trials = trials
    pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1)

    def run(params):
        factory = model_factory(name, params, data["X"], data["features"], seed, threads, device)
        return E.cross_validate(factory, data["X"], data["y"], data["folds"])

    def objective(trial):
        params = spec.space(trial)
        factory = model_factory(name, params, data["X"], data["features"], seed, threads, device)
        scores = []
        for i, fold in enumerate(data["folds"], start=1):
            preds = E.cross_validate(factory, data["X"], data["y"], [fold])
            scores.append(float((preds["forecast"] - preds["actual"]).abs().mean()))
            trial.set_user_attr(f"fold {i} MAE", scores[-1])
            trial.report(float(np.mean(scores)), step=i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    started = time.time()
    study = optuna.create_study(study_name=name, direction="minimize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials)
    best = study.best_trial
    save_forecasts(name, run(best.params))
    trials_table = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "duration", "state"))
    trials_table.assign(model=name).to_csv(OUT / "trials" / f"{name.replace(' ', '_')}.csv", index=False)
    pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    return save_summary({"model": name, "rank": spec.rank, "trials": len(study.trials), "pruned": pruned,
                         "best_trial": best.number,
                         "cv_mae": best.value, "params": best.params, "seconds": round(time.time() - started, 1),
                         "sampler": type(sampler).__name__, "device": device}, trials)


def combinations(tuned: dict, threads: int) -> list[dict]:
    """Equal weight average and stacking of the tuned single complex models, each on the device it was tuned on."""
    from lankagrid.models import evaluate as E
    from lankagrid.models.candidates import SPECS, model_factory
    from lankagrid.models.ensemble import ModelCombination

    data = load()
    seed = data["cfg"].seed
    members = {name: model_factory(name, info["params"], data["X"], data["features"], seed, threads,
                                   info.get("device", "cpu"))
               for name, info in tuned.items() if SPECS[name].rank == 3}
    results = []
    for method, label in (("average", "average of complex models"), ("stacking", "stacking of complex models")):
        started, fitted = time.time(), []

        def factory():
            model = ModelCombination(members, method)
            fitted.append(model)
            return model

        save_forecasts(label, E.cross_validate(factory, data["X"], data["y"], data["folds"]))
        weights = {i: m.weights_.round(4).to_dict() for i, m in enumerate(fitted, start=1)}
        results.append({"model": label, "rank": 4, "members": list(members), "weights_by_fold": weights,
                        "seconds": round(time.time() - started, 1)})
    return results


def classical(budget: int) -> list[dict]:
    """Rule based baselines and the seasonal ARIMA baseline."""
    from lankagrid.models import evaluate as E
    from lankagrid.models.baselines import HistoryBaseline
    from lankagrid.models.sarimax import SarimaxForecaster, calendar_regressors, usable_history

    data = load()
    results = []
    for name, column in RULE_BASED.items():
        save_forecasts(name, E.cross_validate(lambda c=column: HistoryBaseline(c), data["X"], data["y"], data["folds"]))
        results.append(save_summary({"model": name, "rank": 0}, budget))
    started, fitted = time.time(), []
    log_history, regressors = usable_history(data["history"]), calendar_regressors(data["X"])

    def factory():
        model = SarimaxForecaster(log_history, regressors)
        fitted.append(model)
        return model

    save_forecasts("seasonal arima", E.cross_validate(factory, data["X"], data["y"], data["folds"]))
    results.append(save_summary({"model": "seasonal arima", "rank": 1, "seconds": round(time.time() - started, 1),
                                 "order_by_fold": {i: [list(o) for o in m.order_] for i, m in enumerate(fitted, 1)}},
                                budget))
    return results


def run_benchmark(trials: int = 40, workers: int = 6, threads: int = 1, models: list[str] | None = None,
                  log: Callable[[str], None] | None = None, resume: bool = True, gpu: bool = True) -> dict:
    """Tune every model in parallel, then the combinations. Saves forecasts, trials and benchmark.json.

    With resume, models already finished under the same trial budget (for example before an interruption)
    are loaded from reports/benchmark/summaries instead of being tuned again, and the log says so.
    workers x threads sets the CPU load. The default (6 of the 20 threads of the laptop CPU, with XGBoost and
    CatBoost trained on the GPU when gpu is set) keeps a long run within the laptop's thermal limits.
    """
    from lankagrid.models.candidates import GPU_MODELS, SPECS

    log = log or (lambda message: print(message, flush=True))
    names = sorted(models or list(SPECS), key=lambda n: COST_ORDER.index(n) if n in COST_ORDER else len(COST_ORDER))
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = str(threads)  # inherited by the worker processes, avoids oversubscription
    src = str(ROOT / "src")
    os.environ["PYTHONPATH"] = os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    for folder in ("forecasts", "trials", "summaries"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)

    started = time.time()
    results = completed(trials) if resume else {}
    for name in results:
        log(f"{name:28s} loaded from a completed earlier run")
    classical_names = [*RULE_BASED, "seasonal arima"]
    # Fresh worker processes (spawn) on every platform: forking a notebook kernel is unsafe with CUDA libraries.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = []
        if not all(name in results for name in classical_names):
            jobs.append(pool.submit(classical, trials))  # the seasonal ARIMA is long, so it starts first
        jobs += [pool.submit(tune, name, trials, threads, "cuda" if gpu and name in GPU_MODELS else "cpu")
                 for name in names if name not in results]
        for job in as_completed(jobs):
            result = job.result()
            for item in result if isinstance(result, list) else [result]:
                results[item["model"]] = item
                log(f"{item['model']:28s} finished after {time.time() - started:6.0f} s")
    learned = {k: v for k, v in results.items() if "params" in v}
    combined = ("average of complex models", "stacking of complex models")
    if not all(name in results for name in combined):
        for item in combinations(learned, threads=workers * threads):
            results[item["model"]] = save_summary(item, trials)
            log(f"{item['model']:28s} finished after {time.time() - started:6.0f} s")

    data = load()
    info = {"protocol": {"trials_per_model": trials, "sampler": "TPE, 10 random start trials",
                         "pruning": "median pruning of the running mean MAE after fold 2, from trial 11",
                         "objective": "mean validation MAE over the folds (GWh)", "seed": data["cfg"].seed,
                         "folds": len(data["folds"]), "target": "ratio", "features": data["features"]},
            "dataset_sha256": data["digest"], "cpu_threads": os.cpu_count(), "gpu": gpu_name() if gpu else None,
            "platform": sys.platform, "workers": workers,
            "threads_per_model": threads, "gpu_models": list(GPU_MODELS) if gpu else [], "total_seconds": round(time.time() - started, 1),
            "versions": {"python": sys.version.split()[0],
                         **{p: metadata.version(p) for p in ("optuna", "scikit-learn", "xgboost", "lightgbm",
                                                             "catboost", "statsmodels")}},
            "models": results}
    (OUT / "benchmark.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    return info


def load_results() -> tuple[dict, "pd.DataFrame"]:
    """benchmark.json and all saved validation forecasts (one row per model and day)."""
    import pandas as pd

    info = json.loads((OUT / "benchmark.json").read_text())
    forecasts = pd.concat(pd.read_csv(p, parse_dates=["date"], index_col="date")
                          for p in sorted((OUT / "forecasts").glob("*.csv")))
    return info, forecasts
