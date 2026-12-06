"""Benchmark of every forecasting model under one protocol.

Protocol, identical for every learned model:
- the five expanding folds of configs/training.json, the ratio target and the features saved in
  models/selected_features.json by the feature selection;
- hyperparameters searched by Optuna (TPE sampler, fixed seed, 10 random start trials) with the same number
  of trials per model, minimising the mean validation MAE over the five folds. A model whose search space is
  small and discrete (the Gaussian process kernel) is enumerated exhaustively instead;
- the best parameters are refitted on each fold and their validation forecasts saved.
Model combinations (equal and inverse error weighted averages, stacking, greedy ensemble selection and special
day stacking, see ensemble.py) use the tuned single complex models as members. Rule based baselines need no
fit. run_benchmark trains these candidate models and writes reports/benchmark (notebook 05).

run_experiments refits variants of the tuned models and writes reports/experiments (notebook 06). The variants
are experiments, not candidates for selection: every complex model that accepts sample weights under the two
rare day weighting schemes of weighting.py, seed bagging of the gradient boosting models and the mean of the
best tuning trials of each complex model. Each variant reuses the tuned parameters of its model.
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
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib import metadata
from itertools import product
from pathlib import Path
from queue import Empty

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports" / "benchmark"
EXPERIMENTS = ROOT / "reports" / "experiments"
# Most expensive first, so the slowest studies do not run alone at the end of the benchmark.
COST_ORDER = ("gaussian process", "adaboost", "random forest", "bagged trees", "catboost", "extra trees",
              "lightgbm", "xgboost", "svr", "decision tree", "ridge")
# Identifies the tuning protocol. A saved result is reused only when it was produced under the same protocol.
PROTOCOL = "tpe-10-start, median pruning after fold 2, gpu boosting"
RULE_BASED = {"weekly naive": "lag_7", "weekday mean": "same_weekday_mean", "weekday median": "same_weekday_median"}
COMBINATION_LABELS = {"average": "average of complex models",
                      "weighted average": "weighted average of complex models",
                      "stacking": "stacking of complex models",
                      "greedy selection": "greedy selection of complex models",
                      "special day stacking": "special day stacking of complex models"}
COMBINED = tuple(COMBINATION_LABELS.values())
UNWEIGHTED = ("gaussian process",)  # complex models whose fit does not accept sample weights
SEED_BAGGED = ("xgboost", "lightgbm", "catboost")  # models whose fit depends most on the random seed
SEED_COUNT = 5
TOP_TRIALS = 5
NO_TOP_TRIALS = ("gaussian process",)  # its four kernel options are not a ranking of nearby parameter sets


def weighted_name(model: str, scheme: str) -> str:
    return f"{model} ({scheme} weights)"


def seed_bagged_name(model: str) -> str:
    return f"{model} ({SEED_COUNT} seeds)"


def top_trials_name(model: str) -> str:
    return f"{model} (best {TOP_TRIALS} trials)"


REPORT_EVERY = 5        # trials between progress messages of one study
HEARTBEAT_SECONDS = 120  # longest silence before the log lists the models still running
POLL_SECONDS = 2


def _say(progress, message: str) -> None:
    """Send a progress message from a worker process to the main process, if a queue was given."""
    if progress is not None:
        progress.put(message)


def progress_callback(name: str, n_trials: int, progress, started: float, every: int = REPORT_EVERY):
    """An Optuna callback that reports the trial count and the best mean MAE so far every few trials."""
    import optuna

    def report(study, trial) -> None:
        done = len(study.trials)
        if done % every and done != n_trials:
            return
        complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        best = f"best MAE {min(t.value for t in complete):.3f} GWh" if complete else "no complete trial yet"
        _say(progress, f"{name:40s} trial {done:3d}/{n_trials}, {best}, {time.time() - started:5.0f} s")

    return report


def drain(progress) -> list[str]:
    """All messages waiting in the progress queue, without blocking."""
    messages = []
    while True:
        try:
            messages.append(progress.get_nowait())
        except Empty:
            return messages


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


def save_forecasts(name: str, preds, out: Path = OUT) -> None:
    path = out / "forecasts" / f"{name.replace(' ', '_')}.csv"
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


def save_summary(item: dict, budget: int, out: Path = OUT) -> dict:
    """Record a finished model at once, so that an interrupted run can resume without repeating it."""
    path = out / "summaries" / f"{_slug(item['model'])}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**item, "trial_budget": budget, "protocol": PROTOCOL}, indent=1, default=str) + "\n")
    return item


def completed(budget: int, out: Path = OUT) -> dict:
    """Summaries of models already finished under the same trial budget, with their forecasts on disk."""
    done = {}
    for path in sorted((out / "summaries").glob("*.json")):
        item = json.loads(path.read_text())
        same = item.get("trial_budget") == budget and item.get("protocol") == PROTOCOL
        if (same or item["rank"] == 0) and (out / "forecasts" / f"{path.stem}.csv").exists():
            done[item["model"]] = item
    return done


def tune(name: str, trials: int, threads: int, device: str = "cpu", progress=None) -> dict:
    """Run one Optuna study for one model, then refit its best parameters and save the forecasts.

    Each trial is scored fold by fold. After the second fold a trial whose running mean MAE is worse than the
    median of earlier trials at the same fold is stopped (median pruning), which saves computation without
    changing how the best trial is chosen: only trials scored on all folds can be best.
    progress is an optional queue that receives progress messages for the main process.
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
    _say(progress, f"{name:40s} started, {n_trials} trials on {device}")
    study = optuna.create_study(study_name=name, direction="minimize", sampler=sampler, pruner=pruner)
    every = 1 if spec.grid else REPORT_EVERY
    study.optimize(objective, n_trials=n_trials, callbacks=[progress_callback(name, n_trials, progress, started, every)])
    best = study.best_trial
    _say(progress, f"{name:40s} refitting the best trial on every fold")
    save_forecasts(name, run(best.params))
    trials_table = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "duration", "state"))
    trials_table.assign(model=name).to_csv(OUT / "trials" / f"{name.replace(' ', '_')}.csv", index=False)
    pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    return save_summary({"model": name, "rank": spec.rank, "trials": len(study.trials), "pruned": pruned,
                         "best_trial": best.number,
                         "cv_mae": best.value, "params": best.params, "seconds": round(time.time() - started, 1),
                         "sampler": type(sampler).__name__, "device": device}, trials)


def combinations(tuned: dict, threads: int, log: Callable[[str], None] | None = None) -> list[dict]:
    """Every combination method of ensemble.py on the tuned single complex models, each on the device it was
    tuned on. The methods share one cache, so the members are fitted once per fold for all of them."""
    from lankagrid.models import evaluate as E
    from lankagrid.models.candidates import SPECS, model_factory
    from lankagrid.models.ensemble import ModelCombination

    data = load()
    seed = data["cfg"].seed
    members = {name: model_factory(name, info["params"], data["X"], data["features"], seed, threads,
                                   info.get("device", "cpu"))
               for name, info in tuned.items() if SPECS[name].rank == 3}
    results, cache = [], {}
    for method, label in COMBINATION_LABELS.items():
        started, fitted = time.time(), []

        def factory():
            model = ModelCombination(members, method, cache=cache)
            fitted.append(model)
            if log is not None:
                log(f"{label:40s} fitting fold {len(fitted)}/{len(data['folds'])} with {len(members)} members, "
                    f"{time.time() - started:5.0f} s")
            return model

        save_forecasts(label, E.cross_validate(factory, data["X"], data["y"], data["folds"]))
        weights = {i: m.weights_.round(4).to_dict() for i, m in enumerate(fitted, start=1)}
        results.append({"model": label, "rank": 4, "members": list(members), "weights_by_fold": weights,
                        "seconds": round(time.time() - started, 1)})
    return results


def rule_based(budget: int) -> list[dict]:
    """Rule based baselines. They need no fit, so they run in the main process."""
    from lankagrid.models import evaluate as E
    from lankagrid.models.baselines import HistoryBaseline

    data = load()
    results = []
    for name, column in RULE_BASED.items():
        save_forecasts(name, E.cross_validate(lambda c=column: HistoryBaseline(c), data["X"], data["y"], data["folds"]))
        results.append(save_summary({"model": name, "rank": 0}, budget))
    return results


def weighted(name: str, params: dict, scheme: str, budget: int, threads: int, device: str = "cpu",
             progress=None) -> dict:
    """Refit a tuned model with rare day weights on each fold and save its validation forecasts."""
    from lankagrid.models import evaluate as E
    from lankagrid.models.candidates import SPECS, model_factory
    from lankagrid.models.weighting import RareDayWeighting

    data = load()
    label, started = weighted_name(name, scheme), time.time()
    _say(progress, f"{label:40s} started")
    base = model_factory(name, params, data["X"], data["features"], data["cfg"].seed, threads, device)
    save_forecasts(label, E.cross_validate(lambda: RareDayWeighting(base(), scheme), data["X"], data["y"],
                                           data["folds"]), EXPERIMENTS)
    return save_summary({"model": label, "rank": SPECS[name].rank, "base_model": name, "weighting": scheme,
                         "base_params": params, "device": device, "seconds": round(time.time() - started, 1)},
                        budget, EXPERIMENTS)


def best_trials(name: str, count: int = TOP_TRIALS) -> list[dict]:
    """Parameters of the best complete trials of a model's saved study, best first."""
    import pandas as pd

    trials = pd.read_csv(OUT / "trials" / f"{_slug(name)}.csv")
    best = trials[trials["state"] == "COMPLETE"].nsmallest(count, "value")
    if len(best) < count:
        raise RuntimeError(f"{name} has only {len(best)} complete trials, {count} are needed")
    columns = [c for c in best.columns if c.startswith("params_")]
    # Records keep each column's own type. Iterating rows would turn integers into floats whenever every
    # parameter is numeric, and scikit-learn rejects a float max_depth.
    return [{c.removeprefix("params_"): (v.item() if hasattr(v, "item") else v) for c, v in row.items()}
            for row in best[columns].to_dict("records")]


def averaged(name: str, kind: str, params: dict, budget: int, threads: int, device: str = "cpu",
             progress=None) -> dict:
    """Refit the mean of several versions of a tuned model on each fold and save its validation forecasts.

    kind "seeds" averages the tuned parameters under SEED_COUNT random seeds (seed bagging). kind "trials"
    averages the parameters of the TOP_TRIALS best tuning trials.
    """
    from lankagrid.models import evaluate as E
    from lankagrid.models.candidates import SPECS, model_factory
    import numpy as np

    from lankagrid.models.ensemble import MeanOfModels

    data = load()
    seed = data["cfg"].seed
    build = lambda p, s: model_factory(name, p, data["X"], data["features"], s, threads, device)  # noqa: E731
    if kind == "seeds":
        label, versions = seed_bagged_name(name), [build(params, seed + i) for i in range(SEED_COUNT)]
        detail = {"base_params": params, "seeds": [seed + i for i in range(SEED_COUNT)]}
    elif kind == "trials":
        chosen = best_trials(name)
        # The best trial is the tuned model. Its exact parameters replace the rounded copy read from the CSV.
        if not all(np.isclose(chosen[0][k], v) if isinstance(v, float) else chosen[0][k] == v
                   for k, v in params.items()):
            raise RuntimeError(f"the best saved trial of {name} differs from its tuned parameters")
        chosen[0] = dict(params)
        label, versions = top_trials_name(name), [build(p, seed) for p in chosen]
        detail = {"trial_params": chosen}
    else:
        raise ValueError(f"kind must be 'seeds' or 'trials', got {kind!r}")
    started = time.time()
    _say(progress, f"{label:40s} started")
    save_forecasts(label, E.cross_validate(lambda: MeanOfModels(versions), data["X"], data["y"], data["folds"]),
                   EXPERIMENTS)
    return save_summary({"model": label, "rank": SPECS[name].rank, "base_model": name, "averaging": kind,
                         **detail, "device": device, "seconds": round(time.time() - started, 1)}, budget,
                        EXPERIMENTS)


def _collect(labels: dict, progress, results: dict, log: Callable[[str], None], started: float) -> None:
    """Wait for the submitted jobs, logging worker progress as it arrives and a heartbeat during long silences."""
    pending, last = set(labels), time.time()
    while pending:
        done, pending = wait(pending, timeout=POLL_SECONDS, return_when=FIRST_COMPLETED)
        for message in drain(progress):
            log(message)
            last = time.time()
        for job in done:
            result = job.result()
            for item in result if isinstance(result, list) else [result]:
                results[item["model"]] = item
                log(f"{item['model']:40s} finished after {time.time() - started:6.0f} s")
            last = time.time()
        if pending and time.time() - last >= HEARTBEAT_SECONDS:
            running = ", ".join(sorted(labels[job] for job in pending))
            log(f"{'still running':40s} {running} ({(time.time() - started) / 60:.0f} min elapsed)")
            last = time.time()
    for message in drain(progress):
        log(message)


def _prepare(threads: int, out: Path) -> None:
    """Thread limits and import path for the worker processes, and the output folders."""
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = str(threads)  # inherited by the worker processes, avoids oversubscription
    src = str(ROOT / "src")
    os.environ["PYTHONPATH"] = os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    for folder in ("forecasts", "trials", "summaries"):
        (out / folder).mkdir(parents=True, exist_ok=True)


def _versions() -> dict:
    return {"python": sys.version.split()[0],
            **{p: metadata.version(p) for p in ("optuna", "scikit-learn", "xgboost", "lightgbm", "catboost")}}


def _record(path: Path, info: dict, trained: list[str], workers: int) -> dict:
    """Write the run's results, keeping a record of every earlier run, since a resumed run only trains the
    models that were missing. A run that only loads finished results trains nothing, so it adds no record."""
    runs = json.loads(path.read_text()).get("runs", []) if path.exists() else []
    info["runs"] = runs + ([{"cpu_threads": info["cpu_threads"], "gpu": info["gpu"], "platform": info["platform"],
                             "workers": workers, "seconds": info["total_seconds"], "models_trained": trained}]
                           if trained else [])
    if info["runs"]:
        info["total_seconds"] = info["runs"][-1]["seconds"]  # the duration of the last run that trained models
    path.write_text(json.dumps(info, indent=1, default=str) + "\n")
    return info


def run_benchmark(trials: int = 40, workers: int = 6, threads: int = 1, models: list[str] | None = None,
                  log: Callable[[str], None] | None = None, resume: bool = True, gpu: bool = True) -> dict:
    """Tune every candidate model in parallel, then the combinations. Saves forecasts, trials and benchmark.json
    in reports/benchmark.

    With resume, models already finished under the same trial budget (for example before an interruption)
    are loaded from reports/benchmark/summaries instead of being tuned again, and the log says so.
    workers x threads sets the CPU load. The default (6 of the 20 threads of the laptop CPU, with XGBoost and
    CatBoost trained on the GPU when gpu is set) keeps a long run within the laptop's thermal limits.
    """
    from lankagrid.models.candidates import GPU_MODELS, SPECS

    log = log or (lambda message: print(message, flush=True))
    names = sorted(models or list(SPECS), key=lambda n: COST_ORDER.index(n) if n in COST_ORDER else len(COST_ORDER))
    _prepare(threads, OUT)
    known = {*RULE_BASED, *names, *COMBINED}
    started = time.time()
    # Only models of the current candidate set are reused, so results of removed models are ignored.
    results = {k: v for k, v in completed(trials).items() if k in known} if resume else {}
    previous = set(results)
    for name in sorted(results):
        log(f"{name:40s} loaded from a completed earlier run")
    if not all(name in results for name in RULE_BASED):
        for item in rule_based(trials):
            results[item["model"]] = item
            log(f"{item['model']:40s} finished after {time.time() - started:6.0f} s")
    # Fresh worker processes (spawn) on every platform: forking a notebook kernel is unsafe with CUDA libraries.
    # Workers send progress through a managed queue, because their own output does not reach a notebook cell.
    context = multiprocessing.get_context("spawn")
    with context.Manager() as manager, ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        progress = manager.Queue()
        labels = {}
        for name in names:
            if name not in results:
                device = "cuda" if gpu and name in GPU_MODELS else "cpu"
                labels[pool.submit(tune, name, trials, threads, device, progress)] = name
        _collect(labels, progress, results, log, started)
    learned = {k: v for k, v in results.items() if "params" in v}
    members = {k for k in learned if SPECS[k].rank == 3}
    recomputed = set()
    # Combinations are recomputed when one is missing or when the set of tuned complex models has changed.
    if not all(name in results and set(results[name].get("members", [])) == members for name in COMBINED):
        for item in combinations(learned, threads=workers * threads, log=log):
            results[item["model"]] = save_summary(item, trials)
            recomputed.add(item["model"])
            log(f"{item['model']:40s} finished after {time.time() - started:6.0f} s")

    data = load()
    info = {"protocol": {"trials_per_model": trials, "sampler": "TPE, 10 random start trials",
                         "pruning": "median pruning of the running mean MAE after fold 2, from trial 11",
                         "objective": "mean validation MAE over the folds (GWh)", "seed": data["cfg"].seed,
                         "folds": len(data["folds"]), "target": "ratio", "features": data["features"]},
            "dataset_sha256": data["digest"], "cpu_threads": os.cpu_count(), "gpu": gpu_name() if gpu else None,
            "platform": sys.platform, "workers": workers, "threads_per_model": threads,
            "gpu_models": list(GPU_MODELS) if gpu else [], "total_seconds": round(time.time() - started, 1),
            "versions": _versions(), "models": results}
    trained = [n for n in results if n not in previous or n in recomputed]
    return _record(OUT / "benchmark.json", info, trained, workers)


def experiment_jobs(tuned: dict) -> list[tuple[str, str, str]]:
    """(variant name, kind, model) of every experiment on the tuned complex models of the benchmark."""
    from lankagrid.models.weighting import SCHEMES

    complex_models = sorted((n for n, m in tuned.items() if m.get("rank") == 3 and "params" in m),
                            key=lambda n: COST_ORDER.index(n) if n in COST_ORDER else len(COST_ORDER))
    jobs = [(weighted_name(n, s), s, n) for n in complex_models if n not in UNWEIGHTED for s in SCHEMES]
    jobs += [(seed_bagged_name(n), "seeds", n) for n in complex_models if n in SEED_BAGGED]
    jobs += [(top_trials_name(n), "trials", n) for n in complex_models if n not in NO_TOP_TRIALS]
    return jobs


def run_experiments(workers: int = 6, threads: int = 1, log: Callable[[str], None] | None = None,
                    resume: bool = True, gpu: bool = True) -> dict:
    """Refit the variants of the tuned complex models (rare day weighting, seed bagging and the mean of the best
    tuning trials) in parallel. Reads the tuned models from reports/benchmark and saves the variants' forecasts
    and experiments.json in reports/experiments. Resumes like run_benchmark."""
    from lankagrid.models.candidates import GPU_MODELS
    from lankagrid.models.weighting import SCHEMES

    log = log or (lambda message: print(message, flush=True))
    path = OUT / "benchmark.json"
    if not path.exists():
        raise RuntimeError("run the benchmark (notebook 05) before the experiments")
    benchmark = json.loads(path.read_text())
    tuned, budget = benchmark["models"], benchmark["protocol"]["trials_per_model"]
    _prepare(threads, EXPERIMENTS)
    jobs = experiment_jobs(tuned)
    started = time.time()
    results = {k: v for k, v in completed(budget, EXPERIMENTS).items() if k in {j[0] for j in jobs}} if resume else {}
    previous = set(results)
    for name in sorted(results):
        log(f"{name:40s} loaded from a completed earlier run")
    context = multiprocessing.get_context("spawn")
    with context.Manager() as manager, ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        progress = manager.Queue()
        labels = {}
        for label, kind, name in jobs:
            if label in results:
                continue
            params, device = tuned[name]["params"], tuned[name].get("device", "cpu")
            if kind in SCHEMES:
                job = pool.submit(weighted, name, params, kind, budget, threads, device, progress)
            else:
                job = pool.submit(averaged, name, kind, params, budget, threads, device, progress)
            labels[job] = label
        _collect(labels, progress, results, log, started)

    info = {"benchmark_dataset_sha256": benchmark["dataset_sha256"], "trial_budget": budget,
            "cpu_threads": os.cpu_count(), "gpu": gpu_name() if gpu else None, "platform": sys.platform,
            "workers": workers, "threads_per_model": threads, "gpu_models": list(GPU_MODELS) if gpu else [],
            "total_seconds": round(time.time() - started, 1),
            "rare_day_weighting": {"schemes": list(SCHEMES),
                                   "models": sorted({n for _, k, n in jobs if k in SCHEMES})},
            "averaging": {"seed_bagging": {"models": [n for _, k, n in jobs if k == "seeds"], "seeds": SEED_COUNT},
                          "best_trials": {"models": [n for _, k, n in jobs if k == "trials"], "trials": TOP_TRIALS}},
            "versions": _versions(), "models": results}
    trained = [n for n in results if n not in previous]
    return _record(EXPERIMENTS / "experiments.json", info, trained, workers)


def load_results(out: Path = OUT, index: str = "benchmark.json") -> tuple[dict, "pd.DataFrame"]:
    """The run file of a results folder and all its saved validation forecasts (one row per model and day)."""
    import pandas as pd

    info = json.loads((out / index).read_text())
    paths = [out / "forecasts" / f"{_slug(name)}.csv" for name in info["models"]]
    forecasts = pd.concat(pd.read_csv(p, parse_dates=["date"], index_col="date") for p in paths)
    return info, forecasts


def load_experiments() -> tuple[dict, "pd.DataFrame"]:
    """experiments.json and the validation forecasts of every variant (notebook 06)."""
    return load_results(EXPERIMENTS, "experiments.json")
