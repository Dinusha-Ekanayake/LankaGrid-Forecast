import time
from queue import Queue

import optuna

from lankagrid.models import benchmark as B

optuna.logging.set_verbosity(optuna.logging.WARNING)


def run_study(n_trials, every, queue, prune_from=None):
    def objective(trial):
        x = trial.suggest_float("x", -1.0, 1.0)
        if prune_from is not None and trial.number >= prune_from:
            raise optuna.TrialPruned()
        return x * x

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(objective, n_trials=n_trials,
                   callbacks=[B.progress_callback("ridge", n_trials, queue, time.time(), every)])
    return study


def test_progress_reports_every_few_trials_and_at_the_end():
    queue = Queue()
    study = run_study(n_trials=7, every=3, queue=queue)
    messages = B.drain(queue)
    assert [m.split("trial")[1].split(",")[0].strip() for m in messages] == ["3/7", "6/7", "7/7"]
    assert f"best MAE {study.best_value:.3f} GWh" in messages[-1]


def test_progress_handles_a_study_with_only_pruned_trials():
    queue = Queue()
    run_study(n_trials=2, every=1, queue=queue, prune_from=0)
    assert all("no complete trial yet" in m for m in B.drain(queue))


def test_drain_returns_nothing_from_an_empty_queue_and_say_ignores_a_missing_queue():
    assert B.drain(Queue()) == []
    B._say(None, "ignored")


def emit(progress, label):
    B._say(progress, f"{label} working")
    return {"model": label, "rank": 0}


def test_collect_logs_worker_messages_and_results_from_spawned_workers(monkeypatch):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    monkeypatch.setattr(B, "HEARTBEAT_SECONDS", 0)  # also exercises the heartbeat path
    context = multiprocessing.get_context("spawn")
    lines, results = [], {}
    with context.Manager() as manager, ProcessPoolExecutor(2, mp_context=context) as pool:
        progress = manager.Queue()
        labels = {pool.submit(emit, progress, name): name for name in ("a", "b")}
        B._collect(labels, progress, results, lines.append, time.time())
    assert set(results) == {"a", "b"}
    assert {"a working", "b working"} <= set(lines)
    assert sum(line.startswith("a ") and "finished after" in line for line in lines) == 1
