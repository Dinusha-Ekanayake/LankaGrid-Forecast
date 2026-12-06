"""Run the model benchmark from the command line (the same code as notebook 05).

    python scripts/run_benchmark.py --trials 40 --workers 6 --threads 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lankagrid.models.benchmark import OUT, run_benchmark  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and compare every forecasting model under one protocol.")
    parser.add_argument("--trials", type=int, default=40, help="Optuna trials per model")
    parser.add_argument("--workers", type=int, default=6, help="models tuned in parallel")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per model")
    parser.add_argument("--no-gpu", action="store_true", help="train XGBoost and CatBoost on the CPU")
    parser.add_argument("--models", nargs="*", help="subset of models to tune (default: all)")
    args = parser.parse_args()
    info = run_benchmark(args.trials, args.workers, args.threads, args.models, gpu=not args.no_gpu)
    print(f"Saved results to {OUT} after {info['total_seconds']:.0f} s")


if __name__ == "__main__":
    main()
