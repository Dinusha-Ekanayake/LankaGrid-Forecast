"""Model specifications for the benchmark: how each model is built and which hyperparameters are tuned.

Every learned model is a TransformedTargetModel on the ratio target with the same feature columns, so the
benchmark compares learning algorithms only. Search spaces are fixed here, before any study is run.
Complexity ranks follow evaluate.select_model.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import AdaBoostRegressor, BaggingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, RationalQuadratic, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from lankagrid.models.baselines import TransformedTargetModel
from lankagrid.models.preprocess import TargetTransform, linear_preprocessor, tree_preprocessor

Params = dict[str, Any]
GPU_MODELS = ("xgboost", "catboost")  # libraries with a CUDA implementation in the installed builds
GP_KERNELS = ("rbf", "matern_1.5", "matern_2.5", "rational_quadratic")


@dataclass(frozen=True)
class ModelSpec:
    """A model family: its complexity rank, a search space and a builder from parameters to an estimator."""

    name: str
    rank: int
    space: Callable[[Any], Params]                 # optuna trial -> parameters
    build: Callable[[Params, Any, int, int, str], Any]  # (parameters, features, seed, threads, device) -> estimator
    grid: dict[str, list] | None = None            # set when the space is small and enumerated exhaustively


def _linear(X, estimator):
    return make_pipeline(linear_preprocessor(X), estimator)


def _tree(X, estimator):
    return make_pipeline(tree_preprocessor(X), estimator)


def _gp_kernel(name: str):
    shape = {"rbf": RBF(length_scale=10.0),
             "matern_1.5": Matern(length_scale=10.0, nu=1.5),
             "matern_2.5": Matern(length_scale=10.0, nu=2.5),
             "rational_quadratic": RationalQuadratic(length_scale=10.0, alpha=1.0)}[name]
    return ConstantKernel(1.0) * shape + WhiteKernel(noise_level=0.1)


def _forest_space(trial) -> Params:
    return {"n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
            "max_depth": trial.suggest_int("max_depth", 4, 24),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 40, log=True),
            "max_features": trial.suggest_float("max_features", 0.2, 1.0)}


SPECS: dict[str, ModelSpec] = {s.name: s for s in [
    ModelSpec("ridge", 1,
              lambda t: {"alpha": t.suggest_float("alpha", 1e-3, 1e3, log=True)},
              lambda p, X, seed, threads, device: _linear(X, Ridge(**p))),
    ModelSpec("decision tree", 2,
              lambda t: {"max_depth": t.suggest_int("max_depth", 3, 14),
                         "min_samples_leaf": t.suggest_int("min_samples_leaf", 2, 100, log=True)},
              lambda p, X, seed, threads, device: _tree(X, DecisionTreeRegressor(**p, random_state=seed))),
    ModelSpec("random forest", 3, _forest_space,
              lambda p, X, seed, threads, device: _tree(X, RandomForestRegressor(**p, n_jobs=threads, random_state=seed))),
    ModelSpec("extra trees", 3, _forest_space,
              lambda p, X, seed, threads, device: _tree(X, ExtraTreesRegressor(**p, n_jobs=threads, random_state=seed))),
    ModelSpec("bagged trees", 3,
              lambda t: {"n_estimators": t.suggest_int("n_estimators", 100, 800, step=100),
                         "max_depth": t.suggest_int("max_depth", 4, 24),
                         "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 40, log=True),
                         "max_samples": t.suggest_float("max_samples", 0.5, 1.0),
                         "max_features": t.suggest_float("max_features", 0.5, 1.0)},
              lambda p, X, seed, threads, device: _tree(X, BaggingRegressor(
                  DecisionTreeRegressor(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"]),
                  n_estimators=p["n_estimators"], max_samples=p["max_samples"], max_features=p["max_features"],
                  n_jobs=threads, random_state=seed))),
    ModelSpec("adaboost", 3,
              lambda t: {"n_estimators": t.suggest_int("n_estimators", 50, 500, step=50),
                         "learning_rate": t.suggest_float("learning_rate", 0.01, 1.0, log=True),
                         "max_depth": t.suggest_int("max_depth", 2, 6),
                         "loss": t.suggest_categorical("loss", ["linear", "square", "exponential"])},
              lambda p, X, seed, threads, device: make_pipeline(
                  tree_preprocessor(X), SimpleImputer(strategy="median", add_indicator=True),
                  AdaBoostRegressor(DecisionTreeRegressor(max_depth=p["max_depth"]), n_estimators=p["n_estimators"],
                                    learning_rate=p["learning_rate"], loss=p["loss"], random_state=seed))),
    ModelSpec("xgboost", 3,
              lambda t: {"n_estimators": t.suggest_int("n_estimators", 200, 2000, step=100),
                         "learning_rate": t.suggest_float("learning_rate", 0.005, 0.2, log=True),
                         "max_depth": t.suggest_int("max_depth", 2, 8),
                         "min_child_weight": t.suggest_float("min_child_weight", 1.0, 30.0, log=True),
                         "subsample": t.suggest_float("subsample", 0.5, 1.0),
                         "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
                         "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10.0, log=True)},
              lambda p, X, seed, threads, device: _tree(X, _xgb(p, seed, threads, device))),
    ModelSpec("lightgbm", 3,
              lambda t: {"n_estimators": t.suggest_int("n_estimators", 200, 2000, step=100),
                         "learning_rate": t.suggest_float("learning_rate", 0.005, 0.2, log=True),
                         "num_leaves": t.suggest_int("num_leaves", 4, 64, log=True),
                         "min_child_samples": t.suggest_int("min_child_samples", 5, 100, log=True),
                         "subsample": t.suggest_float("subsample", 0.5, 1.0),
                         "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
                         "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10.0, log=True)},
              lambda p, X, seed, threads, device: _tree(X, _lgbm(p, seed, threads))),
    ModelSpec("catboost", 3,
              lambda t: {"iterations": t.suggest_int("iterations", 200, 2000, step=100),
                         "learning_rate": t.suggest_float("learning_rate", 0.005, 0.2, log=True),
                         "depth": t.suggest_int("depth", 3, 8),
                         "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
                         "bagging_temperature": t.suggest_float("bagging_temperature", 0.0, 1.0)},
              lambda p, X, seed, threads, device: _tree(X, _catboost(p, seed, threads, device))),
    ModelSpec("svr", 3,
              lambda t: {"C": t.suggest_float("C", 1e-2, 1e2, log=True),
                         "epsilon": t.suggest_float("epsilon", 1e-3, 1e-1, log=True),
                         "gamma": t.suggest_float("gamma", 1e-4, 1.0, log=True)},
              lambda p, X, seed, threads, device: _linear(X, SVR(kernel="rbf", **p))),
    ModelSpec("gaussian process", 3,
              lambda t: {"kernel": t.suggest_categorical("kernel", list(GP_KERNELS))},
              lambda p, X, seed, threads, device: _linear(X, GaussianProcessRegressor(
                  _gp_kernel(p["kernel"]), normalize_y=True, random_state=seed)),
              grid={"kernel": list(GP_KERNELS)}),
]}


def _xgb(p: Params, seed: int, threads: int, device: str):
    from xgboost import XGBRegressor
    return XGBRegressor(**p, n_jobs=threads, random_state=seed, tree_method="hist", device=device)


def _lgbm(p: Params, seed: int, threads: int):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(**p, subsample_freq=1, n_jobs=threads, random_state=seed, verbose=-1)


def _catboost(p: Params, seed: int, threads: int, device: str):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(**p, thread_count=threads, random_seed=seed, verbose=0, allow_writing_files=False,
                             task_type="GPU" if device == "cuda" else "CPU")


def model_factory(name: str, params: Params, X, columns: list[str], seed: int, threads: int = 1,
                  device: str = "cpu"):
    """A zero argument factory of the named model on the ratio target, as evaluate.cross_validate expects.

    device is "cuda" to train a model of GPU_MODELS on the GPU. Other models ignore it.
    """
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")
    spec = SPECS[name]
    return lambda: TransformedTargetModel(spec.build(params, X[columns], seed, threads, device),
                                          TargetTransform("ratio"), columns)
