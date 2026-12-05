"""Target transforms and fold fitted preprocessing for the day ahead models.

Every statistic (imputation medians, scaling, category lists) is learned inside a scikit-learn pipeline
that is fitted on the training rows of one fold only, so no validation or test value reaches the fit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

# Recent level used to express the target as a ratio. roll_mean_28 is missing after a long data gap, so
# shorter windows of the same history take its place.
LEVEL_CHAIN = ("roll_mean_28", "roll_mean_7", "same_weekday_mean")
TARGETS = ("raw", "ratio", "log")

# Integer coded calendar columns that a linear model must treat as categories, not as quantities.
LINEAR_CATEGORIES = ("day_of_week", "month", "holiday_type", "monsoon_season", "days_from_new_year")
OUTSIDE_WINDOW = "outside"


def recent_level(X: pd.DataFrame) -> pd.Series:
    """Recent generation level in GWh, from the first available column of LEVEL_CHAIN."""
    level = X[LEVEL_CHAIN[0]]
    for column in LEVEL_CHAIN[1:]:
        level = level.fillna(X[column])
    return level.rename("level")


@dataclass(frozen=True)
class TargetTransform:
    """raw: GWh. ratio: GWh divided by the recent level. log: natural log of GWh."""

    kind: str = "raw"

    def __post_init__(self) -> None:
        if self.kind not in TARGETS:
            raise ValueError(f"target kind must be one of {TARGETS}, got {self.kind!r}")

    def forward(self, y: pd.Series, X: pd.DataFrame) -> pd.Series:
        if self.kind == "ratio":
            return y / recent_level(X)
        if self.kind == "log":
            return np.log(y)
        return y.copy()

    def inverse(self, z: np.ndarray, X: pd.DataFrame) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        if self.kind == "ratio":
            return z * recent_level(X).to_numpy()
        if self.kind == "log":
            return np.exp(z)  # a conditional median in GWh, which suits MAE but understates the mean
        return z


def split_columns(X: pd.DataFrame, categories: tuple[str, ...]) -> tuple[list[str], list[str]]:
    categorical = [c for c in X.columns if c in categories]
    numeric = [c for c in X.columns if c not in categorical]
    return numeric, categorical


def _as_category_strings(X: pd.DataFrame) -> pd.DataFrame:
    """Categorical columns as strings. days_from_new_year is empty outside its window, which is a level."""
    out = X.astype(object)
    if "days_from_new_year" in out:
        out["days_from_new_year"] = X["days_from_new_year"].map(
            lambda v: OUTSIDE_WINDOW if pd.isna(v) else str(int(v)))
    return out.astype(str)


def linear_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Median imputation with missing indicators and scaling for numbers, one hot encoding for categories."""
    numeric, categorical = split_columns(X, LINEAR_CATEGORIES)
    numbers = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler())
    cats = Pipeline([
        ("as_text", FunctionTransformer(_as_category_strings, feature_names_out="one-to-one")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", numbers, numeric), ("cat", cats, categorical)], verbose_feature_names_out=False)


def tree_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Trees split on the raw values and handle missing values, so only text categories are encoded."""
    text = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype) or X[c].dtype == object]
    numeric = [c for c in X.columns if c not in text]
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    return ColumnTransformer([("num", "passthrough", numeric), ("cat", encoder, text)], verbose_feature_names_out=False)

