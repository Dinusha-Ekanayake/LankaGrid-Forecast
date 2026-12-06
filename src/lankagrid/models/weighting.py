"""Sample weights that counter the imbalance between ordinary days and rare special days.

Special days (public and Poya holidays, the Avurudu window and election days) are about 7 to 12 percent of the
training days, so a model fitted by least squares or a similar loss spends little effort on them. Resampling
methods for classification (oversampling, SMOTE) do not apply: the target is continuous and synthetic or
duplicated days would break the time order of the series. Weighting the loss is the regression equivalent.

Two schemes are fixed in advance:
- "balanced": special days receive the weight n_ordinary / n_special, so both groups carry equal total weight;
- "square root": special days receive the square root of that ratio, a milder correction.
Weights are computed from the training rows of each fit only and scaled to a mean of one.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SCHEMES = ("balanced", "square root")


def special_days(X: pd.DataFrame) -> np.ndarray:
    """True on public and Poya holidays, in the Avurudu window and on election days."""
    return ((X["holiday_type"].astype(str) != "none") | X["days_from_new_year"].notna()
            | (X["is_election_day"] == 1)).to_numpy(dtype=bool)


def rare_day_weights(X: pd.DataFrame, scheme: str) -> np.ndarray:
    """Weight of each row of X under the named scheme, with a mean of one."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    special = special_days(X)
    n_special, n_ordinary = int(special.sum()), int((~special).sum())
    if n_special == 0 or n_ordinary == 0:
        return np.ones(len(X))
    ratio = n_ordinary / n_special
    weights = np.where(special, ratio if scheme == "balanced" else np.sqrt(ratio), 1.0)
    return weights / weights.mean()


@dataclass
class RareDayWeighting:
    """Fits a TransformedTargetModel with rare day weights. Prediction is unchanged."""

    model: object
    scheme: str
    fallback_mask_: np.ndarray | None = field(default=None, init=False)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RareDayWeighting:
        self.model.fit(X, y, sample_weight=rare_day_weights(X, self.scheme))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        forecast = self.model.predict(X)
        self.fallback_mask_ = getattr(self.model, "fallback_mask_", None)
        return forecast
