"""Forecasts from the saved final model, for the app.

The features are built by the same code as in training (features.build_features). Days after the last
reported day get their calendar from calendar_lk, so a forecast never needs a value typed by hand.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from lankagrid.data.calendar_lk import build_calendar
from lankagrid.models import features as F
from lankagrid.models.config import TrainingConfig

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "lka_daily_generation.csv"
ELECTIONS = ROOT / "data" / "external" / "sri_lanka_elections.csv"
CONFIG = ROOT / "configs" / "training.json"
BUNDLE = ROOT / "models" / "model.joblib"
# Past days rebuilt together with the new ones, so the day before and day after holiday flags are right
# where the reported data ends.
CALENDAR_MARGIN_DAYS = 14


@dataclass(frozen=True)
class Bundle:
    """The final model with what the app needs to explain it."""
    name: str
    model: object                      # predicts GWh from the full feature frame
    features: list[str]
    metadata: dict = field(default_factory=dict)


def save_bundle(bundle: Bundle, path: Path = BUNDLE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path: Path = BUNDLE) -> Bundle:
    if not path.exists():
        raise FileNotFoundError(f"no saved model at {path}: run notebook 07 to train and save the final model")
    bundle = joblib.load(path)
    if not isinstance(bundle, Bundle):
        raise TypeError(f"{path} does not hold a serving.Bundle")
    return bundle


def load_data(path: Path = DATA) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"], index_col="date")


def last_reported(df: pd.DataFrame) -> pd.Timestamp:
    return df["generation_mwh"].last_valid_index()


def extend(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """df with `days` new calendar days after its last row. Generation is unknown and no restriction is in force."""
    if days < 1:
        return df
    end = df.index.max()
    new = pd.date_range(end + pd.Timedelta(days=1), periods=days, freq="D")
    calendar = build_calendar(pd.date_range(end - pd.Timedelta(days=CALENDAR_MARGIN_DAYS), new[-1], freq="D"))
    rows = calendar.loc[new].reindex(columns=df.columns)
    rows[F.CONTEXT] = False
    return pd.concat([df, rows.astype({c: df[c].dtype for c in F.CONTEXT})])


def forecastable(df: pd.DataFrame, cfg: TrainingConfig) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last date a forecast can be made for: every day needs the data of min_lag days before it."""
    return df.index.min() + pd.Timedelta(days=365), last_reported(df) + pd.Timedelta(days=cfg.features.min_lag)


def forecast(bundle: Bundle, df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
             cfg: TrainingConfig | None = None, elections: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Forecast and actual GWh for every day from start to end, both included."""
    cfg = cfg or TrainingConfig.from_json(CONFIG)
    first, last = forecastable(df, cfg)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start > end or start < first or end > last:
        raise ValueError(f"forecasts are available from {first:%Y-%m-%d} to {last:%Y-%m-%d}")
    elections = F.load_elections(ELECTIONS) if elections is None else elections
    full = extend(df, max(0, (end - df.index.max()).days))
    fs = F.build_features(full, elections, cfg.features)
    X = fs.features.loc[start:end]
    predicted = np.asarray(bundle.model.predict(X), dtype=float)
    return pd.DataFrame({"forecast_gwh": predicted, "actual_gwh": fs.target.reindex(X.index)}, index=X.index)
