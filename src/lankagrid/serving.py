"""Forecasts from the saved final model, for the app.

The features are built by the same code as in training (features.build_features). Days after the last
reported day get their calendar from calendar_lk, so a forecast never needs a value typed by hand.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from lankagrid.data.calendar_lk import build_calendar
from lankagrid.data import release
from lankagrid.models import explain as X
from lankagrid.models import features as F
from lankagrid.models.config import TrainingConfig

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "lka_daily_generation.csv"
LIVE = ROOT / "data" / "live"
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
    joblib.dump(bundle, path, compress=3)


def load_bundle(path: Path = BUNDLE) -> Bundle:
    if not path.exists():
        raise FileNotFoundError(f"no saved model at {path}: run notebook 07 to train and save the final model")
    bundle = joblib.load(path)
    if not isinstance(bundle, Bundle):
        raise TypeError(f"{path} does not hold a serving.Bundle")
    return bundle


def load_data(path: Path = DATA) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"], index_col="date")


def live_release_key(directory: Path = LIVE) -> str:
    """Read the small manifest as a cache key; a missing directory selects the frozen data."""
    if not directory.exists():
        return "frozen"
    try:
        return (directory / "release.json").read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"Live dataset manifest unavailable: {error}") from error


def load_release_data(key: str, directory: Path = LIVE) -> pd.DataFrame:
    """Verify a selected release before reading it; reject changes during loading."""
    if key == "frozen":
        if directory.exists():
            raise ValueError("Live dataset changed while loading. Refresh the page.")
        return load_data()
    try:
        expected = json.loads(key)
        actual = release.verify_manifest(directory)
        if actual != expected:
            raise ValueError("Live dataset changed while loading. Refresh the page.")
        data = load_data(directory / release.DATA_FILE)
        if live_release_key(directory) != key:
            raise ValueError("Live dataset changed while loading. Refresh the page.")
        return data
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Live dataset unavailable: {error}") from error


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


HOLIDAYS = {  # label shown in the app: (holiday_name, is_poya, is_special_holiday), None means an ordinary day
    "Ordinary day": None,
    "Sinhala and Tamil New Year": ("Sinhala and Tamil New Year Day", False, False),
    "Vesak Poya": ("Vesak Full Moon Poya Day", True, False),
    "Other Poya day": ("Poya Full Moon Poya Day", True, False),
    "Christmas": ("Christmas Day", False, False),
    "Independence Day": ("Independence Day", False, False),
    "Other public holiday": ("Public holiday", False, False),
    "Special holiday": ("Special Public Holiday", False, True),
}
LEVEL_WINDOW_DAYS = 28


@dataclass(frozen=True)
class Scenario:
    """What the user changed. holiday is a key of HOLIDAYS, level_pct scales the last 28 reported days."""
    holiday: str | None = None
    election: bool = False
    level_pct: float = 0.0


def _set_holiday(full: pd.DataFrame, day: pd.Timestamp, label: str) -> pd.DataFrame:
    full = full.copy()
    spec = HOLIDAYS[label]
    name, poya, special = spec if spec else ("", False, False)
    full.loc[day, ["holiday_name", "is_public_holiday", "is_poya", "is_special_holiday"]] = [
        name, spec is not None, poya, special]
    for offset, column in ((-1, "is_day_before_holiday"), (1, "is_day_after_holiday")):
        neighbour = day + pd.Timedelta(days=offset)
        if neighbour in full.index:
            full.loc[neighbour, column] = spec is not None and not full.loc[neighbour, "is_public_holiday"]
    if spec is not None:
        full.loc[day, ["is_day_before_holiday", "is_day_after_holiday"]] = False
    return full


def _scale_level(full: pd.DataFrame, last_day: pd.Timestamp, pct: float) -> pd.DataFrame:
    full = full.copy()
    window = full.loc[last_day - pd.Timedelta(days=LEVEL_WINDOW_DAYS - 1): last_day]
    full.loc[window.index, "core_raw_mwh"] = window["core_raw_mwh"] * (1 + pct / 100)
    return full


def features_for(df: pd.DataFrame, day: pd.Timestamp, cfg: TrainingConfig, scenario: Scenario = Scenario(),
                 elections: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Model inputs for every date up to day, with the scenario applied."""
    elections = F.load_elections(ELECTIONS) if elections is None else elections
    full = extend(df, max(0, (day - df.index.max()).days))
    if scenario.holiday is not None:
        full = _set_holiday(full, day, scenario.holiday)
    if scenario.level_pct:
        full = _scale_level(full, min(last_reported(df), day - pd.Timedelta(days=cfg.features.min_lag)), scenario.level_pct)
    if scenario.election:
        elections = elections.append(pd.DatetimeIndex([day]))
    return F.build_features(full, elections, cfg.features).features.loc[:day]


def forecast(bundle: Bundle, df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
             cfg: TrainingConfig | None = None, scenario: Scenario = Scenario()) -> pd.DataFrame:
    """Forecast and actual GWh for every day from start to end, both included. The scenario applies to end."""
    cfg = cfg or TrainingConfig.from_json(CONFIG)
    first, last = forecastable(df, cfg)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start > end or start < first or end > last:
        raise ValueError(f"forecasts are available from {first:%Y-%m-%d} to {last:%Y-%m-%d}")
    features = features_for(df, end, cfg, scenario)
    window = features.loc[start:end]
    actual = (df["generation_mwh"] / 1000).reindex(window.index)
    return pd.DataFrame({"forecast_gwh": np.asarray(bundle.model.predict(window), dtype=float),
                         "actual_gwh": actual}, index=window.index)


def drivers(bundle: Bundle, df: pd.DataFrame, day: pd.Timestamp, cfg: TrainingConfig | None = None,
            scenario: Scenario = Scenario(), reference_days: int = 120) -> pd.Series:
    """Contribution of each feature group to the forecast of one day (GWh), against ordinary recent days."""
    cfg = cfg or TrainingConfig.from_json(CONFIG)
    features = features_for(df, pd.Timestamp(day), cfg, scenario)
    recent = features.iloc[-730:-1]
    ordinary = recent[recent["holiday_type"].astype(str).eq("none") & recent["days_from_new_year"].isna()]
    reference = ordinary.sample(min(reference_days, len(ordinary)), random_state=0)
    return X.drivers(bundle.model, features.iloc[[-1]], reference, X.groups_for(bundle.features))


def global_importance(bundle: Bundle, df: pd.DataFrame, cfg: TrainingConfig | None = None,
                      days: int = 365, repeats: int = 5) -> pd.DataFrame:
    """Grouped permutation importance on the last `days` reported days."""
    cfg = cfg or TrainingConfig.from_json(CONFIG)
    features = features_for(df, last_reported(df), cfg)
    actual = (df["generation_mwh"] / 1000).reindex(features.index).dropna().iloc[-days:]
    return X.permutation_importance(bundle.model, features.loc[actual.index], actual,
                                    X.groups_for(bundle.features), repeats=repeats)
