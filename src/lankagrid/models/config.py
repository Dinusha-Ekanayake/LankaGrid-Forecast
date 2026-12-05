"""Training configuration: the split dates and the feature settings, read from configs/training.json."""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import pandas as pd


def _check_keys(cls: type, values: dict) -> None:
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")


@dataclass(frozen=True)
class SplitConfig:
    """Dates that separate training, cross validation and the locked test year."""
    train_start: pd.Timestamp = pd.Timestamp("2017-01-01")
    test_start: pd.Timestamp = pd.Timestamp("2025-12-04")
    test_end: pd.Timestamp = pd.Timestamp("2026-12-03")
    cv_validation_starts: tuple = ("2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01")

    def __post_init__(self) -> None:
        for name in ("train_start", "test_start", "test_end"):
            object.__setattr__(self, name, pd.Timestamp(getattr(self, name)))
        starts = tuple(pd.Timestamp(s) for s in self.cv_validation_starts)
        object.__setattr__(self, "cv_validation_starts", starts)
        if not self.train_start < self.test_start <= self.test_end:
            raise ValueError("need train_start < test_start <= test_end")
        if not starts or list(starts) != sorted(set(starts)):
            raise ValueError("cv_validation_starts must be unique and in order")
        if starts[0] <= self.train_start or starts[-1] >= self.test_start:
            raise ValueError("every validation fold must start after train_start and before test_start")


@dataclass(frozen=True)
class FeatureConfig:
    """Feature settings. min_lag is the newest day of history available when the forecast is made."""
    min_lag: int = 2
    lags: tuple = (2, 7, 14, 21, 28, 364)
    same_weekday_weeks: int = 4
    rolling_windows: tuple = (7, 28)
    anomaly_window: int = 31
    anomaly_band: float = 0.30
    max_fill_gap: int = 14
    avurudu_days_before: int = 7
    avurudu_days_after: int = 10
    yearly_harmonics: int = 2            # sine and cosine pairs for the yearly cycle (notebook 04, section 3.4)

    def __post_init__(self) -> None:
        object.__setattr__(self, "lags", tuple(int(v) for v in self.lags))
        object.__setattr__(self, "rolling_windows", tuple(int(v) for v in self.rolling_windows))
        if self.min_lag < 1:
            raise ValueError("min_lag must be at least 1 day")
        if min(self.lags) < self.min_lag:
            raise ValueError(f"lags {self.lags} use data newer than min_lag={self.min_lag}")
        if 7 < self.min_lag:
            raise ValueError("same weekday features need min_lag <= 7")
        if 28 not in self.rolling_windows:
            raise ValueError("the 28 day rolling mean is the level used by relative features")
        if not 0 < self.anomaly_band < 1 or self.anomaly_window < 7:
            raise ValueError("anomaly_band must be a fraction and anomaly_window at least 7 days")
        if not 1 <= self.yearly_harmonics <= 6:
            raise ValueError("yearly_harmonics must be between 1 and 6")
        if self.same_weekday_weeks < 1 or self.max_fill_gap < 0:
            raise ValueError("same_weekday_weeks must be >= 1 and max_fill_gap >= 0")


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    split: SplitConfig = SplitConfig()
    features: FeatureConfig = FeatureConfig()

    @classmethod
    def from_dict(cls, values: dict) -> "TrainingConfig":
        _check_keys(cls, values)
        split, feats = values.get("split", {}), values.get("features", {})
        _check_keys(SplitConfig, split)
        _check_keys(FeatureConfig, feats)
        return cls(seed=int(values.get("seed", 42)), split=SplitConfig(**split), features=FeatureConfig(**feats))

    @classmethod
    def from_json(cls, path: Path) -> "TrainingConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
