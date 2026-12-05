"""Time ordered splits: expanding window cross validation folds and the locked test year."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from lankagrid.models.config import SplitConfig


@dataclass(frozen=True)
class Fold:
    name: str
    train: pd.DatetimeIndex
    valid: pd.DatetimeIndex
    start: pd.Timestamp       # first day of the validation period
    end: pd.Timestamp         # last day of the validation period

    def period(self, dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """The dates of any index that fall in this fold's validation period."""
        return dates[(dates >= self.start) & (dates <= self.end)]


def development_and_test(dates: pd.DatetimeIndex, cfg: SplitConfig) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Development dates (train_start to the day before test_start) and test dates."""
    dev = dates[(dates >= cfg.train_start) & (dates < cfg.test_start)]
    test = dates[(dates >= cfg.test_start) & (dates <= cfg.test_end)]
    return dev, test


def expanding_folds(dates: pd.DatetimeIndex, cfg: SplitConfig) -> list[Fold]:
    """Each fold trains on every development date before its start and validates up to the next start.

    Pass the trusted dates only (status ok), since every date given becomes a training or validation row.
    The last fold validates up to the day before the test year, so test dates never appear in any fold.
    """
    dev, _ = development_and_test(dates, cfg)
    ends = list(cfg.cv_validation_starts[1:]) + [cfg.test_start]
    folds = []
    for start, end in zip(cfg.cv_validation_starts, ends):
        valid = dev[(dev >= start) & (dev < end)]
        if valid.empty or not (dev < start).any():
            raise ValueError(f"fold starting {start.date()} has no training or no validation dates")
        last = end - pd.Timedelta(days=1)
        folds.append(Fold(name=f"{start.date()} to {last.date()}", train=dev[dev < start], valid=valid,
                          start=start, end=last))
    return folds


def fold_summary(folds: list[Fold]) -> pd.DataFrame:
    return pd.DataFrame([{
        "fold": i + 1, "validation period": f.name,
        "train from": f.train.min().date(), "train to": f.train.max().date(),
        "train days": len(f.train), "validation days": len(f.valid),
    } for i, f in enumerate(folds)]).set_index("fold")
