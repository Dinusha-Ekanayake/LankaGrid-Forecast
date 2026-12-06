"""One table of validation metrics for every candidate model."""
from __future__ import annotations

import pandas as pd

from lankagrid.models import evaluate as E
from lankagrid.models.diagnostics import r_squared

COLUMNS = ["model", "rank", "MAE", "RMSE", "MAPE", "R2", "skill"]


def comparison_table(forecasts: pd.DataFrame, ranks: dict[str, int], baseline: str = "weekday mean") -> pd.DataFrame:
    """MAE and RMSE (GWh), MAPE (%), R squared and skill over the baseline, each averaged over the folds.

    forecasts has the columns model, fold, actual and forecast, as benchmark.load_results returns them.
    """
    rows = {}
    for name, g in forecasts.groupby("model"):
        per_fold = [{**E.metrics(f["actual"], f["forecast"]), "R2": r_squared(f["actual"], f["forecast"])}
                    for _, f in g.groupby("fold")]
        rows[name] = pd.DataFrame(per_fold).mean()
    table = pd.DataFrame(rows).T
    table["skill"] = 1 - table["MAE"] / table.loc[baseline, "MAE"]
    table["rank"] = pd.Series(ranks)
    table = table.rename_axis("model").reset_index().sort_values("MAE")
    return table[COLUMNS].round({"MAE": 3, "RMSE": 3, "MAPE": 2, "R2": 3, "skill": 3}).reset_index(drop=True)
