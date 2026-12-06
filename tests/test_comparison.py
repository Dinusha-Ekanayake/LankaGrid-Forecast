import pandas as pd

from lankagrid.models.comparison import comparison_table


def test_table_ranks_models_by_error_and_reports_skill_over_the_baseline():
    rows = [(m, f, a, a + e) for m, e in (("weekday mean", 2.0), ("good", 1.0)) for f in (1, 2) for a in (10.0, 20.0, 30.0)]
    table = comparison_table(pd.DataFrame(rows, columns=["model", "fold", "actual", "forecast"]),
                             {"weekday mean": 0, "good": 3})
    assert list(table["model"]) == ["good", "weekday mean"]
    assert table.loc[0, "MAE"] == 1.0 and table.loc[0, "skill"] == 0.5 and table.loc[1, "skill"] == 0.0
    assert {"RMSE", "MAPE", "R2", "rank"} <= set(table.columns)
