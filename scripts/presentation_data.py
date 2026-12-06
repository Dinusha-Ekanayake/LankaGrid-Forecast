"""Collect every number shown in the presentation into presentation/deck_data.json.

Sources: the processed dataset, reports/benchmark/benchmark.json (validation, notebook 05) and, once notebook 07
has run, reports/test/test_results.json and reports/test/explain.json. Run from the repository root:
    python scripts/presentation_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from lankagrid.models import benchmark as B  # noqa: E402
from lankagrid.models import evaluate as E  # noqa: E402
from lankagrid.models.comparison import comparison_table  # noqa: E402
from lankagrid.models.preprocess import recent_level  # noqa: E402

OUT = ROOT / "presentation" / "deck_data.json"
TEST = ROOT / "reports" / "test"
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
HOLIDAY_LABELS = {"avurudu_new_year": "Sinhala and Tamil New Year", "avurudu_eve": "New Year eve",
                  "vesak": "Vesak Poya", "day_after_vesak": "Day after Vesak", "christmas": "Christmas",
                  "poya": "Other Poya days", "national_day": "Independence and May Day",
                  "other_public": "Other public holidays", "special": "Special holidays"}
PRETTY = {"svr": "SVR", "xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost",
          "adaboost": "AdaBoost"}


def pretty(name: str) -> str:
    return PRETTY.get(name, name[0].upper() + name[1:])


def dataset(df: pd.DataFrame, y: pd.Series) -> dict:
    trusted = y.dropna()
    monthly = trusted.resample("MS").mean()
    return {"first": f"{df.index.min():%Y-%m-%d}", "last": f"{df.index.max():%Y-%m-%d}",
            "days": len(df), "trusted_days": len(trusted), "excluded_days": len(df) - len(trusted),
            "years": round(len(df) / 365.25, 1), "mean_gwh": round(trusted.mean(), 2),
            "monthly": {"labels": [f"{d:%Y-%m}" for d in monthly.index], "gwh": [None if pd.isna(v) else round(float(v), 2) for v in monthly]}}


SOURCES = {"Hydro": ["major_hydro_mwh", "mini_hydro_mwh"], "Coal": ["coal_mwh"], "Oil": ["oil_mwh"],
           "Solar": ["solar_mwh"], "Wind and other": ["wind_mwh", "biomass_mwh", "battery_mwh"]}


def mix(df: pd.DataFrame) -> dict:
    """Mean daily generation by source and year (GWh), on trusted days only, 2015 to the last year."""
    days = df[df["generation_mwh"].notna()]
    yearly = pd.DataFrame({name: days[cols].sum(axis=1) for name, cols in SOURCES.items()}).groupby(days.index.year).mean() / 1000
    yearly = yearly.loc[2015:]
    latest = yearly.index[yearly.index < df.index.max().year].max()
    share = (yearly.loc[latest] / yearly.loc[latest].sum() * 100).round(0)
    return {"years": [str(y) for y in yearly.index], "series": {k: yearly[k].round(2).tolist() for k in yearly},
            "latest_year": int(latest), "share": {k: int(v) for k, v in share.items()}, "peak_gwh": round(float(days["generation_mwh"].max() / 1000), 1)}


def patterns(X: pd.DataFrame, y: pd.Series) -> dict:
    ratio = (y / recent_level(X)).dropna()
    days = X.loc[ratio.index]
    ordinary = days["holiday_type"].astype(str).eq("none") & days["days_from_new_year"].isna()
    weekday = (ratio[ordinary].groupby(days.loc[ordinary, "day_of_week"]).mean() - 1) * 100
    holiday = (ratio.groupby(days["holiday_type"].astype(str)).mean() - 1) * 100
    holiday = holiday.drop("none").sort_values()
    return {"weekday": {"labels": WEEKDAYS, "pct": weekday.round(1).tolist()},
            "holiday": {"labels": [HOLIDAY_LABELS.get(h, h) for h in holiday.index],
                        "pct": holiday.round(1).tolist(),
                        "days": [int((days["holiday_type"].astype(str) == h).sum()) for h in holiday.index]}}


def leaderboard(data: dict) -> dict:
    """Mean validation MAE of every candidate and the model chosen by the rule of notebook 05."""
    info, forecasts = B.load_results()
    results = {name: g.drop(columns="model") for name, g in forecasts.groupby("model")}
    fold_table = E.fold_mae_table(results, E.fold_scales(data["y"], data["folds"]))
    ranks = {name: info["models"][name]["rank"] for name in fold_table.index}
    selected = E.select_model(fold_table, "weekday mean", ranks, min_rank=3)
    table = comparison_table(forecasts, ranks)
    table.to_csv(ROOT / "models" / "model_comparison.csv", index=False)
    rows = [{"name": pretty(r["model"]), "key": r["model"], "rank": int(r["rank"]), "mae": float(r["MAE"]),
             "rmse": float(r["RMSE"]), "mape": float(r["MAPE"]), "r2": float(r["R2"]), "skill": float(r["skill"])}
            for r in table.to_dict("records")]
    by_fold = {name: (forecasts[forecasts["model"] == name].assign(err=lambda d: (d["forecast"] - d["actual"]).abs())
                      .groupby("fold")["err"].mean().round(2).tolist()) for name in (selected, "ridge", "weekday mean")}
    return {"by_fold": by_fold, "fold_years": [str(2020 + i) for i in range(1, len(by_fold[selected]) + 1)],
            "rows": rows, "selected": selected, "final": final_model(info, forecasts, selected), "hours": round(info.get("total_seconds", 0) / 3600, 1),
            "cpu_threads": info.get("cpu_threads")}


def final_model(info: dict, forecasts: pd.DataFrame, selected: str, baseline: str = "weekday mean") -> dict:
    """Validation diagnostics of the selected model and, for a combination, its mean member weights."""
    from lankagrid.models.diagnostics import r_squared
    chosen = forecasts[forecasts["model"] == selected]
    base = forecasts[forecasts["model"] == baseline]
    mae = (chosen["forecast"] - chosen["actual"]).abs().mean()
    # R squared within each validation year, averaged, as in notebook 05
    r2 = chosen.groupby("fold").apply(lambda g: r_squared(g["actual"], g["forecast"])).mean()
    out = {"r2": round(float(r2), 3),
           "skill_vs_weekday_mean": round(1 - mae / (base["forecast"] - base["actual"]).abs().mean(), 3)}
    weights = info["models"][selected].get("weights_by_fold")
    if weights:
        mean = pd.DataFrame(weights).mean(axis=1).sort_values(ascending=False)
        out["weights"] = {pretty(k): round(v, 3) for k, v in mean.items() if v > 0}
    return out


def optional(name: str) -> dict | None:
    path = TEST / name
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    data = B.load()
    df = pd.read_csv(ROOT / "data" / "processed" / "lka_daily_generation.csv", parse_dates=["date"], index_col="date")
    board = leaderboard(data)
    test = optional("test_results.json")
    selected = board["selected"]
    out = {"dataset": dataset(df, data["y"]), "patterns": patterns(data["X"], data["y"]), "mix": mix(df), "leaderboard": board,
           "features": len(json.loads((ROOT / "models" / "selected_features.json").read_text())["features"]),
           "folds": len(data["folds"]), "selected": selected, "selected_name": pretty(selected),
           "test": test, "explain": optional("explain.json")}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT.relative_to(ROOT)}: selected {selected}, test results {'present' if test else 'pending'}")


if __name__ == "__main__":
    main()
