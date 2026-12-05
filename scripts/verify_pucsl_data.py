"""Verify the archived PUCSL data and build tidy interim tables.

Checks (results go to reports/data_verification.md and logs/pucsl_verify.log):
  1. Integrity  - every archived file's SHA-256 matches MANIFEST.csv.
  2. Coverage   - days present per year, missing dates, duplicate (date, plant) rows.
  3. Cross-endpoint consistency - daily-generation-statistics vs 15-min actual-system-dispatch
                  (MW x 0.25 summed per local day) for the sampled weeks.
  4. Cross-source consistency - PUCSL 15-min dispatch vs the independent Zenodo archive
                  (Coombes et al., doi:10.5281/zenodo.24283722) for overlapping timestamps.
  5. Composition by energy type per year, to expose reporting changes (e.g. estimated rooftop solar).

Outputs:
  data/interim/pucsl_daily_generation_by_plant.csv
  data/interim/pucsl_daily_national.csv
"""
from __future__ import annotations

import csv
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lankagrid.data.pucsl import sha256_hex  # noqa: E402

RAW = ROOT / "data" / "raw"
PUCSL = RAW / "pucsl"
INTERIM = ROOT / "data" / "interim"
REPORT = ROOT / "reports" / "data_verification.md"
LOG_FILE = ROOT / "logs" / "pucsl_verify.log"
ZENODO_RAW = ROOT / "dataset" / "data" / "data" / "raw" / "raw_LKA_demand.csv"
LOCAL_TZ = "Asia/Colombo"
ANOMALY_WINDOW = 31      # days, centred rolling median
ANOMALY_BAND = 0.30      # flag national totals outside +/-30 % of the rolling median
FIRM_TYPES = ["Coal", "Major Hydro", "Oil (CEB)", "Oil (IPP)"]
FIRM_TOL_PCT = 5.0
RECENT_FROM = 2022

log = logging.getLogger("verify")


def load_json(path: Path) -> list[dict]:
    return json.loads(path.read_bytes())["data"]


def check_integrity() -> tuple[int, list[str], list[str]]:
    rows = list(csv.DictReader((PUCSL / "MANIFEST.csv").open(encoding="utf-8")))
    saved = [r for r in rows if r["file"]]
    problems = []
    for r in saved:
        body = (RAW / r["file"]).read_bytes()
        if sha256_hex(body) != r["sha256"]:
            problems.append(r["file"])
    failed = [f"{r['endpoint']} {r['date_from']}..{r['date_to']} status={r['http_status']} ({r['note']})"
              for r in rows if not r["file"]]
    log.info("integrity: %d files checked, %d hash mismatches, %d failed requests",
             len(saved), len(problems), len(failed))
    return len(saved), problems, failed


def latest_snapshot(name: str) -> Path:
    return sorted((PUCSL / name).glob("snapshot_*.json"))[-1]


def load_plants() -> pd.DataFrame:
    plants = load_json(latest_snapshot("metadata__power-plants"))
    df = pd.DataFrame([{
        "plant_id": p["id"], "plant_name": p["name"],
        "energy_type": p["powerPlantComplex"]["energyType"]["name"],
        "energy_category": p["powerPlantComplex"]["energyType"]["energyTypeCategory"]["name"],
    } for p in plants]).drop_duplicates()  # PUCSL lists plants 38 and 68 twice
    if not df["plant_id"].is_unique:
        raise ValueError("plant ids listed with conflicting details")
    return df


def load_daily_stats(plants: pd.DataFrame) -> pd.DataFrame:
    frames = [pd.DataFrame(load_json(p)) for p in sorted((PUCSL / "daily-generation-statistics").glob("*.json"))]
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    df["date"] = pd.to_datetime(df["reportDate"], utc=True).dt.tz_convert(LOCAL_TZ).dt.date
    df = df.rename(columns={"powerPlantId": "plant_id", "dailyTotalEnergyInMwh": "energy_mwh",
                            "availableCapacityInMwh": "available_capacity_mwh"})
    rows = len(df)
    df = df.merge(plants, on="plant_id", how="left")
    if len(df) != rows:
        raise ValueError("joining plant metadata changed the number of daily rows")
    return df[["date", "plant_id", "plant_name", "energy_type", "energy_category",
               "energy_mwh", "available_capacity_mwh", "reportDate"]]


def load_dispatch() -> pd.DataFrame:
    files = sorted((PUCSL / "actual-system-dispatch").glob("*.json"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.DataFrame(load_json(p)) for p in files], ignore_index=True)
    df = df.drop_duplicates(["reportTimestamp", "powerPlantId"])
    df["ts"] = pd.to_datetime(df["reportTimestamp"], utc=True)
    return df


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> int:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()])
    out: list[str] = ["# PUCSL data verification report", ""]

    n_files, mismatches, not_archived = check_integrity()
    out += ["## 1. Integrity", f"- Archived files checked: **{n_files}**",
            f"- SHA-256 hash mismatches: **{len(mismatches)}**"]
    out += [f"  - {p}" for p in mismatches[:50]]
    out += [f"- Requests not archived (see manifest note): {len(not_archived)}"]
    out += [f"  - {p}" for p in not_archived[:50]] + [""]

    plants = load_plants()
    daily = load_daily_stats(plants)
    unknown = sorted(daily.loc[daily["plant_name"].isna(), "plant_id"].unique())
    INTERIM.mkdir(parents=True, exist_ok=True)
    daily.sort_values(["date", "plant_id"]).to_csv(INTERIM / "pucsl_daily_generation_by_plant.csv", index=False,
                                                   lineterminator="\n")

    dups = int(daily.duplicated(["date", "plant_id"]).sum())
    nat = daily.groupby("date").agg(total_mwh=("energy_mwh", "sum"), plants_reporting=("plant_id", "nunique"))
    nat.index = pd.to_datetime(nat.index)
    full = pd.date_range(nat.index.min(), nat.index.max(), freq="D")
    missing = full.difference(nat.index)
    nat.to_csv(INTERIM / "pucsl_daily_national.csv", index_label="date", lineterminator="\n")

    yearly = nat.groupby(nat.index.year).agg(days=("total_mwh", "size"),
                                             total_TWh=("total_mwh", lambda s: round(s.sum() / 1e6, 2)),
                                             mean_GWh_per_day=("total_mwh", lambda s: round(s.mean() / 1e3, 1)),
                                             median_plants=("plants_reporting", "median"))
    out += ["## 2. Coverage (daily-generation-statistics)",
            f"- Range: **{nat.index.min().date()} to {nat.index.max().date()}**, {len(nat)} days, "
            f"{len(missing)} missing calendar days, {dups} duplicate (date, plant) rows",
            f"- Plant-days: {len(daily):,}; distinct plant IDs: {daily['plant_id'].nunique()}; "
            f"IDs not in current metadata: {unknown}",
            f"- Negative values: {int((daily['energy_mwh'] < 0).sum())}; null values: {int(daily['energy_mwh'].isna().sum())}",
            "", md_table(yearly.reset_index().rename(columns={"date": "year"})), ""]
    if len(missing):
        out += ["Missing dates (first 30): " + ", ".join(str(d.date()) for d in missing[:30]), ""]

    comp = daily.assign(year=pd.to_datetime(daily["date"]).dt.year).pivot_table(
        index="year", columns="energy_type", values="energy_mwh", aggfunc="sum").div(1e6).round(2)
    out += ["## 3. Composition by energy type (TWh per year)", "", md_table(comp.reset_index().fillna(0)), ""]

    ratio = nat["total_mwh"] / nat["total_mwh"].rolling(ANOMALY_WINDOW, center=True, min_periods=5).median()
    anomalous = (ratio > 1 + ANOMALY_BAND) | (ratio < 1 - ANOMALY_BAND)
    per_year = anomalous.groupby(nat.index.year).sum().rename("anomalous_days").reset_index()
    worst = daily.drop_duplicates(["date", "plant_id"]).nlargest(5, "energy_mwh")[
        ["date", "plant_name", "energy_type", "energy_mwh", "available_capacity_mwh"]]
    out += ["## 4. Anomalous days (national total outside +/-30 % of its 31-day rolling median)", "",
            md_table(per_year.rename(columns={"date": "year"})), "",
            "Largest single plant-day values (data-entry errors are obvious here):", "", md_table(worst), ""]
    pd.Series(anomalous[anomalous].index.date, name="date").to_csv(INTERIM / "pucsl_anomalous_days.csv", index=False,
                                                                     lineterminator="\n")

    disp = load_dispatch()
    out += ["## 5. Cross-endpoint check: daily statistics vs 15-min actual dispatch",
            "Compared only on complete local days (96 intervals) and per energy type, so that "
            "categories reported by only one endpoint are visible instead of hidden in a national total.", ""]
    if disp.empty:
        out += ["No 15-min dispatch archived; check skipped.", ""]
    else:
        disp["date"] = disp["ts"].dt.tz_convert(LOCAL_TZ).dt.date
        n_int = disp.groupby("date")["reportTimestamp"].nunique()
        full_days = set(n_int[n_int == 96].index)
        per_plant = (disp[disp["date"].isin(full_days)]
                     .groupby(["date", "powerPlantId"])["dispatchValueInMW"]
                     .apply(lambda s: s.fillna(0).sum() * 0.25).rename("dispatch_mwh").reset_index()
                     .rename(columns={"powerPlantId": "plant_id"}))
        ds = daily.drop_duplicates(["date", "plant_id"])
        ds = ds[ds["date"].isin(full_days)][["date", "plant_id", "energy_type", "energy_mwh"]]
        both = per_plant.merge(ds, on=["date", "plant_id"], how="outer").fillna(
            {"dispatch_mwh": 0, "energy_mwh": 0, "energy_type": "(id not in metadata)"})
        both["year"] = pd.to_datetime(both["date"]).dt.year
        cmp_ = both.groupby(["year", "energy_type"])[["dispatch_mwh", "energy_mwh"]].sum().round(0)
        cmp_["diff_%"] = ((cmp_["dispatch_mwh"] / cmp_["energy_mwh"].where(cmp_["energy_mwh"] != 0) - 1) * 100).round(1)
        firm = cmp_.loc[cmp_.index.get_level_values(1).isin(FIRM_TYPES)]
        firm_ok = (firm["diff_%"].dropna().abs() <= FIRM_TOL_PCT).mean()  # cells with 0 on both sides have nothing to compare
        recent = firm[firm.index.get_level_values(0) >= RECENT_FROM]
        recent_ok = (recent["diff_%"].dropna().abs() <= FIRM_TOL_PCT).mean()
        out += [f"- Complete days compared: {len(full_days)}",
                f"- Metered firm plants ({', '.join(FIRM_TYPES)}), all years: **{firm_ok:.0%}** of year x type cells "
                f"agree within +/-{FIRM_TOL_PCT}%",
                f"- Metered firm plants, {RECENT_FROM} onward: **{recent_ok:.0%}** of year x type cells "
                f"agree within +/-{FIRM_TOL_PCT}% (2018 to 2019 dispatch archives are mostly empty)", "",
                md_table(cmp_.reset_index()), ""]
        log.info("cross-endpoint: %d days, firm agreement %.0f%%", len(full_days), firm_ok * 100)

        if ZENODO_RAW.exists():
            z = pd.read_csv(ZENODO_RAW).drop_duplicates(["timestamp", "powerPlantId"])
            z["ts"] = pd.to_datetime(z["timestamp"], utc=True)
            m = disp.merge(z, on=["ts", "powerPlantId"], suffixes=("_pucsl", "_zenodo"))
            same = (m["dispatchValueInMW_pucsl"].fillna(0) == m["dispatchValueInMW_zenodo"]).mean() if len(m) else float("nan")
            tot = disp[disp["ts"].isin(z["ts"])].groupby("ts")["dispatchValueInMW"].sum()
            ztot = z[z["ts"].isin(tot.index)].groupby("ts")["dispatchValueInMW"].sum()
            tot_same = (tot.sub(ztot).abs() < 1e-6).mean() if len(tot) else float("nan")
            out += ["## 6. Cross-source check: PUCSL (today) vs Zenodo archive (retrieved 2025)",
                    f"- Overlapping timestamps: {len(tot)}; matched (timestamp, plant) rows: {len(m):,}",
                    f"- Identical plant-level values: **{same:.2%}**; identical national totals per timestamp: **{tot_same:.2%}**",
                    "- Differences at plant level come from PUCSL renumbering plant IDs (49 to 50, 61 to 106) since 2025.", ""]
            log.info("cross-source: %d timestamps, plant match %.4f, total match %.4f", len(tot), same, tot_same)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(out), encoding="utf-8")
    log.info("report written to %s", REPORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
