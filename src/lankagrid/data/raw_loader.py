"""Load the archived PUCSL API responses into tidy pandas tables."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from lankagrid.data.pucsl import sha256_hex

LOCAL_TZ = "Asia/Colombo"
DAILY_DIR = "daily-generation-statistics"
PLANTS_DIR = "metadata__power-plants"


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def verify_manifest(pucsl_dir: Path) -> pd.DataFrame:
    """Recompute the SHA-256 of every archived file and compare it with MANIFEST.csv."""
    rows = list(csv.DictReader((pucsl_dir / "MANIFEST.csv").open(encoding="utf-8")))
    results = []
    for row in rows:
        if not row["file"]:
            continue
        body = (pucsl_dir.parent / row["file"]).read_bytes()
        results.append({"file": row["file"], "endpoint": row["endpoint"],
                        "hash_ok": sha256_hex(body) == row["sha256"]})
    return pd.DataFrame(results)


def load_plants(pucsl_dir: Path) -> pd.DataFrame:
    """Latest plant metadata snapshot: id, name, energy type, nameplate capacity (MW).

    PUCSL lists a few plants twice (differing only in coordinates). One row per plant is kept so
    that joining this table onto the daily data cannot duplicate rows. A repeated id whose name,
    type or capacity differ is an error.
    """
    path = sorted((pucsl_dir / PLANTS_DIR).glob("snapshot_*.json"))[-1]
    plants = pd.DataFrame([{
        "plant_id": p["id"],
        "plant_name": p["name"],
        "energy_type": p["powerPlantComplex"]["energyType"]["name"],
        "capacity_mw": p.get("capacityData"),
    } for p in read_json(path)["data"]])
    unique = plants.drop_duplicates()
    if not unique["plant_id"].is_unique:
        clashes = sorted(unique.loc[unique["plant_id"].duplicated(), "plant_id"])
        raise ValueError(f"plant ids listed with conflicting details: {clashes}")
    return unique.reset_index(drop=True)


def load_daily_generation(pucsl_dir: Path) -> pd.DataFrame:
    """All daily per plant records, with the archive file each one came from.

    reportDate is local midnight expressed in UTC (for example 2024-05-31T18:30Z is 1 June),
    so it is converted to Sri Lanka time before taking the date.
    """
    frames = []
    for path in sorted((pucsl_dir / DAILY_DIR).glob("*.json")):
        records = read_json(path)["data"]
        if records:
            frames.append(pd.DataFrame(records).assign(source_file=path.name))
    df = pd.concat(frames, ignore_index=True)
    local = pd.to_datetime(df["reportDate"], utc=True).dt.tz_convert(LOCAL_TZ)
    df["date"] = local.dt.tz_localize(None).dt.normalize()
    return df.rename(columns={
        "powerPlantId": "plant_id",
        "dailyTotalEnergyInMwh": "energy_mwh",
        "availableCapacityInMwh": "available_capacity_mwh",
    })[["date", "plant_id", "energy_mwh", "available_capacity_mwh", "reportDate", "source_file"]]
