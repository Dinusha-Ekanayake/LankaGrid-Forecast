"""Build data/processed/ from the raw PUCSL archive, the same way notebook 02 does.

Usage: python scripts/build_dataset.py [--config configs/preprocessing.json]
Exits with code 1 if any validation check fails, and then writes nothing.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lankagrid.data import build, dictionary, events, raw_loader, validation  # noqa: E402

PUCSL = ROOT / "data" / "raw" / "pucsl"
EXTERNAL = ROOT / "data" / "external"
PROCESSED = ROOT / "data" / "processed"
log = logging.getLogger("build_dataset")


def load_inputs(raw_dir: Path = PUCSL) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    integrity = raw_loader.verify_manifest(raw_dir)
    if not integrity["hash_ok"].all():
        raise RuntimeError(f"{(~integrity['hash_ok']).sum()} archived files do not match their hashes")
    rows = raw_loader.load_daily_generation(raw_dir)
    raw = rows.merge(raw_loader.load_plants(raw_dir), on="plant_id", how="left")
    if len(raw) != len(rows) or raw["energy_type"].isna().any():
        raise RuntimeError("plant metadata join changed the row count or left plants unmatched")
    return (raw, events.load_events(EXTERNAL / "sri_lanka_grid_events.csv"),
            events.load_events(EXTERNAL / "sri_lanka_demand_events.csv"),
            events.load_value_exclusions(EXTERNAL / "pucsl_value_exclusions.csv"))


def write_outputs(result: build.BuildResult, table: pd.DataFrame, cfg: build.PreprocessConfig,
                  checks: pd.DataFrame, out_dir: Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = build.write_csv(result.processed, out_dir / "lka_daily_generation.csv")
    build.write_csv(table, out_dir / "data_dictionary.csv", index=False)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "date_range": [str(result.processed.index.min().date()), str(result.end_date.date())],
        "rows": len(result.processed),
        "target_days": int(result.processed["generation_mwh"].notna().sum()),
        "status_counts": {k: int(v) for k, v in result.processed["status"].value_counts().items()},
        "duplicates_removed": result.duplicates_removed,
        "implausible_values_removed": len(result.removed_values),
        "config": cfg.as_dict(),
        "funnel": result.funnel.to_dict("records"),
        "validation": checks[["check", "result"]].to_dict("records"),
        "output_sha256": digest,
    }
    text = json.dumps(summary, indent=2, default=str) + "\n"
    (out_dir / "preprocessing_summary.json").write_bytes(text.encode("utf-8"))
    return digest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "preprocessing.json")
    parser.add_argument("--raw-dir", type=Path, default=PUCSL)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = build.PreprocessConfig.from_json(args.config)
    raw, grid_events, demand_events, exclusions = load_inputs(args.raw_dir)
    result = build.build_dataset(raw, grid_events, demand_events, cfg, exclusions)
    table = dictionary.data_dictionary(result.processed)
    checks = validation.run_checks(result.processed, result.processed, table, result.events_matched,
                                   grid_events, cfg, args.raw_dir)
    failed = checks[checks["result"] == "FAIL"]
    if len(failed):
        log.error("validation failed, nothing written:\n%s", failed.to_string(index=False))
        return 1
    digest = write_outputs(result, table, cfg, checks, args.out_dir)
    log.info("wrote %d days, %d target days, sha256 %s", len(result.processed),
             result.processed["generation_mwh"].notna().sum(), digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
