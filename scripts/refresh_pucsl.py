"""Build and check a candidate daily data refresh without publishing it."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from build_dataset import EXTERNAL, PROCESSED, PUCSL, load_inputs
from lankagrid import serving
from lankagrid.data import build, dictionary, raw_loader, refresh, release, validation
from lankagrid.data.pucsl import PucslClient
from lankagrid.models.config import TrainingConfig


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", type=date.fromisoformat, default=None)
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--stage-dir", type=Path, required=True)
    args = parser.parse_args()
    stage = args.stage_dir
    if stage.exists() and any(stage.iterdir()):
        raise ValueError("Stage directory must be empty")
    stage.mkdir(parents=True, exist_ok=True)
    live = ROOT / "data" / "live"
    manifest = release.verify_manifest(live)
    previous_path = live / release.DATA_FILE if manifest else PROCESSED / release.DATA_FILE
    previous = pd.read_csv(previous_path, index_col="date", parse_dates=True)
    trusted = previous.index[previous["generation_mwh"].notna()].max()
    end = args.end or refresh.colombo_yesterday()
    partitions = refresh.refresh_window(end, trusted.date(), args.start)
    fetched = stage / "fetch" / "pucsl"
    client = PucslClient(fetched, fetched / "MANIFEST.csv")
    refresh.fetch_checked(client, partitions)
    overlay = live / "raw" / "pucsl"
    effective = stage / "effective" / "pucsl"
    refresh.materialize_archive(PUCSL, overlay if overlay.exists() else None, fetched, partitions, effective)
    cfg = build.PreprocessConfig.from_json(ROOT / "configs" / "preprocessing.json")
    raw, grid, demand, exclusions = load_inputs(effective)
    built = build.build_dataset(raw, grid, demand, cfg, exclusions)
    table = dictionary.data_dictionary(built.processed)
    candidate = stage / "candidate"
    candidate.mkdir()
    build.write_csv(built.processed, candidate / release.DATA_FILE)
    build.write_csv(table, candidate / release.DICTIONARY_FILE, index=False)
    saved = pd.read_csv(candidate / release.DATA_FILE, index_col="date", parse_dates=True)
    expected = built.processed.replace("", float("nan"))
    pd.testing.assert_frame_equal(saved, expected, check_dtype=False, check_freq=False,
                                  check_exact=False, rtol=1e-8, atol=1e-8)
    checks = validation.run_checks(saved, built.processed, table, built.events_matched, grid, cfg, effective)
    failures = checks[checks["result"] == "FAIL"]
    if not failures.empty:
        raise ValueError(f"Candidate validation failed: {failures['check'].tolist()}")
    if serving.last_reported(saved) < trusted:
        raise ValueError("Latest trusted observation regressed")
    common = saved.index.intersection(previous.index)
    changed = ~saved.loc[common].eq(previous.loc[common]).fillna(False)
    changed &= ~(saved.loc[common].isna() & previous.loc[common].isna())
    changed_dates = changed.any(axis=1)
    removed_dates = previous.index.difference(saved.index)
    if len(removed_dates):
        dates = [str(value.date()) for value in removed_dates]
        raise ValueError(f"Historical dates removed from candidate ({len(dates)}): {dates[:20]}")
    outside = changed_dates[changed_dates].index < pd.Timestamp(partitions[0][0])
    if outside.any():
        raise ValueError(f"Historical changes outside correction window: {int(outside.sum())}")
    forecast_day = serving.forecastable(saved, TrainingConfig.from_json(serving.CONFIG))[1]
    prediction = serving.forecast(serving.load_bundle(), saved, forecast_day, forecast_day)
    if not math.isfinite(float(prediction.iloc[0]["forecast_gwh"])):
        raise ValueError("Candidate forecast is not finite")
    raw_provenance = {p.relative_to(effective).as_posix(): digest(p) for p in effective.rglob("*.json")}
    provenance = dict(raw_provenance)
    for path in [ROOT / "configs" / "preprocessing.json", *EXTERNAL.glob("*.csv")]:
        provenance[path.relative_to(ROOT).as_posix()] = digest(path)
    metadata = release.create_manifest(candidate, provenance)
    (candidate / "release.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    previous_dictionary = live / release.DICTIONARY_FILE if manifest else PROCESSED / release.DICTIONARY_FILE
    current_months = {(start.year, start.month) for start, _ in partitions}
    overlay_months = ({refresh.month_of(path) for path in (overlay / raw_loader.DAILY_DIR).glob("*.json")}
                      if overlay.exists() else set())
    refresh.write_overlay(effective, overlay_months | current_months, candidate / "raw" / "pucsl",
                          raw_provenance, metadata["release_id"])
    previous_raw_provenance = {
        path.relative_to(PUCSL).as_posix(): digest(path)
        for path in PUCSL.rglob("*.json")
        if path.name != "overlay.json"
        and not (path.parent.name == raw_loader.DAILY_DIR and refresh.month_of(path) in overlay_months)
    }
    if overlay.exists():
        previous_raw_provenance.update({
            path.relative_to(overlay).as_posix(): digest(path)
            for path in overlay.rglob("*.json")
            if path.name != "overlay.json"
        })
    old_records = refresh._daily_records(PUCSL, current_months - overlay_months)
    if overlay.exists():
        old_records.update(refresh._daily_records(overlay, current_months & overlay_months))
    new_records = refresh._daily_records(fetched, current_months)
    old_plant_root = overlay if overlay.exists() and (overlay / raw_loader.PLANTS_DIR).exists() else PUCSL
    old_plants = sorted((old_plant_root / raw_loader.PLANTS_DIR).glob("snapshot_*.json"))[-1]
    new_plants = sorted((fetched / raw_loader.PLANTS_DIR).glob("snapshot_*.json"))[-1]
    prior_targets = previous.reindex(saved.index)["generation_mwh"]
    newly_excluded = saved.index[prior_targets.notna() & saved["generation_mwh"].isna()]
    result = {
        "status": "validated",
        "requested_range": [partitions[0][0].isoformat(), end.isoformat()],
        "trusted_through": metadata["latest_trusted_date"],
        "source_lag_days": (refresh.colombo_yesterday() + timedelta(days=1)
                            - date.fromisoformat(metadata["latest_trusted_date"])).days,
        "changed_dates": [str(d.date()) for d in changed_dates[changed_dates].index],
        "changed_count": int(changed_dates.sum()),
        "added_dates": [str(d.date()) for d in saved.index.difference(previous.index)],
        "newly_excluded_dates": [str(d.date()) for d in newly_excluded],
        "newly_excluded_count": len(newly_excluded),
        "removed_dates": [],
        "raw_changed": (previous_raw_provenance != raw_provenance
                        or old_records != new_records or digest(old_plants) != digest(new_plants)),
        "release_changed": (metadata["sha256"][release.DATA_FILE] != digest(previous_path)
                            or metadata["sha256"][release.DICTIONARY_FILE] != digest(previous_dictionary)),
        "sha256": metadata["sha256"],
    }
    (stage / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    return 0


def main() -> int:
    """Persist structured failure information while preserving a nonzero exit."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stage-dir", type=Path)
    parser.add_argument("--start")
    parser.add_argument("--end")
    args, _ = parser.parse_known_args()
    try:
        return _run()
    except Exception as error:
        stage = args.stage_dir
        if stage is not None and (not stage.exists() or not (stage / "result.json").exists()):
            try:
                stage.mkdir(parents=True, exist_ok=True)
                report = {
                    "status": "failed",
                    "requested_start": args.start,
                    "requested_end": args.end,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                (stage / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            except OSError:
                pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
