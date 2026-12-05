"""Download official Sri Lankan electricity data from the PUCSL data portal.

Usage (from the repo root):
    python scripts/fetch_pucsl_data.py                      # metadata + daily stats + unserved energy
    python scripts/fetch_pucsl_data.py --dispatch-sample    # also 15-min dispatch, one week per year
    python scripts/fetch_pucsl_data.py --dispatch-full      # all 15-min dispatch (several hours)

Outputs:
    data/raw/pucsl/<endpoint>/<from>_<to>.json.gz   exact API responses (gzip)
    data/raw/pucsl/MANIFEST.csv                      one row per request: URL, status, SHA-256 ...
    logs/pucsl_fetch.log                             full request log

The script is resumable: ranges already archived are skipped.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lankagrid.data.pucsl import PucslClient, day_chunks, month_chunks  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "pucsl"
MANIFEST = RAW_DIR / "MANIFEST.csv"
LOG_FILE = ROOT / "logs" / "pucsl_fetch.log"

DAILY_STATS = "api/daily-generation-statistics"
DISPATCH = "api/actual-system-dispatch"
UNSERVED = "api/system-unserved-energy"
METADATA = ["api/metadata/power-plants", "api/metadata/power-plant-complexes",
            "api/metadata/latest-year"]

DEFAULT_START = date(2013, 1, 1)
DISPATCH_START = date(2018, 1, 1)
DISPATCH_CHUNK_DAYS = 3          # 7-day 15-min requests take ~30 s and risk server timeouts
SAMPLE_WEEK = (6, 1)             # first week of June each year


def setup_logging() -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in (logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(fmt)
        root.addHandler(handler)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    p.add_argument("--end", type=date.fromisoformat, default=date.today() - timedelta(days=1))
    p.add_argument("--dispatch-sample", action="store_true")
    p.add_argument("--dispatch-full", action="store_true")
    p.add_argument("--skip-daily", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.start > args.end:
        raise SystemExit(f"--start {args.start} is after --end {args.end}")
    setup_logging()
    log = logging.getLogger("fetch")
    log.info("=== run start: %s..%s args=%s", args.start, args.end, vars(args))
    client = PucslClient(RAW_DIR, MANIFEST)

    for ep in METADATA:
        client.fetch_snapshot(ep)

    if not args.skip_daily:
        for a, b in month_chunks(args.start, args.end):
            client.fetch_range(DAILY_STATS, a, b, {"dateAggregation": "day"})
        for a, b in month_chunks(args.start, args.end):
            client.fetch_range(UNSERVED, a, b)

    # actual-system-dispatch takes UTC dates with an exclusive 'to'. Sri Lanka local day D runs
    # from (D-1) 18:30 UTC to D 18:15 UTC, so UTC days start-1 .. end are fetched.
    dispatch_params = {"dateAggregation": "15min"}
    if args.dispatch_full:
        start = max(args.start, DISPATCH_START) - timedelta(days=1)
        for a, b in day_chunks(start, args.end, DISPATCH_CHUNK_DAYS):
            client.fetch_range(DISPATCH, a, b, dispatch_params, exclusive_end=True)
    elif args.dispatch_sample:
        for year in range(max(args.start.year, DISPATCH_START.year), args.end.year + 1):
            wk_start = date(year, *SAMPLE_WEEK)
            wk_end = min(wk_start + timedelta(days=6), args.end)
            for a, b in day_chunks(wk_start - timedelta(days=1), wk_end, DISPATCH_CHUNK_DAYS):
                client.fetch_range(DISPATCH, a, b, dispatch_params, exclusive_end=True)

    log.info("=== run end")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
