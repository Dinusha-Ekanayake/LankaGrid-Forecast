"""Date windows and checked PUCSL retrieval for a staged refresh."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import csv
import hashlib
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import pandas as pd

from lankagrid.data import raw_loader
from lankagrid.data.pucsl import MANIFEST_FIELDS, PucslClient, count_records, month_chunks, sha256_hex

DAILY_ENDPOINT = "api/daily-generation-statistics"
PLANTS_ENDPOINT = "api/metadata/power-plants"


def month_of(path: Path) -> tuple[int, int]:
    first, last = (date.fromisoformat(s) for s in path.stem.split("_"))
    if (first.year, first.month) != (last.year, last.month):
        raise ValueError(f"Daily shard crosses a month: {path}")
    return first.year, first.month


def colombo_yesterday(now: datetime | None = None) -> date:
    now = now if now is not None else datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Current time must include a timezone")
    return now.astimezone(ZoneInfo("Asia/Colombo")).date() - timedelta(days=1)


def refresh_window(end: date, trusted_through: date, start: date | None = None) -> list[tuple[date, date]]:
    """Return inclusive calendar-month partitions, including catch-up and corrections."""
    if start is not None and start > end:
        raise ValueError("Start date must not be after end date")
    earliest = min(trusted_through + timedelta(days=1), end - timedelta(days=34))
    if start is not None:
        earliest = min(earliest, start)
    return list(month_chunks(earliest.replace(day=1), end))


def fetch_checked(client: PucslClient, partitions: list[tuple[date, date]]) -> list[Path]:
    """Fetch into an empty staging root and reject any gap in successful leaf ranges."""
    root = client.raw_dir
    if root.exists() and any(root.iterdir()):
        raise ValueError("Refresh staging root must be empty")
    if not partitions:
        raise ValueError("At least one partition is required")
    previous = None
    for start, end in partitions:
        if start > end or (previous is not None and start != previous + timedelta(days=1)):
            raise ValueError("Partitions must be contiguous, ascending, and nonempty")
        previous = end

    if client.fetch_snapshot(PLANTS_ENDPOINT) is None:
        raise RuntimeError("Failed to fetch plant metadata")
    paths = []
    for start, end in partitions:
        leaves = client.fetch_range(DAILY_ENDPOINT, start, end, {"dateAggregation": "day"})
        ranges = []
        for path in leaves:
            try:
                first, last = (date.fromisoformat(part) for part in path.stem.split("_"))
                if count_records(path.read_bytes()) is None:
                    raise ValueError("Invalid response envelope")
            except (OSError, ValueError) as error:
                raise RuntimeError(f"Invalid staged response: {path}") from error
            ranges.append((first, last))
        cursor = start
        for first, last in sorted(ranges):
            if first != cursor or last < first or last > end:
                raise RuntimeError(f"Incomplete or overlapping fetch for {start} to {end}")
            cursor = last + timedelta(days=1)
        if cursor != end + timedelta(days=1):
            raise RuntimeError(f"Incomplete fetch for {start} to {end}")
        paths.extend(leaves)
    return paths


def _daily_records(root: Path, months: set[tuple[int, int]]) -> dict[tuple, tuple]:
    """Index plant-days in selected months, rejecting duplicates and malformed records."""
    records = {}
    for path in sorted((root / raw_loader.DAILY_DIR).glob("*.json")):
        payload = json.loads(path.read_bytes())
        if not isinstance(payload.get("data"), list):
            raise ValueError(f"Invalid daily response: {path}")
        for row in payload["data"]:
            day = pd.Timestamp(row["reportDate"])
            if day.tzinfo is None:
                raise ValueError(f"Missing timezone in {path}")
            day = day.tz_convert(raw_loader.LOCAL_TZ).date()
            if (day.year, day.month) not in months:
                continue
            key = (day, row["powerPlantId"])
            value = (row["dailyTotalEnergyInMwh"], row["availableCapacityInMwh"])
            if key in records:
                raise ValueError(f"Duplicate plant-day {key}")
            records[key] = value
    return records


def materialize_archive(baseline: Path, overlay: Path | None, refreshed: Path,
                        partitions: list[tuple[date, date]], destination: Path) -> None:
    """Copy verified inputs into a new effective archive and supersede refreshed months.

    A missing previously reported plant-day requires review. Value corrections are retained.
    Destination must be a new directory named pucsl for manifest-relative paths.
    """
    baseline, refreshed, destination = Path(baseline), Path(refreshed), Path(destination)
    if destination.name != "pucsl" or destination.exists():
        raise ValueError("Destination must be a new directory named pucsl")
    if not partitions:
        raise ValueError("No refreshed partitions")
    months = set()
    for start, end in partitions:
        if start.day != 1 or (start.year, start.month) != (end.year, end.month):
            raise ValueError("Each partition must start on the first of its month")
        if (start.year, start.month) in months:
            raise ValueError("Duplicate month partition")
        months.add((start.year, start.month))

    roots = [baseline] + ([Path(overlay)] if overlay is not None else [])
    roots.append(refreshed)
    for root in roots:
        verified = raw_loader.verify_manifest(root)
        if verified.empty or not verified["hash_ok"].all():
            raise ValueError(f"Invalid archive manifest: {root}")

    # Previous overlay supersedes the baseline for every month it contains.
    overlay_months = ({month_of(p) for p in (Path(overlay) / raw_loader.DAILY_DIR).glob("*.json")}
                      if overlay is not None else set())
    previous = {}
    for root in roots[:-1]:
        selected = months - overlay_months if root == baseline else months
        previous.update(_daily_records(root, selected))
    current = _daily_records(refreshed, months)
    for start, end in partitions:
        shards = []
        for path in (refreshed / raw_loader.DAILY_DIR).glob("*.json"):
            first, last = (date.fromisoformat(s) for s in path.stem.split("_"))
            if (first.year, first.month) == (start.year, start.month):
                for row in json.loads(path.read_bytes())["data"]:
                    reported = pd.Timestamp(row["reportDate"])
                    if reported.tzinfo is None or not first <= reported.tz_convert(raw_loader.LOCAL_TZ).date() <= last:
                        raise ValueError(f"Observation outside its requested range: {path}")
                shards.append((first, last))
        cursor = start
        for first, last in sorted(shards):
            if first != cursor or last < first or last > end:
                raise ValueError("Incomplete or overlapping refreshed shards")
            cursor = last + timedelta(days=1)
        if cursor != end + timedelta(days=1):
            raise ValueError("Incomplete refreshed shards")
    missing = previous.keys() - current.keys()
    if missing:
        raise ValueError(f"Previously reported plant-days disappeared: {len(missing)}")

    selected = {}
    for root in roots:
        with (root / "MANIFEST.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if not row["file"]:
                continue
            relative = Path(row["file"])
            if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "pucsl":
                raise ValueError("Invalid manifest path")
            path = root.parent / relative
            subpath = Path(*relative.parts[1:])
            if subpath.parts[0] == raw_loader.DAILY_DIR:
                month = month_of(path)
                if root == baseline and (month in overlay_months or month in months):
                    continue
                if overlay is not None and root == Path(overlay) and month in months:
                    continue
                if root == refreshed and month not in months:
                    raise ValueError("Refreshed shard outside requested months")
            if subpath in selected:
                if sha256_hex(path.read_bytes()) != sha256_hex(selected[subpath][0].read_bytes()):
                    raise ValueError(f"Conflicting archive path: {subpath}")
                continue
            selected[subpath] = (path, row)

    destination.mkdir(parents=True)
    with (destination / "MANIFEST.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for subpath, (source, row) in sorted(selected.items()):
            target = destination / subpath
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            row["file"] = (Path("pucsl") / subpath).as_posix()
            row["sha256"] = sha256_hex(target.read_bytes())
            writer.writerow(row)


def write_overlay(effective: Path, months: set[tuple[int, int]], destination: Path,
                  provenance: dict[str, str] | None = None, release_id: str | None = None) -> None:
    """Retain corrections and tie raw-only changes to their processed snapshot."""
    if destination.exists() or destination.name != "pucsl":
        raise ValueError("Overlay destination must be a new directory named pucsl")
    snapshots = sorted((effective / raw_loader.PLANTS_DIR).glob("snapshot_*.json"))
    if not snapshots:
        raise ValueError("Plant metadata snapshot is missing")
    newest = snapshots[-1].relative_to(effective)
    with (effective / "MANIFEST.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    chosen = []
    for row in rows:
        if not row["file"]:
            continue
        rel = Path(*Path(row["file"]).parts[1:])
        if ((rel.parts[0] == raw_loader.DAILY_DIR and month_of(rel) in months)
                or rel == newest):
            chosen.append((rel, row))
    destination.mkdir(parents=True)
    with (destination / "MANIFEST.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for rel, row in chosen:
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(effective / rel, target)
            writer.writerow(row)

    # A raw correction can be accepted even when CSV bytes do not change. Keep
    # its provenance beside the overlay instead of minting a CSV release.
    source_map = provenance or {}
    canonical = json.dumps(source_map, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    persisted = {rel.as_posix(): sha256_hex((destination / rel).read_bytes()) for rel, _ in chosen}
    persisted_json = json.dumps(persisted, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    metadata = {
        "schema_version": 1,
        "processed_release_id": release_id,
        "effective_raw_provenance_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "persisted_raw_sha256": hashlib.sha256(persisted_json.encode("utf-8")).hexdigest(),
    }
    (destination / "overlay.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
