from datetime import date, datetime, timezone
import csv
import json
from urllib.parse import parse_qs, urlparse

import pytest
import pandas as pd

from lankagrid.data.pucsl import MANIFEST_FIELDS, PucslClient, sha256_hex
from lankagrid.data.raw_loader import load_daily_generation, verify_manifest
from lankagrid.data.refresh import colombo_yesterday, fetch_checked, refresh_window, materialize_archive, write_overlay
from lankagrid.data.validation import full_calendar_years


class Response:
    def __init__(self, status, body):
        self.status_code = status
        self.content = body


class Session:
    def __init__(self, failed_day=None):
        self.headers = {}
        self.failed_day = failed_day

    def get(self, url, timeout):
        query = parse_qs(urlparse(url).query)
        if not query:
            return Response(200, b'{"data":[]}')
        start, end = date.fromisoformat(query["from"][0]), date.fromisoformat(query["to"][0])
        if (end - start).days > 1 or start == self.failed_day:
            return Response(500, b"error")
        return Response(200, b'{"data":[]}')


def client(tmp_path, failed_day=None):
    root = tmp_path / "pucsl"
    return PucslClient(root, root / "MANIFEST.csv", session=Session(failed_day), sleep=lambda _: None)


def test_correction_window_and_missed_months():
    assert refresh_window(date(2027, 1, 2), date(2026, 12, 3)) == [
        (date(2026, 11, 1), date(2026, 11, 30)),
        (date(2026, 12, 1), date(2026, 12, 31)),
        (date(2027, 1, 1), date(2027, 1, 2)),
    ]
    chunks = refresh_window(date(2024, 4, 2), date(2023, 12, 30))
    assert chunks[0] == (date(2023, 12, 1), date(2023, 12, 31))
    assert (date(2024, 2, 1), date(2024, 2, 29)) in chunks
    assert refresh_window(date(2024, 4, 2), date(2024, 4, 1), date(2023, 5, 20))[0][0] == date(2023, 5, 1)


def test_colombo_midnight():
    assert colombo_yesterday(datetime(2024, 3, 1, 18, 29, tzinfo=timezone.utc)) == date(2024, 2, 29)
    assert colombo_yesterday(datetime(2024, 3, 1, 18, 30, tzinfo=timezone.utc)) == date(2024, 3, 1)


def test_split_leaves_cover_request_and_empty_responses_are_valid(tmp_path):
    paths = fetch_checked(client(tmp_path), [(date(2024, 1, 1), date(2024, 1, 4))])
    assert [p.name for p in paths] == ["2024-01-01_2024-01-02.json", "2024-01-03_2024-01-04.json"]
    with pytest.raises(ValueError, match="empty"):
        fetch_checked(client(tmp_path), [(date(2024, 1, 1), date(2024, 1, 4))])


def test_failed_leaf_rejects_partial_results(tmp_path):
    with pytest.raises(RuntimeError, match="Incomplete"):
        fetch_checked(client(tmp_path, date(2024, 1, 3)), [(date(2024, 1, 1), date(2024, 1, 4))])


def archive(root, filename, records):
    folder = root / "daily-generation-statistics"
    folder.mkdir(parents=True)
    payload = json.dumps({"data": records}).encode()
    (folder / filename).write_bytes(payload)
    row = dict.fromkeys(MANIFEST_FIELDS, "")
    row.update(file=f"pucsl/daily-generation-statistics/{filename}",
               endpoint="api/daily-generation-statistics", sha256=sha256_hex(payload))
    with (root / "MANIFEST.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerow(row)


def record(day, value):
    return {"reportDate": day + "T18:30:00Z", "powerPlantId": 1,
            "dailyTotalEnergyInMwh": value, "availableCapacityInMwh": 100}


def test_effective_archive_replaces_partial_month_and_preserves_baseline(tmp_path):
    baseline = tmp_path / "baseline" / "pucsl"
    refreshed = tmp_path / "fresh" / "pucsl"
    archive(baseline, "2024-01-01_2024-01-02.json", [record("2024-01-01", 10)])
    archive(refreshed, "2024-01-01_2024-01-03.json", [record("2024-01-01", 12)])
    original = (baseline / "MANIFEST.csv").read_bytes()
    dest = tmp_path / "output" / "pucsl"
    materialize_archive(baseline, None, refreshed, [(date(2024, 1, 1), date(2024, 1, 3))], dest)
    assert verify_manifest(dest).hash_ok.all()
    assert load_daily_generation(dest).energy_mwh.tolist() == [12]
    assert not (dest / "daily-generation-statistics" / "2024-01-01_2024-01-02.json").exists()
    assert (baseline / "MANIFEST.csv").read_bytes() == original
    retry = tmp_path / "retry" / "pucsl"
    materialize_archive(baseline, dest, refreshed, [(date(2024, 1, 1), date(2024, 1, 3))], retry)
    assert load_daily_generation(retry).energy_mwh.tolist() == [12]


def test_disappearance_and_duplicate_require_review(tmp_path):
    baseline = tmp_path / "baseline" / "pucsl"
    fresh = tmp_path / "fresh" / "pucsl"
    archive(baseline, "2024-01-01_2024-01-02.json", [record("2024-01-01", 10)])
    archive(fresh, "2024-01-01_2024-01-03.json", [])
    with pytest.raises(ValueError, match="disappeared"):
        materialize_archive(baseline, None, fresh, [(date(2024, 1, 1), date(2024, 1, 3))], tmp_path / "out" / "pucsl")
    duplicate = tmp_path / "duplicate" / "pucsl"
    archive(duplicate, "2024-01-01_2024-01-03.json", [record("2024-01-01", 10), record("2024-01-01", 11)])
    with pytest.raises(ValueError, match="Duplicate"):
        materialize_archive(baseline, None, duplicate, [(date(2024, 1, 1), date(2024, 1, 3))], tmp_path / "out" / "pucsl")


def test_empty_unpublished_tail_is_accepted(tmp_path):
    baseline, fresh = tmp_path / "base" / "pucsl", tmp_path / "new" / "pucsl"
    archive(baseline, "2024-01-01_2024-01-02.json", [record("2024-01-01", 10)])
    archive(fresh, "2024-02-01_2024-02-02.json", [])
    dest = tmp_path / "out" / "pucsl"
    materialize_archive(baseline, None, fresh, [(date(2024, 2, 1), date(2024, 2, 2))], dest)
    assert len(load_daily_generation(dest)) == 1


def test_complete_calendar_years_exclude_partial_january():
    frame = pd.DataFrame({"year": pd.date_range("2024-01-01", "2025-01-15").year},
                         index=pd.date_range("2024-01-01", "2025-01-15"))
    result = full_calendar_years(frame)
    assert len(result) == 366
    assert set(result.year) == {2024}


def test_overlay_retains_prior_months_across_refreshes(tmp_path):
    baseline, first = tmp_path / "base" / "pucsl", tmp_path / "first" / "pucsl"
    archive(baseline, "2024-01-01_2024-01-02.json", [record("2024-01-01", 10)])
    archive(first, "2024-01-01_2024-01-03.json", [record("2024-01-01", 12)])
    # The overlay also carries the most recent plant metadata.
    plant = first / "metadata__power-plants" / "snapshot_20240101.json"
    plant.parent.mkdir()
    plant.write_bytes(b'{"data":[]}')
    with (first / "MANIFEST.csv").open("a", newline="", encoding="utf-8") as stream:
        row = dict.fromkeys(MANIFEST_FIELDS, "")
        row.update(file="pucsl/metadata__power-plants/snapshot_20240101.json",
                   endpoint="api/metadata/power-plants", sha256=sha256_hex(plant.read_bytes()))
        csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS).writerow(row)
    effective = tmp_path / "effective" / "pucsl"
    materialize_archive(baseline, None, first, [(date(2024, 1, 1), date(2024, 1, 3))], effective)
    overlay = tmp_path / "overlay" / "pucsl"
    write_overlay(effective, {(2024, 1)}, overlay)
    overlay_metadata = json.loads((overlay / "overlay.json").read_text())
    assert overlay_metadata["effective_raw_provenance_sha256"]
    assert overlay_metadata["persisted_raw_sha256"]
    second = tmp_path / "second" / "pucsl"
    archive(second, "2024-02-01_2024-02-02.json", [])
    result = tmp_path / "second-effective" / "pucsl"
    materialize_archive(baseline, overlay, second, [(date(2024, 2, 1), date(2024, 2, 2))], result)
    assert verify_manifest(result).hash_ok.all()
    assert load_daily_generation(result).energy_mwh.tolist() == [12]
