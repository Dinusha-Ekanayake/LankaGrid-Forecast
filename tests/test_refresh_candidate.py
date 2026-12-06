"""Offline end-to-end checks against the frozen archive and deployed model."""
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import refresh_pucsl as command
from lankagrid.data import refresh
from lankagrid.data import build, dictionary, validation
from lankagrid.data.pucsl import MANIFEST_FIELDS


def archived_fetch(client, partitions):
    """Replay the existing exact month responses and plant snapshot."""
    selected = {f"{start}_{end}.json" for start, end in partitions}
    with (command.PUCSL / "MANIFEST.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows = [r for r in rows if r["file"] and (
        (r["endpoint"] == refresh.DAILY_ENDPOINT and Path(r["file"]).name in selected)
        or r["endpoint"] == refresh.PLANTS_ENDPOINT)]
    assert selected == {Path(r["file"]).name for r in rows if r["endpoint"] == refresh.DAILY_ENDPOINT}
    client.raw_dir.mkdir(parents=True)
    with client.manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            relative = Path(*Path(row["file"]).parts[1:])
            target = client.raw_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(command.PUCSL / relative, target)
            writer.writerow(row)


def test_frozen_replay_builds_unchanged_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(command.refresh, "fetch_checked", archived_fetch)
    monkeypatch.setattr(sys, "argv", ["refresh_pucsl.py", "--end", "2026-12-04",
                                     "--stage-dir", str(tmp_path / "stage")])
    assert command.main() == 0
    stage = tmp_path / "stage"
    result = json.loads((stage / "result.json").read_text())
    assert not result["raw_changed"] and not result["release_changed"]
    assert (stage / "candidate" / "raw" / "pucsl" / "MANIFEST.csv").exists()


def test_fetch_failure_produces_no_release(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("incomplete request")
    monkeypatch.setattr(command.refresh, "fetch_checked", fail)
    monkeypatch.setattr(sys, "argv", ["refresh_pucsl.py", "--end", "2026-12-04",
                                     "--stage-dir", str(tmp_path / "stage")])
    with pytest.raises(RuntimeError, match="incomplete"):
        command.main()
    assert not (tmp_path / "stage" / "candidate" / "release.json").exists()
    failure = json.loads((tmp_path / "stage" / "result.json").read_text())
    assert failure["status"] == "failed"
    assert failure["error_type"] == "RuntimeError"
    assert "incomplete request" in failure["error"]


def test_raw_only_revision_is_recorded(tmp_path, monkeypatch):
    def revised(client, partitions):
        archived_fetch(client, partitions)
        with client.manifest_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        row = next(r for r in rows if r["endpoint"] == refresh.PLANTS_ENDPOINT)
        path = client.raw_dir.parent / row["file"]
        body = json.loads(path.read_bytes())
        body["data"][0]["locationX"] = 123.456
        payload = json.dumps(body).encode()
        revised_path = path.with_name("snapshot_20261205T000000Z.json")
        path.rename(revised_path)
        revised_path.write_bytes(payload)
        row["file"] = "pucsl/metadata__power-plants/" + revised_path.name
        row["sha256"] = hashlib.sha256(payload).hexdigest()
        with client.manifest_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    monkeypatch.setattr(command.refresh, "fetch_checked", revised)
    monkeypatch.setattr(sys, "argv", ["refresh_pucsl.py", "--end", "2026-12-04",
                                     "--stage-dir", str(tmp_path / "stage")])
    assert command.main() == 0
    result = json.loads((tmp_path / "stage" / "result.json").read_text())
    assert result["raw_changed"] and not result["release_changed"]
    assert result["status"] == "validated"
    assert "source_lag_days" in result and "newly_excluded_dates" in result
    overlay_metadata = json.loads((tmp_path / "stage" / "candidate" / "raw" / "pucsl" / "overlay.json").read_text())
    assert overlay_metadata["effective_raw_provenance_sha256"]
    assert overlay_metadata["processed_release_id"]


def test_generation_revision_creates_changed_candidate(tmp_path, monkeypatch):
    def revised(client, partitions):
        archived_fetch(client, partitions)
        with client.manifest_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        row = next(r for r in rows if r["file"].endswith("2026-12-01_2026-12-04.json"))
        path = client.raw_dir.parent / row["file"]
        body = json.loads(path.read_bytes())
        body["data"][0]["dailyTotalEnergyInMwh"] += 1
        payload = json.dumps(body).encode()
        path.write_bytes(payload)
        row["sha256"] = hashlib.sha256(payload).hexdigest()
        with client.manifest_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    monkeypatch.setattr(command.refresh, "fetch_checked", revised)
    monkeypatch.setattr(sys, "argv", ["refresh_pucsl.py", "--end", "2026-12-04",
                                     "--stage-dir", str(tmp_path / "stage")])
    assert command.main() == 0
    stage = tmp_path / "stage"
    result = json.loads((stage / "result.json").read_text())
    assert result["raw_changed"] and result["release_changed"]
    assert "2026-12-01" in result["changed_dates"]
    assert all(day >= "2026-10-01" for day in result["changed_dates"])


def test_holiday_check_includes_full_year_and_excludes_partial_year():
    cfg = build.PreprocessConfig.from_json(ROOT / "configs" / "preprocessing.json")
    raw, grid, demand, exclusions = command.load_inputs()
    result = build.build_dataset(raw, grid, demand, cfg, exclusions)
    data = result.processed.copy()
    # Truncate to a complete 2025 plus an incomplete January 2026.
    data = data.loc[:"2026-01-15"].copy()
    table = dictionary.data_dictionary(data)

    def poya_result(frame):
        checks = validation.run_checks(frame, frame, table, result.events_matched, grid, cfg, command.PUCSL)
        return checks.set_index("check").loc["12 or 13 Poya days per full year", "result"]

    assert poya_result(data) == "PASS"
    data.loc["2025", "is_poya"] = False
    assert poya_result(data) == "FAIL"
