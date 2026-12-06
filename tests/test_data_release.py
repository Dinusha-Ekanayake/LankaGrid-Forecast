import json
from datetime import datetime, timezone

import pytest

from lankagrid.data.release import create_manifest, verify_manifest


def snapshot(path):
    path.mkdir()
    (path / "lka_daily_generation.csv").write_text(
        "date,generation_mwh\n2025-01-01,1200\n2025-01-02,\n", encoding="utf-8"
    )
    (path / "data_dictionary.csv").write_text("column,use\ndate,calendar\n", encoding="utf-8")


def test_identity_ignores_path_clock_and_provenance_order(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    snapshot(a)
    snapshot(b)
    first = create_manifest(a, {"raw/a": "a", "config": "b"}, datetime(2025, 1, 1, tzinfo=timezone.utc))
    second = create_manifest(b, {"config": "b", "raw/a": "a"}, datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert first["release_id"] == second["release_id"]
    assert first["provenance_sha256"] == second["provenance_sha256"]
    assert (first["rows"], first["trusted_days"], first["latest_trusted_date"]) == (2, 1, "2025-01-01")
    with (b / "lka_daily_generation.csv").open("a", encoding="utf-8") as file:
        file.write(" ")
    assert create_manifest(b, {})["release_id"] != first["release_id"]


def test_missing_and_corrupt_releases(tmp_path):
    directory = tmp_path / "live"
    assert verify_manifest(directory) is None
    snapshot(directory)
    with pytest.raises(ValueError, match="Invalid live release"):
        verify_manifest(directory)
    manifest = create_manifest(directory, {"raw/a": "abc"})
    path = directory / "release.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert verify_manifest(directory) == manifest
    (directory / "data_dictionary.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_manifest(directory)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid live release"):
        verify_manifest(directory)
