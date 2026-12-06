"""Create and verify metadata for a live dataset snapshot."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = 1
DATA_FILE = "lka_daily_generation.csv"
DICTIONARY_FILE = "data_dictionary.csv"


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_hash(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def create_manifest(directory: Path, provenance: dict[str, str], created_at: datetime | None = None) -> dict:
    """Describe the written CSVs; provenance maps stable relative input names to their hashes."""
    directory = Path(directory)
    hashes = {name: _hash(directory / name) for name in (DATA_FILE, DICTIONARY_FILE)}
    table = pd.read_csv(directory / DATA_FILE, parse_dates=["date"])
    if table.empty or table["date"].isna().any() or table["generation_mwh"].notna().sum() == 0:
        raise ValueError("Snapshot must contain dated rows and a trusted generation value")
    created_at = created_at or datetime.now(timezone.utc)
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError("Creation time must include a timezone")
    identity = {"schema_version": SCHEMA_VERSION, "sha256": hashes}
    return {
        **identity,
        "release_id": _canonical_hash(identity),
        "provenance_sha256": _canonical_hash(provenance),
        "rows": len(table),
        "trusted_days": int(table["generation_mwh"].notna().sum()),
        "first_date": table["date"].min().date().isoformat(),
        "last_date": table["date"].max().date().isoformat(),
        "latest_trusted_date": table.loc[table["generation_mwh"].notna(), "date"].max().date().isoformat(),
        "created_utc": created_at.astimezone(timezone.utc).isoformat(timespec="seconds"),
    }


def verify_manifest(directory: Path) -> dict | None:
    """Return a verified manifest, or None when the live directory does not exist."""
    directory = Path(directory)
    if not directory.exists():
        return None
    try:
        manifest = json.loads((directory / "release.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest["schema_version"] != SCHEMA_VERSION:
            raise ValueError("Unsupported release manifest")
        hashes = manifest["sha256"]
        if not isinstance(hashes, dict) or set(hashes) != {DATA_FILE, DICTIONARY_FILE}:
            raise ValueError("Invalid release file hashes")
        if any(_hash(directory / name) != expected for name, expected in hashes.items()):
            raise ValueError("Release file hash mismatch")
        if manifest["release_id"] != _canonical_hash({"schema_version": SCHEMA_VERSION, "sha256": hashes}):
            raise ValueError("Release identity mismatch")
        actual = create_manifest(directory, {}, datetime.fromisoformat(manifest["created_utc"]))
        for key in ("rows", "trusted_days", "first_date", "last_date", "latest_trusted_date"):
            if manifest[key] != actual[key]:
                raise ValueError(f"Release metadata mismatch: {key}")
        provenance = manifest["provenance_sha256"]
        if not isinstance(provenance, str) or len(provenance) != 64 or any(c not in "0123456789abcdef" for c in provenance):
            raise ValueError("Invalid provenance hash")
        return manifest
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid live release: {error}") from error
