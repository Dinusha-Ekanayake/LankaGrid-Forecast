"""Client for the official PUCSL electricity dispatch data portal.

Source: Public Utilities Commission of Sri Lanka (PUCSL), https://gendata.pucsl.gov.lk
(linked as "Data Portal" from the official site https://www.pucsl.gov.lk).

Every response is stored byte-for-byte as received (gzip-compressed on disk), hashed
with SHA-256 over the uncompressed bytes, and recorded in a manifest so that any
downstream number can be traced back to an exact official API response.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterator
from urllib.parse import urlencode

import requests

BASE_URL = "https://gendata.pucsl.gov.lk"
USER_AGENT = "LankaGrid-Forecast academic research client (python-requests)"
REQUEST_TIMEOUT_S = 120
MAX_ATTEMPTS = 3
BACKOFF_S = 5.0
POLITE_DELAY_S = 1.0

MANIFEST_FIELDS = [
    "retrieved_at_utc", "endpoint", "date_from", "date_to", "url", "http_status",
    "bytes", "sha256", "records", "file", "note",
]

log = logging.getLogger("lankagrid.pucsl")


@dataclass(frozen=True)
class FetchResult:
    url: str
    status: int
    body: bytes
    elapsed_s: float


def build_url(endpoint: str, params: dict[str, str] | None = None) -> str:
    """Return the full API URL for an endpoint such as 'api/daily-generation-statistics'."""
    url = f"{BASE_URL}/{endpoint.strip('/')}"
    return f"{url}?{urlencode(params)}" if params else url


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def month_chunks(start: date, end: date) -> Iterator[tuple[date, date]]:
    """Yield (first_day, last_day) per calendar month, clipped to [start, end]."""
    cur = start
    while cur <= end:
        nxt = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
        yield cur, min(nxt - timedelta(days=1), end)
        cur = nxt


def day_chunks(start: date, end: date, size_days: int) -> Iterator[tuple[date, date]]:
    """Yield consecutive inclusive ranges of at most size_days days."""
    if size_days < 1:
        raise ValueError("size_days must be >= 1")
    cur = start
    while cur <= end:
        last = min(cur + timedelta(days=size_days - 1), end)
        yield cur, last
        cur = last + timedelta(days=1)


def split_range(start: date, end: date) -> tuple[tuple[date, date], tuple[date, date]] | None:
    """Split an inclusive date range into two halves; None if it is a single day."""
    if start >= end:
        return None
    mid = start + timedelta(days=(end - start).days // 2)
    return (start, mid), (mid + timedelta(days=1), end)


def count_records(body: bytes) -> int | None:
    """Number of items in the API's {'data': [...]} envelope, or None if not that shape."""
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    data = payload.get("data") if isinstance(payload, dict) else None
    return len(data) if isinstance(data, list) else None


def is_json_envelope(body: bytes) -> bool:
    """True if body is a JSON object with a 'data' key (scalar or list)."""
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return False
    return isinstance(payload, dict) and "data" in payload


class PucslClient:
    """Polite, retrying HTTP client that archives every successful response."""

    def __init__(self, raw_dir: Path, manifest_path: Path,
                 session: requests.Session | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 polite_delay_s: float = POLITE_DELAY_S) -> None:
        self.raw_dir = raw_dir
        self.manifest_path = manifest_path
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        self.sleep = sleep
        self.polite_delay_s = polite_delay_s

    # ---- HTTP -----------------------------------------------------------------
    def get(self, url: str) -> FetchResult:
        """GET with retries on network errors and 5xx. Returns the last result."""
        last: FetchResult | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            t0 = time.monotonic()
            try:
                resp = self.session.get(url, timeout=REQUEST_TIMEOUT_S)
                last = FetchResult(url, resp.status_code, resp.content, time.monotonic() - t0)
            except requests.RequestException as exc:
                log.warning("attempt %d/%d network error url=%s err=%r", attempt, MAX_ATTEMPTS, url, exc)
                last = FetchResult(url, 0, b"", time.monotonic() - t0)
            else:
                log.info("attempt %d/%d status=%d bytes=%d elapsed=%.1fs url=%s",
                         attempt, MAX_ATTEMPTS, last.status, len(last.body), last.elapsed_s, url)
                if last.status < 500:
                    break
            if attempt < MAX_ATTEMPTS:
                self.sleep(BACKOFF_S * attempt)
        self.sleep(self.polite_delay_s)
        assert last is not None
        return last

    # ---- archiving --------------------------------------------------------------
    def archive_path(self, endpoint: str, start: date | None, end: date | None) -> Path:
        name = endpoint.strip("/").split("/", 1)[-1].replace("/", "__")
        if start and end:
            stem = f"{start.isoformat()}_{end.isoformat()}"
        else:
            stem = f"snapshot_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
        return self.raw_dir / name / f"{stem}.json.gz"

    def already_archived(self, endpoint: str, start: date, end: date) -> bool:
        return self.archive_path(endpoint, start, end).exists()

    def record(self, *, endpoint: str, start: date | None, end: date | None,
               result: FetchResult, path: Path | None, note: str = "") -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.manifest_path.exists()
        row = {
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "endpoint": endpoint,
            "date_from": start.isoformat() if start else "",
            "date_to": end.isoformat() if end else "",
            "url": result.url,
            "http_status": result.status,
            "bytes": len(result.body),
            "sha256": sha256_hex(result.body) if result.body else "",
            "records": count_records(result.body) if result.status == 200 else "",
            "file": path.relative_to(self.raw_dir.parent).as_posix() if path else "",
            "note": note,
        }
        with self.manifest_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
            if is_new:
                writer.writeheader()
            writer.writerow(row)

    def save(self, path: Path, body: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # mtime=0 keeps the .gz byte-identical for identical responses.
        with path.open("wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
            gz.write(body)

    # ---- high-level fetches -------------------------------------------------------
    def fetch_snapshot(self, endpoint: str) -> Path | None:
        """Fetch a parameterless endpoint (e.g. metadata) and archive it."""
        result = self.get(build_url(endpoint))
        ok = result.status == 200 and is_json_envelope(result.body)
        path = self.archive_path(endpoint, None, None) if ok else None
        if path:
            self.save(path, result.body)
        self.record(endpoint=endpoint, start=None, end=None, result=result, path=path,
                    note="" if ok else "not saved: non-200 or unexpected body")
        return path

    def fetch_range(self, endpoint: str, start: date, end: date,
                    extra_params: dict[str, str] | None = None,
                    exclusive_end: bool = False) -> list[Path]:
        """Fetch the inclusive day range [start, end]; on failure split it in half recursively.

        exclusive_end: the endpoint treats 'to' as an exclusive UTC instant (true for
        actual-system-dispatch), so 'to' is sent as end + 1 day to cover the whole last day.
        """
        if self.already_archived(endpoint, start, end):
            log.info("skip (archived) %s %s..%s", endpoint, start, end)
            return [self.archive_path(endpoint, start, end)]
        to = end + timedelta(days=1) if exclusive_end else end
        params = {**(extra_params or {}), "from": start.isoformat(), "to": to.isoformat()}
        result = self.get(build_url(endpoint, params))
        if result.status == 200 and count_records(result.body) is not None:
            path = self.archive_path(endpoint, start, end)
            self.save(path, result.body)
            self.record(endpoint=endpoint, start=start, end=end, result=result, path=path)
            return [path]
        halves = split_range(start, end)
        note = "failed; splitting range" if halves else "failed; single day, giving up"
        self.record(endpoint=endpoint, start=start, end=end, result=result, path=None, note=note)
        log.error("%s %s..%s status=%d -> %s", endpoint, start, end, result.status, note)
        if not halves:
            return []
        return [p for half in halves
                for p in self.fetch_range(endpoint, *half, extra_params=extra_params, exclusive_end=exclusive_end)]
