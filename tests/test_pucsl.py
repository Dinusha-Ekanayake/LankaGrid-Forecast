import csv
import gzip
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lankagrid.data import pucsl  # noqa: E402


class FakeResponse:
    def __init__(self, status: int, body: bytes) -> None:
        self.status_code = status
        self.content = body


class FakeSession:
    """Returns 500 for ranges longer than max_days, otherwise a small JSON body."""

    def __init__(self, max_days: int = 31) -> None:
        self.headers: dict[str, str] = {}
        self.max_days = max_days
        self.urls: list[str] = []

    def get(self, url: str, timeout: int) -> FakeResponse:
        self.urls.append(url)
        q = dict(p.split("=") for p in url.split("?")[1].split("&"))
        span = (date.fromisoformat(q["to"]) - date.fromisoformat(q["from"])).days + 1
        if span > self.max_days:
            return FakeResponse(500, b"Internal Server Error")
        return FakeResponse(200, b'{"data":[{"x":1},{"x":2}],"message":"OK"}')


def make_client(tmp_path: Path, session: FakeSession) -> pucsl.PucslClient:
    return pucsl.PucslClient(tmp_path / "pucsl", tmp_path / "pucsl" / "MANIFEST.csv",
                             session=session, sleep=lambda s: None)


def test_month_chunks_cover_range_exactly_including_year_boundary():
    chunks = list(pucsl.month_chunks(date(2023, 11, 15), date(2024, 2, 10)))
    assert chunks == [
        (date(2023, 11, 15), date(2023, 11, 30)),
        (date(2023, 12, 1), date(2023, 12, 31)),
        (date(2024, 1, 1), date(2024, 1, 31)),
        (date(2024, 2, 1), date(2024, 2, 10)),
    ]


def test_day_chunks_and_validation():
    assert list(pucsl.day_chunks(date(2024, 1, 1), date(2024, 1, 7), 3)) == [
        (date(2024, 1, 1), date(2024, 1, 3)),
        (date(2024, 1, 4), date(2024, 1, 6)),
        (date(2024, 1, 7), date(2024, 1, 7)),
    ]
    with pytest.raises(ValueError):
        list(pucsl.day_chunks(date(2024, 1, 1), date(2024, 1, 2), 0))


def test_split_range():
    assert pucsl.split_range(date(2024, 1, 1), date(2024, 1, 1)) is None
    assert pucsl.split_range(date(2024, 1, 1), date(2024, 1, 4)) == (
        (date(2024, 1, 1), date(2024, 1, 2)), (date(2024, 1, 3), date(2024, 1, 4)))


def test_count_records_handles_bad_bodies():
    assert pucsl.count_records(b'{"data":[1,2,3]}') == 3
    assert pucsl.count_records(b"Internal Server Error") is None
    assert pucsl.count_records(b'{"data":{"a":1}}') is None
    assert pucsl.is_json_envelope(b'{"data":2023,"message":"OK"}')
    assert not pucsl.is_json_envelope(b"Internal Server Error")


def test_fetch_range_archives_exact_bytes_and_logs_sha256(tmp_path):
    client = make_client(tmp_path, FakeSession())
    paths = client.fetch_range("api/daily-generation-statistics",
                               date(2024, 6, 1), date(2024, 6, 30), {"dateAggregation": "day"})
    assert len(paths) == 1
    body = gzip.decompress(paths[0].read_bytes())
    rows = list(csv.DictReader(client.manifest_path.open(encoding="utf-8")))
    assert rows[0]["sha256"] == pucsl.sha256_hex(body)
    assert rows[0]["records"] == "2" and rows[0]["http_status"] == "200"
    assert "dateAggregation=day" in rows[0]["url"]


def test_fetch_range_splits_on_server_error_and_logs_failure(tmp_path):
    session = FakeSession(max_days=2)
    client = make_client(tmp_path, session)
    paths = client.fetch_range("api/actual-system-dispatch", date(2024, 1, 1), date(2024, 1, 4))
    assert [p.name for p in paths] == ["2024-01-01_2024-01-02.json.gz", "2024-01-03_2024-01-04.json.gz"]
    rows = list(csv.DictReader(client.manifest_path.open(encoding="utf-8")))
    assert rows[0]["http_status"] == "500" and "splitting" in rows[0]["note"]
    # 4-day request is retried MAX_ATTEMPTS times, then two successful halves
    assert len(session.urls) == pucsl.MAX_ATTEMPTS + 2


def test_fetch_range_exclusive_end_sends_next_day(tmp_path):
    session = FakeSession()
    client = make_client(tmp_path, session)
    paths = client.fetch_range("api/actual-system-dispatch", date(2024, 6, 1), date(2024, 6, 3),
                               {"dateAggregation": "15min"}, exclusive_end=True)
    assert "from=2024-06-01&to=2024-06-04" in session.urls[0]
    assert paths[0].name == "2024-06-01_2024-06-03.json.gz"


def test_fetch_range_is_resumable(tmp_path):
    session = FakeSession()
    client = make_client(tmp_path, session)
    client.fetch_range("api/x", date(2024, 1, 1), date(2024, 1, 31))
    client.fetch_range("api/x", date(2024, 1, 1), date(2024, 1, 31))
    assert len(session.urls) == 1
