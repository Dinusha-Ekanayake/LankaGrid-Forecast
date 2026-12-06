import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from mirror_dataset import committed_release, mirror
from lankagrid.data import release


class FakeHub:
    def __init__(self):
        self.versions = {"one": {"README.md": (ROOT / "docs" / "DATA_CARD.md").read_text(encoding="utf-8").encode()}}
        self.current = "one"
        self.fail_commit = False
        self.corrupt_read = False
        self.commits = 0

    def head(self, repo):
        return self.current

    def read(self, repo, name, revision, missing_ok=False):
        value = self.versions[revision].get(name)
        if value is None and not missing_ok:
            raise FileNotFoundError(name)
        if self.corrupt_read and name == release.DATA_FILE and revision != "one":
            return b"corrupt"
        return value

    def commit(self, repo, files, parent):
        if self.fail_commit or parent != self.current:
            raise RuntimeError("conflict or unavailable")
        self.commits += 1
        self.current = str(self.commits)
        self.versions[self.current] = dict(files)
        return self.current


@pytest.fixture
def snapshot(tmp_path):
    directory = tmp_path / "release"
    directory.mkdir()
    (directory / release.DATA_FILE).write_bytes(b"date,generation_mwh\n2025-01-01,42\n")
    (directory / release.DICTIONARY_FILE).write_bytes(b"column,use\ndate,calendar\n")
    (directory / "release.json").write_text(json.dumps(release.create_manifest(directory, {})))
    return directory


def test_upload_then_retry_is_noop_and_card_preserves_content(snapshot):
    hub = FakeHub()
    old = hub.versions["one"]["README.md"].decode()
    revision, changed = mirror(hub, snapshot, "a" * 40)
    assert changed and hub.commits == 1
    card = hub.versions[revision]["README.md"].decode()
    assert card.startswith(old[:old.index("---", 3) + 3])
    assert "## Known limitations" in card and "4,610" not in card
    assert "2025-01-01" in card and "1 rows" in card
    assert mirror(hub, snapshot, "a" * 40) == (revision, False)


def test_failed_commit_retry_and_failed_verification_retry(snapshot):
    hub = FakeHub()
    hub.fail_commit = True
    with pytest.raises(RuntimeError):
        mirror(hub, snapshot, "a" * 40)
    hub.fail_commit = False
    hub.corrupt_read = True
    with pytest.raises(ValueError, match="verification"):
        mirror(hub, snapshot, "a" * 40)
    hub.corrupt_read = False
    assert mirror(hub, snapshot, "a" * 40) == ("1", False)
    assert hub.commits == 1


def test_reads_committed_bytes_ignoring_working_tree(tmp_path, snapshot):
    repo = tmp_path / "git"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    dest = repo / "data" / "live"
    dest.mkdir(parents=True)
    for file in snapshot.iterdir():
        (dest / file.name).write_bytes(file.read_bytes())
    subprocess.run(["git", "-C", str(repo), "add", "data/live"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "snapshot"], check=True)
    (dest / release.DATA_FILE).write_text("uncommitted")
    extracted = tmp_path / "extracted"
    sha = committed_release(repo, "HEAD", extracted)
    assert len(sha) == 40
    assert (extracted / release.DATA_FILE).read_bytes() == (snapshot / release.DATA_FILE).read_bytes()


def test_concurrent_remote_edit_is_preserved_and_retry_reconciles(snapshot):
    hub = FakeHub()
    original_commit = hub.commit

    def concurrent_update(repo, files, parent):
        hub.versions["concurrent"] = dict(hub.versions["one"])
        hub.versions["concurrent"]["README.md"] += b"\nAdditional contributor note.\n"
        hub.current = "concurrent"
        return original_commit(repo, files, parent)

    hub.commit = concurrent_update
    with pytest.raises(RuntimeError, match="conflict"):
        mirror(hub, snapshot, "a" * 40)
    assert hub.versions["concurrent"]["README.md"].endswith(b"Additional contributor note.\n")
    hub.commit = original_commit
    revision, changed = mirror(hub, snapshot, "a" * 40)
    assert changed
    assert hub.versions[revision]["README.md"].endswith(b"Additional contributor note.\n")
