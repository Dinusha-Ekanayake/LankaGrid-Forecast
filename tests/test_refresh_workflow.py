"""Offline rehearsal of the actual publication shell block."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from lankagrid.data import release
from test_dataset_mirror import FakeHub

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from mirror_dataset import committed_release, mirror


def git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def test_publish_and_reconcile_in_temporary_repositories(tmp_path):
    bash = shutil.which("bash")
    if os.name == "nt":
        git_exe = Path(shutil.which("git"))
        bash = str(git_exe.parent.parent / "bin" / "bash.exe")
    if not bash or not Path(bash).exists():
        pytest.skip("Bash is needed to rehearse the workflow block")
    origin, work = tmp_path / "origin.git", tmp_path / "work"
    git("init", "--bare", "-q", str(origin), cwd=tmp_path)
    work.mkdir()
    git("init", "-q", "-b", "main", cwd=work)
    git("config", "user.name", "Test", cwd=work)
    git("config", "user.email", "test@example.com", cwd=work)
    git("config", "core.autocrlf", "false", cwd=work)
    (work / "readme").write_text("initial")
    git("add", "readme", cwd=work)
    git("commit", "-qm", "initial", cwd=work)
    git("remote", "add", "origin", str(origin), cwd=work)
    git("push", "-q", "-u", "origin", "main", cwd=work)

    artifact = tmp_path / "artifact"
    candidate = artifact / "candidate"
    (candidate / "raw" / "pucsl").mkdir(parents=True)
    (candidate / "raw" / "pucsl" / "MANIFEST.csv").write_text("manifest\n")
    (candidate / release.DATA_FILE).write_bytes(b"date,generation_mwh\n2025-01-01,42\n")
    (candidate / release.DICTIONARY_FILE).write_bytes(b"column,use\ndate,calendar\n")
    (candidate / "release.json").write_text(json.dumps(release.create_manifest(candidate, {})))
    (artifact / "result.json").write_text(json.dumps({"raw_changed": True, "release_changed": True}))

    workflow = (ROOT / ".github" / "workflows" / "refresh-pucsl.yml").read_text()
    block = workflow.split("      - name: Commit accepted snapshot", 1)[1].split("  mirror:", 1)[0]
    script = block.split("        run: |\n", 1)[1]
    script = "\n".join(line[10:] for line in script.splitlines() if line.strip())
    def shell_path(path):
        return "/" + path.drive[0].lower() + path.as_posix()[2:] if os.name == "nt" else str(path)
    env = dict(os.environ, DEFAULT_BRANCH="main", RUNNER_TEMP=shell_path(tmp_path),
               GITHUB_STEP_SUMMARY=shell_path(tmp_path / "summary"))
    subprocess.run([bash, "-c", script], cwd=work, env=env, check=True, capture_output=True, text=True)
    accepted = git("rev-parse", "HEAD", cwd=work)
    assert accepted == git("rev-parse", "refs/heads/main", cwd=origin)
    extracted = tmp_path / "extracted"
    committed_release(work, accepted, extracted)
    hub = FakeHub()
    assert mirror(hub, extracted, accepted)[1]
    (artifact / "result.json").write_text(json.dumps({"raw_changed": False, "release_changed": False}))
    subprocess.run([bash, "-c", script], cwd=work, env=env, check=True, capture_output=True, text=True)
    assert git("rev-parse", "HEAD", cwd=work) == accepted
    assert not mirror(hub, extracted, accepted)[1]
