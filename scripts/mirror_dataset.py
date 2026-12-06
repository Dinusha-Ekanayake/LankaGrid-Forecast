"""Mirror a committed live data release to the Hugging Face dataset."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lankagrid.data import release

REPO = "Dinusha-Ekanayake/lankagrid-daily-generation"
BEGIN = "<!-- lankagrid-live:start -->"
END = "<!-- lankagrid-live:end -->"


def update_card(card: str, metadata: dict, source_sha: str) -> str:
    """Update managed facts while retaining the existing card's remaining content."""
    facts = (f"{BEGIN}\n"
             f"Coverage: {metadata['first_date']} to {metadata['last_date']}. "
             f"{metadata['rows']:,} rows, {metadata['trusted_days']:,} trusted targets.\n\n"
             f"CSV SHA-256: `{metadata['sha256'][release.DATA_FILE]}`  \n"
             f"Source Git commit: `{source_sha}`\n{END}")
    if BEGIN in card or END in card:
        if card.count(BEGIN) != 1 or card.count(END) != 1 or card.index(BEGIN) > card.index(END):
            raise ValueError("Malformed managed data-card section")
        return card[:card.index(BEGIN)] + facts + card[card.index(END) + len(END):]
    if not card.startswith("---\n") or "## Summary\n" not in card:
        raise ValueError("Unrecognized dataset card")
    card, titles = re.subn(r"(?m)^(# LankaGrid: .*?\(PUCSL, )\d{4} to \d{4}(\))$",
                            r"\g<1>historical and current\2", card)
    card, summaries = re.subn(
        r"One row per calendar day from \d{4}-\d{2}-\d{2} to \d{4}-\d{2}-\d{2} "
        r"\([\d,]+ rows, [\d,]+ with a trusted target\), built from the",
        "One row per calendar day, built from the", card)
    card, counts = re.subn(r" \([\d,]+ of [\d,]+ days\)", "", card)
    if (titles, summaries, counts) != (1, 1, 1):
        raise ValueError("Dataset card requires review before managed updates")
    return card.replace("## Summary\n", "## Summary\n" + facts + "\n\n", 1)


def committed_release(repo: Path, revision: str, destination: Path) -> str:
    """Extract exactly the files from the requested Git commit, ignoring the working tree."""
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--verify", revision + "^{commit}"],
                                  text=True).strip()
    destination.mkdir()
    for name in (release.DATA_FILE, release.DICTIONARY_FILE, "release.json"):
        content = subprocess.check_output(["git", "-C", str(repo), "show", f"{sha}:data/live/{name}"])
        (destination / name).write_bytes(content)
    if release.verify_manifest(destination) is None:
        raise ValueError("Committed release is missing")
    return sha


def mirror(client, directory: Path, source_sha: str, repo_id: str = REPO) -> tuple[str, bool]:
    """Reconcile one accepted release; client methods read and commit immutable revisions."""
    metadata = release.verify_manifest(directory)
    if metadata is None:
        raise ValueError("Release is missing")
    head = client.head(repo_id)
    card = client.read(repo_id, "README.md", head).decode("utf-8")
    desired = {
        release.DATA_FILE: (directory / release.DATA_FILE).read_bytes(),
        release.DICTIONARY_FILE: (directory / release.DICTIONARY_FILE).read_bytes(),
        "release.json": (directory / "release.json").read_bytes(),
        "README.md": update_card(card, metadata, source_sha).encode("utf-8"),
    }
    current = {name: client.read(repo_id, name, head, missing_ok=True) for name in desired}
    if current == desired:
        return head, False
    new_head = client.commit(repo_id, desired, head)
    for name, expected in desired.items():
        if client.read(repo_id, name, new_head) != expected:
            raise ValueError(f"Mirror verification failed for {name} at {new_head}")
    return new_head, True


class HubClient:
    def __init__(self):
        from huggingface_hub import HfApi
        self.api = HfApi()

    def head(self, repo_id):
        return self.api.dataset_info(repo_id, revision="main").sha

    def read(self, repo_id, name, revision, missing_ok=False):
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError
        try:
            path = hf_hub_download(repo_id, name, repo_type="dataset", revision=revision)
        except EntryNotFoundError:
            if missing_ok:
                return None
            raise
        return Path(path).read_bytes()

    def commit(self, repo_id, files, parent):
        from huggingface_hub import CommitOperationAdd
        operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=data) for name, data in files.items()]
        result = self.api.create_commit(repo_id, repo_type="dataset", revision="main", parent_commit=parent,
                                        operations=operations, commit_message="Update validated generation dataset")
        return result.oid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision", help="Accepted Git release commit")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "release"
        sha = committed_release(ROOT, args.revision, directory)
        revision, changed = mirror(HubClient(), directory, sha)
        print(json.dumps({"source_sha": sha, "hub_revision": revision, "uploaded": changed}))


if __name__ == "__main__":
    main()
