"""Publish a validated metadata proposal, without checking out or updating PR code.

Used only by the fresh publisher job in refresh_model_metadata.yml. The updater
must first reconstruct the pinned candidate in this checkout. The only writable
paths are the three metadata data files; existing PRs/branches are never edited.
"""

import base64
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPOSITORY = "stanfordnlp/dspy"
ROOT = Path(__file__).resolve().parents[1]
PREFIX = "dspy/clients/model_metadata"
FILES = ("snapshot.json.gz", "LICENSE", "provenance.json")


def github(path, payload=None):
    command = ["gh", "api", f"repos/{REPOSITORY}/{path}"]
    if payload is not None:
        command += ["--method", "POST", "--input", "-"]
    result = subprocess.run(command, input=json.dumps(payload) if payload is not None else None,
                            check=True, stdout=subprocess.PIPE, text=True, timeout=60)
    return json.loads(result.stdout)


def publish(base, summary, root=ROOT):
    if not re.fullmatch(r"[0-9a-f]{40}", base):
        raise ValueError("Expected the validated base commit")
    record = json.loads((root / PREFIX / "provenance.json").read_text())
    version = record["version"]
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:\.post[0-9]+)?", version):
        raise ValueError("Invalid candidate version")
    branch = f"automation/litellm-metadata-{version}"
    # An existing proposal, including a manually closed one, is a human-owned
    # decision. Do not reopen it, replace its description, or rewrite its branch.
    if github(f"pulls?state=all&head=stanfordnlp:{branch}&per_page=100"):
        print("This release already has a PR; leaving it unchanged.")
        return
    page = 1
    while True:
        pulls = github(f"pulls?state=open&per_page=100&page={page}")
        if any(p["head"]["ref"].startswith(("automation/litellm-metadata-", "automation/metadata-litellm-",
                                           "automation/update-model-metadata")) for p in pulls):
            print("A metadata PR is awaiting review; leaving it unchanged.")
            return
        if len(pulls) < 100:
            break
        page += 1
    if any(ref["ref"] == f"refs/heads/{branch}" for ref in github(f"git/matching-refs/heads/{branch}")):
        raise ValueError("Candidate branch already exists without a PR; inspect it manually")
    if github("git/ref/heads/main")["object"]["sha"] != base:
        raise ValueError("Default branch changed; retry from the new base")
    tree = []
    for name in FILES:
        path = root / PREFIX / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 32 * 1024 * 1024:
            raise ValueError("Expected bounded, regular metadata files")
        blob = github("git/blobs", {"content": base64.b64encode(path.read_bytes()).decode(), "encoding": "base64"})
        tree.append({"path": f"{PREFIX}/{name}", "mode": "100644", "type": "blob", "sha": blob["sha"]})
    base_tree = github(f"git/commits/{base}")["tree"]["sha"]
    new_tree = github("git/trees", {"base_tree": base_tree, "tree": tree})["sha"]
    if new_tree == base_tree:
        print("Metadata already matches the base.")
        return
    title = f"Refresh LiteLLM metadata to {version}"
    commit = github("git/commits", {"message": title, "tree": new_tree, "parents": [base]})["sha"]
    if github("git/ref/heads/main")["object"]["sha"] != base:
        raise ValueError("Default branch changed before publication; retry from the new base")
    # Create-only API: a race cannot overwrite a human branch, even when its
    # history happens to be an ancestor of the candidate. No force push/merge.
    github("git/refs", {"ref": f"refs/heads/{branch}", "sha": commit})
    body = (f"Refresh the bundled snapshot from LiteLLM {version}; license unchanged.\n\n"
            f"Catalog entries: {summary['added']} added, {summary['removed']} removed, {summary['changed']} changed. "
            "Wheel hash and source commit are recorded in provenance.\n\n"
            "Offline metadata tests passed. Human review is required for pricing/capability semantics. "
            "Approve the pending workflows to run CI; this automation does not merge PRs.")
    pr = github("pulls", {"title": title, "head": branch, "base": "main", "body": body})
    print(pr["html_url"])


if __name__ == "__main__":
    publish(os.environ["GITHUB_SHA"], json.loads(Path(sys.argv[1]).read_text()))
