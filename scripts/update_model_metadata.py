"""Refresh DSPy's bundled metadata from a released LiteLLM wheel, without importing it.

Run: python -I -S scripts/update_model_metadata.py VERSION
CI selects a pinned manifest with --select (requires packaging), then passes that
JSON to --manifest in fresh validation and publication jobs. Neither consumes
executable artifacts from another job. No candidate wheel is installed/imported.
"""

import argparse
import gzip
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

TARGET = Path(__file__).resolve().parents[1] / "dspy/clients/model_metadata"
# Supply-chain incident: reject BEFORE any artifact request, including explicit versions.
BLOCKED = {"1.107.0"}
VERSION = r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:\.post(?:0|[1-9][0-9]*))?"
CATALOG = "litellm/model_prices_and_context_window_backup.json"
DATA_LIMIT = 32 * 1024 * 1024
WHEEL_LIMIT = 128 * 1024 * 1024
UPSTREAM = "https://api.github.com/repos/BerriAI/litellm/git"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Redirects are not allowed for metadata sources")


def download(url, limit=DATA_LIMIT):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.netloc not in {
        "pypi.org", "files.pythonhosted.org", "api.github.com", "raw.githubusercontent.com",
    } or parsed.query or parsed.fragment):
        raise ValueError("Unexpected metadata source URL")
    request = urllib.request.Request(url, headers={"User-Agent": "DSPy/metadata-refresh"})
    with urllib.request.build_opener(NoRedirect()).open(request, timeout=60) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Metadata download exceeds size limit")
    return data


def check_version(version):
    if not isinstance(version, str) or not re.fullmatch(VERSION, version) or version in BLOCKED:
        raise ValueError("Expected an eligible canonical stable/post LiteLLM version")


def artifact(version):
    check_version(version)
    release = json.loads(download(f"https://pypi.org/pypi/litellm/{version}/json"))
    if release["info"]["version"] != version:
        raise ValueError("PyPI release version mismatch")
    wheels = sorted((a for a in release["urls"] if a["filename"].endswith(".whl") and not a["yanked"]),
                    key=lambda a: a["filename"])
    if not wheels:
        raise ValueError("Release has no non-yanked wheel")
    selected = wheels[0]
    if (not selected["url"].startswith("https://files.pythonhosted.org/packages/")
            or not re.fullmatch(r"[0-9a-f]{64}", selected["digests"]["sha256"])
            or not 0 < selected["size"] <= WHEEL_LIMIT):
        raise ValueError("Invalid wheel provenance or size")
    return {"version": version, "source": selected["url"], "wheel_sha256": selected["digests"]["sha256"]}


def tag_commit(version):
    check_version(version)
    obj = json.loads(download(f"{UPSTREAM}/ref/tags/v{version}"))["object"]
    for _ in range(5):
        if not re.fullmatch(r"[0-9a-f]{40}", obj["sha"]):
            break
        if obj["type"] == "commit":
            return obj["sha"]
        if obj["type"] != "tag":
            break
        obj = json.loads(download(f"{UPSTREAM}/tags/{obj['sha']}"))["object"]
    raise ValueError("Release tag does not resolve to a commit")


def select(target=TARGET):
    from packaging.version import InvalidVersion, Version

    releases = json.loads(download("https://pypi.org/pypi/litellm/json"))["releases"]
    eligible = []
    for name, files in releases.items():
        try:
            check_version(name)
            version = Version(name)
        except (ValueError, InvalidVersion):
            continue
        if any(a["filename"].endswith(".whl") and not a["yanked"] for a in files):
            eligible.append(version)
    if not eligible:
        raise ValueError("No eligible LiteLLM release")
    current = json.loads((target / "provenance.json").read_text())
    latest = max(eligible)
    if latest < Version(current["version"]):
        raise ValueError("Refusing metadata downgrade")
    selected = artifact(str(latest))
    if latest == Version(current["version"]):
        if any(selected[key] != current[key] for key in selected):
            raise ValueError("Bundled release artifact moved")
        if hashlib.sha256(gzip.decompress((target / "snapshot.json.gz").read_bytes())).hexdigest() != current["snapshot_sha256"]:
            raise ValueError("Bundled snapshot checksum mismatch")
        if "upstream_commit" in current and tag_commit(str(latest)) != current["upstream_commit"]:
            raise ValueError("Bundled release tag moved")
        return None
    return {**selected, "upstream_commit": tag_commit(str(latest))}


def reject_constant(value):
    raise ValueError(f"Non-finite JSON value: {value}")


def catalog(data):
    result = json.loads(data, parse_constant=reject_constant)
    if not isinstance(result, dict) or not result or any(not isinstance(v, dict) for v in result.values()):
        raise ValueError("Catalog must be a nonempty object of objects")
    return result


def refresh(manifest, target=TARGET):
    if set(manifest) != {"version", "source", "wheel_sha256", "upstream_commit"}:
        raise ValueError("Unexpected manifest fields")
    version = manifest["version"]
    check_version(version)
    current = json.loads((target / "provenance.json").read_text())
    check_version(current["version"])
    # Canonical three-part releases, optionally followed by .postN, compare as
    # integer tuples. Validation/publication remain stdlib-only (-I -S).
    if tuple(map(int, re.findall(r"\d+", version))) < tuple(map(int, re.findall(r"\d+", current["version"]))):
        raise ValueError("Refusing metadata downgrade")
    if version == current["version"] and any(manifest[key] != current[key] for key in manifest if key in current):
        raise ValueError("Bundled release provenance moved")
    expected = {**artifact(version), "upstream_commit": tag_commit(version)}
    if manifest != expected:
        raise ValueError("Release provenance changed since selection")
    wheel = download(manifest["source"], WHEEL_LIMIT)
    if hashlib.sha256(wheel).hexdigest() != manifest["wheel_sha256"]:
        raise ValueError("Wheel checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
        names = archive.namelist()
        licenses = [name for name in names if re.fullmatch(r"litellm-[^/]+\.dist-info/(?:licenses/)?LICENSE", name)]
        if names.count(CATALOG) != 1 or len(licenses) != 1:
            raise ValueError("Missing or ambiguous wheel metadata/license")
        extracted = []
        for name, limit in ((CATALOG, DATA_LIMIT), (licenses[0], 1024 * 1024)):
            with archive.open(name) as member:
                data = member.read(limit + 1)
            if len(data) > limit:
                raise ValueError("Wheel member exceeds size limit")
            extracted.append(data)
        data, license_text = extracted
    if license_text != (target / "LICENSE").read_bytes():
        raise ValueError("License changed; human review required")
    upstream = download(f"https://raw.githubusercontent.com/BerriAI/litellm/{manifest['upstream_commit']}/model_prices_and_context_window.json")
    if data != upstream:
        raise ValueError("Wheel catalog differs from tagged source")
    new = catalog(data)
    old = catalog(gzip.decompress((target / "snapshot.json.gz").read_bytes()))
    changed = [key for key in new.keys() & old.keys() if new[key] != old[key]]
    fields = sorted({field for key in changed for field in new[key].keys() | old[key].keys()
                     if field not in new[key] or field not in old[key] or new[key][field] != old[key][field]})
    summary = {"added": len(new.keys() - old.keys()), "removed": len(old.keys() - new.keys()),
               "changed": len(changed), "changed_fields": fields}
    # Complete every check before replacing the last usable snapshot.
    # GzipFile gives stable header bytes across supported Python versions.
    compressed = io.BytesIO()
    with gzip.GzipFile(fileobj=compressed, mode="wb", filename="", mtime=0) as stream:
        stream.write(data)
    (target / "snapshot.json.gz").write_bytes(compressed.getvalue())
    (target / "LICENSE").write_bytes(license_text)
    (target / "provenance.json").write_text(json.dumps(
        {**manifest, "snapshot_sha256": hashlib.sha256(data).hexdigest()}, indent=2,
    ) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("version", nargs="?")
    source.add_argument("--select", action="store_true", help="Print a pinned manifest, or nothing if current")
    source.add_argument("--manifest", help="Refresh from an exact JSON manifest")
    args = parser.parse_args()
    if args.select:
        selected = select()
        if selected is not None:
            print(json.dumps(selected, separators=(",", ":")))
    else:
        manifest = json.loads(args.manifest) if args.manifest else {
            **artifact(args.version), "upstream_commit": tag_commit(args.version),
        }
        print(json.dumps(refresh(manifest), sort_keys=True))


if __name__ == "__main__":
    main()
