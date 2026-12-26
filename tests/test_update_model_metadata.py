"""Metadata maintenance uses public release data, never candidate Python code."""

import base64
import gzip
import hashlib
import io
import json
import zipfile

import pytest

from scripts import publish_model_metadata as publisher
from scripts import update_model_metadata as updater


@pytest.fixture
def release(tmp_path, monkeypatch):
    old = b'{"removed":{},"kept":{"input_cost_per_token":2}}'
    new = b'{"added":{},"kept":{"input_cost_per_token":3,"supports_vision":false}}'
    version = "1.10.0.post1"
    commit = "b" * 40
    source = f"https://files.pythonhosted.org/packages/test/litellm-{version}.whl"
    target = tmp_path / publisher.PREFIX
    target.mkdir(parents=True)
    (target / "snapshot.json.gz").write_bytes(gzip.compress(old))
    (target / "LICENSE").write_bytes(b"MIT test license\n")
    (target / "provenance.json").write_text(json.dumps({"version": "1.9.0"}))

    def wheel(data=new, license_text=b"MIT test license\n", duplicate=False):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr(updater.CATALOG, data)
            archive.writestr(f"litellm-{version}.dist-info/LICENSE", license_text)
            archive.writestr("litellm/__init__.py", "raise AssertionError('candidate imported')")
            archive.writestr("evil.pth", "import sys; sys.exit('startup hook executed')")
            archive.writestr("../escaped.py", "raise AssertionError('archive extracted')")
            if duplicate:
                archive.writestr(updater.CATALOG, data)
        return output.getvalue()

    payload = wheel()
    record = {"filename": f"litellm-{version}-py3-none-any.whl", "url": source,
              "digests": {"sha256": hashlib.sha256(payload).hexdigest()}, "size": len(payload), "yanked": False}
    manifest = {"version": version, "source": source, "wheel_sha256": record["digests"]["sha256"],
                "upstream_commit": commit}
    routes = {
        "https://pypi.org/pypi/litellm/json": json.dumps({"releases": {
            "1.9.0": [record], "1.10.0": [record], version: [record],
            "1.11.0rc1": [record], "1.12.0.dev1": [record], "1.13.0": [{**record, "yanked": True}],
            "1.107.0": [record], "99.0.0": [{**record, "filename": "litellm.tar.gz"}],
        }}).encode(),
        f"https://pypi.org/pypi/litellm/{version}/json": json.dumps({
            "info": {"version": version}, "urls": [record],
        }).encode(),
        f"{updater.UPSTREAM}/ref/tags/v{version}": json.dumps({"object": {"type": "commit", "sha": commit}}).encode(),
        source: payload,
        f"https://raw.githubusercontent.com/BerriAI/litellm/{commit}/model_prices_and_context_window.json": new,
    }
    requests = []

    class HTTP:
        def open(self, request, timeout):
            requests.append(request.full_url)
            return io.BytesIO(routes[request.full_url])

    monkeypatch.setattr(updater.urllib.request, "build_opener", lambda *args: HTTP())
    return target, manifest, routes, requests, wheel


def test_selection_refresh_and_noop_are_pinned_and_data_only(release):
    target, manifest, routes, requests, _ = release
    assert updater.select(target) == manifest  # Numeric/post ordering, not lexical or PyPI's latest field.
    assert not any("1.107.0" in url or "files.pythonhosted.org" in url for url in requests)
    summary = updater.refresh(manifest, target)
    assert summary == {"added": 1, "removed": 1, "changed": 1,
                       "changed_fields": ["input_cost_per_token", "supports_vision"]}
    assert gzip.decompress((target / "snapshot.json.gz").read_bytes()) == routes[next(
        url for url in routes if url.startswith("https://raw.githubusercontent.com/")
    )]
    record = json.loads((target / "provenance.json").read_text())
    assert record == {**manifest, "snapshot_sha256": hashlib.sha256(
        b'{"added":{},"kept":{"input_cost_per_token":3,"supports_vision":false}}'
    ).hexdigest()}
    first = {p.name: p.read_bytes() for p in target.iterdir()}
    assert updater.select(target) is None
    updater.refresh(manifest, target)
    assert {p.name: p.read_bytes() for p in target.iterdir()} == first
    assert set(first) == {"snapshot.json.gz", "LICENSE", "provenance.json"}
    assert not (target.parent / "escaped.py").exists()


@pytest.mark.parametrize("version", ["1.107.0", "01.107.0", "1.107", "1.108.0rc1", "1.108.0.dev1", "../1.108.0"])
def test_explicit_ineligible_versions_never_fetch(version, release):
    _, _, _, requests, _ = release
    with pytest.raises(ValueError, match="eligible"):
        updater.artifact(version)
    assert requests == []


@pytest.mark.parametrize("problem", ["hash", "tag", "source", "license", "json", "duplicate", "oversize"])
def test_rejected_candidate_preserves_snapshot(problem, release, monkeypatch):
    target, manifest, routes, _, wheel = release
    before = {p.name: p.read_bytes() for p in target.iterdir()}
    version, source = manifest["version"], manifest["source"]
    if problem == "hash":
        routes[source] += b"tampered"
    elif problem == "tag":
        manifest["upstream_commit"] = "c" * 40
    elif problem == "source":
        manifest["source"] = "https://attacker.invalid/evil.whl"
    else:
        data = b"[]" if problem == "json" else routes[next(
            url for url in routes if url.startswith("https://raw.githubusercontent.com/")
        )]
        if problem == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate name"):
                routes[source] = wheel(data, duplicate=True)
        else:
            routes[source] = wheel(data, license_text=b"different" if problem == "license" else b"MIT test license\n")
        manifest["wheel_sha256"] = hashlib.sha256(routes[source]).hexdigest()
        url = f"https://pypi.org/pypi/litellm/{version}/json"
        metadata = json.loads(routes[url])
        metadata["urls"][0]["digests"]["sha256"] = manifest["wheel_sha256"]
        routes[url] = json.dumps(metadata).encode()
        if problem == "json":
            routes[next(url for url in routes if url.startswith("https://raw.githubusercontent.com/"))] = data
        if problem == "oversize":
            monkeypatch.setattr(updater, "DATA_LIMIT", len(data) - 1)
    with pytest.raises(ValueError):
        updater.refresh(manifest, target)
    assert {p.name: p.read_bytes() for p in target.iterdir()} == before


def test_moved_release_and_downgrade_are_not_noops(release):
    target, manifest, _, _, _ = release
    updater.refresh(manifest, target)
    record = json.loads((target / "provenance.json").read_text())
    (target / "provenance.json").write_text(json.dumps({**record, "wheel_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="moved"):
        updater.select(target)
    (target / "provenance.json").write_text(json.dumps({**record, "version": "2.0.0"}))
    with pytest.raises(ValueError, match="downgrade"):
        updater.select(target)
    with pytest.raises(ValueError, match="downgrade"):
        updater.refresh(manifest, target)


@pytest.mark.parametrize("url", ["http://pypi.org/x", "https://pypi.org.attacker.invalid/x", "https://user@pypi.org/x"])
def test_download_host_boundary(url, release):
    with pytest.raises(ValueError, match="source URL"):
        updater.download(url)


@pytest.fixture
def remote(monkeypatch):
    state = {"pulls": [], "refs": [], "writes": [], "head": "a" * 40}

    def api(path, payload=None):
        if payload is not None:
            state["writes"].append((path, payload))
            if path == "git/refs":
                state["refs"].append(payload)
            if path == "pulls":
                state["pulls"].append({**payload, "head": {"ref": payload["head"]}, "state": "open"})
                return {"html_url": "https://github.com/stanfordnlp/dspy/pull/123"}
            return {"sha": "c" * 40}
        if path.startswith("pulls?state=all"):
            return [p for p in state["pulls"] if p["head"]["ref"] == "automation/litellm-metadata-1.10.0.post1"]
        if path.startswith("pulls?state=open"):
            return [p for p in state["pulls"] if p["state"] == "open"]
        if path.startswith("git/matching-refs/"):
            return state["refs"]
        if path == "git/ref/heads/main":
            return {"object": {"sha": state["head"]}}
        if path == f"git/commits/{'a' * 40}":
            return {"tree": {"sha": "b" * 40}}
        raise AssertionError(path)

    monkeypatch.setattr(publisher, "github", api)
    return state


def test_publish_only_data_once_and_preserve_human_decisions(release, remote, tmp_path):
    target, manifest, _, _, _ = release
    summary = updater.refresh(manifest, target)
    (tmp_path / "untrusted.py").write_text("raise AssertionError('must not publish')")
    publisher.publish("a" * 40, summary, tmp_path)
    tree = next(payload for path, payload in remote["writes"] if path == "git/trees")
    assert {entry["path"] for entry in tree["tree"]} == {
        f"{publisher.PREFIX}/{name}" for name in ("snapshot.json.gz", "LICENSE", "provenance.json")
    }
    blobs = [base64.b64decode(payload["content"]) for path, payload in remote["writes"] if path == "git/blobs"]
    assert blobs == [(target / name).read_bytes() for name in ("snapshot.json.gz", "LICENSE", "provenance.json")]
    assert remote["refs"] == [{"ref": "refs/heads/automation/litellm-metadata-1.10.0.post1", "sha": "c" * 40}]
    for state in ("open", "closed"):
        remote["pulls"][0]["state"] = state
        remote["writes"].clear()
        publisher.publish("a" * 40, summary, tmp_path)
        assert remote["writes"] == []


@pytest.mark.parametrize("problem", ["base moved", "existing branch", "older open PR"])
def test_publisher_does_not_overwrite_unreviewed_state(problem, release, remote, tmp_path):
    target, manifest, _, _, _ = release
    summary = updater.refresh(manifest, target)
    if problem == "base moved":
        remote["head"] = "d" * 40
    elif problem == "existing branch":
        remote["refs"].append({"ref": "refs/heads/automation/litellm-metadata-1.10.0.post1", "sha": "d" * 40})
    else:
        remote["pulls"].append({"head": {"ref": "automation/metadata-litellm-1.10.0"}, "state": "open"})
        publisher.publish("a" * 40, summary, tmp_path)
    if problem != "older open PR":
        with pytest.raises(ValueError):
            publisher.publish("a" * 40, summary, tmp_path)
    assert remote["writes"] == []
