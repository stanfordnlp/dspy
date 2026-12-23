import gzip
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from dspy.utils import download


@pytest.fixture
def download_server(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state = {
        "payload": b'{"question":"unchanged dataset row","answer":"ok"}\n' * 64,
        "encoding": "gzip",
        "gets": 0,
        "heads": 0,
        "length": True,
    }

    class Handler(BaseHTTPRequestHandler):
        def respond(self, include_body):
            prefix = "get" if include_body else "head"
            encoding = state.get(prefix + "_encoding", state["encoding"])
            body = state["payload"]
            if encoding and encoding.strip().lower() == "gzip":
                body = gzip.compress(body, mtime=0)
            self.send_response(state.get(prefix + "_status", 200))
            length = state.get(prefix + "_length", len(body) if state["length"] else None)
            if length is not None:
                self.send_header("Content-Length", str(length))
            if encoding:
                self.send_header("Content-Encoding", encoding)
            self.end_headers()
            if include_body:
                state["gets"] += 1
                self.wfile.write(body[: len(body) // 2] if state.get("interrupt") else body)

        def do_HEAD(self):
            state["heads"] += 1
            self.respond(False)

        def do_GET(self):
            self.respond(True)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/dataset.jsonl", state, tmp_path / "dataset.jsonl"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("encoding", ["gzip", "identity", None])
def test_download_reuses_unchanged_file(download_server, encoding):
    url, state, path = download_server
    state["encoding"] = encoding
    download(url)
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 1


def test_download_refreshes_changed_compressed_file(download_server):
    url, state, path = download_server
    download(url)
    previous_size = len(gzip.compress(state["payload"], mtime=0))
    state["payload"] = bytes(range(256)) * 8
    assert len(gzip.compress(state["payload"], mtime=0)) != previous_size
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 2


def test_download_refreshes_truncated_local_file(download_server):
    url, state, path = download_server
    download(url)
    path.write_bytes(b"truncated")
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 2


@pytest.mark.parametrize("encoding", [None, "identity"])
def test_download_refreshes_changed_encoding(download_server, encoding):
    url, state, path = download_server
    download(url)
    state["encoding"] = encoding
    state["payload"] = b"changed identity response"
    download(url)
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 2


def test_download_without_content_length(download_server):
    url, state, path = download_server
    state["length"] = False
    download(url)
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 2


@pytest.mark.parametrize("metadata", [None, "not json", "[]", "{}"])
def test_download_refreshes_missing_or_invalid_metadata(download_server, metadata):
    url, state, path = download_server
    download(url)
    metadata_path = path.with_name(path.name + ".download.json")
    if metadata is None:
        metadata_path.unlink()
    else:
        metadata_path.write_text(metadata)
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 2


def test_download_refreshes_removed_file(download_server):
    url, state, path = download_server
    download(url)
    path.unlink()
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 2


def test_download_refreshes_different_url_with_same_filename(download_server):
    url, state, path = download_server
    download(url)
    download(url.replace("/dataset.jsonl", "/other/dataset.jsonl"))
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 2


@pytest.mark.parametrize("head_encoding,get_encoding", [("gzip", "identity"), ("identity", "gzip")])
def test_download_uses_get_representation_metadata(download_server, head_encoding, get_encoding):
    url, state, path = download_server
    state.update(encoding=head_encoding, get_encoding=get_encoding)
    download(url)
    state["encoding"] = get_encoding
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 1


def test_download_does_not_cache_interrupted_response(download_server):
    url, state, path = download_server
    download(url)
    previous = path.read_bytes()
    metadata_path = path.with_name(path.name + ".download.json")
    previous_metadata = metadata_path.read_bytes()
    state.update(payload=bytes(range(256)) * 8, interrupt=True)
    with pytest.raises(requests.exceptions.RequestException):
        download(url)
    assert path.read_bytes() == previous
    assert metadata_path.read_bytes() == previous_metadata
    state["interrupt"] = False
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 3


@pytest.mark.parametrize("encoding", [None, "identity"])
def test_download_unknown_head_length_replaces_empty_file(download_server, encoding):
    url, state, path = download_server
    state.update(encoding=encoding, length=False)
    path.write_bytes(b"")
    download(url)
    assert path.read_bytes() == state["payload"]
    download(url)
    assert state["gets"] == 2


@pytest.mark.parametrize("encoding", [None, "identity"])
def test_download_known_empty_file_reuses_cache(download_server, encoding):
    url, state, path = download_server
    state.update(encoding=encoding, payload=b"")
    download(url)
    download(url)
    assert path.read_bytes() == b""
    assert state["gets"] == 1


@pytest.mark.parametrize("status", [405, 501, 403])
@pytest.mark.parametrize("encoding", [None, "gzip"])
def test_head_refusal_must_not_trust_length(download_server, status, encoding):
    url, state, path = download_server
    state.update(encoding=encoding, head_status=status)
    path.write_bytes(b"x" * len(state["payload"]))
    download(url)
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 2


@pytest.mark.parametrize("length", ["abc", "-1", "none", "5, 7"])
@pytest.mark.parametrize("encoding", ["gzip", None])
def test_malformed_head_falls_back_to_get(download_server, length, encoding):
    url, state, path = download_server
    state.update(encoding=encoding, head_length=length)
    download(url)
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 2


@pytest.mark.parametrize("encoding", [None, "gzip"])
@pytest.mark.parametrize("failure", ["interrupt", "status", "malformed"])
def test_failed_refresh_preserves_existing(download_server, encoding, failure):
    url, state, path = download_server
    state["encoding"] = encoding
    download(url)
    previous = path.read_bytes()
    sidecar = path.with_name(path.name + ".download.json")
    previous_metadata = sidecar.read_bytes() if sidecar.exists() else None
    state["payload"] = bytes(range(256)) * 512
    if failure == "interrupt":
        state["interrupt"] = True
    elif failure == "status":
        state["get_status"] = 503
    else:
        state["get_length"] = "5, 7"
    with pytest.raises(requests.exceptions.RequestException):
        download(url)
    assert path.read_bytes() == previous
    assert (sidecar.read_bytes() if sidecar.exists() else None) == previous_metadata
    assert {p.name for p in path.parent.iterdir()} == {path.name} | ({sidecar.name} if previous_metadata else set())
    state.pop("interrupt", None)
    state.pop("get_status", None)
    state.pop("get_length", None)
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 3


@pytest.mark.parametrize("failure", ["interrupt", "status", "malformed"])
def test_failed_initial_get_does_not_publish_partial(download_server, failure):
    url, state, path = download_server
    state["payload"] = bytes(range(256)) * 512
    if failure == "interrupt":
        state["interrupt"] = True
    elif failure == "status":
        state["get_status"] = 404
    else:
        state["get_length"] = "5, 7"
    with pytest.raises(requests.exceptions.RequestException):
        download(url)
    assert not path.exists()
    assert not list(path.parent.iterdir())


@pytest.mark.parametrize("get_length", [None, "abc", "-1"])
def test_unknown_encoded_get_then_identity_same_length(download_server, get_length):
    url, state, path = download_server
    state["get_length"] = get_length
    download(url)
    old = path.read_bytes()
    state.update(encoding=None, payload=b"x" * len(old))
    state.pop("get_length")
    download(url)
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 2


@pytest.mark.parametrize("encoding", [None, "identity"])
def test_encoded_to_identity_same_decoded_length(download_server, encoding):
    url, state, path = download_server
    download(url)
    old = path.read_bytes()
    state.update(encoding=encoding, payload=b"x" * len(old))
    download(url)
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 2
    assert not path.with_name(path.name + ".download.json").exists()


def test_seeded_payload_matrix(download_server):
    url, state, path = download_server
    r = random.Random(11007)
    for n in [0, 1, 7, 8191, 8192, 8193, 65535] + [r.randrange(1, 12000) for _ in range(10)]:
        state.update(payload=r.randbytes(n), encoding="gzip")
        path.unlink(missing_ok=True)
        before = state["gets"]
        download(url)
        download(url)
        assert path.read_bytes() == state["payload"]
        assert state["gets"] == before + 1
        path.write_bytes(b"" if n else b"x")
        download(url)
        assert path.read_bytes() == state["payload"]
        assert state["gets"] == before + 2


def test_encoding_normalization(download_server):
    url, state, path = download_server
    state.update(encoding="identity")
    download(url)
    state["encoding"] = " Identity "
    download(url)
    assert path.read_bytes() == state["payload"]
    assert state["gets"] == 1


def test_known_empty_gzip_file_reuses_cache(download_server):
    url, state, path = download_server
    state["payload"] = b""
    download(url)
    download(url)
    assert path.read_bytes() == b""
    assert (state["heads"], state["gets"]) == (2, 1)
