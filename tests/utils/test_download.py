import gzip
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
        "length": True,
    }

    class Handler(BaseHTTPRequestHandler):
        def respond(self, include_body):
            encoding = state.get("get_encoding", state["encoding"]) if include_body else state["encoding"]
            body = state["payload"]
            if encoding == "gzip":
                body = gzip.compress(body, mtime=0)
            self.send_response(200)
            if state["length"]:
                self.send_header("Content-Length", str(len(body)))
            if encoding:
                self.send_header("Content-Encoding", encoding)
            self.end_headers()
            if include_body:
                state["gets"] += 1
                self.wfile.write(body[: len(body) // 2] if state.get("interrupt") else body)

        def do_HEAD(self):
            self.respond(False)

        def do_GET(self):
            self.respond(True)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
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
    state.update(payload=bytes(range(256)) * 8, interrupt=True)
    with pytest.raises(requests.exceptions.RequestException):
        download(url)
    assert not path.with_name(path.name + ".download.json").exists()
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
