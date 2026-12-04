import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import pytest

from dspy.utils import download


@pytest.mark.parametrize("use_gzip", [False, True])
def test_download_does_not_refetch_unchanged_file(tmp_path, monkeypatch, use_gzip):
    payload = b'{"ok": true}\n' * 100
    compressed = gzip.compress(payload)
    get_count = 0

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_headers(self):
            body = compressed if use_gzip else payload
            self.send_response(200)
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return body

        def do_HEAD(self):
            self._send_headers()

        def do_GET(self):
            nonlocal get_count
            get_count += 1
            body = self._send_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.chdir(tmp_path)
        url = f"http://127.0.0.1:{server.server_port}/data.jsonl"
        download(url)
        download(url)
        assert (tmp_path / "data.jsonl").read_bytes() == payload
        assert get_count == 1
    finally:
        server.shutdown()
        server.server_close()
