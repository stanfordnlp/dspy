import os

import requests

from dspy.streaming.messages import StatusMessage, StatusMessageProvider
from dspy.utils import exceptions
from dspy.utils.annotation import experimental
from dspy.utils.callback import BaseCallback, with_callbacks
from dspy.utils.dummies import DummyLM, DummyVectorizer, dummy_rm
from dspy.utils.inspect_history import pretty_print_history
from dspy.utils.syncify import syncify


def download(url):
    filename = os.path.basename(url)
    head_resp = requests.head(url, allow_redirects=True, headers={"Accept-Encoding": "identity"})
    remote_size = int(head_resp.headers.get("Content-Length", 0))
    content_encoding = head_resp.headers.get("Content-Encoding", "").strip().lower()
    is_compressed = bool(content_encoding and content_encoding != "identity")
    local_size = os.path.getsize(filename) if os.path.exists(filename) else 0

    needs_download = not os.path.exists(filename) or local_size == 0
    if not needs_download and not is_compressed and remote_size > 0:
        needs_download = local_size != remote_size

    if needs_download:
        print(f"Downloading '{filename}'...")
        with requests.get(url, stream=True) as r, open(filename, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)


__all__ = [
    "download",
    "exceptions",
    "BaseCallback",
    "with_callbacks",
    "DummyLM",
    "DummyVectorizer",
    "dummy_rm",
    "experimental",
    "StatusMessage",
    "StatusMessageProvider",
    "pretty_print_history",
]
