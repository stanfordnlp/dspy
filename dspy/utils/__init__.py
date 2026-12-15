import hashlib
import json
import os

import requests

from dspy.streaming.messages import StatusMessage, StatusMessageProvider
from dspy.utils import exceptions
from dspy.utils.annotation import experimental
from dspy.utils.callback import BaseCallback, register_callback, unregister_callback, with_callbacks
from dspy.utils.dummies import DummyLM, DummyVectorizer, dummy_rm
from dspy.utils.inspect_history import pretty_print_history
from dspy.utils.syncify import syncify


def download(url):
    """Download a file, reusing the local copy when its size matches.

    Encoded responses need a .download.json sidecar because the saved
    file is decoded but Content-Length describes the encoded bytes. Changes
    that leave the remote size unchanged may still go undetected.
    """
    filename = os.path.basename(url)
    metadata_filename = filename + ".download.json"
    with requests.head(url, allow_redirects=True) as response:
        remote_size = int(response.headers.get("Content-Length", -1))
        encoding = response.headers.get("Content-Encoding", "identity").lower()
    local_size = os.path.getsize(filename) if os.path.exists(filename) else 0

    # iter_content() decodes the response, so these two sizes may differ.
    encoded = encoding != "identity"
    metadata = {
        "url_hash": hashlib.sha256(url.encode()).hexdigest(),
        "encoding": encoding,
        "remote_size": remote_size,
        "local_size": local_size,
    }
    if os.path.exists(filename):
        if not encoded and local_size == remote_size:
            return
        if encoded and remote_size > 0:
            try:
                with open(metadata_filename) as f:
                    if json.load(f) == metadata:
                        return
            except (OSError, ValueError):
                pass

    # Invalidate the metadata before a download that could fail partway through.
    if os.path.exists(metadata_filename):
        os.remove(metadata_filename)
    print(f"Downloading '{filename}'...")
    with requests.get(url, stream=True) as r, open(filename, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
        # The response may have changed since HEAD; record what GET returned.
        metadata.update(
            encoding=r.headers.get("Content-Encoding", "identity").lower(),
            remote_size=int(r.headers.get("Content-Length", 0)),
            local_size=f.tell(),
        )
    if metadata["encoding"] != "identity" and metadata["remote_size"] > 0:
        with open(metadata_filename, "w") as metadata_file:
            json.dump(metadata, metadata_file)


__all__ = [
    "download",
    "exceptions",
    "BaseCallback",
    "with_callbacks",
    "register_callback",
    "unregister_callback",
    "DummyLM",
    "DummyVectorizer",
    "dummy_rm",
    "experimental",
    "StatusMessage",
    "StatusMessageProvider",
    "pretty_print_history",
]
