import hashlib
import json
import os
import tempfile
from typing import TYPE_CHECKING

from dspy._lazy import exports
from dspy.utils.syncify import syncify

if TYPE_CHECKING:
    from dspy.streaming.messages import StatusMessage, StatusMessageProvider
    from dspy.utils import exceptions
    from dspy.utils.annotation import experimental
    from dspy.utils.callback import BaseCallback, register_callback, unregister_callback, with_callbacks
    from dspy.utils.dummies import DummyLM, DummyVectorizer, dummy_rm
    from dspy.utils.inspect_history import pretty_print_history


def download(url):
    """Download a file, reusing the local copy when its size matches.

    Encoded responses need a .download.json sidecar because the saved
    file is decoded but Content-Length describes the encoded bytes. Changes
    that leave the remote size unchanged may still go undetected.
    """
    import requests

    def content_length(response):
        try:
            size = int(response.headers.get("Content-Length", -1))
        except ValueError:
            return -1
        return size if size >= 0 else -1

    def content_encoding(response):
        return response.headers.get("Content-Encoding", "").strip().lower() or "identity"

    filename = os.path.basename(url)
    metadata_filename = filename + ".download.json"
    remote_size, encoding = -1, "identity"
    try:
        with requests.head(url, allow_redirects=True) as response:
            if 200 <= response.status_code < 300:
                remote_size = content_length(response)
                encoding = content_encoding(response)
    except requests.exceptions.RequestException:
        # HEAD may be refused or its headers unusable even when GET works.
        # Without valid HEAD metadata, always try the GET.
        pass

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
        # A sidecar from an encoded response rules out the identity shortcut,
        # even if the new representation happens to have the same size.
        if not encoded and local_size == remote_size and not os.path.exists(metadata_filename):
            return
        if encoded and remote_size > 0:
            try:
                with open(metadata_filename) as f:
                    if json.load(f) == metadata:
                        return
            except (OSError, ValueError):
                pass

    print(f"Downloading '{filename}'...")
    # Keep existing data and metadata until the complete new response has
    # been obtained. A temporary directory on the same filesystem lets us
    # publish the finished file by replacement, without a partial download.
    with tempfile.TemporaryDirectory(dir=".") as directory:
        data_path = os.path.join(directory, "data")
        metadata_path = os.path.join(directory, "metadata")
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            with open(data_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
                # The response may have changed since HEAD; use GET's metadata.
                metadata.update(
                    encoding=content_encoding(r),
                    remote_size=content_length(r),
                    local_size=f.tell(),
                )
            # urllib3 versions that do not enforce Content-Length themselves
            # can finish an interrupted stream without raising. raw.tell()
            # counts wire bytes, unlike the decoded data written above.
            if metadata["remote_size"] >= 0 and r.raw.tell() != metadata["remote_size"]:
                raise requests.exceptions.ChunkedEncodingError("Incomplete download: Content-Length mismatch")

        # Even an encoded GET of unknown length needs a marker: it is not
        # reusable by size, but must not be mistaken for an identity response.
        save_metadata = metadata["encoding"] != "identity"
        if save_metadata:
            with open(metadata_path, "w") as metadata_file:
                json.dump(metadata, metadata_file)

        # Remove old metadata before replacing the data, so a stale sidecar
        # cannot describe new data if publication is interrupted.
        if os.path.exists(metadata_filename):
            os.remove(metadata_filename)
        os.replace(data_path, filename)
        if save_metadata:
            os.replace(metadata_path, metadata_filename)


__all__, __getattr__, __dir__ = exports(
    globals(),
    {
        "": "exceptions",
        "dspy.utils.callback": "BaseCallback with_callbacks register_callback unregister_callback",
        "dspy.utils.dummies": "DummyLM DummyVectorizer dummy_rm",
        "dspy.utils.annotation": "experimental",
        "dspy.streaming.messages": "StatusMessage StatusMessageProvider",
        "dspy.utils.inspect_history": "pretty_print_history",
    },
    submodules="annotation asyncify caching callback callback_context constants dummies inspect_history lazy_import "
    "magicattr parallelizer pickle_by_value saving unbatchify usage_tracker",
)
__all__.append("download")
