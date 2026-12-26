import os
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
    import requests

    filename = os.path.basename(url)
    remote_size = int(requests.head(url, allow_redirects=True).headers.get("Content-Length", 0))
    local_size = os.path.getsize(filename) if os.path.exists(filename) else 0

    if not os.path.exists(filename) or local_size != remote_size:
        print(f"Downloading '{filename}'...")
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            with open(filename, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)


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
