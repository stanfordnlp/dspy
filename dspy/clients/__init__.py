import logging
import os
from typing import TYPE_CHECKING, Any

from dspy._lazy import exports
from dspy.clients._litellm import get_litellm
from dspy.clients.cache import Cache
from dspy.utils.caching import default_cache_dir

if TYPE_CHECKING:
    from dspy.clients.base_lm import BaseLM, inspect_history
    from dspy.clients.embedding import Embedder
    from dspy.clients.lm import LM
    from dspy.clients.provider import Provider, TrainingJob

logger = logging.getLogger(__name__)

DISK_CACHE_DIR = default_cache_dir()
DISK_CACHE_LIMIT = int(os.environ.get("DSPY_CACHE_LIMIT", 3e10))  # 30 GB default


def configure_cache(
    enable_disk_cache: bool | None = True,
    enable_memory_cache: bool | None = True,
    disk_cache_dir: str | None = DISK_CACHE_DIR,
    disk_size_limit_bytes: int | None = DISK_CACHE_LIMIT,
    memory_max_entries: int = 1000000,
    restrict_pickle: bool = True,
    safe_types: list[type[Any]] | None = None,
):
    """Configure the cache for DSPy.

    Args:
        enable_disk_cache: Whether to enable on-disk cache.
        enable_memory_cache: Whether to enable in-memory cache.
        disk_cache_dir: The directory to store the on-disk cache.
        disk_size_limit_bytes: The size limit of the on-disk cache.
        memory_max_entries: The maximum number of entries in the in-memory cache. To allow the cache to grow without
                            bounds, set this parameter to `math.inf` or a similar value.
        restrict_pickle: When True (default), restrict pickle deserialization to a known-safe
            set of types. When False, use unrestricted pickle.
        safe_types: Additional types to allow when restrict_pickle is True.
    """

    # Cache only validates these once disk caching is actually attempted, but we need them
    # to raise here regardless of enable_disk_cache so a config mistake can't get silently
    # swallowed by the disk-cache-init fallback below and turned into a memory-only cache.
    if restrict_pickle:
        for t in safe_types or []:
            if not isinstance(t, type):
                raise TypeError(f"safe_types entries must be types, got {t!r}")
    if disk_size_limit_bytes is not None and not isinstance(disk_size_limit_bytes, int):
        raise TypeError(f"disk_size_limit_bytes must be None or an int, got {disk_size_limit_bytes!r}")

    try:
        DSPY_CACHE = Cache(
            enable_disk_cache,
            enable_memory_cache,
            disk_cache_dir,
            disk_size_limit_bytes,
            memory_max_entries,
            restrict_pickle=restrict_pickle,
            safe_types=safe_types,
        )
    except Exception as e:
        if not enable_disk_cache:
            raise
        # Same fallback used when the cache is first created at import time: a corrupted
        # or unwritable disk cache directory shouldn't leave the process without a cache.
        logger.warning("Failed to initialize disk cache, falling back to memory-only cache: %s", e)
        DSPY_CACHE = Cache(
            False,
            enable_memory_cache,
            disk_cache_dir,
            disk_size_limit_bytes,
            memory_max_entries,
            restrict_pickle=restrict_pickle,
            safe_types=safe_types,
        )

    import dspy

    # Hold the lock the lazy build holds, or a concurrent first read of `dspy.cache` overwrites this cache
    # with the default one it was already building.
    with dspy._cache_lock:
        dspy.cache = DSPY_CACHE



def _get_dspy_cache():
    disk_cache_dir = default_cache_dir()
    disk_cache_limit = int(os.environ.get("DSPY_CACHE_LIMIT", 3e10))

    try:
        _dspy_cache = Cache(
            enable_disk_cache=True,
            enable_memory_cache=True,
            disk_cache_dir=disk_cache_dir,
            disk_size_limit_bytes=disk_cache_limit,
            memory_max_entries=1000000,
        )
    except Exception as e:
        # If cache creation fails (e.g., in AWS Lambda), create a memory-only cache
        logger.warning("Failed to initialize disk cache, falling back to memory-only cache: %s", e)
        _dspy_cache = Cache(
            enable_disk_cache=False,
            enable_memory_cache=True,
            disk_cache_dir=disk_cache_dir,
            disk_size_limit_bytes=disk_cache_limit,
            memory_max_entries=1000000,
        )
    return _dspy_cache


def configure_litellm_logging(level: str = "ERROR"):
    """Configure LiteLLM logging to the specified level."""
    # Litellm uses a global logger called `verbose_logger` to control all loggings.
    litellm = get_litellm(feature="LiteLLM logging")
    verbose_logger = litellm._logging.verbose_logger

    numeric_logging_level = getattr(logging, level)

    verbose_logger.setLevel(numeric_logging_level)
    for h in verbose_logger.handlers:
        h.setLevel(numeric_logging_level)


def enable_litellm_logging():
    litellm = get_litellm(feature="LiteLLM logging")
    litellm.suppress_debug_info = False
    litellm._dspy_logging_configured = True
    configure_litellm_logging("DEBUG")


def disable_litellm_logging():
    litellm = get_litellm(feature="LiteLLM logging")
    litellm.suppress_debug_info = True
    litellm._dspy_logging_configured = True
    configure_litellm_logging("ERROR")


__all__, __getattr__, __dir__ = exports(
    globals(),
    {
        "dspy.clients.base_lm": "BaseLM inspect_history",
        "dspy.clients.lm": "LM",
        "dspy.clients.provider": "Provider TrainingJob",
        "dspy.clients.embedding": "Embedder",
    },
    submodules="backend_selection base_lm call_context call_result capabilities embedding engines errors lm lm15_boundary "
    "model_metadata openai provider requests utils_finetune",
)
__all__ += ["enable_litellm_logging", "disable_litellm_logging", "configure_cache"]
