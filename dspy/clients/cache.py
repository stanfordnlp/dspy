import copy
import inspect
import logging
import os
import pickle
import threading
from functools import wraps
from hashlib import sha256
from typing import Any

import cloudpickle
import pydantic

from dspy.utils.json_utils import dumps

logger = logging.getLogger(__name__)


def _transform_value(value):
    if isinstance(value, type) and issubclass(value, pydantic.BaseModel):
        return value.model_json_schema()
    elif isinstance(value, pydantic.BaseModel):
        return value.model_dump(mode="json")
    elif callable(value):
        try:
            return f"<callable_source:{inspect.getsource(value)}>"
        except (TypeError, OSError):
            return f"<callable:{value.__name__ if hasattr(value, '__name__') else 'lambda'}>"
    elif isinstance(value, dict):
        return {k: _transform_value(v) for k, v in value.items()}
    else:
        return value


class Cache:
    """DSPy Cache

    `Cache` provides 2 levels of caching (in the given order):
        1. In-memory cache - implemented with cachetools.LRUCache
        2. On-disk cache - implemented with diskcache.FanoutCache
    """

    def __init__(
        self,
        enable_disk_cache: bool,
        enable_memory_cache: bool,
        disk_cache_dir: str | None,
        disk_size_limit_bytes: int | None = 1024 * 1024 * 10,
        memory_max_entries: int = 1000000,
        restrict_pickle: bool = True,
        safe_types: list[type[Any]] | None = None,
    ):
        """
        Args:
            enable_disk_cache: Whether to enable on-disk cache.
            enable_memory_cache: Whether to enable in-memory cache.
            disk_cache_dir: The directory where the disk cache is stored.
            disk_size_limit_bytes: The maximum size of the disk cache (in bytes).
            memory_max_entries: The maximum size of the in-memory cache (in number of items).
            restrict_pickle: When True (default), restrict pickle deserialization to a known-safe
                set of types. When False, use unrestricted pickle.
            safe_types: Additional types to allow when restrict_pickle is True.
        """

        self.enable_disk_cache = enable_disk_cache
        self.enable_memory_cache = enable_memory_cache
        self.disk_cache_dir = os.fspath(disk_cache_dir) if disk_cache_dir is not None else None
        # Each tier imports its backend in its own branch, so declining a tier also drops its dependency.
        if self.enable_memory_cache:
            from cachetools import LRUCache

            if memory_max_entries is None:
                raise ValueError("`memory_max_entries` cannot be None. Use `math.inf` if you need an unbounded cache.")
            elif memory_max_entries <= 0:
                raise ValueError(f"`memory_max_entries` must be a positive number, but received {memory_max_entries}")
            self.memory_cache = LRUCache(maxsize=memory_max_entries)
        else:
            self.memory_cache = {}
        if self.enable_disk_cache:
            from diskcache import FanoutCache

            from dspy.clients.disk_serialization import restricted_disk

            fanout_kwargs = dict(
                directory=self.disk_cache_dir,
                shards=16,
                timeout=10,
                size_limit=disk_size_limit_bytes,
            )
            if restrict_pickle:
                for t in safe_types or []:
                    if not isinstance(t, type):
                        raise TypeError(f"safe_types entries must be types, got {t!r}")
                allowed = frozenset((cls.__module__, cls.__qualname__) for cls in (safe_types or []))
                fanout_kwargs["disk"] = restricted_disk(allowed)
            self.disk_cache = FanoutCache(**fanout_kwargs)
        else:
            self.disk_cache = {}

        self._lock = threading.RLock()

    def __contains__(self, key: str) -> bool:
        """Check if a key is in the cache."""
        return key in self.memory_cache or key in self.disk_cache

    def cache_key(self, request: dict[str, Any], ignored_args_for_cache_key: list[str] | None = None) -> str:
        """
        Obtain a unique cache key for the given request dictionary by hashing its JSON
        representation. For request fields having types that are known to be JSON-incompatible,
        convert them to a JSON-serializable format before hashing.
        """

        ignored_args_for_cache_key = ignored_args_for_cache_key or []
        params = {k: _transform_value(v) for k, v in request.items() if k not in ignored_args_for_cache_key}
        return sha256(dumps(params, sort_keys=True).encode()).hexdigest()

    def get(self, request: dict[str, Any], ignored_args_for_cache_key: list[str] | None = None) -> Any:
        if not self.enable_memory_cache and not self.enable_disk_cache:
            return None

        try:
            key = self.cache_key(request, ignored_args_for_cache_key)
        except Exception:
            logger.debug("Failed to generate cache key for request: %s", request)
            return None

        if self.enable_memory_cache:
            with self._lock:
                response = self.memory_cache.get(key)
            if response is not None:
                try:
                    return self._prepare_cached_response(response)
                except Exception as e:
                    logger.debug("Failed to prepare memory cache entry %s: %s", key, e)
                    with self._lock:
                        if self.memory_cache.get(key) is response:
                            self.memory_cache.pop(key, None)

        if self.enable_disk_cache:
            from dspy.clients.disk_serialization import DeserializationError

            try:
                response = self.disk_cache.get(key)
            except (DeserializationError, pickle.PickleError):
                logger.debug("Failed to deserialize disk cache entry %s", key)
                self._evict_unreadable_disk_entry(key)
                return None

            if response is None:
                return None

            try:
                prepared_response = self._prepare_cached_response(response)
            except Exception as e:
                logger.debug("Failed to prepare disk cache entry %s: %s", key, e)
                self._evict_unreadable_disk_entry(key)
                return None

            if self.enable_memory_cache:
                with self._lock:
                    self.memory_cache[key] = response
            return prepared_response

        return None

    def _prepare_cached_response(self, response):
        response = copy.deepcopy(response)
        if hasattr(response, "usage"):
            # Clear the usage data when cache is hit, because no LM call is made
            response.usage = {}
            # Strict provider models reject
            # undeclared attributes in pydantic __setattr__, so stamp the marker
            # directly on the instance dict.
            object.__setattr__(response, "cache_hit", True)
        return response

    def _evict_unreadable_disk_entry(self, key: str) -> None:
        from dspy.clients.disk_serialization import DeserializationError

        try:
            with self.disk_cache.transact():
                try:
                    current_response = self.disk_cache.get(key)
                except DeserializationError:
                    self.disk_cache.delete(key)
                    return

                if current_response is None:
                    return

                try:
                    self._prepare_cached_response(current_response)
                except Exception:
                    self.disk_cache.delete(key)
        except Exception as e:
            logger.debug("Failed to evict unreadable disk cache entry %s: %s", key, e)

    def put(
        self,
        request: dict[str, Any],
        value: Any,
        ignored_args_for_cache_key: list[str] | None = None,
        enable_memory_cache: bool = True,
    ) -> None:
        enable_memory_cache = self.enable_memory_cache and enable_memory_cache

        # Early return to avoid computing cache key if both memory and disk cache are disabled
        if not enable_memory_cache and not self.enable_disk_cache:
            return

        try:
            key = self.cache_key(request, ignored_args_for_cache_key)
        except Exception:
            logger.debug("Failed to generate cache key for request: %s", request)
            return

        # Store a private snapshot so callers cannot mutate the cached value.
        # If creating the snapshot fails, treat the value as uncacheable.
        try:
            value_to_cache = copy.deepcopy(value)
        except Exception as e:
            logger.debug("Failed to copy value for cache: %s", e)
            return

        if enable_memory_cache:
            with self._lock:
                self.memory_cache[key] = value_to_cache

        if self.enable_disk_cache:
            try:
                self.disk_cache.set(key, value_to_cache)
            except Exception as e:
                logger.debug("Failed to put value in disk cache: %s", e)

    def reset_memory_cache(self) -> None:
        if not self.enable_memory_cache:
            return

        with self._lock:
            self.memory_cache.clear()

    def save_memory_cache(self, filepath: str) -> None:
        if not self.enable_memory_cache:
            return

        with self._lock:
            with open(filepath, "wb") as f:
                cloudpickle.dump(self.memory_cache, f)

    def load_memory_cache(self, filepath: str, allow_pickle: bool = False) -> None:
        if not allow_pickle:
            raise ValueError(
                "Loading untrusted .pkl files can run arbitrary code, which may be dangerous. "
                "Set `allow_pickle=True` to load if you are running in a trusted environment and the file is from a trusted source."
            )

        if not self.enable_memory_cache:
            return

        with self._lock:
            with open(filepath, "rb") as f:
                self.memory_cache = cloudpickle.load(f)


def request_cache(
    cache_arg_name: str | None = None,
    ignored_args_for_cache_key: list[str] | None = None,
    enable_memory_cache: bool = True,
    *,  # everything after this is keyword-only
    maxsize: int | None = None,  # legacy / no-op
):
    """
    Decorator for applying caching to a function based on the request argument.

    Args:
        cache_arg_name: The name of the argument that contains the request. If not provided, the entire kwargs is used
            as the request.
        ignored_args_for_cache_key: A list of arguments to ignore when computing the cache key from the request.
        enable_memory_cache: Whether to enable in-memory cache at call time. If False, the memory cache will not be
            written to on new data.
    """
    ignored_args_for_cache_key = ignored_args_for_cache_key or ["api_key", "api_base", "base_url"]
    # Deprecation notice
    if maxsize is not None:
        logger.warning(
            "[DEPRECATION] `maxsize` is deprecated and no longer does anything; "
            "the cache is now handled internally by `dspy.cache`. "
            "This parameter will be removed in a future release.",
        )

    def decorator(fn):
        @wraps(fn)
        def process_request(args, kwargs):
            # Use fully qualified function name for uniqueness
            fn_identifier = f"{fn.__module__}.{fn.__qualname__}"

            # Create a modified request that includes the function identifier so that it's incorporated into the cache
            # key. Deep copy protects the key from in-place changes by the wrapped callable.
            if cache_arg_name:
                # When `cache_arg_name` is provided, use the value of the argument with this name as the request for
                # caching.
                modified_request = copy.deepcopy(kwargs[cache_arg_name])
            else:
                # When `cache_arg_name` is not provided, use the entire kwargs as the request for caching.
                modified_request = copy.deepcopy(kwargs)
                for i, arg in enumerate(args):
                    modified_request[f"positional_arg_{i}"] = arg
            modified_request["_fn_identifier"] = fn_identifier

            return modified_request

        @wraps(fn)
        def sync_wrapper(*args, **kwargs):
            import dspy

            cache = dspy.cache
            modified_request = process_request(args, kwargs)

            # Retrieve from cache if available
            cached_result = cache.get(modified_request, ignored_args_for_cache_key)

            if cached_result is not None:
                return cached_result

            # Otherwise, compute and store the result
            # Make a copy of the original request in case it's modified in place, e.g., deleting some fields
            original_request = copy.deepcopy(modified_request)
            result = fn(*args, **kwargs)
            # `enable_memory_cache` can be provided at call time to avoid indefinite growth.
            cache.put(original_request, result, ignored_args_for_cache_key, enable_memory_cache)

            return result

        @wraps(fn)
        async def async_wrapper(*args, **kwargs):
            import dspy

            cache = dspy.cache
            modified_request = process_request(args, kwargs)

            # Retrieve from cache if available
            cached_result = cache.get(modified_request, ignored_args_for_cache_key)
            if cached_result is not None:
                return cached_result

            # Otherwise, compute and store the result
            # Make a copy of the original request in case it's modified in place, e.g., deleting some fields
            original_request = copy.deepcopy(modified_request)
            result = await fn(*args, **kwargs)
            cache.put(original_request, result, ignored_args_for_cache_key, enable_memory_cache)

            return result

        if inspect.iscoroutinefunction(fn):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator
