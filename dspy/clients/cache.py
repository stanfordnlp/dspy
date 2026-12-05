import copy
import inspect
import logging
import os
import struct
import threading
import weakref
from functools import wraps
from hashlib import sha256
from typing import Any

import cloudpickle
import orjson
import pydantic

logger = logging.getLogger(__name__)

_CALLABLE_STATE_HASH_CACHE: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()
_CALLABLE_STATE_HASH_LOCK = threading.Lock()


def _canonicalize_for_cache(value: Any, seen: set[int]) -> bytes:
    """Serialize *value* deterministically so unordered collections and ndarrays have stable hashes."""
    if value is None:
        return b"N"
    if isinstance(value, bool):
        return b"B1" if value else b"B0"
    if isinstance(value, int):
        return b"I:" + str(value).encode("ascii") + b";"
    if isinstance(value, float):
        return b"F:" + struct.pack("!d", value)
    if isinstance(value, str):
        encoded = value.encode("utf-8")
        return b"S" + str(len(encoded)).encode("ascii") + b":" + encoded
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        return b"Y" + str(len(raw)).encode("ascii") + b":" + raw

    obj_id = id(value)
    if obj_id in seen:
        return b"<cycle>"

    custom_key_fn = getattr(value, "__dspy_cache_key__", None)
    if callable(custom_key_fn):
        seen.add(obj_id)
        try:
            cls = type(value)
            custom_bytes = _canonicalize_for_cache(custom_key_fn(), seen)
            header = f"{cls.__module__}.{cls.__qualname__}".encode()
            return b"K:" + header + b":" + custom_bytes
        finally:
            seen.remove(obj_id)

    seen.add(obj_id)
    try:
        if isinstance(value, (list, tuple)):
            tag = b"L[" if isinstance(value, list) else b"T("
            return tag + b",".join(_canonicalize_for_cache(item, seen) for item in value) + b"]"
        if isinstance(value, (set, frozenset)):
            tag = b"E{" if isinstance(value, set) else b"Z{"
            parts = sorted(_canonicalize_for_cache(item, seen) for item in value)
            return tag + b",".join(parts) + b"}"
        if isinstance(value, dict):
            entries = sorted(
                (_canonicalize_for_cache(k, seen), _canonicalize_for_cache(v, seen)) for k, v in value.items()
            )
            return b"D{" + b",".join(k + b"=>" + v for k, v in entries) + b"}"

        cls = type(value)
        if cls.__module__ == "numpy" and cls.__name__ == "ndarray":
            dtype = value.dtype
            header = f"NP:{dtype.str}:{value.shape}:".encode()
            if dtype == object:
                items = b",".join(_canonicalize_for_cache(item, seen) for item in value.flat)
                return header + sha256(items).digest()
            arr = value if value.flags.c_contiguous else value.copy(order="C")
            return header + sha256(memoryview(arr).cast("B")).digest()

        if hasattr(value, "__dict__") or hasattr(cls, "__slots__"):
            state_items: list[tuple[str, Any]] = []
            if hasattr(value, "__dict__"):
                state_items.extend(value.__dict__.items())
            slots = getattr(cls, "__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for slot in slots:
                if slot not in ("__dict__", "__weakref__") and hasattr(value, slot):
                    state_items.append((slot, getattr(value, slot)))
            # Objects that use custom __getstate__ (or no Python attributes) fall through to cloudpickle
            if state_items and getattr(cls, "__getstate__", None) in (None, object.__getstate__):
                state_items.sort(key=lambda pair: pair[0])
                encoded_attrs = b",".join(k.encode() + b"=" + _canonicalize_for_cache(v, seen) for k, v in state_items)
                return f"O:{cls.__module__}.{cls.__qualname__}:".encode() + encoded_attrs + b";"

        return b"P:" + cloudpickle.dumps(value)
    finally:
        seen.remove(obj_id)


def _hash_callable_state(state: Any) -> str:
    custom_key_fn = getattr(state, "__dspy_cache_key__", None)
    if callable(custom_key_fn):
        cls = type(state)
        raw = f"{cls.__module__}.{cls.__qualname__}:".encode() + _canonicalize_for_cache(custom_key_fn(), set())
        return sha256(raw).hexdigest()

    with _CALLABLE_STATE_HASH_LOCK:
        cached = _CALLABLE_STATE_HASH_CACHE.get(state)
    if cached is not None:
        return cached

    state_hash = sha256(_canonicalize_for_cache(state, set())).hexdigest()
    with _CALLABLE_STATE_HASH_LOCK:
        try:
            _CALLABLE_STATE_HASH_CACHE[state] = state_hash
        except TypeError:
            pass
    return state_hash


def _safe_deepcopy_request(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _safe_deepcopy_request(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_safe_deepcopy_request(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_safe_deepcopy_request(v) for v in value)
    try:
        return copy.deepcopy(value)
    except TypeError:
        return value


def _callable_cache_key(value):
    if inspect.ismethod(value):
        target_fn = value.__func__
        state = value.__self__
    elif not inspect.isfunction(value) and not inspect.isbuiltin(value) and not isinstance(value, type):
        if type(value).__module__ == "unittest.mock":
            return f"<callable:{getattr(value, '__name__', 'lambda')}>"
        target_fn = type(value).__call__
        state = value
    else:
        target_fn = value
        state = None

    try:
        source_repr = f"<callable_source:{inspect.getsource(target_fn)}>"
    except (TypeError, OSError):
        source_repr = f"<callable:{getattr(value, '__name__', 'lambda')}>"

    extra_parts = []
    if state is not None:
        extra_parts.append(f"state={_hash_callable_state(state)}")
    closure = getattr(target_fn, "__closure__", None)
    if closure:
        closure_hash = sha256(_canonicalize_for_cache(tuple(cell.cell_contents for cell in closure), set())).hexdigest()
        extra_parts.append(f"closure={closure_hash}")

    if extra_parts:
        return f"{source_repr}:{'|'.join(extra_parts)}"
    return source_repr


def _transform_value(value):
    if isinstance(value, type) and issubclass(value, pydantic.BaseModel):
        return value.model_json_schema()
    elif isinstance(value, pydantic.BaseModel):
        return value.model_dump(mode="json")
    elif callable(value):
        return _callable_cache_key(value)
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
        return sha256(orjson.dumps(params, option=orjson.OPT_SORT_KEYS)).hexdigest()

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
                return self._prepare_cached_response(response)

        if self.enable_disk_cache:
            from dspy.clients.disk_serialization import DeserializationError

            try:
                response = self.disk_cache.get(key)
            except DeserializationError:
                logger.debug("Failed to deserialize disk cache entry %s", key)
                self.disk_cache.delete(key)
                return None

            if response is None:
                return None

            if self.enable_memory_cache:
                with self._lock:
                    self.memory_cache[key] = response
            return self._prepare_cached_response(response)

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

        if enable_memory_cache:
            with self._lock:
                self.memory_cache[key] = value

        if self.enable_disk_cache:
            try:
                self.disk_cache.set(key, value)
            except Exception as e:
                logger.debug("Failed to put value in disk cache: %s, %s", value, e)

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
                modified_request = _safe_deepcopy_request(kwargs[cache_arg_name])
            else:
                # When `cache_arg_name` is not provided, use the entire kwargs as the request for caching.
                modified_request = _safe_deepcopy_request(kwargs)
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
            original_request = _safe_deepcopy_request(modified_request)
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
            original_request = _safe_deepcopy_request(modified_request)
            result = await fn(*args, **kwargs)
            cache.put(original_request, result, ignored_args_for_cache_key, enable_memory_cache)

            return result

        if inspect.iscoroutinefunction(fn):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator
