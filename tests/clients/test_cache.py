import enum
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from unittest.mock import patch

import pydantic
import pytest
from cachetools import LRUCache
from diskcache import FanoutCache

import dspy
from dspy.clients.cache import Cache


@dataclass
class DummyResponse:
    message: str
    usage: dict


@dataclass
class CacheValidationDataclass:
    name: str
    value: int


@pytest.fixture
def cache_config(tmp_path):
    """Default cache configuration."""
    return {
        "enable_disk_cache": True,
        "enable_memory_cache": True,
        "disk_cache_dir": str(tmp_path),
        "disk_size_limit_bytes": 1024 * 1024,  # 1MB
        "memory_max_entries": 100,
        "safe_types": [DummyResponse],
    }


@pytest.fixture
def cache(cache_config):
    """Create a cache instance with the default configuration."""
    return Cache(**cache_config)


@pytest.fixture
def restricted_cache(tmp_path):
    """Create a cache instance with restricted pickle deserialization."""
    return Cache(
        enable_disk_cache=True,
        enable_memory_cache=True,
        disk_cache_dir=str(tmp_path / "restricted"),
        disk_size_limit_bytes=1024 * 1024,
        memory_max_entries=100,
        restrict_pickle=True,
    )


def test_initialization(tmp_path):
    """Test different cache initialization configurations."""
    # Test memory-only cache
    memory_cache = Cache(
        enable_disk_cache=False,
        enable_memory_cache=True,
        disk_cache_dir="",
        disk_size_limit_bytes=0,
        memory_max_entries=50,
    )
    assert isinstance(memory_cache.memory_cache, LRUCache)
    assert memory_cache.memory_cache.maxsize == 50
    assert memory_cache.disk_cache == {}

    # Test disk-only cache
    disk_cache = Cache(
        enable_disk_cache=True,
        enable_memory_cache=False,
        disk_cache_dir=str(tmp_path),
        disk_size_limit_bytes=1024,
        memory_max_entries=0,
    )
    assert isinstance(disk_cache.disk_cache, FanoutCache)
    assert disk_cache.memory_cache == {}

    # Test disabled cache
    disabled_cache = Cache(
        enable_disk_cache=False,
        enable_memory_cache=False,
        disk_cache_dir="",
        disk_size_limit_bytes=0,
        memory_max_entries=0,
    )
    assert disabled_cache.memory_cache == {}
    assert disabled_cache.disk_cache == {}


def test_invalid_cache_initialization():
    with pytest.raises(ValueError, match=r"`memory_max_entries` must be a positive number, but received -1"):
        Cache(
            enable_disk_cache=False,
            enable_memory_cache=True,
            disk_cache_dir="",
            disk_size_limit_bytes=0,
            memory_max_entries=-1,
        )
    with pytest.raises(
        ValueError, match=r"`memory_max_entries` cannot be None. Use `math.inf` if you need an unbounded cache."
    ):
        Cache(
            enable_disk_cache=False,
            enable_memory_cache=True,
            disk_cache_dir="",
            disk_size_limit_bytes=0,
            memory_max_entries=None,
        )


def test_cache_key_generation(cache):
    """Test cache key generation with different types of inputs."""
    # Test with simple dictionary
    request = {"prompt": "Hello", "model": "openai/gpt-4o-mini", "temperature": 0.7}
    key = cache.cache_key(request)
    assert isinstance(key, str)
    assert len(key) == 64  # SHA-256 hash is 64 characters

    # Test with pydantic model
    class TestModel(pydantic.BaseModel):
        name: str
        value: int

    model = TestModel(name="test", value=42)
    request_with_model = {"data": model}
    key_with_model = cache.cache_key(request_with_model)
    assert isinstance(key_with_model, str)

    # Test with pydantic model class
    request_with_model_class = {"model_class": TestModel}
    key_with_model_class = cache.cache_key(request_with_model_class)
    assert isinstance(key_with_model_class, str)


def test_cache_key_is_stable_across_releases(cache):
    # Changing how requests are serialized invalidates every existing disk cache entry. The expected
    # hash is what DSPy produced when it serialized cache keys with orjson, which kept dataclass
    # fields in declaration order, skipped private fields, and sorted dicts held in enum values.
    @dataclass
    class SamplingConfig:
        top_k: int
        min_p: float
        _api_key: str

    class Format(enum.Enum):
        JSON = {"type": "json_object", "schema": {"required": ["b", "a"], "properties": {"b": {}, "a": {}}}}

    request = {
        "model": "openai/gpt-4o-mini",
        "temperature": 0.7,
        "messages": [{"role": "user", "content": "Café ✓"}],
        "stop": ["\n"],
        "n": None,
        "extra": {"b": 1, "a": True},
        "sampling": SamplingConfig(top_k=5, min_p=0.1, _api_key="sk-secret"),
        "format": Format.JSON,
    }
    assert cache.cache_key(request) == "1e939ae4006a21667815d6d02b00bef4965f2b048baac5ff65d39d5eff8f4645"


@pytest.mark.parametrize(
    ("request_payload", "legacy_key"),
    [
        # Small-float boundaries where stdlib json.dumps emits 1e-05..1e-09 while 3.5.0 (orjson)
        # emitted fixed decimal (0.00001) for 1e-5 <= |x| < 1e-4 and 1e-6..1e-9 without a leading zero.
        (
            {"model": "custom/example", "temperature": 0.00001, "prompt": "hello"},
            "c41201a5075e18e7f7edd4625d404e6e55e28bd4c9cde2e056cbc94ec36b2653",
        ),
        (
            {"model": "custom/example", "temperature": 9.999999999999999e-5, "prompt": "hello"},
            "d207cdb2d374d6947b6f195ba634f6cffe3124b3dacc24e4c89ee551c7a32768",
        ),
        (
            {"model": "custom/example", "temperature": -0.00001, "prompt": "hello"},
            "78d0c53f6bda72cfea1a25616929fd831bfbb6f80634813897ac24d8adf0aa70",
        ),
        (
            {"model": "custom/example", "temperature": 1e-6, "prompt": "hello"},
            "0c452ec1d43503b29a5704eb35b634dc3e866b3be2f1764fa6259209556c1bf9",
        ),
        (
            {"model": "custom/example", "temperature": 1e-9, "prompt": "hello"},
            "9156f5659480ec9f060f1f5ce8cb0249279cff61185ef550e49c91c84058717c",
        ),
        # Controls: normal float, fixed-decimal boundary, two-digit negative exponent, and literal
        # "1e-05"/"1e-06" text inside strings with escaped quotes/backslashes.
        (
            {"model": "custom/example", "temperature": 0.5, "prompt": "hello"},
            "58029c99017bcbd75df2507f424ca3b12a865b299043875f9df075121823e970",
        ),
        (
            {"model": "custom/example", "temperature": 0.0001, "prompt": "hello"},
            "b95ef250efea0cfc89a5bacea5cefa42b50cbc96d0c2be2660def2a3406d0177",
        ),
        (
            {"model": "custom/example", "temperature": 1e-10, "prompt": "hello"},
            "1ae70867f983c9de5a9d32523afbfcff03dc10030fd3cdf5d648e030ed613703",
        ),
        (
            {"model": "custom/example", "temperature": 0.00001, "prompt": 'keep "1e-05" \\"1e-06\\" literal'},
            "ec3293dbad6ee522bc3ff861a46010fac63dd7d5cf96c0bbf7dc83f0ac804141",
        ),
    ],
)
def test_legacy_3_5_0_disk_cache_reuse_at_small_float_boundaries(tmp_path, request_payload, legacy_key):
    """Disk-only Cache reuses entries written under 3.5.0 (orjson) keys across float boundaries."""
    writer = Cache(enable_disk_cache=True, enable_memory_cache=False, disk_cache_dir=str(tmp_path))
    writer.disk_cache.set(legacy_key, {"answer": 17})
    writer.disk_cache.close()

    reader = Cache(enable_disk_cache=True, enable_memory_cache=False, disk_cache_dir=str(tmp_path))
    try:
        assert reader.cache_key(request_payload) == legacy_key
        assert legacy_key in reader
        assert reader.get(request_payload) == {"answer": 17}
    finally:
        reader.disk_cache.close()


def test_put_and_get(cache):
    """Test putting and getting from cache."""
    # Test putting and getting from memory cache
    request = {"prompt": "Hello", "model": "openai/gpt-4o-mini", "temperature": 0.7}

    value = DummyResponse(message="This is a test response", usage={"prompt_tokens": 10, "completion_tokens": 20})

    cache.put(request, value)
    result = cache.get(request)

    assert result.message == value.message
    assert result.usage == {}

    # Test with disk cache
    # First, clear memory cache to ensure we're using disk cache
    cache.reset_memory_cache()

    # Get from disk cache
    result_from_disk = cache.get(request)
    assert result_from_disk.message == value.message
    assert result_from_disk.usage == {}

    # Verify it was also added back to memory cache
    assert cache.cache_key(request) in cache.memory_cache


def test_get_evicts_unreadable_memory_entry(cache):
    request = {"prompt": "Hello", "model": "openai/gpt-4o-mini"}
    key = cache.cache_key(request)
    cache.memory_cache[key] = {"result": "SUCCESS", "lock": threading.RLock()}

    assert cache.get(request) is None
    assert key not in cache.memory_cache


def test_get_evicts_unreadable_disk_entry(cache):
    request = {"prompt": "Hello", "model": "openai/gpt-4o-mini"}
    response = {"result": "SUCCESS", "lock": threading.RLock()}

    with (
        patch.object(cache.disk_cache, "get", return_value=response),
        patch.object(cache.disk_cache, "delete") as delete,
    ):
        assert cache.get(request) is None

    delete.assert_called_once_with(cache.cache_key(request))
    assert cache.cache_key(request) not in cache.memory_cache


def test_get_preserves_disk_entry_replaced_during_preparation(cache):
    request = {"prompt": "Hello", "model": "openai/gpt-4o-mini"}
    key = cache.cache_key(request)
    stale_response = {"result": "STALE"}
    replacement = {"result": "REPLACEMENT"}
    cache.disk_cache.set(key, stale_response)
    original_prepare = cache._prepare_cached_response

    def replace_then_fail(response):
        if response == stale_response:
            cache.disk_cache.set(key, replacement)
            raise TypeError("stale response cannot be prepared")
        return original_prepare(response)

    with patch.object(cache, "_prepare_cached_response", side_effect=replace_then_fail):
        assert cache.get(request) is None

    assert cache.disk_cache.get(key) == replacement


def test_get_returns_miss_when_disk_eviction_fails(cache):
    request = {"prompt": "Hello", "model": "openai/gpt-4o-mini"}
    response = {"result": "SUCCESS", "lock": threading.RLock()}

    with (
        patch.object(cache.disk_cache, "get", return_value=response),
        patch.object(cache.disk_cache, "delete", side_effect=OSError("disk is read-only")),
    ):
        assert cache.get(request) is None


def test_cache_miss(cache):
    """Test getting a non-existent key."""
    assert cache.get({"prompt": "Non-existent", "model": "gpt-4"}) is None


def test_unserializable_key(cache):
    """Unserializable request key returns None without raising."""
    class UnserializableObject:
        pass

    request = {"data": UnserializableObject()}
    assert cache.get(request) is None
    cache.put(request, "value")  # should not raise


def test_reset_memory_cache(cache):
    """Test resetting memory cache."""
    # Add some items to the memory cache
    requests = [{"prompt": f"Hello {i}", "model": "openai/gpt-4o-mini"} for i in range(5)]
    for i, req in enumerate(requests):
        cache.put(req, f"Response {i}")

    # Verify items are in memory cache
    for req in requests:
        key = cache.cache_key(req)
        assert key in cache.memory_cache

    # Reset memory cache
    cache.reset_memory_cache()

    # Verify memory cache is empty
    assert len(cache.memory_cache) == 0

    # But disk cache still has the items
    for req in requests:
        result = cache.get(req)
        assert result is not None


def test_save_and_load_memory_cache(cache, tmp_path):
    """Test saving and loading memory cache."""
    # Add some items to the memory cache
    requests = [{"prompt": f"Hello {i}", "model": "openai/gpt-4o-mini"} for i in range(5)]
    for i, req in enumerate(requests):
        cache.put(req, f"Response {i}")

    # Save memory cache to a temporary file
    temp_cache_file = tmp_path / "memory_cache.pkl"
    cache.save_memory_cache(str(temp_cache_file))

    # Create a new cache instance with disk cache disabled
    new_cache = Cache(
        enable_memory_cache=True,
        enable_disk_cache=False,
        disk_cache_dir=tmp_path / "disk_cache",
        disk_size_limit_bytes=0,
        memory_max_entries=100,
    )

    # Load the memory cache without allowing pickle (default)
    with pytest.raises(ValueError):
        new_cache.load_memory_cache(str(temp_cache_file))

    # Load the memory cache with allow_pickle=True
    new_cache.load_memory_cache(str(temp_cache_file), allow_pickle=True)

    # Verify items are in the new memory cache
    for req in requests:
        result = new_cache.get(req)
        assert result is not None
        assert result == f"Response {requests.index(req)}"


def test_request_cache_decorator(cache):
    """Test the lm_cache decorator."""
    from dspy.clients.cache import request_cache

    # Mock the dspy.cache attribute
    with patch("dspy.cache", cache):
        # Define a test function
        @request_cache()
        def test_function(prompt, model):
            return f"Response for {prompt} with {model}"

        # First call should compute the result
        result1 = test_function(prompt="Hello", model="openai/gpt-4o-mini")
        assert result1 == "Response for Hello with openai/gpt-4o-mini"

        # Second call with same arguments should use cache
        with patch.object(cache, "get") as mock_get:
            mock_get.return_value = "Cached response"
            result2 = test_function(prompt="Hello", model="openai/gpt-4o-mini")
            assert result2 == "Cached response"
            mock_get.assert_called_once()

        # Call with different arguments should compute again
        result3 = test_function(prompt="Different", model="openai/gpt-4o-mini")
        assert result3 == "Response for Different with openai/gpt-4o-mini"


def test_request_cache_does_not_share_mutable_result_with_cache(cache):
    from dspy.clients.cache import request_cache

    call_count = 0

    with patch("dspy.cache", cache):

        @request_cache()
        def test_function():
            nonlocal call_count
            call_count += 1
            return {"choices": [{"message": {"content": "ORIGINAL"}}]}

        first_result = test_function()
        first_result["choices"][0]["message"]["content"] = "MUTATED"
        second_result = test_function()

    assert second_result["choices"][0]["message"]["content"] == "ORIGINAL"
    assert call_count == 1


def test_request_cache_recomputes_values_that_cannot_be_copied(cache):
    from dspy.clients.cache import request_cache

    call_count = 0

    with patch("dspy.cache", cache):

        @request_cache()
        def test_function():
            nonlocal call_count
            call_count += 1
            return {"result": "SUCCESS", "lock": threading.RLock()}

        assert test_function()["result"] == "SUCCESS"
        assert test_function()["result"] == "SUCCESS"

    assert call_count == 2


def test_request_cache_decorator_with_ignored_args_for_cache_key(cache):
    """Test the request_cache decorator with ignored_args_for_cache_key."""
    from dspy.clients.cache import request_cache

    # Mock the dspy.cache attribute
    with patch("dspy.cache", cache):
        # Define a test function
        @request_cache(ignored_args_for_cache_key=["model"])
        def test_function1(prompt, model):
            return f"Response for {prompt} with {model}"

        @request_cache()
        def test_function2(prompt, model):
            return f"Response for {prompt} with {model}"

        # First call should compute the result
        result1 = test_function1(prompt="Hello", model="openai/gpt-4o-mini")
        result2 = test_function1(prompt="Hello", model="openai/gpt-4o")

        # Because model arg is ignored, the second call should return the same result as the first
        assert result1 == result2

        result3 = test_function2(prompt="Hello", model="openai/gpt-4o-mini")
        result4 = test_function2(prompt="Hello", model="openai/gpt-4o")

        # Because model arg is not ignored, the second call should return a different result
        assert result3 != result4


@pytest.mark.asyncio
async def test_request_cache_decorator_async(cache):
    """Test the request_cache decorator with async functions."""
    from dspy.clients.cache import request_cache

    # Mock the dspy.cache attribute
    with patch("dspy.cache", cache):
        # Define a test function
        @request_cache()
        async def test_function(prompt, model):
            return f"Response for {prompt} with {model}"

        # First call should compute the result
        result1 = await test_function(prompt="Hello", model="openai/gpt-4o-mini")
        assert result1 == "Response for Hello with openai/gpt-4o-mini"

        # Second call with same arguments should use cache
        with patch.object(cache, "get") as mock_get:
            mock_get.return_value = "Cached response"
            result2 = await test_function(prompt="Hello", model="openai/gpt-4o-mini")
            assert result2 == "Cached response"
            mock_get.assert_called_once()

        # Call with different arguments should compute again
        result3 = await test_function(prompt="Different", model="openai/gpt-4o-mini")
        assert result3 == "Response for Different with openai/gpt-4o-mini"


def test_cache_consistency_with_lm_call_modifies_the_request(cache):
    """Test that the cache is consistent with the LM call that modifies the request."""
    from dspy.clients.cache import request_cache

    # Mock the dspy.cache attribute
    with patch("dspy.cache", cache):
        # Define a test function
        @request_cache()
        def test_function(**kwargs):
            del kwargs["field_to_delete"]
            return kwargs

        # First call should compute the result
        test_function(field_to_delete="delete", field_to_keep="keep")

        # The cache key should use the original request, not the modified one
        assert (
            cache.get(
                {
                    "field_to_keep": "keep",
                    "_fn_identifier": f"{test_function.__module__}.{test_function.__qualname__}",
                }
            )
            is None
        )
        assert (
            cache.get(
                {
                    "field_to_keep": "keep",
                    "field_to_delete": "delete",
                    "_fn_identifier": f"{test_function.__module__}.{test_function.__qualname__}",
                }
            )
            is not None
        )


def test_cache_fallback_on_restricted_environment():
    """Test that DSPy gracefully falls back to memory-only cache when disk cache fails."""
    old_env = os.environ.get("DSPY_CACHEDIR")
    try:
        # Set an invalid cache directory that can't be created
        os.environ["DSPY_CACHEDIR"] = "/dev/null/invalid_path"

        import dspy
        from dspy.clients import _get_dspy_cache

        dspy.cache = _get_dspy_cache()

        # Cache should work with memory-only fallback despite invalid disk path
        test_request = {"model": "test", "prompt": "hello"}
        dspy.cache.put(test_request, "fallback_result")
        result = dspy.cache.get(test_request)

        assert result == "fallback_result", "Memory cache fallback should work"

    finally:
        if old_env is None:
            os.environ.pop("DSPY_CACHEDIR", None)
        else:
            os.environ["DSPY_CACHEDIR"] = old_env


def test_cache_init_with_disk_disabled_and_none_dir():
    cache = Cache(
        enable_disk_cache=False,
        enable_memory_cache=True,
        disk_cache_dir=None,
    )
    assert cache.disk_cache_dir is None
    assert cache.enable_disk_cache is False


# -- restrict_pickle tests --


def test_model_response_roundtrip_in_restricted_mode(restricted_cache):
    from openai.types.chat import ChatCompletion

    response = ChatCompletion(
        id="test-123", model="gpt-4o", created=0, object="chat.completion",
        choices=[{"message": {"role": "assistant", "content": "cached response"}, "index": 0, "finish_reason": "stop"}],
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )
    request = {"model": "openai/gpt-5-nano", "prompt": "test"}

    restricted_cache.put(request, response)
    restricted_cache.reset_memory_cache()

    result = restricted_cache.get(request)
    assert isinstance(result, ChatCompletion)
    assert result.choices[0].message.content == "cached response"


def test_registered_dataclass_roundtrip_in_restricted_mode(tmp_path):
    cache = Cache(
        enable_disk_cache=True,
        enable_memory_cache=False,
        disk_cache_dir=str(tmp_path),
        restrict_pickle=True,
        safe_types=[CacheValidationDataclass],
    )
    request = {
        "model": "test",
        "prompt": "registered_dataclass_test",
        "payload": CacheValidationDataclass(name="request", value=1),
    }
    response = CacheValidationDataclass(name="hello", value=3)

    cache.put(request, response)
    result = cache.get(request)

    assert isinstance(result, CacheValidationDataclass)
    assert result == response


def test_configure_cache_registers_safe_types(tmp_path):
    original_cache = dspy.cache
    try:
        dspy.configure_cache(
            enable_disk_cache=True,
            enable_memory_cache=False,
            disk_cache_dir=str(tmp_path / "configured"),
            restrict_pickle=True,
            safe_types=[CacheValidationDataclass],
        )
        request = {"model": "test", "prompt": "configured_safe_type"}
        response = CacheValidationDataclass(name="configured", value=7)

        dspy.cache.put(request, response)
        result = dspy.cache.get(request)

        assert isinstance(result, CacheValidationDataclass)
        assert result == response
    finally:
        dspy.cache = original_cache


def test_corrupt_disk_entries_return_none(tmp_path):
    """Real pickle corruption in a cache entry must return None, not raise."""
    import sqlite3

    cache = Cache(
        enable_disk_cache=True,
        enable_memory_cache=False,
        disk_cache_dir=str(tmp_path),
        restrict_pickle=True,
    )
    request = {"model": "test", "prompt": "will_be_corrupted"}
    cache.put(request, {"value": "good"})
    key = cache.cache_key(request)

    # Corrupt the pickle blob in the SQLite database
    for shard_id in range(16):
        db_path = os.path.join(str(tmp_path), f"{shard_id:03d}", "cache.db")
        if not os.path.exists(db_path):
            continue
        conn = sqlite3.connect(db_path)
        row = conn.execute("SELECT rowid, value FROM Cache WHERE key = ?", (key,)).fetchone()
        if row:
            conn.execute("UPDATE Cache SET value = X'DEADBEEF' WHERE rowid = ?", (row[0],))
            conn.commit()
        conn.close()

    assert cache.get(request) is None


def test_restricted_and_unrestricted_share_wire_format(tmp_path):
    """Both modes use standard pickle, so entries written by one can be read by the other."""
    shared_dir = tmp_path / "shared"
    request = {"model": "test", "prompt": "shared"}

    unrestricted = Cache(
        enable_disk_cache=True, enable_memory_cache=False,
        disk_cache_dir=shared_dir, disk_size_limit_bytes=1024 * 1024,
        restrict_pickle=False,
    )
    unrestricted.put(request, {"value": "hello"})
    unrestricted.disk_cache.close()

    restricted = Cache(
        enable_disk_cache=True, enable_memory_cache=False,
        disk_cache_dir=shared_dir, disk_size_limit_bytes=1024 * 1024,
        restrict_pickle=True,
    )
    assert restricted.get(request) == {"value": "hello"}


@pytest.mark.parametrize("nested, size", [(False, 3), (True, 3), (False, 10000)])
def test_restricted_array_is_a_miss_when_cache_reopened_unrestricted(tmp_path, nested, size):
    np = pytest.importorskip("numpy")
    request = {"model": "test", "prompt": "array"}
    restricted = Cache(
        enable_disk_cache=True, enable_memory_cache=False,
        disk_cache_dir=tmp_path, restrict_pickle=True,
    )
    array = np.arange(size)
    restricted.put(request, {"embedding": array} if nested else array)
    restricted.put({"prompt": "plain"}, {"value": "still readable"})
    key = restricted.cache_key(request)
    restricted.disk_cache.close()

    unrestricted = Cache(
        enable_disk_cache=True, enable_memory_cache=False,
        disk_cache_dir=tmp_path, restrict_pickle=False,
    )
    assert key in unrestricted.disk_cache
    assert unrestricted.get(request) is None
    assert key not in unrestricted.disk_cache
    assert unrestricted.get({"prompt": "plain"}) == {"value": "still readable"}


@dataclass
class _UnlistedDataclass:
    value: int


@pytest.mark.parametrize("configure", [False, True], ids=["Cache", "configure_cache"])
@pytest.mark.parametrize("options", [{}, {"restrict_pickle": False}], ids=["default", "opt_out"])
def test_unlisted_type_disk_cache_defaults(cache_config, configure, options):
    if configure:
        dspy.configure_cache(**cache_config, **options)
        cache = dspy.cache
    else:
        cache = Cache(**cache_config, **options)
    request = {"model": "test", "prompt": "dataclass"}
    response = _UnlistedDataclass(value=1)

    try:
        cache.put(request, response)

        # Memory cache still works regardless of pickle restrictions.
        assert cache.get(request) == response

        cache.reset_memory_cache()
        expected = None if options.get("restrict_pickle", True) else response
        assert cache.get(request) == expected
    finally:
        cache.disk_cache.close()


def test_safe_types_rejects_non_types(tmp_path):
    with pytest.raises(TypeError, match="safe_types entries must be types"):
        Cache(
            enable_disk_cache=True,
            enable_memory_cache=False,
            disk_cache_dir=str(tmp_path),
            restrict_pickle=True,
            safe_types=["not_a_type"],
        )


class _StrictProviderResponse(pydantic.BaseModel):
    """Mimics a provider SDK response that forbids undeclared fields."""

    model_config = pydantic.ConfigDict(extra="forbid")

    output: list[dict]
    usage: dict


def test_prepare_cached_response_marks_strict_models_as_cache_hit(cache):
    response = _StrictProviderResponse(output=[{"type": "message"}], usage={"total_tokens": 3})

    prepared = cache._prepare_cached_response(response)

    assert prepared.cache_hit is True
    assert prepared.usage == {}
    # The original response is not mutated.
    assert getattr(response, "cache_hit", False) is False
    assert response.usage == {"total_tokens": 3}


def test_import_dspy_does_not_build_the_default_cache():
    """Run in a subprocess: this process imported dspy long ago."""
    probe = "import dspy; print('cache' in vars(dspy))"
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False", "`import dspy` built the default cache"
