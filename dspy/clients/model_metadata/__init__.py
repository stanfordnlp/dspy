"""Model metadata without an inference SDK dependency.

Match the existing remote-first loading policy: once on first use, fetch the
upstream map, waiting at most two seconds in total, otherwise use the packaged
backup for the rest of the process. The map never changes after first use.
LITELLM_LOCAL_MODEL_COST_MAP and LITELLM_MODEL_COST_MAP_URL retain their meaning.
No persistent remote cache is introduced. Metadata is advisory, not routing.
"""

import copy
import gzip
import json
import logging
import math
import os
import re
import threading
import urllib.request
import zlib
from importlib.resources import files

logger = logging.getLogger(__name__)
_URL = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
_RESERVED = {"sample_spec", "fallback_generalizations"}
_MAX_BYTES = 32 * 1024 * 1024
# Total wait for the upstream map, DNS included. Gzip makes it ~0.4 MB.
_FETCH_WAIT = 2.0
_lock = threading.RLock()
_data = None
_source = {}
# model_info results for one map: (map, {(model, namespaces): entry}).
_info_memo = (None, {})


def _snapshot():
    return json.loads(gzip.decompress(files(__package__).joinpath("snapshot.json.gz").read_bytes()))


def _count(data):
    return sum(key not in _RESERVED and isinstance(value, dict) for key, value in data.items())


async def apreload():
    """Load once without blocking an event loop (including lock contention)."""
    if _data is None:
        import asyncio

        await asyncio.to_thread(_load)


def _fetch(url, local, outcome, done):
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "DSPy/model-metadata", "Accept-Encoding": "gzip"})
        with urllib.request.urlopen(request, timeout=5) as response:
            payload = response.read(_MAX_BYTES + 1)
            encoding = (getattr(response, "headers", None) or {}).get("Content-Encoding", "")
        if encoding == "gzip":
            payload = zlib.decompressobj(wbits=31).decompress(payload, _MAX_BYTES + 1)
        if len(payload) > _MAX_BYTES:
            raise ValueError("metadata exceeds 32 MB")
        if outcome.get("abandoned"):
            return  # the caller already settled on the bundled snapshot
        candidate = json.loads(payload)
        if not isinstance(candidate, dict) or _count(candidate) < max(100, _count(local) * 0.5):
            raise ValueError("metadata is empty or has shrunk unexpectedly")
        if any(not isinstance(v, dict) for k, v in candidate.items() if k not in _RESERVED):
            raise ValueError("model entries must be objects")
        outcome["data"] = candidate
    except Exception as exc:
        outcome["error"] = exc
    finally:
        done.set()


def _load():
    global _data, _source
    # The map is published only after it is fully built. Normal reads need
    # neither a network call nor a blocking lock after initialization.
    if _data is not None:
        return _data
    with _lock:
        if _data is not None:
            return _data
        local = _snapshot()
        forced = os.getenv("LITELLM_LOCAL_MODEL_COST_MAP", "").lower() == "true"
        url = os.getenv("LITELLM_MODEL_COST_MAP_URL", _URL)
        data = local
        reason = None
        remote = False
        if not forced:
            # A thread bounds the whole fetch; urlopen's timeout bounds each
            # socket operation but not DNS or the total time.
            outcome, done = {}, threading.Event()
            try:
                threading.Thread(target=_fetch, args=(url, local, outcome, done), daemon=True,
                                 name="dspy-model-metadata-fetch").start()
            except RuntimeError:  # e.g. Pyodide, which cannot start threads
                _fetch(url, local, outcome, done)
            if not done.wait(_FETCH_WAIT):
                outcome["abandoned"] = True
                reason = "TimeoutError"
            elif "data" in outcome:
                data, remote = outcome["data"], True
            else:
                reason = type(outcome["error"]).__name__
            if reason is not None:
                # The configured URL may contain credentials; do not log it or
                # exceptions from the HTTP client verbatim.
                logger.warning("Model metadata refresh failed (%s); using bundled snapshot.", reason)
        _source = {"source": "remote" if remote else "local", "is_env_forced": forced,
                   "fallback_reason": reason,
                   "snapshot_version": json.loads(files(__package__).joinpath("provenance.json").read_text())["version"]}
        _data = data
        return data


def source_info():
    """Describe the loaded map without exposing configured URL credentials."""
    _load()
    return dict(_source)


def _provider_names(provider):
    # Metadata namespaces, NOT inference routes. Cloud deployment prices must
    # not fall back to a public provider's prices.
    return {
        "openai-chat": ("openai",), "claude-code": ("anthropic",),
        "openai-codex": ("openai",), "vertex": ("vertex_ai", "gemini"),
        "vertex-express": ("vertex_ai", "gemini"), "vertex-anthropic": ("vertex_ai",),
        "azure-chat": ("azure",), "azure-anthropic": ("azure_ai",),
        "bedrock-chat": ("bedrock",), "bedrock-mantle-chat": ("bedrock_mantle",),
        "bedrock-anthropic": ("bedrock",), "aws-anthropic": ("aws-anthropic",),
        "deepseek-anthropic": ("deepseek",), "meta-chat": ("meta",),
        "meta-anthropic": ("meta",), "moonshotai": ("moonshot", "moonshotai"),
        "moonshotai-responses": ("moonshot", "moonshotai"),
        "moonshotai-anthropic": ("moonshot", "moonshotai"),
        "vllm": ("hosted_vllm", "vllm"),
        "fireworks": ("fireworks_ai",), "together": ("together_ai",),
    }.get(provider, (provider,))


def _entry(data, key):
    entry = data.get(key)
    if not isinstance(entry, dict) or key in _RESERVED:
        return None
    if "alias_of" not in entry:
        return entry
    # Upstream pointer rows name one concrete entry, not another alias.
    target = entry["alias_of"]
    if len(entry) != 1 or not isinstance(target, str) or target in _RESERVED:
        return None
    entry = data.get(target)
    return entry if isinstance(entry, dict) and "alias_of" not in entry else None


def model_info(provider, model, *, namespaces=None):
    """Return a copy of the most specific matching entry, or an empty dict.

    Missing capability fields may inherit from a provider-matched bare entry;
    explicit false values do not. Prices never inherit from another entry.
    ``namespaces`` names the snapshot namespaces to read for a declared
    provider (its registration's ``metadata_namespaces``); an empty tuple
    reads nothing. Without it the provider's own namespace table applies.
    """
    global _info_memo
    data = _load()
    names = tuple(namespaces) if namespaces is not None else _provider_names(provider)
    if not names:
        return {}
    # Lookups for models missing from the map scan every entry, and pricing
    # repeats them on each call. Results are kept for the loaded map object,
    # so replacing the map (as tests do) starts over.
    owner, memo = _info_memo
    if owner is not data:
        owner, memo = data, {}
        _info_memo = (owner, memo)
    result = memo.get((model, names))
    if result is None:
        result = _model_info(data, model, names)
        if len(memo) >= 1024:
            memo.clear()
        memo[model, names] = result
    return copy.deepcopy(result)


def _model_info(data, model, names):
    keys = [f"{name}/{model}" for name in names]
    bare = _entry(data, model)
    if isinstance(bare, dict) and bare.get("litellm_provider") in names:
        keys.append(model)
    found_key = next((key for key in keys if _entry(data, key) is not None), None)
    found = _entry(data, found_key)
    rule_model = model
    if found_key is not None and "alias_of" in data[found_key]:
        rule_model = data[found_key]["alias_of"]
        # Match the same model spelling as a direct lookup in this namespace.
        for name in names:
            if rule_model.startswith(f"{name}/"):
                rule_model = rule_model[len(name) + 1:]
                break
    if found is None:
        for key, entry in data.items():
            if key in _RESERVED or entry.get("litellm_provider") not in names:
                continue
            aliases = entry.get("aliases")
            if isinstance(aliases, list) and any(alias in keys or alias == model for alias in aliases):
                found = entry
                break
    result = copy.deepcopy(found or {})
    if isinstance(bare, dict) and bare.get("litellm_provider") in names:
        for key, value in bare.items():
            if key.startswith("supports_") and result.get(key) is None:
                result[key] = value
    # Upstream family declarations supply capabilities, never guessed pricing.
    rules = data.get("fallback_generalizations", {}).get("rules", [])
    for rule in rules if isinstance(rules, list) else []:
        if not isinstance(rule, dict) or not isinstance(rule.get("pattern"), str):
            continue
        providers = rule.get("fill_missing_for_providers")
        if found is not None and providers is not None and found.get("litellm_provider") not in providers:
            continue
        try:
            matches = re.search(rule["pattern"], rule_model) is not None
        except re.error:
            continue
        if matches:
            for key, value in (rule.get("model_info") or {}).items():
                if key.startswith("supports_") and result.get(key) is None:
                    result[key] = value
    return result


def rate(info, key):
    value = info.get(key)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else None
