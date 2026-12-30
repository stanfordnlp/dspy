"""Reported costs or token-cost estimates from lm15 usage and upstream prices.

Unknown pricing is not zero. Hosted tools and unmodelled billing dimensions
return no estimate instead of claiming a complete bill from token prices alone.
"""

import math
import re
from datetime import date, datetime, timezone

from dspy.clients.model_metadata import model_info, rate, source_info


def estimate_cost(response, *, provider, requested_model, request=None, namespaces=None):
    """Return (reported or estimated USD cost, provenance), or (None, reason metadata).

    Advisory metadata must never turn a completed generation into a failure.
    ``namespaces`` are a declared provider's metadata namespaces; the price
    comes from them alone, and the provenance names them.
    """
    try:
        return _estimate_cost(response, provider=provider, requested_model=requested_model, request=request,
                              namespaces=namespaces)
    except Warning:
        raise
    except Exception:
        return None, {"kind": "unknown", "reason": "pricing metadata could not be interpreted"}


def _estimate_cost(response, *, provider, requested_model, request=None, namespaces=None):
    from dspy.lm15 import BuiltinTool

    def unknown(reason):
        return None, {"kind": "unknown", "reason": reason}

    # Declared providers use their namespaces alone: LiteLLM's generic
    # compatibility route may price a different provider, not the gateway.
    # Ordinary routes may report a bill even without a native pricing provider.
    # Test for None, not truthiness: a reported zero is still authoritative.
    reported = (response.provider_data or {}).get("_hidden_params", {}).get("response_cost")
    if namespaces is None and reported is not None:
        return reported, {"kind": "reported", "currency": "USD", "source": "litellm",
                          "field": "_hidden_params.response_cost"}
    from dspy.clients.backend_selection import extraction_envelope

    envelope = extraction_envelope(response)
    if envelope is not None:
        extraction_meta, envelope_key = envelope
        if isinstance(extraction_meta.get("usage"), dict):
            extraction_cost = extraction_meta["usage"].get("cost")
            if (
                extraction_cost is not None
                and not isinstance(extraction_cost, bool)
                and isinstance(extraction_cost, (int, float))
                and math.isfinite(extraction_cost)
                and extraction_cost >= 0
            ):
                source = str(extraction_meta.get("provider") or provider or envelope_key).lower()
                return float(extraction_cost), {
                    "kind": "reported",
                    "currency": "USD",
                    "source": source,
                    "field": f"{envelope_key}.usage.cost",
                }

    if provider is None:
        return unknown("custom engine has no pricing provider")
    if any(part.type in {"image", "audio", "video", "document", "binary"} for part in response.message.parts):
        return unknown("generated-media billing is not covered by text token rates")
    if provider in {"claude-code", "openai-codex"}:
        return unknown("subscription usage is not per-token API billing")
    if request is not None and any(isinstance(tool, BuiltinTool) for tool in request.tools):
        return unknown("hosted-tool fees are not included in token rates")
    if namespaces is not None and not namespaces:
        return unknown("declared provider names no metadata namespace for pricing")
    info = model_info(provider, response.model, namespaces=namespaces)
    priced_model = response.model
    if not info:
        info = model_info(provider, requested_model, namespaces=namespaces)
        priced_model = requested_model
    # This catalog entry prices only routing, not the selected model's inference.
    if info.get("litellm_provider") == "azure" and priced_model.removeprefix("azure/") == "model-router":
        return unknown("Azure model-router fees exclude the selected model's inference cost")
    u = response.usage
    if u.input_tokens is None or u.output_tokens is None:
        return unknown("input or output usage was not reported")
    anthropic = provider in {"anthropic", "aws-anthropic", "bedrock-anthropic", "azure-anthropic",
                             "vertex-anthropic", "deepseek-anthropic", "meta-anthropic", "moonshotai-anthropic"}
    cached, written = u.cache_read_tokens or 0, u.cache_write_tokens or 0
    inputs = u.input_tokens - cached - written
    reasoning = u.reasoning_tokens or 0
    outputs = u.output_tokens - reasoning
    input_audio, output_audio = u.input_audio_tokens or 0, u.output_audio_tokens or 0
    inputs -= input_audio
    outputs -= output_audio
    if min(inputs, outputs) < 0:
        return unknown("usage dimensions cannot be separated safely")
    total_input = u.input_tokens
    tier = request.config.service_tier if request is not None else None
    # Prefer the provider's actual served tier when it reports one.
    raw = response.provider_data or {}
    tier = raw.get("service_tier") or (raw.get("usageMetadata") or {}).get("serviceTier") or tier
    tier = {"default": None, "standard": None, "auto": None, "ON_DEMAND": None, "unspecified": None}.get(tier, tier)
    if tier not in (None, "priority", "flex"):
        return unknown("unrecognised service-tier pricing")
    suffix = f"_{tier}" if tier else ""

    # Apply upstream price switches to this call's copy, not the shared catalog.
    # Later timestamps win; null removes a rate. Naive timestamps mean UTC,
    # while bare dates and malformed entries have no effective instant.
    schedule = info.get("scheduled_pricing")
    due = []
    now = datetime.now(timezone.utc)
    for entry in schedule if isinstance(schedule, list) else []:
        effective_at = entry.get("effective_at") if isinstance(entry, dict) else None
        if not isinstance(effective_at, str):
            continue
        try:
            date.fromisoformat(effective_at)
        except ValueError:
            pass
        else:
            continue
        try:
            moment = datetime.fromisoformat(effective_at.replace("Z", "+00:00"))
        except ValueError:
            continue
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        if moment <= now:
            due.append((moment, entry))
    for _, entry in sorted(due, key=lambda pair: pair[0]):
        for key, value in entry.items():
            if key not in {"effective_at", "source"}:
                if value is None:
                    info.pop(key, None)
                else:
                    info[key] = value

    def price(key, *, fallback=None, long_write=False):
        duration = "_above_1hr" if long_write else ""
        # Each billed dimension and service tier owns its thresholds. An audio
        # threshold must not make an otherwise flat text rate disappear.
        for name in (key, fallback) if fallback and not duration else (key,):
            pattern = re.escape(name + duration) + r"_above_(\d+)k_tokens" + re.escape(suffix)
            thresholds = {int(m.group(1)) * 1000 for field in info if (m := re.fullmatch(pattern, field))}
            threshold = max((n for n in thresholds if total_input > n), default=None)
            long_context = f"_above_{threshold // 1000}k_tokens" if threshold else ""
            found = rate(info, name + duration + long_context + suffix)
            if found is not None:
                return found
        return None

    long_write = bool(request is not None and request.config.cache is not None
                      and request.config.cache.retention == "long" and anthropic)
    dimensions = [
        (inputs, price("input_cost_per_token")),
        (outputs, price("output_cost_per_token")),
        (reasoning, price("output_cost_per_reasoning_token", fallback="output_cost_per_token")),
        (cached, price("cache_read_input_token_cost", fallback="input_cost_per_token")),
        (written, price("cache_creation_input_token_cost", fallback="input_cost_per_token", long_write=long_write)),
        (input_audio, price("input_cost_per_audio_token", fallback="input_cost_per_token")),
        (output_audio, price("output_cost_per_audio_token", fallback="output_cost_per_token")),
    ]
    if any(count and amount is None for count, amount in dimensions):
        return unknown("a billed token dimension has no known rate")
    if not info:
        return unknown("no matching pricing entry")
    return sum(count * amount for count, amount in dimensions if count and amount is not None), {
        "kind": "estimate", "currency": "USD", "provider": provider, "model": priced_model,
        "metadata": {**source_info(), **({"namespaces": list(namespaces)} if namespaces else {})},
    }
