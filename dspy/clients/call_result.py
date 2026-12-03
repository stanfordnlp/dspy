"""DSPy execution metadata around unmodified lm15 responses."""

import json
from dataclasses import asdict, dataclass, field

from dspy._vendor.lm15.registry import PROVIDERS
from dspy._vendor.lm15.serde import response_from_dict, response_to_dict
from dspy.clients.engines._source_evidence import _GEMINI_ROUTE, _model_identifier
from dspy.clients.lm15_boundary import plain
from dspy.lm15 import DataPart, Response, TextPart, ThinkingPart
from dspy.primitives.native_record import OriginMetadata

# 1.x records use provider-specific counters and cannot be safely read as 2.x Usage.
CACHE_FORMAT = "dspy-lm15-result-v2"
_ORIGIN_VERSION = 2


class AttributeDict(dict):
    """Convenience outputs remain accessible by key and by attribute."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def model_dump(self, **kwargs):
        return plain(self)


def attributes(obj):
    if isinstance(obj, dict):
        return AttributeDict({key: attributes(item) for key, item in obj.items()})
    if isinstance(obj, list):
        return [attributes(item) for item in obj]
    return obj


def response_text(response: Response) -> str | None:
    """The visible answer text, even when tool calls or media accompany it."""
    texts = [part.text if isinstance(part, TextPart) else json.dumps(part.value, ensure_ascii=False)
             for part in response.message.parts if isinstance(part, (TextPart, DataPart))]
    return "".join(texts) if texts else None


def convenience_output(response: Response, *, logprobs=False):
    """The list-call view of one response: a string, or a dict with extra fields."""
    thinking = "".join(part.text for part in response.message.parts if isinstance(part, ThinkingPart))
    output = {"text": response_text(response)}
    if thinking:
        output["reasoning_content"] = thinking
    if tool_calls := response.tool_calls:
        output["tool_calls"] = [attributes({
            "id": call.id, "type": "function",
            "function": {"name": call.name, "arguments": json.dumps(call.input)},
        }) for call in tool_calls]
    if citations := response.citations:
        output["citations"] = [
            {key: val for key, val in {"text": part.text, "title": part.title, "url": part.url}.items() if val is not None}
            for part in citations
        ]
    if logprobs:
        output["logprobs"] = attributes({"content": [
            {"token": token.token, "logprob": token.logprob,
             "bytes": list(token.bytes) if token.bytes is not None else None,
             "top_logprobs": [{"token": top.token, "logprob": top.logprob,
                               "bytes": list(top.bytes) if top.bytes is not None else None} for top in token.top]}
            for token in response.logprobs or ()
        ]})
    return output


def usage_dict(response: Response, provider=None):
    u = response.usage
    inputs, outputs = u.input_tokens, u.output_tokens
    # lm15 2.x includes cache and reasoning in the canonical totals on every route.
    data = {key: val for key, val in {
        "prompt_tokens": inputs, "completion_tokens": outputs,
        "total_tokens": u.total_tokens,
    }.items() if val is not None}
    prompt_details = {key: val for key, val in {
        "cached_tokens": u.cache_read_tokens, "cache_creation_tokens": u.cache_write_tokens,
        "audio_tokens": u.input_audio_tokens,
    }.items() if val is not None}
    completion_details = {key: val for key, val in {
        "reasoning_tokens": u.reasoning_tokens, "audio_tokens": u.output_audio_tokens,
    }.items() if val is not None}
    if data or prompt_details or completion_details:
        data["prompt_tokens_details"] = prompt_details or None
        data["completion_tokens_details"] = completion_details or None
    return data


@dataclass
class CallResult:
    responses: tuple[Response, ...] = ()
    outputs: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    cost: float | None = None
    response_model: str | None = None
    cache_hit: bool = False
    cost_details: dict = field(default_factory=dict)
    origins: tuple[OriginMetadata | None, ...] = ()

    @classmethod
    def native(cls, response, *, model_type="chat", logprobs=False, provider=None, origin=None):
        output = convenience_output(response, logprobs=logprobs)
        if model_type == "text" and logprobs:
            choices = (response.provider_data or {}).get("choices") or []
            if choices and "logprobs" in choices[0]:
                # Keep text offsets and unknown token scores in the public
                # SDK-shaped view; canonical scores cannot represent either.
                output["logprobs"] = attributes(choices[0]["logprobs"])
        outputs = [output] if model_type == "responses" or len(output) > 1 else [output["text"]]
        return cls(
            (response,), outputs, usage_dict(response, provider),
            response_model=response.model, origins=(_safe_origin(origin, response),),
        )

    def response_origins(self):
        if type(self.origins) is not tuple or len(self.origins) != len(self.responses):
            return (None,) * len(self.responses)
        return tuple(_safe_origin(origin, response) for origin, response in zip(self.origins, self.responses, strict=True))

    def dump(self):
        record = {"_dspy_format": CACHE_FORMAT,
                "responses": [response_to_dict(r, include_provider_data=True) for r in self.responses],
                "outputs": plain(self.outputs), "usage": plain(self.usage), "cost": self.cost,
                "cost_details": plain(self.cost_details), "response_model": self.response_model}
        origins = [_dump_origin(origin) for origin in self.response_origins()]
        if any(origin is not None for origin in origins):
            record["origins"] = origins
        return record

    @classmethod
    def load(cls, record):
        responses = tuple(response_from_dict(r) for r in record["responses"])
        origins = record.get("origins")
        origins = (
            tuple(_restore_origin(value, response) for value, response in zip(origins, responses, strict=True))
            if type(origins) is list and len(origins) == len(responses) else ()
        )
        return cls(responses, attributes(record["outputs"]), {}, record["cost"], record["response_model"], True,
                   record.get("cost_details", {}), origins)


def _reported_model(response, provider):
    definition = PROVIDERS.get(provider)
    if definition is None or type(response.provider_data) is not dict:
        return None
    # These native parsers keep the wire payload, including the stream end
    # payload when it is available. Response.model can instead be a fallback.
    if definition.dialect == "gemini":
        key = "modelVersion"
    elif definition.dialect in ("anthropic", "openai-chat", "openai-responses"):
        key = "model"
    else:
        return None
    return _model_identifier(response.provider_data.get(key))


def _validated_origin(origin, response):
    if type(origin) is not OriginMetadata or not isinstance(response, Response):
        return None
    if type(origin.provider) is not str or origin.provider not in PROVIDERS:
        return None
    if origin.resolved_model is not None and _model_identifier(origin.resolved_model) is None:
        return None
    if origin.reported_model is not None and (
        _model_identifier(origin.reported_model) is None
        or origin.reported_model != _reported_model(response, origin.provider)
    ):
        return None
    if origin.route is not None and (
        type(origin.route) is not str or origin.route != _GEMINI_ROUTE
        or origin.provider != "gemini" or origin.resolved_model is None
    ):
        return None
    return origin


def _safe_origin(origin, response):
    try:
        return _validated_origin(origin, response)
    except Exception:
        return None


def _dump_origin(origin):
    try:
        if origin is not None:
            return {"origin_version": _ORIGIN_VERSION, **asdict(origin)}
    except Exception:
        pass
    return None


def _restore_origin(value, response):
    try:
        return _load_origin(value, response)
    except Exception:
        return None


def _load_origin(value, response):
    if (
        type(value) is dict
        and value.keys() == {"origin_version", "provider", "reported_model", "route", "resolved_model"}
        and type(value["origin_version"]) is int and value["origin_version"] == _ORIGIN_VERSION
    ):
        return _validated_origin(OriginMetadata(
            value["provider"], value["reported_model"], value["route"], value["resolved_model"],
        ), response)
    return None


def combine(results, *, model_type):
    from dspy.utils.usage_tracker import UsageTracker

    tracker = UsageTracker()
    for result in results:
        tracker.add_usage("combined", result.usage)
    outputs = [out for result in results for out in result.outputs]
    if any(isinstance(out, dict) for out in outputs):
        outputs = [out if isinstance(out, dict) else {"text": out} for out in outputs]
    costs = [r.cost for r in results]
    return CallResult(tuple(r for item in results for r in item.responses), outputs,
                      tracker.get_total_tokens().get("combined", {}),
                      sum(costs) if costs and all(c is not None for c in costs) else None,
                      response_model=next((r.response_model for r in results if r.responses), None),
                      cost_details={"candidates": [r.cost_details for r in results]} if any(r.cost_details for r in results) else {},
                      origins=tuple(origin for result in results for origin in result.response_origins()))
