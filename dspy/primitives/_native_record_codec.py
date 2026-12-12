"""Closed, versioned persistence for private History evidence."""

import base64
import hashlib
import hmac
import json
import re
import struct
from dataclasses import fields

from pydantic import BaseModel

from dspy._vendor.lm15.registry import PROVIDERS
from dspy._vendor.lm15.serde import message_from_dict, message_to_dict
from dspy._vendor.lm15.types import Message, TokenLogprob, TopLogprob
from dspy.clients.engines._source_evidence import _GEMINI_ROUTE, _model_identifier
from dspy.primitives.native_record import _NATIVE_RECORD_KEY, NativeRecord, OriginMetadata, _typed_key

_TAG = "dspy-native-record"
_MAX_DEPTH = 128
_SCALARS = {bool: "bool", int: "int", str: "str"}
_SEQUENCES = {list: "list", tuple: "tuple", set: "set", frozenset: "frozenset"}
_LOGPROBS = {"token-logprob": TokenLogprob, "top-logprob": TopLogprob}
_MODEL_STATE = ("__dict__", "__pydantic_extra__", "__pydantic_private__", "__pydantic_fields_set__")
_ORIGIN_FIELDS = tuple(item.name for item in fields(OriginMetadata))
_BODY_FIELDS = {"type", "version", "message", "input_snapshot", "parsed_snapshot", "origin"}


def _require(condition):
    if not condition:
        raise ValueError("Invalid native History codec value")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def _json_tree(value, depth=0):
    if depth > _MAX_DEPTH * 4:
        return False
    kind = type(value)
    if kind in (type(None), bool, str, int):
        return True
    if kind is float:
        from math import isfinite

        return isfinite(value)
    if kind is list:
        return all(_json_tree(item, depth + 1) for item in value)
    if kind is dict:
        return all(type(key) is str and _json_tree(item, depth + 1) for key, item in value.items())
    return False


def _hex(value, size):
    return type(value) is str and re.fullmatch(f"[0-9a-f]{{{size}}}", value) is not None


def _models():
    from dspy.adapters.types.history import History
    from dspy.adapters.types.reasoning import Reasoning
    from dspy.adapters.types.tool import ToolCallResults, ToolCalls

    return {
        "reasoning": Reasoning,
        "tool-call": ToolCalls.ToolCall,
        "tool-calls": ToolCalls,
        "tool-result": ToolCallResults.ToolCallResult,
        "tool-results": ToolCallResults,
        "history-value": History,
    }


def _strings(mapping):
    return type(mapping) is dict and all(type(key) is str for key in mapping)


def _exact_list(value, kind):
    return type(value) is list and all(type(item) is kind for item in value)


def _model_state(value):
    return {key: object.__getattribute__(value, key) for key in _MODEL_STATE}


def _construct_model(tag, kind, state, models):
    _require(_strings(state) and state.keys() == set(_MODEL_STATE))
    data, extra, private, supplied = (state[name] for name in _MODEL_STATE)
    _require(_strings(data) and data.keys() == kind.model_fields.keys())
    _require(extra is None)
    if tag == "history-value":
        _require(type(private) is dict and _typed_key(private) == _typed_key({"_native_field_remap": {}}))
    else:
        _require(private is None or (type(private) is dict and not private))
    _require(type(supplied) is set and all(type(key) is str for key in supplied) and supplied <= data.keys())
    if tag == "reasoning":
        _require(type(data["content"]) is str)
    elif tag in ("tool-call", "tool-result"):
        key = "id" if tag == "tool-call" else "call_id"
        _require(data[key] is None or type(data[key]) is str)
        _require(type(data["name"]) is str)
        if tag == "tool-call":
            _require(_strings(data["args"]) and _exact_list(data["continuation"], dict))
        else:
            _require(type(data["is_error"]) is bool)
    elif tag == "tool-calls":
        _require(_exact_list(data["tool_calls"], models["tool-call"]))
        _require(data["tool_call_results"] is None or type(data["tool_call_results"]) in (
            dict, list, tuple, models["tool-results"],
        ))
    elif tag == "tool-results":
        _require(_exact_list(data["tool_call_results"], models["tool-result"]))
    else:
        _require(_exact_list(data["messages"], dict))
        for entry in data["messages"]:
            _require(_strings(entry) and not _is_native_envelope(entry.get(_NATIVE_RECORD_KEY)))
    value = kind.model_construct(_fields_set=supplied, **data)
    _require(_typed_key(_model_state(value)) == _typed_key(state))
    return value


def _construct_logprob(kind, data):
    _require(_strings(data) and data.keys() == {item.name for item in fields(kind)})
    _require(type(data["token"]) is str and type(data["logprob"]) is float)
    _require(data["token_id"] is None or type(data["token_id"]) is int)
    octets = data["bytes"]
    _require(octets is None or (type(octets) is tuple and all(type(n) is int and 0 <= n < 256 for n in octets)))
    if kind is TokenLogprob:
        _require(type(data["top"]) is tuple and all(type(item) is TopLogprob for item in data["top"]))
    return kind(**data)


def _encode_node(value, models, active, depth):
    _require(depth <= _MAX_DEPTH)
    kind = type(value)
    _require(type(kind) in (type, type(BaseModel)))
    if value is None:
        return ["null"]
    if kind in _SCALARS:
        return [_SCALARS[kind], value]
    if kind is float:
        return ["float64", struct.pack("!d", value).hex()]
    if kind is bytes:
        return ["bytes", base64.b64encode(value).decode("ascii")]

    identity = id(value)
    _require(identity not in active)
    active.add(identity)

    def encode(child):
        return _encode_node(child, models, active, depth + 1)

    try:
        if kind in _SEQUENCES:
            items = [encode(item) for item in value]
            if kind in (set, frozenset):
                items.sort(key=_canonical)
            return [_SEQUENCES[kind], items]
        if kind is dict:
            return ["dict", [[encode(key), encode(item)] for key, item in value.items()]]
        for tag, model in models.items():
            if kind is model:
                return ["model", tag, encode(_model_state(value))]
        if models:
            for tag, dataclass in _LOGPROBS.items():
                if kind is dataclass:
                    return ["dataclass", tag, encode({f.name: getattr(value, f.name) for f in fields(kind)})]
        raise ValueError("Unsupported native History codec type")
    finally:
        active.remove(identity)


def _decode_node(node, models, depth, *, hashed=False):
    _require(depth <= _MAX_DEPTH and type(node) is list and bool(node) and type(node[0]) is str)
    tag = node[0]
    if tag == "null":
        _require(len(node) == 1)
        return None
    if tag in ("model", "dataclass"):
        _require(not hashed and bool(models) and len(node) == 3 and type(node[1]) is str)
        name = node[1]
        data = _decode_node(node[2], models, depth + 1)
        if tag == "model":
            return _construct_model(name, models[name], data, models)
        return _construct_logprob(_LOGPROBS[name], data)
    _require(len(node) == 2)
    payload = node[1]
    for kind, scalar_tag in _SCALARS.items():
        if tag == scalar_tag:
            _require(type(payload) is kind)
            return payload
    if tag == "float64":
        _require(_hex(payload, 16))
        return struct.unpack("!d", bytes.fromhex(payload))[0]
    if tag == "bytes":
        _require(type(payload) is str and payload.isascii())
        return base64.b64decode(payload, validate=True)
    _require(type(payload) is list)
    if tag == "dict":
        _require(not hashed)
        value = {}
        for pair in payload:
            _require(type(pair) is list and len(pair) == 2)
            key = _decode_node(pair[0], models, depth + 1, hashed=True)
            _require(key not in value)
            value[key] = _decode_node(pair[1], models, depth + 1)
        return value
    for kind, sequence_tag in _SEQUENCES.items():
        if tag == sequence_tag:
            _require(not hashed or kind in (tuple, frozenset))
            value = kind(_decode_node(child, models, depth + 1, hashed=hashed or kind in (set, frozenset))
                         for child in payload)
            _require(len(value) == len(payload))
            return value
    raise ValueError("Unsupported native History codec tag")


def _decode_checked(node, models):
    value = _decode_node(node, models, 0)
    _typed_key(value)
    _require(_typed_key(_encode_node(value, models, set(), 0)) == _typed_key(node))
    _canonical(node)
    return value


def _encode_value(value):
    models = _models()
    node = _encode_node(value, models, set(), 0)
    _require(_typed_key(_decode_checked(node, models)) == _typed_key(value))
    return node


def _decode_value(node):
    return _decode_checked(node, _models())


def _decode_message(node):
    data = _decode_checked(node, {})
    _require(_strings(data) and data.get("role") == "assistant")
    parts = data.get("parts")
    _require(_exact_list(parts, dict) and bool(parts))
    message = message_from_dict(data)
    _typed_key(message, message=True)
    _require(_typed_key(data) == _typed_key(message_to_dict(message)))
    return message


def _encode_message(message):
    _require(type(message) is Message and message.role == "assistant")
    node = _encode_node(message_to_dict(message), {}, set(), 0)
    _require(_typed_key(_decode_message(node), message=True) == _typed_key(message, message=True))
    return node


def _valid_origin(origin):
    if type(origin) is not OriginMetadata:
        return False
    provider, reported, route, resolved = (getattr(origin, key) for key in _ORIGIN_FIELDS)
    if all(value is None for value in (provider, reported, route, resolved)):
        return True
    return (
        type(provider) is str and provider in PROVIDERS
        and (reported is None or _model_identifier(reported) is not None)
        and (resolved is None or _model_identifier(resolved) is not None)
        and (route is None or (type(route) is str and route == _GEMINI_ROUTE and provider == "gemini"
                               and resolved is not None))
    )


def _valid_namespace(inputs, outputs):
    return (
        _strings(inputs) and _strings(outputs) and not inputs.keys() & outputs.keys()
        and _NATIVE_RECORD_KEY not in inputs and _NATIVE_RECORD_KEY not in outputs
    )


def _is_native_envelope(value):
    return type(value) is dict and any(
        type(key) is str and key == "type" and type(tag) is str and tag == _TAG
        for key, tag in value.items()
    )


def _record_body(record):
    _require(_valid_namespace(record.input_snapshot, record.parsed_snapshot) and _valid_origin(record.origin))
    return {
        "type": _TAG,
        "version": 1,
        "message": _encode_message(record.message),
        "input_snapshot": _encode_value(record.input_snapshot),
        "parsed_snapshot": _encode_value(record.parsed_snapshot),
        "origin": {key: getattr(record.origin, key) for key in _ORIGIN_FIELDS},
    }


def _decode_body(body):
    origin = body["origin"]
    _require(_strings(origin) and origin.keys() == set(_ORIGIN_FIELDS))
    record = NativeRecord(
        _decode_message(body["message"]), _decode_value(body["input_snapshot"]),
        _decode_value(body["parsed_snapshot"]), OriginMetadata(**origin),
    )
    _require(_canonical(_record_body(record)) == _canonical(body))
    return record


def _encode_record(record):
    try:
        _require(type(record) is NativeRecord)
        detached = record.clone_if_intact()
        _require(detached is not None)
        body = _record_body(detached)
        _require(_decode_body(body)._integrity == detached._integrity)
        return {**body, "integrity": hashlib.sha256(_canonical(body)).hexdigest()}
    except Exception:
        return None


def _decode_record(envelope):
    try:
        _require(_is_native_envelope(envelope) and _strings(envelope) and envelope.keys() == _BODY_FIELDS | {"integrity"})
        digest = envelope["integrity"]
        _require(type(envelope["version"]) is int and envelope["version"] == 1 and _hex(digest, 64))
        _require(_json_tree(envelope))
        body = {key: envelope[key] for key in _BODY_FIELDS}
        _require(hmac.compare_digest(hashlib.sha256(_canonical(body)).hexdigest(), digest))
        return _decode_body(body)
    except Exception:
        return None
