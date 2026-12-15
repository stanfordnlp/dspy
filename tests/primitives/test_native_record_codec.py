import struct

import pytest
from pydantic import BaseModel

import dspy
from dspy._vendor.lm15.types import (
    AudioPart,
    BinaryPart,
    CitationPart,
    ContinuationState,
    DataPart,
    DocumentPart,
    ImagePart,
    Message,
    RefusalPart,
    TextPart,
    ThinkingPart,
    TokenLogprob,
    ToolCallPart,
    ToolResultPart,
    TopLogprob,
    VideoPart,
)
from dspy.adapters.types.tool import ToolCallResults, ToolCalls
from dspy.primitives._native_record_codec import (
    _decode_message,
    _decode_record,
    _decode_value,
    _encode_message,
    _encode_record,
    _encode_value,
)
from dspy.primitives.native_record import NativeRecord, OriginMetadata, _typed_key


@pytest.mark.parametrize(
    "value",
    [None, True, 1, "snow \u2603", b"\xff", b"", -0.0, float("inf"),
     struct.unpack("!d", bytes.fromhex("7ff8000000000042"))[0],
     {"type": "dspy-native-record", 2: ("x", [1, True]), (1,): {3, 2}, b"z": frozenset({1})},
     {}, [], (), set(), frozenset()],
)
def test_value_lossless(value):
    node = _encode_value(value)
    decoded = _decode_value(node)
    assert _typed_key(decoded) == _typed_key(value)
    assert _typed_key(_encode_value(decoded)) == _typed_key(node)


@pytest.mark.parametrize(
    "node",
    [["int", True], ["null", 0], ["bool", 1], ["float64", "FFFFFFFFFFFFFFFF"],
     ["bytes", "AB=="], ["bytes", "_w=="], ["model", "builtins.dict", ["null"]],
     ["dict", [[["bool", True], ["int", 1]], [["int", 1], ["int", 2]]]],
     ["set", [["int", 2], ["int", 1]]],
     ["frozenset", [["float64", "0000000000000000"], ["float64", "8000000000000000"]]],
     ["set", [["float64", "7ff8000000000000"], ["float64", "7ff8000000000000"]]],
     ["dict", [[["list", []], ["null"]]]], ["str"], ["unknown", []]],
)
def test_rejects_invalid_nodes(node):
    with pytest.raises((TypeError, ValueError, KeyError)):
        _decode_value(node)


def test_alias_cycle_depth_and_unregistered_model():
    class Unregistered(BaseModel):
        x: int

    values = ["a"]
    detached = _decode_value(_encode_value([values, values]))
    assert detached == [["a"], ["a"]] and detached[0] is not detached[1]
    values.append(values)
    with pytest.raises(ValueError):
        _encode_value(values)
    nested = []
    for _ in range(130):
        nested = [nested]
    with pytest.raises(ValueError):
        _encode_value(nested)
    with pytest.raises(ValueError):
        _encode_value(Unregistered(x=1))


def test_registered_models_preserve_exact_state():
    call = ToolCalls.ToolCall(name="find", args={"tuple": (b"\xff",)}, id=None)
    explicit = ToolCalls.ToolCall(name="find", args={}, continuation=[])
    results = ToolCallResults.from_tool_calls_and_values([call], [{"value": 3}], [True])
    value = [
        dspy.Reasoning(content="thought"), call, explicit, ToolCalls(tool_calls=[call], tool_call_results=results),
        results, results.tool_call_results[0], dspy.History(messages=[{"ordinary": {"tuple": (1, 2)}}]),
        TokenLogprob("x", -0.0, (120,), 0, (TopLogprob("y", -1.0),)),
    ]
    decoded = _decode_value(_encode_value(value))
    assert _typed_key(decoded) == _typed_key(value)
    assert "continuation" not in decoded[1].model_fields_set and "continuation" in decoded[2].model_fields_set
    with pytest.raises(ValueError):
        _encode_value(dspy.History(messages=[{"__dspy_native_record__": {"type": "dspy-native-record", "version": 99}}]))


def test_assistant_wire_parts_and_opaque_state():
    state = ContinuationState("gemini", "thought_signature", {"value": "AAEC/w=="})
    message = Message(
        "assistant",
        [
            ThinkingPart("", continuation=(state,)), TextPart("text"), DataPart({"answer": 1}),
            ToolCallPart("id", "find", {"q": "x"}, continuation=(state,)), RefusalPart("no"),
            CitationPart(url="https://example.test"), ImagePart("image/png", data="AAEC/w=="),
            AudioPart("audio/wav", data="AAEC/w=="), VideoPart("video/mp4", data="AAEC/w=="),
            DocumentPart("application/pdf", data="AAEC/w=="), BinaryPart("application/octet-stream", data="AAEC/w=="),
        ],
        continuation=(state,),
    )
    clone = _decode_message(_encode_message(message))
    assert _typed_key(clone, message=True) == _typed_key(message, message=True)
    assert clone.parts[6].bytes == b"\x00\x01\x02\xff"
    clone.parts[0].continuation[0].data["value"] = "changed"
    assert message.parts[0].continuation[0].data["value"] == "AAEC/w=="
    with pytest.raises(TypeError):
        ContinuationState("gemini", "thought_signature", {"value": b"\xff"})
    with pytest.raises(TypeError):
        ToolCallPart(None, "find", {})
    with pytest.raises(TypeError):
        Message.assistant([ToolResultPart("id", [TextPart("result")])])


@pytest.mark.parametrize(
    "value",
    [{"role": "user", "parts": [{"type": "text", "text": "x"}]},
     {"role": "assistant", "parts": ["x"]},
     {"role": "assistant", "parts": [{"type": "text", "text": "x", "extra": True}]},
     {"role": "assistant", "parts": [{"type": "text"}]},
     {"role": "assistant", "parts": [{"type": "bogus"}]},
     {"role": "assistant", "parts": [{"type": "text", "text": "x", "continuation": [{"provider": "p", "kind": "k"}]}]}],
)
def test_message_rejects_noncanonical_serde_input(value):
    with pytest.raises((TypeError, ValueError)):
        _decode_message(_encode_value(value))


@pytest.mark.parametrize(
    "origin",
    [OriginMetadata(), OriginMetadata("gemini", "reported", "gemini-api/v1beta", "routed"),
     OriginMetadata("gemini", None, None, "routed"), OriginMetadata("openai", "reported")],
)
def test_envelope_integrity_namespace_and_origin(origin):
    record = NativeRecord(Message.assistant("exact"), {"question": b"\xff"}, {"answer": 3}, origin)
    envelope = _encode_record(record)
    assert envelope["version"] == 1 and len(envelope["integrity"]) == 64
    assert set(envelope) == {"type", "version", "message", "input_snapshot", "parsed_snapshot", "origin", "integrity"}
    restored = _decode_record(envelope)
    assert restored._integrity == record._integrity and restored.origin == origin
    assert _encode_record(restored) == envelope
    assert _decode_record({**envelope, "version": True}) is None
    assert _decode_record({**envelope, "version": 2}) is None
    assert _decode_record({**envelope, "integrity": "0" * 64}) is None
    assert _decode_record({**envelope, "message": _encode_message(Message.assistant("edited"))}) is None


def test_invalid_origin_with_matching_digest():
    from hashlib import sha256

    from dspy.primitives._native_record_codec import _canonical

    envelope = _encode_record(NativeRecord(Message.assistant("x"), {}, {}, OriginMetadata()))
    body = {key: value for key, value in envelope.items() if key != "integrity"}
    body["origin"] = {"provider": "gemini", "reported_model": None, "route": "alternate", "resolved_model": "test"}
    assert _decode_record({**body, "integrity": sha256(_canonical(body)).hexdigest()}) is None
