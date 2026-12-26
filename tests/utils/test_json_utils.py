import dataclasses
import json

from dspy.utils.json_utils import dumps


def _reject_constant(value: str) -> None:
    raise AssertionError(f"non-finite constant in output: {value}")


def test_non_finite_floats_serialize_as_null():
    assert dumps(
        {"score": float("nan"), "limit": float("inf"), "floor": float("-inf")}
    ) == ('{"score":null,"limit":null,"floor":null}')


def test_non_finite_floats_inside_containers_serialize_as_null():
    assert dumps({"values": [1.5, float("nan")]}) == '{"values":[1.5,null]}'
    assert dumps([float("inf"), 2.0]) == "[null,2.0]"


def test_non_finite_floats_inside_dataclasses_serialize_as_null():
    @dataclasses.dataclass
    class Score:
        value: float

    assert dumps(Score(value=float("nan"))) == '{"value":null}'


def test_sorted_output_keeps_non_finite_floats_null():
    assert dumps({"b": float("nan"), "a": 1.0}, sort_keys=True) == '{"a":1.0,"b":null}'


def test_output_is_strict_json():
    payload = dumps({"score": float("nan"), "limit": float("inf")})

    assert json.loads(payload, parse_constant=_reject_constant) == {
        "score": None,
        "limit": None,
    }
    assert "NaN" not in payload
    assert "Infinity" not in payload


def test_finite_values_are_unchanged():
    assert dumps({"score": 1.5, "name": "café", "ok": True, "none": None}) == (
        '{"score":1.5,"name":"café","ok":true,"none":null}'
    )
