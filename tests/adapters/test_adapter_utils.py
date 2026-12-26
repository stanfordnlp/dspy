# ruff: noqa: UP007

import enum
from typing import Literal, Optional, Union

import pytest
from pydantic import BaseModel

from dspy import OutputField, Signature
from dspy.adapters import ChatAdapter, JSONAdapter, XMLAdapter
from dspy.adapters.utils import find_enum_member, get_annotation_name, parse_value


class Profile(BaseModel):
    name: str
    age: int


def test_parse_value_str_annotation():
    # Test basic string conversion
    assert parse_value(123, str) == "123"
    assert parse_value(True, str) == "True"
    assert parse_value("hello", str) == "hello"
    assert parse_value(None, str) == "None"
    assert parse_value([1, 2, 3], str) == "[1, 2, 3]"


def test_parse_value_pydantic_types():
    # Test with pydantic BaseModel - JSON string input
    json_str = '{"name": "John", "age": 30}'
    result = parse_value(json_str, Profile)
    assert isinstance(result, Profile)
    assert result.name == "John"
    assert result.age == 30

    # Test with pydantic BaseModel - dict input
    dict_input = {"name": "Jane", "age": 25}
    result = parse_value(dict_input, Profile)
    assert isinstance(result, Profile)
    assert result.name == "Jane"
    assert result.age == 25

    # Test with invalid pydantic data
    with pytest.raises(Exception):
        parse_value('{"name": "John"}', Profile)  # missing required age field


def test_parse_value_basic_types():
    # Test int
    assert parse_value("42", int) == 42
    assert parse_value(42, int) == 42

    # Test float
    assert parse_value("3.14", float) == 3.14
    assert parse_value(3.14, float) == 3.14

    # Test bool
    assert parse_value("true", bool) is True
    assert parse_value(True, bool) is True
    assert parse_value("false", bool) is False

    # Test list
    assert parse_value("[1, 2, 3]", list[int]) == [1, 2, 3]
    assert parse_value([1, 2, 3], list[int]) == [1, 2, 3]


def test_parse_value_literal():
    # Test Literal type
    assert parse_value("option1", Literal["option1", "option2"]) == "option1"
    assert parse_value("option2", Literal["option1", "option2"]) == "option2"

    # Test Literal with quotes and prefixes
    assert parse_value("'option1'", Literal["option1", "option2"]) == "option1"
    assert parse_value('"option1"', Literal["option1", "option2"]) == "option1"
    assert parse_value("Literal[option1]", Literal["option1", "option2"]) == "option1"
    assert parse_value("str[option1]", Literal["option1", "option2"]) == "option1"

    # Test invalid literal
    with pytest.raises(ValueError):
        parse_value("invalid", Literal["option1", "option2"])


def test_parse_value_literal_non_string_members():
    # Text adapters yield literal values as strings; coerce them to the member type.
    assert parse_value("2", Literal[1, 2, 3]) == 2
    assert parse_value('"2"', Literal[1, 2, 3]) == 2
    assert parse_value("True", Literal[True, False]) is True

    with pytest.raises(ValueError):
        parse_value("42", Literal[1, 2, 3])


def test_parse_value_literal_equal_values_with_different_types():
    # Native JSON values can compare equal to a member without having its type.
    assert type(parse_value(True, Literal[1])) is int
    assert type(parse_value(1.0, Literal[1])) is int
    assert parse_value(1, Literal[True]) is True


def test_parse_value_union():
    # Test Union with None (Optional)
    assert parse_value("test", Optional[str]) == "test"
    assert parse_value("test", str | None) == "test"
    assert parse_value("5", int | None) == 5
    assert parse_value(None, Optional[str]) is None
    assert parse_value("text with [placeholder]", Optional[str]) == "text with [placeholder]"
    assert parse_value("text with [placeholder]", str | None) == "text with [placeholder]"

    # Test Union fallback to str
    assert parse_value("fallback", Union[int, str, None]) == "fallback"
    assert parse_value(5, Union[int, str, None]) == 5
    assert parse_value("fallback", int | str | None) == "fallback"
    assert parse_value(5, int | str | None) == 5
    assert parse_value("text with [placeholder]", Union[int, str, None]) == "text with [placeholder]"


def test_parse_value_json_repair():
    # Test cases where json_repair is needed
    assert parse_value('{"key": "value"}', dict) == {"key": "value"}

    # Test ast.literal_eval fallback
    assert parse_value("{'key': 'value'}", dict) == {"key": "value"}

    # Test fallback to original value when parsing fails
    malformed = "not json or literal"
    with pytest.raises(Exception):
        parse_value(malformed, dict)


@pytest.mark.parametrize(
    "pep604_annotation,typing_annotation,expected",
    [
        (str | None, Optional[str], "Union[str, NoneType]"),  # noqa: UP045
        (int | str, Union[int, str], "Union[int, str]"),
        (int | str | None, Union[int, str, None], "Union[int, str, NoneType]"),
        (list[str] | None, Optional[list[str]], "Union[list[str], NoneType]"),  # noqa: UP045
        (dict[str, int | None], dict[str, Optional[int]], "dict[str, Union[int, NoneType]]"),  # noqa: UP045
    ],
)
def test_get_annotation_name_pep604_union_matches_typing_union(pep604_annotation, typing_annotation, expected):
    assert get_annotation_name(typing_annotation) == expected
    assert get_annotation_name(pep604_annotation) == expected


def test_find_enum_member_numeric_and_bool_strings():
    class Priority(enum.Enum):
        ZERO = 0
        LOW = 1
        HIGH = 2
        NEG = -1

    class IntPri(enum.IntEnum):
        ONE = 1
        TWO = 2

    class AutoEnum(enum.Enum):
        ALPHA = enum.auto()
        BETA = enum.auto()

    class FloatEnum(enum.Enum):
        HALF = 0.5
        FULL = 1.0

    class BoolEnum(enum.Enum):
        YES = True
        NO = False

    class MixedEnum(enum.Enum):
        INT_ONE = 1
        STR_ONE = "1"

    assert find_enum_member(Priority, 1) is Priority.LOW
    assert find_enum_member(Priority, "1") is Priority.LOW
    assert find_enum_member(Priority, " 0 ") is Priority.ZERO
    assert find_enum_member(Priority, "-1") is Priority.NEG
    assert find_enum_member(Priority, "HIGH") is Priority.HIGH

    assert parse_value("1", IntPri) is IntPri.ONE
    assert parse_value("2", AutoEnum) is AutoEnum.BETA
    assert parse_value("ALPHA", AutoEnum) is AutoEnum.ALPHA
    assert parse_value("0.5", FloatEnum) is FloatEnum.HALF
    assert parse_value("True", BoolEnum) is BoolEnum.YES
    assert parse_value("False", BoolEnum) is BoolEnum.NO

    # Preserve exact match precedence when both int and str forms exist
    assert find_enum_member(MixedEnum, 1) is MixedEnum.INT_ONE
    assert find_enum_member(MixedEnum, "1") is MixedEnum.STR_ONE

    # Keep bool and int distinct (since bool is a subclass of int in Python)
    for bad_int in (True, False, "True", "False", "3"):
        with pytest.raises(ValueError):
            find_enum_member(Priority, bad_int)

    for bad_bool in (1, 0, "1", "0"):
        with pytest.raises(ValueError):
            find_enum_member(BoolEnum, bad_bool)


def test_adapters_parse_int_valued_enum():
    class Pri(enum.Enum):
        LOW = 1
        HIGH = 2

    class Sig(Signature):
        answer: Pri = OutputField()

    assert ChatAdapter().parse(Sig, "[[ ## answer ## ]]\n1\n\n[[ ## completed ## ]]") == {"answer": Pri.LOW}
    assert XMLAdapter().parse(Sig, "<answer>2</answer>") == {"answer": Pri.HIGH}
    assert JSONAdapter().parse(Sig, '{"answer": 1}') == {"answer": Pri.LOW}
