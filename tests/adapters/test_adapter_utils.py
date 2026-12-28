# ruff: noqa: UP007

from typing import Literal, Optional, Union

import pytest
from pydantic import BaseModel

from dspy.adapters.utils import get_annotation_name, parse_value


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


def test_parse_value_enum_non_string_values():
    import enum

    class Color(enum.Enum):
        RED = 1
        GREEN = 2

    class Size(enum.Enum):
        SMALL = enum.auto()
        LARGE = enum.auto()

    # Chat adapters deliver text: int/auto values arrive stringified.
    assert parse_value("1", Color) is Color.RED
    assert parse_value("2", Color) is Color.GREEN
    assert parse_value(1, Color) is Color.RED
    assert parse_value("RED", Color) is Color.RED
    assert parse_value("SMALL", Size) is Size.SMALL
    with pytest.raises(ValueError, match="not a valid name or value"):
        parse_value("3", Color)


def test_parse_value_optional_enum():
    import enum

    class Color(enum.Enum):
        RED = 1
        GREEN = 2

    assert parse_value("RED", Color | None) is Color.RED
    assert parse_value("1", Color | None) is Color.RED
    assert parse_value(2, Color | None) is Color.GREEN
    assert parse_value("null", Color | None) is None
    assert parse_value(None, Color | None) is None
    with pytest.raises(ValueError, match="not a valid name or value"):
        parse_value("BLUE", Color | None)


def test_parse_value_enum_rejects_number_for_string_enum():
    import enum

    class Number(enum.Enum):
        ONE = "1"

    with pytest.raises(ValueError, match="not a valid name or value"):
        parse_value(1, Number)


def test_parse_value_optional_enum_quoted():
    import enum

    class Color(str, enum.Enum):
        RED = "red"

    assert parse_value('"red"', Color | None) is Color.RED


def test_parse_value_optional_enum_quoted_value_not_double_decoded():
    import enum

    class Style(str, enum.Enum):
        QUOTED = '"red"'
        PLAIN = "red"

    # The raw text is itself a member value, so it must not be JSON-decoded
    # into PLAIN's value before matching.
    assert parse_value('"red"', Style | None) is Style.QUOTED
    assert parse_value("red", Style | None) is Style.PLAIN
