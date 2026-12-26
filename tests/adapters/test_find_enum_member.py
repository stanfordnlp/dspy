import enum
import pytest

from dspy.adapters.utils import find_enum_member


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


def test_find_enum_member_rejects_unhashable_identifier_with_value_error():
    assert find_enum_member(Color, "red") is Color.RED
    assert find_enum_member(Color, "BLUE") is Color.BLUE
    with pytest.raises(ValueError, match="not a valid name or value"):
        find_enum_member(Color, ["red"])
    with pytest.raises(ValueError, match="not a valid name or value"):
        find_enum_member(Color, {"value": "red"})
