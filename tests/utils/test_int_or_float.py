import pytest

from dspy.dsp.utils.utils import int_or_float


def test_int_or_float_parses_integers_and_decimals():
    assert int_or_float("42") == 42
    assert isinstance(int_or_float("42"), int)
    assert int_or_float("3.14") == 3.14


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1e5", 100000.0),
        ("1E3", 1000.0),
        ("2.5E-2", 0.025),
        ("1e-3", 0.001),
    ],
)
def test_int_or_float_parses_scientific_notation(value, expected):
    assert int_or_float(value) == expected
