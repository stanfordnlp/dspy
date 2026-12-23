import pytest

from dspy.dsp.utils.utils import int_or_float


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("42", 42),
        ("-7", -7),
        ("3.14", 3.14),
        ("1e5", 100000.0),
        ("2.5E-2", 0.025),
    ],
)
def test_int_or_float(raw, expected):
    res = int_or_float(raw)
    assert type(res) is type(expected)
    assert res == expected


def test_int_or_float_invalid_raises():
    with pytest.raises(ValueError):
        int_or_float("not_a_number")
