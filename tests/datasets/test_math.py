import pytest

from dspy.datasets.math import extract_answer


@pytest.mark.parametrize(
    ("solution", "expected"),
    [
        (r"Four days after Monday is $\boxed{\text{Friday}}$.", "Friday"),
        (r"The day is $\boxed{\text{Tuesday}}$.", "Tuesday"),
        (r"The day is $\boxed{ \text{ Sunday } }$.", "Sunday"),
        (r"The answer is $\boxed{(\text{E})}$.", "(E)"),
        (r"The answer is $\boxed{\text{(C)}}$.", "(C)"),
        (r"The mass is $\boxed{7\text{ kg}}$.", "7"),
        (r"The answer is $\boxed{\frac{1}{2}}$.", r"\frac{1}{2}"),
    ],
)
def test_extract_answer(solution, expected):
    assert extract_answer(solution) == expected


def test_extract_answer_without_boxed():
    assert extract_answer("No boxed answer here.") is None
