from types import SimpleNamespace

import pytest

from dspy.datasets.gsm8k import gsm8k_metric, parse_integer_answer


@pytest.mark.parametrize(
    ("raw_answer", "expected"),
    [
        ("5", 5),
        ("-5", -5),
        ("+5", 5),
        ("0", 0),
        ("-0", 0),
        ("The answer is -5.", -5),
        ("The answer is 5.", 5),
        ("-1,200", -1200),
        ("-$5", -5),
        ("$-5", -5),
        ("-$1,200.50", -1200),
        ("$-1,200.50", -1200),
        ("(-5)", -5),
        ("(-$5)", -5),
        ("-5.5", -5),
        ("-0.5", 0),
        ("-.5", 0),
        (".5", 0),
        ("-5%", -5),
        ("-5kg", -5),
        ("x=-5", -5),
        ("#### -5", -5),
        ("####-5", -5),
        ("\u22125", -5),
    ],
)
def test_parse_integer_answer_signed_and_formatted(raw_answer, expected):
    assert parse_integer_answer(raw_answer) == expected


@pytest.mark.parametrize(
    ("raw_answer", "expected"),
    [
        ("5-", 5),
        ("--5", 5),
        ("--$5", 5),
        ("step-5", 5),
        ("step-$5", 5),
        ("10 - 5", 5),
        ("10 - 5 = -5", -5),
        ("no numbers", 0),
        ("", 0),
    ],
)
def test_parse_integer_answer_hyphen_and_empty_guards(raw_answer, expected):
    assert parse_integer_answer(raw_answer) == expected


def test_parse_integer_answer_multiline():
    multiline = "first 10\nsecond -5"
    assert parse_integer_answer(multiline, only_first_line=True) == 10
    assert parse_integer_answer(multiline, only_first_line=False) == -5


@pytest.mark.parametrize(
    ("gold_answer", "pred_answer", "expected"),
    [
        ("5", "5", True),
        ("5", "-5", False),
        ("5", "6", False),
        ("-5", "-5", True),
        ("-5", "5", False),
        ("-5", "-$5", True),
        ("0", "-0", True),
    ],
)
def test_gsm8k_metric_respects_sign(gold_answer, pred_answer, expected):
    gold = SimpleNamespace(answer=gold_answer)
    pred = SimpleNamespace(answer=pred_answer)
    assert gsm8k_metric(gold, pred) is expected
