# FILEPATH: /Users/ahle/repos/dspy/tests/evaluate/test_metrics.py

import dspy
from dspy.evaluate.metrics import answer_exact_match
from dspy.predict import Predict


def test_answer_exact_match_string():
    example = dspy.Example(
        question="What is 1+1?",
        answer="2",
    ).with_inputs("question")
    pred = Predict("question -> answer")
    pred.answer = "2"
    assert answer_exact_match(example, pred)


def test_answer_exact_match_list():
    example = dspy.Example(
        question="What is 1+1?",
        answer=["2", "two"],
    ).with_inputs("question")
    pred = Predict("question -> answer")
    pred.answer = "2"
    assert answer_exact_match(example, pred)


def test_answer_exact_match_no_match():
    example = dspy.Example(
        question="What is 1+1?",
        answer="2",
    ).with_inputs("question")
    pred = Predict("question -> answer")
    pred.answer = "3"
    assert not answer_exact_match(example, pred)


def test_metrics_score_an_empty_answer_list_as_no_match():
    from dspy.evaluate.metrics import EM, F1, HotPotF1

    assert EM("2", []) is False
    assert F1("2", []) == 0.0
    assert HotPotF1("2", []) == 0.0


def test_answer_exact_match_with_no_gold_answers_is_not_a_match():
    example = dspy.Example(question="What is 1+1?", answer=[]).with_inputs("question")
    pred = dspy.Prediction(answer="2")
    assert not answer_exact_match(example, pred)
    assert not answer_exact_match(example, pred, frac=0.5)
