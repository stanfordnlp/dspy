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


def test_metrics_handle_empty_answers_list():
    from dspy.evaluate.metrics import EM, F1, HotPotF1

    assert EM("answer", []) is False
    assert F1("answer", []) == 0.0
    assert HotPotF1("answer", []) == 0.0
    example = dspy.Example(question="q", answer=[]).with_inputs("question")
    pred = Predict("question -> answer")
    pred.answer = "answer"
    assert answer_exact_match(example, pred) is False
