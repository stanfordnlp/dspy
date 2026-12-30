# FILEPATH: /Users/ahle/repos/dspy/tests/evaluate/test_metrics.py

import unicodedata

import pytest

import dspy
from dspy.evaluate.metrics import EM, F1, HotPotF1, answer_exact_match, normalize_text, precision_score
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


def test_article_boundaries_do_not_merge_distinct_accented_answers():
    gold, guess = "Andréa Martin", "André Martin"
    assert not EM(guess, [gold])
    assert F1(guess, [gold]) == 0.5
    assert HotPotF1(guess, [gold]) == 0.5
    assert precision_score(guess, gold) == 0.5

    example = dspy.Example(answer=gold)
    pred = dspy.Prediction(answer=guess)
    assert not answer_exact_match(example, pred)
    assert not answer_exact_match(example, pred, frac=0.75)
    assert answer_exact_match(example, pred, frac=0.5)
    assert EM(guess, [gold, guess])
    assert not EM("Thé", ["Á"])


@pytest.mark.parametrize(
    "word", ["Andréa", "Léa", "Océan", "Thé", "año", "África", "À", "thèse", "A\u0327\u0301", "the\u0308"]
)
def test_article_removal_preserves_combining_sequences(word):
    decomposed = unicodedata.normalize("NFD", word)
    assert normalize_text(word) == decomposed.lower()
    assert normalize_text(decomposed) == decomposed.lower()


def test_article_removal_still_strips_standalone_articles_around_accented_words():
    assert EM("The café!", ["cafe\u0301"])
    assert EM("An apple and a pear", ["apple and pear"])
    assert EM("The قِطّ", ["قِطّ"])
