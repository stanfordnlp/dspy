"""Static contracts for evaluation metrics, checked by ty.

Unused-ignore errors catch invalid calls that stop producing diagnostics.
"""

from typing import NamedTuple

from typing_extensions import assert_type

from dspy import Example, Prediction
from dspy.evaluate import metrics


def check_scores() -> None:
    answers = ["Paris", "City of Light"]
    assert_type(metrics.normalize_text("Paris"), str)
    assert_type(metrics.EM("Paris", answers), bool)
    assert_type(metrics.F1("Paris", answers), float)
    assert_type(metrics.HotPotF1("Paris", answers), float)
    assert_type(metrics.em_score("Paris", "Paris"), bool)
    assert_type(metrics.f1_score("Paris", "Paris"), float)
    assert_type(metrics.hotpot_f1_score("Paris", "Paris"), float)
    assert_type(metrics.precision_score("Paris", "Paris"), float)

    metrics.EM("Paris", "Paris")  # ty: ignore[invalid-argument-type]
    metrics.F1("Paris", [1])  # ty: ignore[invalid-argument-type]
    metrics.normalize_text(None)  # ty: ignore[invalid-argument-type]


class _TextAnswer(NamedTuple):
    answer: str


class _References(NamedTuple):
    answer: list[str]


class _Passages(NamedTuple):
    context: list[str]


def check_answer_matching() -> None:
    single = Example(answer="Paris")
    multiple = Example(answer=["Paris", "City of Light"])
    pred = Prediction(answer="Paris", context=["Paris is in France."])
    assert_type(metrics.answer_exact_match(single, pred), bool)
    assert_type(metrics.answer_exact_match(multiple, pred, None, frac=0.5), bool)
    assert_type(metrics.answer_passage_match(single, pred), bool)
    assert_type(metrics.answer_passage_match(multiple, pred, trace=[]), bool)

    # Check the field types independently of DSPy's dynamic attributes.
    answer = _TextAnswer("Paris")
    references = _References(["Paris", "City of Light"])
    passages = _Passages(["Paris is in France."])
    assert_type(metrics.answer_exact_match(references, answer), bool)
    assert_type(metrics.answer_passage_match(answer, passages), bool)

    metrics.answer_exact_match(answer, references)  # ty: ignore[invalid-argument-type]
    metrics.answer_passage_match(references, answer)  # ty: ignore[invalid-argument-type]
    metrics.answer_exact_match(single, pred, frac="half")  # ty: ignore[invalid-argument-type]
