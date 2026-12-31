"""Static contracts for Example field selection and copying, checked by ty."""

from typing_extensions import assert_type

from dspy.primitives.example import Example
from dspy.primitives.prediction import Prediction


def check_example(example: Example, prediction: Prediction) -> None:
    assert_type(example.keys(include_dspy=True), list[str])
    assert_type(example.with_inputs("question").inputs(), Example)
    assert_type(example.copy(answer=42).without("answer"), Example)

    tagged = prediction.with_inputs("question")
    assert_type(tagged, Prediction)
    assert_type(tagged.inputs(), Prediction)
    assert_type(tagged.labels(), Prediction)
    assert_type(tagged.copy(score=0.5), Prediction)
    assert_type(tagged.without("score"), Prediction)

    example.with_inputs(1)  # ty: ignore[invalid-argument-type]
    example.without(["answer"])  # ty: ignore[invalid-argument-type]
