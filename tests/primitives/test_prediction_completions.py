import pytest

import dspy


def test_from_completions_keeps_records_with_different_keys_apart():
    pred = dspy.Prediction.from_completions([{"answer": "blue"}, {"reasoning": "second answer"}])

    assert len(pred.completions) == 2
    assert pred.completions[0].toDict() == {"answer": "blue", "reasoning": None}
    assert pred.completions[1].toDict() == {"answer": None, "reasoning": "second answer"}


def test_from_completions_first_record_populates_the_store():
    pred = dspy.Prediction.from_completions([{"answer": "blue"}, {"reasoning": "second answer"}])

    assert pred.answer == "blue"
    assert pred.reasoning is None


def test_from_completions_with_matching_keys_is_unchanged():
    pred = dspy.Prediction.from_completions([{"answer": "blue"}, {"answer": "red"}])

    assert len(pred.completions) == 2
    assert [c.answer for c in pred.completions] == ["blue", "red"]
    assert pred.answer == "blue"


def test_completions_rejects_non_dict_records():
    with pytest.raises(TypeError, match="Each completion must be a dict-like object"):
        dspy.Prediction.from_completions([{"answer": "blue"}, "red"])
