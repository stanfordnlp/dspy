from dspy.primitives.prediction import Prediction


def test_records_with_different_keys_stay_separate():
    prediction = Prediction.from_completions([{"answer": "blue"}, {"reasoning": "second answer"}])

    assert len(prediction.completions) == 2
    assert prediction.completions[0].toDict() == {"answer": "blue", "reasoning": None}
    assert prediction.completions[1].toDict() == {"answer": None, "reasoning": "second answer"}


def test_key_present_on_only_some_records():
    prediction = Prediction.from_completions([{"answer": "a", "logprobs": [1]}, {"answer": "b"}])

    assert prediction.completions.answer == ["a", "b"]
    assert prediction.completions.logprobs == [[1], None]
