import pytest

import dspy


def test_labeled_few_shot_rejects_negative_k():
    with pytest.raises(ValueError, match="k must be non-negative"):
        dspy.LabeledFewShot(k=-1)


@pytest.mark.parametrize("sample", [True, False])
@pytest.mark.parametrize(("k", "expected_count"), [(0, 0), (1, 1), (3, 2)])
def test_labeled_few_shot_demo_count(k, expected_count, sample):
    trainset = [
        dspy.Example(title="App crashes", label="bug").with_inputs("title"),
        dspy.Example(title="How do I install it?", label="question").with_inputs("title"),
    ]
    compiled = dspy.LabeledFewShot(k=k).compile(dspy.Predict("title -> label"), trainset=trainset, sample=sample)

    assert len(compiled.demos) == expected_count
