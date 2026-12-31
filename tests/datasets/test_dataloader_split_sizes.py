import random

import pytest

from dspy import Example
from dspy.datasets.dataloader import DataLoader


@pytest.fixture(autouse=True)
def preserve_random_state():
    state = random.getstate()
    yield
    random.setstate(state)


@pytest.mark.parametrize(
    "sizes, parameter",
    [
        ({"train_size": -1}, "train_size"),
        ({"train_size": -5}, "train_size"),
        ({"train_size": 6}, "train_size"),
        ({"train_size": 2, "test_size": -1}, "test_size"),
        ({"train_size": 2, "test_size": -5}, "test_size"),
        ({"train_size": 2, "test_size": 4}, "test_size"),
    ],
)
def test_train_test_split_rejects_invalid_integer_sizes(sizes, parameter):
    dataset = [Example(value=i) for i in range(5)]

    with pytest.raises(ValueError, match=parameter):
        DataLoader().train_test_split(dataset, **sizes)


@pytest.mark.parametrize(
    "sizes, expected_lengths",
    [
        ({"train_size": 0}, (0, 5)),
        ({"train_size": 5}, (5, 0)),
        ({"train_size": 2, "test_size": 0}, (2, 0)),
        ({"train_size": 2, "test_size": 3}, (2, 3)),
        ({"train_size": 0.6, "test_size": 0.4}, (3, 2)),
        ({"train_size": 2}, (2, 3)),
    ],
)
def test_train_test_split_preserves_valid_sizes(sizes, expected_lengths):
    dataset = [Example(value=i) for i in range(5)]

    split = DataLoader().train_test_split(dataset, **sizes)

    assert (len(split["train"]), len(split["test"])) == expected_lengths
    assert {example.value for example in split["train"]}.isdisjoint(example.value for example in split["test"])
    assert [example.value for example in dataset] == list(range(5))
