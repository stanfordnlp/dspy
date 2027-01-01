import sys
from types import SimpleNamespace

import pytest

from dspy.datasets.dataloader import DataLoader

pytestmark = pytest.mark.extra


def test_from_huggingface_propagates_split_iteration_errors(monkeypatch):
    class BrokenSplit:
        def __iter__(self):
            raise AttributeError("decoder failed")

    datasets = SimpleNamespace(load_dataset=lambda name: {"train": BrokenSplit()})
    monkeypatch.setitem(sys.modules, "datasets", datasets)

    with pytest.raises(AttributeError, match="decoder failed"):
        DataLoader().from_huggingface("local", fields=("q",))


def test_from_pandas_preserves_integer_values_with_float_columns():
    import pandas as pd

    identifiers = [2**53 + 1, 2**63 - 1]
    df = pd.DataFrame({"id": identifiers, "score": [0.5, 1.5]}, index=[7, 7])

    examples = DataLoader().from_pandas(df, input_keys=("id",))

    assert [int(example.id) for example in examples] == identifiers
    assert all(isinstance(example.id, int) for example in examples)
    assert [example.inputs().toDict() for example in examples] == [{"id": identifier} for identifier in identifiers]
    assert [example.labels().toDict() for example in examples] == [{"score": 0.5}, {"score": 1.5}]


def test_from_pandas_preserves_selected_fields_and_column_names():
    import pandas as pd

    df = pd.DataFrame({"sample id": [2**53 + 1], "_score": [0.5], "unused": [1.5]})

    examples = DataLoader().from_pandas(df, fields=["_score", "sample id"])

    assert list(examples[0].keys()) == ["_score", "sample id"]
    assert int(examples[0]["sample id"]) == 2**53 + 1
    assert isinstance(examples[0]["sample id"], int)
    assert examples[0]["_score"] == 0.5


@pytest.mark.parametrize("fields", [None, []])
def test_from_pandas_preserves_rows_without_columns(fields):
    import pandas as pd

    df = pd.DataFrame(index=[3, 5])

    examples = DataLoader().from_pandas(df, fields=fields)

    assert [example.toDict() for example in examples] == [{}, {}]


def test_from_pandas_empty_fields_preserves_row_count():
    import pandas as pd

    df = pd.DataFrame({"id": [1, 2]})

    examples = DataLoader().from_pandas(df, fields=[])

    assert [example.toDict() for example in examples] == [{}, {}]


def test_from_pandas_empty_dataframe():
    import pandas as pd

    assert DataLoader().from_pandas(pd.DataFrame(columns=["id", "score"])) == []


@pytest.mark.parametrize("fields", [None, ["id"], ["score", "id"]])
def test_from_pandas_preserves_duplicate_column_labels(fields):
    import pandas as pd

    df = pd.DataFrame({"first": [2**53 + 1], "second": [2**53 + 3], "score": [0.5]}, index=[7])
    df.columns = ["id", "id", "score"]

    examples = DataLoader().from_pandas(df, fields=fields)

    assert len(examples) == 1
    pd.testing.assert_series_equal(
        examples[0].id, pd.Series([2**53 + 1, 2**53 + 3], index=["id", "id"], name=7, dtype=object)
    )
    assert list(examples[0].keys()) == list(dict.fromkeys(df.columns if fields is None else fields))


def test_from_pandas_default_input_keys_empty():
    """When input_keys is not provided (default empty), inputs() returns empty
    and labels() returns all fields without raising."""
    import pandas as pd

    df = pd.DataFrame({"question": ["What is 2+2?"], "answer": ["4"], "context": ["math"]})

    # Default input_keys=() - no input_keys provided
    examples = DataLoader().from_pandas(df)

    assert len(examples) == 1
    ex = examples[0]

    # Verify internal state
    assert ex._input_keys == set()

    # inputs() should return empty dict
    assert ex.inputs().toDict() == {}

    # labels() should return all fields
    assert ex.labels().toDict() == {"question": "What is 2+2?", "answer": "4", "context": "math"}


def test_from_pandas_explicit_empty_input_keys():
    """When input_keys is explicitly set to empty tuple, same behavior as default."""
    import pandas as pd

    df = pd.DataFrame({"question": ["What is 2+2?"], "answer": ["4"]})

    # Explicit empty input_keys
    examples = DataLoader().from_pandas(df, input_keys=())

    assert len(examples) == 1
    ex = examples[0]

    # Verify internal state
    assert ex._input_keys == set()

    # inputs() should return empty dict
    assert ex.inputs().toDict() == {}

    # labels() should return all fields
    assert ex.labels().toDict() == {"question": "What is 2+2?", "answer": "4"}


def test_from_pandas_selects_single_column_index_and_empty_index():
    """Regression test for pandas Index truthiness ambiguity (GH#11121).

    A pandas Index passed as input_keys must not raise ValueError on bool().
    An empty Index behaves like the default empty input_keys tuple.
    """
    import pandas as pd

    df = pd.DataFrame(
        {"question": ["What is 2+2?"], "answer": ["4"], "context": ["math"]}
    )

    # A pandas Index selection (one column) must load without raising.
    examples = DataLoader().from_pandas(df, input_keys=df.columns[:1])
    assert len(examples) == 1
    assert examples[0].inputs().toDict() == {"question": "What is 2+2?"}
    assert examples[0].labels().toDict() == {"answer": "4", "context": "math"}

    # An empty Index selection behaves like the default empty input_keys tuple.
    examples = DataLoader().from_pandas(df, input_keys=df.columns[:0])
    assert len(examples) == 1
    assert examples[0].inputs().toDict() == {}
    assert examples[0].labels().toDict() == {
        "question": "What is 2+2?",
        "answer": "4",
        "context": "math",
    }
