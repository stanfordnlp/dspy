import pytest

import dspy
from dspy.datasets.dataloader import DataLoader

pytestmark = pytest.mark.extra


def _examples(n: int) -> list[dspy.Example]:
    return [dspy.Example(x=i) for i in range(n)]


@pytest.mark.parametrize("size", [-1, 100, True, -0.5, 1.5])
@pytest.mark.parametrize("argument", ["train_size", "test_size"])
def test_train_test_split_rejects_invalid_sizes(argument: str, size: int | float) -> None:
    kwargs = {"train_size": 5, argument: size}
    with pytest.raises(ValueError, match=f"Invalid `{argument}`"):
        DataLoader().train_test_split(_examples(10), **kwargs)


def test_train_test_split_accepts_boundary_integer_sizes() -> None:
    examples = _examples(10)
    for train_size, test_size in [(0, None), (10, None), (0, 10), (5, 5)]:
        split = DataLoader().train_test_split(examples, train_size=train_size, test_size=test_size)
        assert len(split["train"]) + len(split["test"]) == 10


def test_train_test_split_rejects_invalid_size_types() -> None:
    with pytest.raises(ValueError, match="Invalid `train_size`"):
        DataLoader().train_test_split(_examples(10), train_size="5")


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
