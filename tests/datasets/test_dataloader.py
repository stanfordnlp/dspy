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


def test_from_huggingface_reads_selected_fields_with_nested_and_missing_values(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        '{"question": "q1", "answer": "a1", "meta": {"ids": [1, 2]}, "score": 0.5}\n'
        '{"question": "q2", "answer": null, "meta": null, "score": null}\n'
    )

    splits = DataLoader().from_huggingface(
        "json", data_files={"train": str(path)}, fields=("meta", "question", "answer"), input_keys=("question",)
    )

    assert list(splits) == ["train"]
    assert [example.toDict() for example in splits["train"]] == [
        {"meta": {"ids": [1, 2]}, "question": "q1", "answer": "a1"},
        {"meta": None, "question": "q2", "answer": None},
    ]
    assert [list(example.keys()) for example in splits["train"]] == [["meta", "question", "answer"]] * 2
    assert [example.inputs().toDict() for example in splits["train"]] == [{"question": "q1"}, {"question": "q2"}]
