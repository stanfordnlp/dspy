import random
from collections.abc import Mapping
from typing import TYPE_CHECKING

import dspy
from dspy.datasets.dataset import Dataset

if TYPE_CHECKING:
    import pandas as pd


def _to_examples(rows, fields, input_keys) -> list[dspy.Example]:
    examples = []
    for row in rows:
        keys = row.keys() if fields is None else fields
        examples.append(dspy.Example({key: row[key] for key in keys}).with_inputs(*input_keys))
    return examples


def _hf_rows(dataset, fields):
    """Rows of a Hugging Face dataset, decoding only `fields` a column at a time.

    Iterating a `datasets.Dataset` decodes every column of every row one row at a time, which dominates load time
    for large datasets. Anything other than an unformatted `Dataset` that has all `fields` (streaming datasets, lists,
    numpy-formatted datasets, missing fields) is iterated as before.
    """
    dataset_format = getattr(dataset, "format", None)
    if not isinstance(dataset_format, dict) or dataset_format.get("type") is not None:
        return dataset

    names = dataset.column_names if fields is None else list(dict.fromkeys(fields))
    if not names or not set(names) <= set(dataset.column_names):
        return dataset

    columns = dataset.select_columns(names)[:]
    return (dict(zip(names, values, strict=True)) for values in zip(*(columns[name] for name in names), strict=True))


def _from_file(file_format, file_path, fields, input_keys) -> list[dspy.Example]:
    from datasets import load_dataset

    dataset = load_dataset(file_format, data_files=file_path)["train"]
    fields = fields or list(dataset.features)
    return _to_examples(_hf_rows(dataset, fields), fields, input_keys)


class DataLoader(Dataset):
    def __init__(self):
        pass

    def from_huggingface(
        self,
        dataset_name: str,
        *args,
        input_keys: tuple[str] = (),
        fields: tuple[str] | None = None,
        **kwargs,
    ) -> Mapping[str, list[dspy.Example]] | list[dspy.Example]:
        if fields and not isinstance(fields, tuple):
            raise ValueError("Invalid fields provided. Please provide a tuple of fields.")

        if not isinstance(input_keys, tuple):
            raise ValueError("Invalid input keys provided. Please provide a tuple of input keys.")

        from datasets import load_dataset

        dataset = load_dataset(dataset_name, *args, **kwargs)

        if isinstance(dataset, list) and isinstance(kwargs["split"], list):
            dataset = {split_name: dataset[idx] for idx, split_name in enumerate(kwargs["split"])}

        fields = fields or None
        if isinstance(dataset, Mapping):
            return {name: _to_examples(_hf_rows(rows, fields), fields, input_keys) for name, rows in dataset.items()}
        return _to_examples(_hf_rows(dataset, fields), fields, input_keys)

    def from_csv(
        self,
        file_path: str,
        fields: list[str] | None = None,
        input_keys: tuple[str] = (),
    ) -> list[dspy.Example]:
        return _from_file("csv", file_path, fields, input_keys)

    def from_pandas(
        self,
        df: "pd.DataFrame",
        fields: list[str] | None = None,
        input_keys: tuple[str] = (),
    ) -> list[dspy.Example]:
        if fields is None:
            fields = list(df.columns)

        # Object dtype preserves individual values when iterrows combines numeric columns.
        df = df.astype(object)
        try:
            locations = [df.columns.get_loc(field) for field in fields]
        except Exception:
            locations = None
        if fields and locations is not None and all(isinstance(location, int) for location in locations):
            # Each field names exactly one column: read whole columns instead of building a Series per row.
            columns = [df.iloc[:, location].tolist() for location in locations]
            rows = (dict(zip(fields, values, strict=True)) for values in zip(*columns, strict=True))
        else:
            rows = (row for _, row in df.iterrows())
        return _to_examples(rows, fields, input_keys)

    def from_json(
        self,
        file_path: str,
        fields: list[str] | None = None,
        input_keys: tuple[str] = (),
    ) -> list[dspy.Example]:
        return _from_file("json", file_path, fields, input_keys)

    def from_parquet(
        self,
        file_path: str,
        fields: list[str] | None = None,
        input_keys: tuple[str] = (),
    ) -> list[dspy.Example]:
        return _from_file("parquet", file_path, fields, input_keys)

    def from_rm(self, num_samples: int, fields: list[str], input_keys: list[str]) -> list[dspy.Example]:
        try:
            rm = dspy.settings.rm
            try:
                rows = rm.get_objects(num_samples=num_samples, fields=fields)
                return _to_examples(rows, fields, input_keys)
            except AttributeError:
                raise ValueError(
                    "Retrieval module does not support `get_objects`. Please use a different retrieval module."
                )
        except AttributeError:
            raise ValueError("Retrieval module not found. Please set a retrieval module using `dspy.configure`.")

    def sample(
        self,
        dataset: list[dspy.Example],
        n: int,
        *args,
        **kwargs,
    ) -> list[dspy.Example]:
        if not isinstance(dataset, list):
            raise ValueError(
                f"Invalid dataset provided of type {type(dataset)}. Please provide a list of `dspy.Example`s."
            )

        return random.sample(dataset, n, *args, **kwargs)

    def train_test_split(
        self,
        dataset: list[dspy.Example],
        train_size: int | float = 0.75,
        test_size: int | float | None = None,
        random_state: int | None = None,
    ) -> Mapping[str, list[dspy.Example]]:
        if random_state is not None:
            random.seed(random_state)

        dataset_shuffled = dataset.copy()
        random.shuffle(dataset_shuffled)

        if train_size is not None and isinstance(train_size, float) and (0 < train_size < 1):
            train_end = int(len(dataset_shuffled) * train_size)
        elif train_size is not None and isinstance(train_size, int):
            train_end = train_size
        else:
            raise ValueError(
                "Invalid `train_size`. Please provide a float between 0 and 1 to represent the proportion of the "
                "dataset to include in the train split or an int to represent the absolute number of samples to "
                f"include in the train split. Received `train_size`: {train_size}."
            )

        if test_size is not None:
            if isinstance(test_size, float) and (0 < test_size < 1):
                test_end = int(len(dataset_shuffled) * test_size)
            elif isinstance(test_size, int):
                test_end = test_size
            else:
                raise ValueError(
                    "Invalid `test_size`. Please provide a float between 0 and 1 to represent the proportion of the "
                    "dataset to include in the test split or an int to represent the absolute number of samples to "
                    f"include in the test split. Received `test_size`: {test_size}."
                )
            if train_end + test_end > len(dataset_shuffled):
                raise ValueError(
                    "`train_size` + `test_size` cannot exceed the total number of samples. Received "
                    f"`train_size`: {train_end}, `test_size`: {test_end}, and `dataset_size`: {len(dataset_shuffled)}."
                )
        else:
            test_end = len(dataset_shuffled) - train_end

        train_dataset = dataset_shuffled[:train_end]
        test_dataset = dataset_shuffled[train_end : train_end + test_end]

        return {"train": train_dataset, "test": test_dataset}
