from collections.abc import Mapping
from typing import Any

from dspy.primitives.example import Example
from dspy.primitives.native_record import _NATIVE_RECORD_KEY, NativeRecord, _snapshot_fields_match, _typed_key


class Prediction(Example):
    """A prediction object that contains the output of a DSPy module.

    Prediction inherits from Example.

    To allow feedback-augmented scores, Prediction supports comparison operations
    (<, >, <=, >=) for Predictions with a `score` field. The comparison operations
    compare the 'score' values as floats. For equality comparison, Predictions are equal
    if their underlying data stores are equal (inherited from Example).

    Arithmetic operations (+, /, etc.) are also supported for Predictions with a 'score'
    field, operating on the score value.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        del self._demos
        del self._input_keys

        self._completions = None
        self._lm_usage = None
        self._native_record: NativeRecord | None = None

    def to_history_entry(self, *, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Return a fresh History entry using the original user-turn inputs.

        Include applied defaults and original typed values. Omit prior conversation
        History, request-only tool declarations and control kwargs. Missing, edited
        or unverifiable native metadata yields an ordinary parsed-only entry.
        For a predictor with a conversation input named `prior`, pass that
        conversation separately. Index selection is supported when the returned
        Prediction has completions.

        >>> question = "What is 6 * 7?"
        >>> prediction = predict(question=question, prior=dspy.History(messages=[]))
        >>> selected = prediction.completions[0]
        >>> ordinary = {"question": question, **selected}
        >>> entry = selected.to_history_entry(inputs={"question": question})
        >>> ordinary["answer"] == entry["answer"]
        True

        Eligible evidence can accompany the explicit entry for potential reuse
        on a verified destination. Production native replay is currently gated.
        `Prediction._native_record` and `Completions._native_records` are private
        DSPy internals. Copies, votes and optimizer-derived objects have no
        native propagation contract.
        """
        if not isinstance(inputs, Mapping):
            raise TypeError("inputs must be a mapping of user-turn fields")
        user_inputs = dict(inputs)
        if any(type(key) is not str for key in user_inputs):
            raise TypeError("input keys must be strings")
        outputs = dict(self)
        if _NATIVE_RECORD_KEY in user_inputs or _NATIVE_RECORD_KEY in outputs:
            raise ValueError("Reserved native History key collision")
        if user_inputs.keys() & outputs.keys():
            raise ValueError("History input/output field collision")

        entry = {**user_inputs, **outputs}
        record = vars(self).get("_native_record")
        if type(self) is Prediction and type(record) is NativeRecord:
            try:
                detached = record.clone_if_intact()
                if (
                    detached is not None
                    and _snapshot_fields_match(user_inputs, detached.input_snapshot)
                    and _snapshot_fields_match(outputs, detached.parsed_snapshot)
                ):
                    entry[_NATIVE_RECORD_KEY] = detached
            except Exception:
                pass
        return entry

    def get_lm_usage(self):
        return self._lm_usage

    def set_lm_usage(self, value):
        self._lm_usage = value

    @classmethod
    def from_completions(cls, list_or_dict, signature=None):
        obj = cls()
        obj._completions = Completions(list_or_dict, signature=signature)
        obj._store = {k: v[0] for k, v in obj._completions.items()}

        return obj

    def __repr__(self):
        store_repr = ",\n    ".join(f"{k}={v!r}" for k, v in self._store.items())

        if self._completions is None or len(self._completions) == 1:
            return f"Prediction(\n    {store_repr}\n)"

        num_completions = len(self._completions)
        return f"Prediction(\n    {store_repr},\n    completions=Completions(...)\n) ({num_completions-1} completions omitted)"

    def __str__(self):
        return self.__repr__()

    def __float__(self):
        if "score" not in self._store:
            raise ValueError("Prediction object does not have a 'score' field to convert to float.")
        return float(self._store["score"])

    def __add__(self, other):
        if isinstance(other, (float, int)):
            return self.__float__() + other
        elif isinstance(other, Prediction):
            return self.__float__() + float(other)
        raise TypeError(f"Unsupported type for addition: {type(other)}")

    def __radd__(self, other):
        if isinstance(other, (float, int)):
            return other + self.__float__()
        elif isinstance(other, Prediction):
            return float(other) + self.__float__()
        raise TypeError(f"Unsupported type for addition: {type(other)}")

    def __truediv__(self, other):
        if isinstance(other, (float, int)):
            return self.__float__() / other
        elif isinstance(other, Prediction):
            return self.__float__() / float(other)
        raise TypeError(f"Unsupported type for division: {type(other)}")

    def __rtruediv__(self, other):
        if isinstance(other, (float, int)):
            return other / self.__float__()
        elif isinstance(other, Prediction):
            return float(other) / self.__float__()
        raise TypeError(f"Unsupported type for division: {type(other)}")

    def __lt__(self, other):
        if isinstance(other, (float, int)):
            return self.__float__() < other
        elif isinstance(other, Prediction):
            return self.__float__() < float(other)
        raise TypeError(f"Unsupported type for comparison: {type(other)}")

    def __le__(self, other):
        if isinstance(other, (float, int)):
            return self.__float__() <= other
        elif isinstance(other, Prediction):
            return self.__float__() <= float(other)
        raise TypeError(f"Unsupported type for comparison: {type(other)}")

    def __gt__(self, other):
        if isinstance(other, (float, int)):
            return self.__float__() > other
        elif isinstance(other, Prediction):
            return self.__float__() > float(other)
        raise TypeError(f"Unsupported type for comparison: {type(other)}")

    def __ge__(self, other):
        if isinstance(other, (float, int)):
            return self.__float__() >= other
        elif isinstance(other, Prediction):
            return self.__float__() >= float(other)
        raise TypeError(f"Unsupported type for comparison: {type(other)}")

    @property
    def completions(self):
        return self._completions


class Completions:
    def __init__(self, list_or_dict, signature=None):
        self.signature = signature

        if isinstance(list_or_dict, list):
            kwargs = {}
            for arg in list_or_dict:
                for k, v in arg.items():
                    kwargs.setdefault(k, []).append(v)
        else:
            kwargs = list_or_dict

        assert all(isinstance(v, list) for v in kwargs.values()), "All values must be lists"

        if kwargs:
            length = len(next(iter(kwargs.values())))
            assert all(len(v) == length for v in kwargs.values()), "All lists must have the same length"

        self._completions = kwargs
        self._native_records: tuple[NativeRecord | None, ...] | None = None

    def items(self):
        return self._completions.items()

    def __getitem__(self, key):
        if isinstance(key, int):
            if key < 0 or key >= len(self):
                raise IndexError("Index out of range")

            selected = Prediction(**{k: v[key] for k, v in self._completions.items()})
            _attach_selected_record(self, key, selected)
            return selected

        return self._completions[key]

    def __getattr__(self, name):
        if name == "_completions":
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        if name in self._completions:
            return self._completions[name]

        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __len__(self):
        # Return the length of the list for one of the keys
        # It assumes all lists have the same length
        return len(next(iter(self._completions.values())))

    def __contains__(self, key):
        return key in self._completions

    def __repr__(self):
        items_repr = ",\n    ".join(f"{k}={v!r}" for k, v in self._completions.items())
        return f"Completions(\n    {items_repr}\n)"

    def __str__(self):
        # return str(self._completions)
        return self.__repr__()


_STANDARD_PREDICTION = Prediction
_STANDARD_COMPLETIONS = Completions
_STANDARD_FACTORY = Prediction.from_completions.__func__
_STANDARD_PREDICTION_INIT = Prediction.__init__
_STANDARD_COMPLETIONS_INIT = Completions.__init__
_STANDARD_COMPLETIONS_ITEMS = Completions.items


def _uses_standard_construction(prediction_class):
    return (
        prediction_class is Prediction is _STANDARD_PREDICTION
        and Completions is _STANDARD_COMPLETIONS
        and getattr(Prediction.from_completions, "__func__", None) is _STANDARD_FACTORY
        and Prediction.__init__ is _STANDARD_PREDICTION_INIT
        and Completions.__init__ is _STANDARD_COMPLETIONS_INIT
        and Completions.items is _STANDARD_COMPLETIONS_ITEMS
        and Prediction.__new__ is object.__new__
        and Completions.__new__ is object.__new__
    )


def _aligned_columns(columns, count):
    return (
        type(columns) is dict and bool(columns)
        and all(type(key) is str for key in columns)
        and all(type(column) is list and len(column) == count for column in columns.values())
    )


def _attach_native_records(prediction, rows, row_refs, records, *, signature):
    """Attach only after the known positional constructor returns the traced object."""
    try:
        if (
            type(prediction) is not _STANDARD_PREDICTION
            or type(rows) is not list or type(row_refs) is not tuple or type(records) is not tuple
            or not rows or len(rows) != len(row_refs) or len(rows) != len(records)
            or len({id(row) for row in rows}) != len(rows)
            or any(type(row) is not dict or row is not ref for row, ref in zip(rows, row_refs, strict=True))
        ):
            return
        completions = vars(prediction).get("_completions")
        if type(completions) is not _STANDARD_COMPLETIONS or vars(completions).get("signature") is not signature:
            return
        columns = vars(completions).get("_completions")
        primary = vars(prediction).get("_store")
        if (
            not _aligned_columns(columns, len(rows))
            or type(primary) is not dict or any(type(key) is not str for key in primary)
            or primary.keys() != columns.keys()
            or any(primary[key] is not column[0] for key, column in columns.items())
        ):
            return

        for index, (row, record) in enumerate(zip(rows, records, strict=True)):
            if (
                any(type(key) is not str for key in row) or row.keys() != columns.keys()
                or any(column[index] is not row[key] for key, column in columns.items())
            ):
                return
            if record is None:
                continue
            reconstructed = {key: column[index] for key, column in columns.items()}
            if (
                type(record) is not NativeRecord or not record.is_intact()
                or _typed_key(row) != record._integrity[2]
                or not _snapshot_fields_match(reconstructed, record.parsed_snapshot)
                or (index == 0 and not _snapshot_fields_match(primary, record.parsed_snapshot))
            ):
                return

        vars(completions)["_native_records"] = records
        vars(prediction)["_native_record"] = records[0]
    except Exception:
        pass


def _attach_selected_record(completions, index, selected):
    try:
        if type(completions) is not _STANDARD_COMPLETIONS or type(selected) is not _STANDARD_PREDICTION:
            return
        slots = vars(completions).get("_native_records")
        if type(slots) is not tuple or not 0 <= index < len(slots):
            return
        if not _aligned_columns(vars(completions).get("_completions"), len(slots)):
            return
        record = slots[index]
        if (
            type(record) is NativeRecord and record.is_intact()
            and _snapshot_fields_match(vars(selected).get("_store"), record.parsed_snapshot)
        ):
            vars(selected)["_native_record"] = record
    except Exception:
        pass
