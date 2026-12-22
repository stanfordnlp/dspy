from dspy.dsp.utils import process_grouped_by_first_item


def test_process_grouped_by_first_item_yields_last_group():
    rows = [("q1", "a"), ("q2", "b"), ("q2", "c")]

    assert list(process_grouped_by_first_item(rows)) == [("q1", ["a"]), ("q2", ["b", "c"])]


def test_process_grouped_by_first_item_single_group():
    assert list(process_grouped_by_first_item([("q1", "a")])) == [("q1", ["a"])]


def test_process_grouped_by_first_item_empty():
    assert list(process_grouped_by_first_item([])) == []


def test_process_grouped_by_first_item_return_value():
    rows = [("q1", "a"), ("q2", "b"), ("q2", "c")]
    generator = process_grouped_by_first_item(rows)

    assert next(generator) == ("q1", ["a"])
    assert next(generator) == ("q2", ["b", "c"])

    try:
        next(generator)
    except StopIteration as stop:
        assert dict(stop.value) == {"q1": ["a"], "q2": ["b", "c"]}
    else:
        raise AssertionError("generator should be exhausted")
