from dspy.dsp.utils.utils import zipstar


def test_zipstar_truncates_ragged_rows_to_shortest_row():
    assert zipstar([[1, 2], [3]]) == [[1, 3]]
    assert zipstar([[1, 2, 3], [4, 5], [6, 7, 8]]) == [[1, 4, 6], [2, 5, 7]]


def test_zipstar_handles_empty_input():
    assert zipstar([]) == []


def test_zipstar_matches_zip_for_ragged_rows_with_many_entries():
    rows = [[0]] + [[i, i + 1] for i in range(1, 100)]
    assert zipstar(rows) == [list(column) for column in zip(*rows, strict=False)]
