from dspy.dsp.utils.utils import zipstar


def test_zipstar_regular_and_empty():
    assert zipstar([]) == []
    assert zipstar([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]


def test_zipstar_ragged_rows_under_threshold():
    assert zipstar([[1, 2, 3], [4]]) == [[1, 4]]
    assert zipstar([[1, 2], []]) == []
