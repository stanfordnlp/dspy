import pytest

from dspy.dsp.utils.utils import batch


def test_batch_splits_items_and_rejects_non_positive_bsize():
    assert list(batch([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]

    with pytest.raises(ValueError, match="bsize"):
        list(batch([1, 2, 3], 0))

    with pytest.raises(ValueError, match="bsize"):
        list(batch([1, 2, 3], -2))
