from concurrent.futures import ThreadPoolExecutor

import pytest

from dspy.utils.unbatchify import Unbatchify


def test_unbatchify_raises_when_batch_fn_output_count_mismatches():
    def bad_batch_fn(items):
        return items[:-1]

    unbatcher = Unbatchify(bad_batch_fn, max_batch_size=2, max_wait_time=0.1)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(unbatcher, "a")
            f2 = pool.submit(unbatcher, "b")
            with pytest.raises(ValueError, match="outputs for 2 inputs"):
                f1.result(timeout=2.0)
            with pytest.raises(ValueError, match="outputs for 2 inputs"):
                f2.result(timeout=2.0)
    finally:
        unbatcher.close()
