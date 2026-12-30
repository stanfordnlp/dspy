import traceback

import pytest

import dspy
from dspy.utils.parallelizer import ParallelExecutor


def test_parallel_executor_propagates_real_task_exception_for_example_inputs():
    examples = [
        dspy.Example(question="question-0").with_inputs("question"),
        dspy.Example(question="question-1").with_inputs("question"),
    ]

    def task(example):
        if example.question == "question-1":
            raise ValueError("real task failure")
        return example.question

    executor = ParallelExecutor(num_threads=2, max_errors=1, disable_progress_bar=True)

    with pytest.raises(Exception) as exc_info:
        executor.execute(task, examples)

    rendered_error = "".join(traceback.format_exception(exc_info.value))
    assert "real task failure" in rendered_error
