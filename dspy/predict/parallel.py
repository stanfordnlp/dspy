from typing import Any

from dspy.dsp.utils.settings import settings
from dspy.primitives.example import Example
from dspy.utils.parallelizer import ParallelExecutor


class Parallel:
    def __init__(
        self,
        num_threads: int | None = None,
        max_errors: int | None = None,
        access_examples: bool = True,
        return_failed_examples: bool = False,
        provide_traceback: bool | None = None,
        disable_progress_bar: bool = False,
        timeout: int = 120,
        straggler_limit: int = 3,
    ):
        """
        A utility class for parallel, multi-threaded execution of (module, example) pairs.
        Supports various example formats (e.g., `Example`, dict, tuple, list), robust error handling,
        optional progress tracking, and can optionally return failed examples and exceptions.

        Args:
            num_threads (Optional[int]): The number of threads to use. Defaults to `settings.num_threads`.
            max_errors (Optional[int]): The maximum number of errors allowed before raising an exception. Defaults to `settings.max_errors`.
            access_examples (bool): Whether to unpack `Example` objects via `.inputs()`. Defaults to True.
            return_failed_examples (bool): Whether to return failed examples. Defaults to False.
            provide_traceback (Optional[bool]): Whether to provide traceback. Defaults to None.
            disable_progress_bar (bool): Whether to disable progress bar. Defaults to False.

        Example:
            ```python
            import dspy
            from dspy import Parallel
            lm = dspy.LM("openai/gpt-4o-mini")
            dspy.configure(lm=lm)

            examples = [
                {"question": "What is the capital of Spain?"},
                {"question": "What is 3 * 4?"},
                {"question": "Who wrote Hamlet?"},
            ]

            module = dspy.Predict("question->answer")
            exec_pairs = [(module, example) for example in examples]
            parallel = Parallel(num_threads=3, disable_progress_bar=False)
            results = parallel(exec_pairs)
            for i, result in enumerate(results):
                print(f"Result {i+1}: {result.answer}")

            # Expected Output:
            # Result 1: Madrid
            # Result 2: 12
            # Result 3: William Shakespeare
            ```
        """

        self.num_threads = num_threads or settings.num_threads
        self.max_errors = settings.max_errors if max_errors is None else max_errors
        self.access_examples = access_examples
        self.return_failed_examples = return_failed_examples
        self.provide_traceback = provide_traceback
        self.disable_progress_bar = disable_progress_bar
        self.timeout = timeout
        self.straggler_limit = straggler_limit

    def forward(self, exec_pairs: list[tuple[Any, Example]], num_threads: int | None = None) -> list[Any]:
        num_threads = num_threads if num_threads is not None else self.num_threads

        executor = ParallelExecutor(
            num_threads=num_threads,
            max_errors=self.max_errors,
            provide_traceback=self.provide_traceback,
            disable_progress_bar=self.disable_progress_bar,
            timeout=self.timeout,
            straggler_limit=self.straggler_limit,
        )

        def process_pair(pair):
            result = None
            module, example = pair

            if isinstance(example, Example):
                if self.access_examples:
                    result = module(**example.inputs())
                else:
                    result = module(example)
            elif isinstance(example, dict):
                result = module(**example)
            elif isinstance(example, list) and module.__class__.__name__ == "Parallel":
                result = module(example)
            elif isinstance(example, tuple):
                result = module(*example)
            else:
                raise ValueError(
                    f"Invalid example type: {type(example)}, only supported types are Example, dict, list and tuple"
                )
            return result

        results = executor.execute(process_pair, exec_pairs)
        if not self.return_failed_examples:
            return results

        failed_examples = [exec_pairs[i][1] for i in executor.failed_indices]
        exceptions = [executor.exceptions_map[i] for i in executor.failed_indices]
        return results, failed_examples, exceptions

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)
