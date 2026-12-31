import contextlib
import logging
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable, Collection, Generator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from enum import Enum
from itertools import islice
from types import FrameType
from typing import Any, TypeVar

import tqdm

from dspy.dsp.utils.settings import settings, thread_local_overrides
from dspy.utils.callback_context import _bind_active_call_id
from dspy.utils.usage_tracker import UsageTracker

T = TypeVar("T")
R = TypeVar("R")

logger = logging.getLogger(__name__)


class _ResultState(Enum):
    # A distinct sentinel type lets ty separate unfinished slots from task results.
    UNSET = "unset"


_UNSET = _ResultState.UNSET


@dataclass
class _Progress:
    completed: int = 0
    scored: int = 0
    score: float = 0


class ParallelExecutor:
    def __init__(
        self,
        num_threads: int | None = None,
        max_errors: int | None = None,
        disable_progress_bar: bool = False,
        provide_traceback: bool | None = None,
        compare_results: bool = False,
        timeout: float = 120,
        straggler_limit: int = 3,
    ) -> None:
        """
        Propagates DSPy settings and callback ancestry into each task while isolating task-local changes,
        irrespective of whether num_threads == 1 or > 1. Handles also straggler timeouts.
        """
        self.num_threads = num_threads or settings.num_threads
        self.max_errors = settings.max_errors if max_errors is None else max_errors
        self.disable_progress_bar = disable_progress_bar
        self.provide_traceback = provide_traceback if provide_traceback is not None else settings.provide_traceback
        self.compare_results = compare_results
        self.timeout = timeout
        self.straggler_limit = straggler_limit

        self.error_count = 0
        self.error_lock = threading.Lock()
        self.cancel_jobs = threading.Event()
        self.failed_indices: list[int] = []
        self.exceptions_map: dict[int, Exception] = {}

    def execute(self, function: Callable[[T], R], data: Collection[T]) -> list[R | None]:
        """Return results in input iteration order, with None for failed or unfinished items.

        Successful tasks may also return None. Use failed_indices and exceptions_map
        to identify task exceptions. With compare_results=True, each non-None result
        must support indexing its final element as a numeric score.
        """
        tqdm.tqdm._instances.clear()
        function = _bind_active_call_id(function)
        run = self._execute_sequential if self.num_threads == 1 else self._execute_parallel
        caller_tracker = settings.usage_tracker
        if caller_tracker is None:
            return run(function, data)

        item_trackers: list[UsageTracker] = []

        def tracked_function(item: T) -> R:
            tracker = UsageTracker()
            item_trackers.append(tracker)
            with settings.context(usage_tracker=tracker):
                return function(item)

        try:
            return run(tracked_function, data)
        finally:
            # A slow item that was started again may still be running. Count what it has used so far, but don't let it
            # change the caller's totals later.
            for tracker in list(item_trackers):
                caller_tracker.add_all(tracker)

    def _wrap_function(self, user_function: Callable[[T], R]) -> Callable[[T], R | Exception | None]:
        def safe_func(item: T) -> R | Exception | None:
            if self.cancel_jobs.is_set():
                return None
            try:
                return user_function(item)
            except Exception as e:
                with self.error_lock:
                    self.error_count += 1
                    if self.error_count >= self.max_errors:
                        self.cancel_jobs.set()
                if self.provide_traceback:
                    logger.error(f"Error for {item}: {e}\n{traceback.format_exc()}")
                else:
                    logger.error(f"Error for {item}: {e}. Set `provide_traceback=True` for traceback.")
                return e

        return safe_func

    def _execute_sequential(self, function: Callable[[T], R], data: Collection[T]) -> list[R | None]:
        """Execute items sequentially on the main thread."""
        results: list[R | _ResultState | None] = [_UNSET] * len(data)
        progress = _Progress()
        parent_overrides = thread_local_overrides.get().copy()

        def isolated_function(item: T) -> R:
            # Match worker isolation without leaving the main thread.
            new_overrides = parent_overrides.copy()
            if new_overrides.get("usage_tracker"):
                new_overrides["usage_tracker"] = copy.deepcopy(new_overrides["usage_tracker"])
            token = thread_local_overrides.set(new_overrides)
            try:
                return function(item)
            finally:
                thread_local_overrides.reset(token)

        # Initialization failures are task failures too: apply the same error budget.
        safe_function = self._wrap_function(isolated_function)

        pbar = tqdm.tqdm(
            total=len(data),
            dynamic_ncols=True,
            disable=self.disable_progress_bar,
            file=sys.stdout,
        )

        try:
            for idx, item in enumerate(data):
                if self.cancel_jobs.is_set():
                    break

                outcome = safe_function(item)
                self._process_outcome(results, idx, outcome, progress)
                self._report_progress(pbar, progress, len(data))
        except KeyboardInterrupt:
            self.cancel_jobs.set()
            logger.warning("SIGINT received. Cancelling.")
            raise
        finally:
            pbar.close()

        if self.cancel_jobs.is_set():
            logger.warning("Execution cancelled due to errors or interruption.")
            raise Exception("Execution cancelled due to errors or interruption.")

        return [None if result is _UNSET else result for result in results]

    def _execute_parallel(self, function: Callable[[T], R], data: Collection[T]) -> list[R | None]:
        safe_function = self._wrap_function(function)
        results: list[R | _ResultState | None] = [_UNSET] * len(data)
        progress = _Progress()

        # We resubmit at most once per item.
        start_time_map: dict[int, float] = {}
        start_time_lock = threading.Lock()
        resubmitted: set[int] = set()

        # This is the worker function each thread will run.
        def worker(index: int, item: T) -> R | Exception | None:
            if self.cancel_jobs.is_set():
                return None
            # Record actual start time
            with start_time_lock:
                start_time_map[index] = time.monotonic()

            # Apply parent's thread-local overrides
            original = thread_local_overrides.get()
            new_overrides = {**original, **parent_overrides}
            token = thread_local_overrides.set(new_overrides)

            try:
                return safe_function(item)
            finally:
                thread_local_overrides.reset(token)

        # Handle Ctrl-C in the main thread
        @contextlib.contextmanager
        def interrupt_manager() -> Generator[None, None, None]:
            if threading.current_thread() is threading.main_thread():
                orig_handler = signal.getsignal(signal.SIGINT)

                def handler(sig: int, frame: FrameType | None) -> None:
                    self.cancel_jobs.set()
                    logger.warning("SIGINT received. Cancelling.")
                    if callable(orig_handler):
                        orig_handler(sig, frame)
                    else:
                        # SIG_DFL and SIG_IGN are enum sentinels, not functions.
                        # While evaluation owns SIGINT it means cancellation;
                        # restore the original disposition on leaving this scope.
                        signal.default_int_handler(sig, frame)

                signal.signal(signal.SIGINT, handler)
                try:
                    yield
                finally:
                    signal.signal(signal.SIGINT, orig_handler)
            else:
                yield

        executor = ThreadPoolExecutor(max_workers=self.num_threads)
        try:
            with interrupt_manager():
                parent_overrides = thread_local_overrides.get().copy()

                pending: dict[Future[R | Exception | None], tuple[int, T]] = {}
                items = enumerate(data)
                submitted = 0
                # Keep the workers fed without retaining a Future for every example.
                window = 2 * self.num_threads

                pbar = tqdm.tqdm(
                    total=len(data),
                    dynamic_ncols=True,
                    disable=self.disable_progress_bar,
                    file=sys.stdout,
                )

                while progress.completed < len(results) and not self.cancel_jobs.is_set():
                    for idx, item in islice(items, max(0, window - len(pending))):
                        pending[executor.submit(worker, idx, item)] = (idx, item)
                        submitted += 1
                    if not pending:
                        break
                    done, not_done = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                    for f in done:
                        index, _ = pending.pop(f)
                        with start_time_lock:
                            start_time_map.pop(index, None)
                        try:
                            outcome = f.result()
                        except Exception:
                            pass
                        else:
                            if results[index] is _UNSET:
                                self._process_outcome(results, index, outcome, progress)
                                self._report_progress(pbar, progress, len(data))

                    # A nearly empty window is only the tail once every input has been submitted.
                    if 0 < self.timeout and submitted == len(results) and len(not_done) <= self.straggler_limit:
                        now = time.monotonic()
                        for f in not_done:
                            idx, item = pending[f]
                            if idx in resubmitted:
                                continue
                            with start_time_lock:
                                st = start_time_map.get(idx)
                            if st and now - st >= self.timeout:
                                resubmitted.add(idx)
                                try:
                                    pending[executor.submit(worker, idx, item)] = (idx, item)
                                except RuntimeError:
                                    # Resubmission is best-effort during interpreter shutdown.
                                    continue

                pbar.close()

        finally:
            # Avoid waiting on leftover tasks that no longer matter
            executor.shutdown(wait=False)

        if self.cancel_jobs.is_set():
            logger.warning("Execution cancelled due to errors or interruption.")
            raise Exception("Execution cancelled due to errors or interruption.")

        return [None if result is _UNSET else result for result in results]

    def _process_outcome(
        self, results: list[R | _ResultState | None], idx: int, outcome: R | Exception | None, progress: _Progress
    ) -> None:
        """Store a single outcome and track errors."""
        if isinstance(outcome, Exception):
            with self.error_lock:
                self.failed_indices.append(idx)
                self.exceptions_map[idx] = outcome
        else:
            results[idx] = outcome
            progress.completed += 1
            if self.compare_results and outcome is not None:
                scored: Any = outcome
                progress.score = progress.score + scored[-1]
                progress.scored += 1

    def _report_progress(self, pbar: tqdm.tqdm, progress: _Progress, total: int) -> None:
        if self.compare_results:
            self._update_progress(pbar, progress.score, progress.scored)
        else:
            self._update_progress(pbar, progress.completed, total)

    def _update_progress(self, pbar: tqdm.tqdm, nresults: float, ntotal: int) -> None:
        if self.disable_progress_bar:
            return
        if self.compare_results:
            pct = round(100 * nresults / ntotal, 1) if ntotal else 0
            pbar.set_description(f"Average Metric: {nresults:.2f} / {ntotal} ({pct}%)")
        else:
            pbar.set_description(f"Processed {nresults} / {ntotal} examples")
        pbar.update()
