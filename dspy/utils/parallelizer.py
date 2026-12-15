import contextlib
import copy
import logging
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable, Collection, Generator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from enum import Enum
from types import FrameType
from typing import Any, Literal, TypeVar, cast

import tqdm

from dspy.dsp.utils.settings import settings, thread_local_overrides
from dspy.utils.callback_context import _bind_active_call_id

T = TypeVar("T")
R = TypeVar("R")
_WorkerResult = tuple[int, R | Exception | Literal["cancelled"] | None]

logger = logging.getLogger(__name__)


class _ResultState(Enum):
    # A distinct sentinel type lets ty separate unfinished slots from task results.
    UNSET = "unset"


_UNSET = _ResultState.UNSET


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
        if self.num_threads == 1:
            return self._execute_sequential(function, data)
        return self._execute_parallel(function, data)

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
        safe_function = self._wrap_function(function)
        results: list[R | _ResultState | None] = [_UNSET] * len(data)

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
                self._process_outcome(results, idx, outcome)
                self._report_progress(pbar, results, len(data))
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
        job_cancelled = "cancelled"

        # We resubmit at most once per item.
        start_time_map: dict[int, float] = {}
        start_time_lock = threading.Lock()
        resubmitted: set[Future[_WorkerResult[R]]] = set()

        # This is the worker function each thread will run.
        def worker(
            parent_overrides: dict[str, Any], submission_id: int, index: int, item: T
        ) -> _WorkerResult[R]:
            if self.cancel_jobs.is_set():
                return index, job_cancelled
            # Record actual start time
            with start_time_lock:
                start_time_map[submission_id] = time.time()

            # Apply parent's thread-local overrides
            original = thread_local_overrides.get()
            new_overrides = {**original, **parent_overrides.copy()}
            if new_overrides.get("usage_tracker"):
                # Usage tracker needs to be deep copied across threads so that each thread tracks its own usage
                new_overrides["usage_tracker"] = copy.deepcopy(new_overrides["usage_tracker"])
            token = thread_local_overrides.set(new_overrides)

            try:
                return index, safe_function(item)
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

                futures_map: dict[Future[_WorkerResult[R]], tuple[int, int, T]] = {}
                futures_set: set[Future[_WorkerResult[R]]] = set()
                submission_counter = 0

                for idx, item in enumerate(data):
                    f = executor.submit(worker, parent_overrides, submission_counter, idx, item)
                    futures_map[f] = (submission_counter, idx, item)
                    futures_set.add(f)
                    submission_counter += 1

                pbar = tqdm.tqdm(
                    total=len(data),
                    dynamic_ncols=True,
                    disable=self.disable_progress_bar,
                    file=sys.stdout,
                )

                def all_done() -> bool:
                    return all(result is not _UNSET for result in results)

                while futures_set and not self.cancel_jobs.is_set():
                    if all_done():
                        break
                    done, not_done = wait(futures_set, timeout=1, return_when=FIRST_COMPLETED)
                    for f in done:
                        futures_set.remove(f)
                        try:
                            index, outcome = f.result()
                        except Exception:
                            pass
                        else:
                            if outcome != job_cancelled and results[index] is _UNSET:
                                # Restore R after excluding the cancellation marker; ty otherwise
                                # infers a narrower R incompatible with the invariant results list.
                                self._process_outcome(results, index, cast(R | Exception | None, outcome))
                                if isinstance(outcome, Exception) and any(
                                    futures_map[g][1] == index for g in futures_set
                                ):
                                    # A resubmitted copy of this item is still running and may
                                    # still produce a value, so keep the slot open for it: the
                                    # failure is recorded, but the run waits for the copy.
                                    results[index] = _UNSET

                            self._report_progress(pbar, results, len(data))

                    if all_done():
                        break

                    # Check stragglers if few remain
                    if 0 < self.timeout and len(not_done) <= self.straggler_limit:
                        now = time.time()
                        for f in list(not_done):
                            if f not in resubmitted:
                                sid, idx, item = futures_map[f]
                                with start_time_lock:
                                    st = start_time_map.get(sid, None)
                                if st and (now - st) >= self.timeout:
                                    resubmitted.add(f)
                                    try:
                                        nf = executor.submit(
                                            worker,
                                            parent_overrides,
                                            submission_counter,
                                            idx,
                                            item,
                                        )
                                    except RuntimeError:
                                        # The pool is shutting down (e.g. interpreter
                                        # teardown on long evals). Resubmission is
                                        # best-effort: skip it rather than crash the
                                        # whole evaluation with "cannot schedule new
                                        # futures after shutdown".
                                        continue
                                    # Mark the resubmission itself as already
                                    # resubmitted so we honor "at most once per item"
                                    # even if it later becomes a straggler too.
                                    resubmitted.add(nf)
                                    futures_map[nf] = (submission_counter, idx, item)
                                    futures_set.add(nf)
                                    submission_counter += 1

                pbar.close()

        finally:
            # Avoid waiting on leftover tasks that no longer matter
            executor.shutdown(wait=False)

        if self.cancel_jobs.is_set():
            logger.warning("Execution cancelled due to errors or interruption.")
            raise Exception("Execution cancelled due to errors or interruption.")

        return [None if result is _UNSET else result for result in results]

    def _process_outcome(
        self, results: list[R | _ResultState | None], idx: int, outcome: R | Exception | None
    ) -> None:
        """Store a single outcome and track errors."""
        if isinstance(outcome, Exception):
            with self.error_lock:
                self.failed_indices.append(idx)
                self.exceptions_map[idx] = outcome
            # A failed example is finished work: resolve its slot to None, the
            # value execute() already returns for failed items. Leaving it
            # _UNSET makes all_done() stay false, so a run keeps waiting on a
            # hung original call even after every resubmission has completed.
            results[idx] = None
        else:
            results[idx] = outcome

    def _report_progress(self, pbar: tqdm.tqdm, results: Collection[Any], total: int) -> None:
        """Compute progress; compare_results opts into dynamically shaped, score-bearing results."""
        if self.compare_results:
            vals = [result[-1] for result in results if result is not _UNSET and result is not None]
            self._update_progress(pbar, sum(vals), len(vals))
        else:
            self._update_progress(
                pbar,
                len([result for result in results if result is not _UNSET]),
                total,
            )

    def _update_progress(self, pbar: tqdm.tqdm, nresults: float, ntotal: int) -> None:
        if self.compare_results:
            pct = round(100 * nresults / ntotal, 1) if ntotal else 0
            pbar.set_description(f"Average Metric: {nresults:.2f} / {ntotal} ({pct}%)")
        else:
            pbar.set_description(f"Processed {nresults} / {ntotal} examples")
        pbar.update()
