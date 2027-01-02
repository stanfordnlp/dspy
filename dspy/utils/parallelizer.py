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
from typing import Any, TypeVar, cast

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


class _Cancelled(Enum):
    # Marks an input the worker gate skipped; no task result can be this object.
    CANCELLED = "cancelled"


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

        Cancellation is cooperative: execute() stops waiting and returns/raises, but a task
        already running on a pool thread cannot be killed -- it keeps running in the background
        until it finishes, and may delay interpreter exit if it blocks indefinitely.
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
        self.interrupted = threading.Event()
        self.failed_indices: list[int] = []
        self.exceptions_map: dict[int, Exception] = {}
        # Index -> whether its failure currently counts toward error_count. An index is
        # charged at most once, however many of its attempts fail.
        self._charged: dict[int, bool] = {}

    def execute(self, function: Callable[[T], R], data: Collection[T]) -> list[R | None]:
        """Return results in input iteration order, with None for failed or unfinished items.

        Successful tasks may also return None. Use failed_indices and exceptions_map
        to identify task exceptions. With compare_results=True, each non-None result
        must support indexing its final element as a numeric score.
        """
        tqdm.tqdm._instances.clear()
        self._charged.clear()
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

    def _record_error(self, idx: int, item: Any, e: Exception) -> None:
        with self.error_lock:
            if idx in self._charged:
                return
            self._charged[idx] = True
            self.error_count += 1
            if self.error_count >= self.max_errors:
                self.cancel_jobs.set()
        if self.provide_traceback:
            formatted_tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
            logger.error(f"Error for {item}: {e}\n{formatted_tb}")
        else:
            logger.error(f"Error for {item}: {e}. Set `provide_traceback=True` for traceback.")

    def _wrap_function(self, user_function: Callable[[T], R]) -> Callable[[T], R | Exception | None]:
        def safe_func(item: T) -> R | Exception | None:
            try:
                return user_function(item)
            except Exception as e:
                return e

        return safe_func

    def _execute_sequential(self, function: Callable[[T], R], data: Collection[T]) -> list[R | None]:
        """Execute items sequentially on the main thread."""
        safe_function = self._wrap_function(function)
        results: list[R | _ResultState | None] = [_UNSET] * len(data)
        progress = _Progress()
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
                if isinstance(outcome, Exception):
                    self._record_error(idx, item, outcome)
                self._report_progress(pbar, progress, len(data))
        except KeyboardInterrupt:
            self.interrupted.set()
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
        skipped: list[tuple[int, T]] = []

        # This is the worker function each thread will run.
        def worker(index: int, item: T) -> R | Exception | _Cancelled | None:
            if self.cancel_jobs.is_set():
                if self.interrupted.is_set() or not self._charged.get(index):
                    return _Cancelled.CANCELLED
            # Record actual start time
            with start_time_lock:
                start_time_map[index] = time.monotonic()

            # Apply parent's thread-local overrides
            original = thread_local_overrides.get()
            new_overrides = {**original, **parent_overrides}
            token = thread_local_overrides.set(new_overrides)

            try:
                outcome = safe_function(item)
                if isinstance(outcome, Exception):
                    # Charged here, not when the main thread collects it, so the error budget
                    # cancels queued work before this worker starts its next input.
                    self._record_error(index, item, outcome)
                return outcome
            finally:
                thread_local_overrides.reset(token)

        # Handle Ctrl-C in the main thread
        @contextlib.contextmanager
        def interrupt_manager() -> Generator[None, None, None]:
            if threading.current_thread() is threading.main_thread():
                orig_handler = signal.getsignal(signal.SIGINT)

                def handler(sig: int, frame: FrameType | None) -> None:
                    self.interrupted.set()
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

                pending: dict[Future[R | Exception | _Cancelled | None], tuple[int, T]] = {}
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

                recovery_grace = None

                def keep_running():
                    # After budget cancellation, futures for charged indices (a failure not yet
                    # collected, or an in-flight retry) get one straggler-timeout grace period to
                    # land or recover; then they are abandoned explicitly and the cancellation
                    # stands. A real interrupt exits at once.
                    nonlocal recovery_grace
                    if not self.cancel_jobs.is_set():
                        recovery_grace = None
                        return True
                    if self.interrupted.is_set():
                        return False
                    recoverable = [f for f, (idx, _) in pending.items() if self._charged.get(idx)]
                    if not recoverable:
                        return False
                    recovery_grace = recovery_grace or time.monotonic() + max(self.timeout, 1.0)
                    if time.monotonic() < recovery_grace:
                        return True
                    for f in recoverable:
                        _, item = pending.pop(f)
                        logger.warning(
                            f"Abandoning in-flight retry for {item} after the "
                            "cancellation grace period; its recorded failure stands. The retry "
                            "cannot be killed and keeps running on its pool thread until it "
                            "finishes; if it blocks indefinitely it may delay interpreter exit."
                        )
                    return False

                while progress.completed < len(results) and keep_running():
                    # While cancelled, only in-flight work may still finish; take no new inputs.
                    capacity = 0 if self.cancel_jobs.is_set() else max(0, window - len(pending))
                    for idx, item in islice(items, capacity):
                        pending[executor.submit(worker, idx, item)] = (idx, item)
                        submitted += 1
                    if not pending:
                        break
                    done, not_done = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                    for f in done:
                        index, item = pending.pop(f)
                        with start_time_lock:
                            start_time_map.pop(index, None)
                        try:
                            outcome = f.result()
                        except Exception as e:
                            # A harness-internal failure (e.g. copying thread-local overrides), not a
                            # user-function exception. Record it the same way so it isn't silently dropped.
                            if self._should_finalize(index, e, results):
                                self._process_outcome(results, index, e, progress)
                                self._record_error(index, item, e)
                                self._report_progress(pbar, progress, len(data))
                        else:
                            if outcome is _Cancelled.CANCELLED:
                                skipped.append((index, item))
                            elif self._should_finalize(index, outcome, results):
                                # Restore R after excluding the cancellation marker; ty otherwise
                                # infers a narrower R incompatible with the invariant results list.
                                self._process_outcome(results, index, cast(R | Exception | None, outcome), progress)
                                if not isinstance(outcome, Exception):
                                    # The other attempt for this index may have failed first; a success
                                    # always wins, so drop that stale failure.
                                    self._clear_stale_failure(index)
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

                    # Inputs skipped by the worker gate during a since-revoked cancellation
                    # would otherwise end as silent Nones, so resubmit them.
                    if skipped and not self.cancel_jobs.is_set():
                        for idx, item in skipped:
                            if results[idx] is _UNSET and idx not in self.exceptions_map:
                                try:
                                    pending[executor.submit(worker, idx, item)] = (idx, item)
                                except RuntimeError:
                                    continue
                        skipped.clear()

                pbar.close()

        finally:
            # Avoid waiting on leftover tasks that no longer matter; queued-but-unstarted
            # ones are cancelled outright so they never run after execute() returns.
            executor.shutdown(wait=False, cancel_futures=True)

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

    def _should_finalize(self, idx: int, outcome: object, results: list[Any]) -> bool:
        """Whether this future's outcome should be recorded for idx, given what the other
        future for the same straggler-retried index may have already recorded.

        results[idx] stays _UNSET for an exception outcome (see _process_outcome), so
        checking against _UNSET -- not None, which a task can legitimately return -- is
        what lets this tell "not yet recorded" apart from "already recorded by the other
        future" once both completions are failures. A later success always overrides an
        earlier failure (the retry recovered); a later failure is dropped once idx already
        has an outcome either way, so one logical input can't be double-counted or have its
        result silently overwritten by a duplicate completion.
        """
        if results[idx] is not _UNSET:
            return False
        if isinstance(outcome, Exception):
            return idx not in self.exceptions_map
        return True

    def _clear_stale_failure(self, idx: int) -> None:
        """A retry recovered idx after its original attempt failed. Undo what _record_error
        did for that stale failure: give back error_count, and cancel_jobs too if it was the
        error budget (not a real interrupt) that set it. The recovery grace in keep_running applies
        only while cancel_jobs is set. Once this clears cancel_jobs, in-flight futures are waited on
        as in any run under max_errors."""
        with self.error_lock:
            self.exceptions_map.pop(idx, None)
            if self._charged.get(idx):
                self.error_count -= 1
                if not self.interrupted.is_set() and self.error_count < self.max_errors:
                    self.cancel_jobs.clear()
            # Settled: a later failing attempt for idx must not charge the budget again.
            self._charged[idx] = False
            if idx in self.failed_indices:
                self.failed_indices.remove(idx)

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
