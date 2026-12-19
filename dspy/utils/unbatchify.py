import queue
import threading
import time
import weakref
from concurrent.futures import Future
from typing import Any, Callable


class Unbatchify:
    def __init__(
        self,
        batch_fn: Callable[[list[Any]], list[Any]],
        max_batch_size: int = 32,
        max_wait_time: float = 0.1
    ):
        """
        Initializes the Unbatchify.

        Args:
            batch_fn: The batch-processing function that accepts a list of inputs and returns a list of outputs.
            max_batch_size: The maximum number of items to include in a batch.
            max_wait_time: The maximum time (in seconds) to wait for batch to fill before processing.
        """

        self.batch_fn = batch_fn
        self.max_batch_size = max_batch_size
        self.max_wait_time = max_wait_time
        self.input_queue = queue.Queue()
        self.stop_event = threading.Event()
        # A running thread is a GC root, so the worker only gets a weak reference. A bound-method target would keep
        # this object alive until close(), and with it batch_fn's owner, which often owns this object in turn.
        self.worker_thread = threading.Thread(
            target=Unbatchify._worker, args=(weakref.ref(self), self.input_queue, self.stop_event)
        )
        self.worker_thread.daemon = True  # Ensures thread exits when main program exits
        self.worker_thread.start()

    def __call__(self, input_item: Any) -> Any:
        """
        Thread-safe function that accepts a single input and returns the corresponding output.

        Args:
            input_item: The single input item to process.

        Returns:
            The output corresponding to the input_item after processing through batch_fn.
        """
        future = Future()
        self.input_queue.put((input_item, future))
        try:
            result = future.result()
        except Exception as e:
            raise e
        return result

    @staticmethod
    def _worker(unbatchify_ref, input_queue, stop_event):
        """
        Worker thread that batches inputs and processes them using batch_fn.

        Runs until close() is called or the Unbatchify is garbage collected.
        """
        while not stop_event.is_set() and Unbatchify._process_next_batch(unbatchify_ref, input_queue):
            pass

        # Clean up remaining items when stopping
        while True:
            try:
                _, future = input_queue.get_nowait()
                future.set_exception(RuntimeError("Unbatchify is closed"))
            except queue.Empty:
                break

    @staticmethod
    def _process_next_batch(unbatchify_ref, input_queue):
        """
        Collects and processes one batch. Returns False once the Unbatchify has been garbage collected.

        Strong references to the Unbatchify, batch_fn and the futures live only in this call, and none is held while
        waiting for input, so an idle worker never keeps them alive.
        """
        unbatchify = unbatchify_ref()
        if unbatchify is None:
            return False
        max_batch_size, max_wait_time = unbatchify.max_batch_size, unbatchify.max_wait_time
        del unbatchify

        batch = []
        futures = []
        start_time = time.time()
        while len(batch) < max_batch_size and (time.time() - start_time) < max_wait_time:
            remaining_time = max_wait_time - (time.time() - start_time)
            try:
                input_item, future = input_queue.get(timeout=max(remaining_time, 0))
                batch.append(input_item)
                futures.append(future)
            except queue.Empty:
                break

        if not batch:
            time.sleep(0.01)
            return True

        # Callers hold the Unbatchify while they wait on their futures, so it is still alive here.
        unbatchify = unbatchify_ref()
        try:
            outputs = unbatchify.batch_fn(batch)
            for output, future in zip(outputs, futures, strict=False):
                future.set_result(output)
        except Exception as e:
            for future in futures:
                future.set_exception(e)
        return True

    def close(self):
        """
        Stops the worker thread and cleans up resources.
        """
        if not self.stop_event.is_set():
            self.stop_event.set()
            self.worker_thread.join()

    def __enter__(self):
        """
        Enables use as a context manager.
        """
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """
        Ensures resources are cleaned up when exiting context.
        """
        self.close()
