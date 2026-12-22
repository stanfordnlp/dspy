import gc
import json
import os
import tracemalloc
from pathlib import Path

import pytest
import tqdm

_retained: dict[str, int] = {}


def pytest_configure(config):
    config.addinivalue_line("markers", "walltime: benchmark measured in wall-clock time instead of instructions")
    config.addinivalue_line("markers", "memory: benchmark measured in bytes left allocated, with retained_memory")
    # Valgrind counts every thread's instructions, so a thread that wakes on a timer adds noise to
    # whichever benchmark is running. tqdm's monitor thread is one; benchmarks must not leave others.
    tqdm.tqdm.monitor_interval = 0


@pytest.fixture
def retained_memory(request):
    """Runs a function and returns the bytes it left allocated once garbage is collected.

    The workflow reads the result from the file named by DSPY_BENCHMARK_MEMORY_OUT.
    """

    def measure(fn) -> int:
        gc.collect()
        tracemalloc.start()
        try:
            fn()
            gc.collect()
            retained = tracemalloc.get_traced_memory()[0]
        finally:
            tracemalloc.stop()
        _retained[request.node.nodeid.rsplit("benchmarks/", 1)[-1]] = retained
        return retained

    return measure


def pytest_sessionfinish(session):
    if out := os.environ.get("DSPY_BENCHMARK_MEMORY_OUT"):
        Path(out).write_text(json.dumps(_retained))
