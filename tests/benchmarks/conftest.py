import tqdm


def pytest_configure(config):
    config.addinivalue_line("markers", "walltime: benchmark measured in wall-clock time instead of instructions")
    # Valgrind counts every thread's instructions, so a thread that wakes on a timer adds noise to
    # whichever benchmark is running. tqdm's monitor thread is one; benchmarks must not leave others.
    tqdm.tqdm.monitor_interval = 0
