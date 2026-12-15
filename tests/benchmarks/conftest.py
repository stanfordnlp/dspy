def pytest_configure(config):
    config.addinivalue_line("markers", "walltime: benchmark measured in wall-clock time instead of instructions")
