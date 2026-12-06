from importlib import resources


def test_py_typed_marker_present():
    assert resources.files("dspy").joinpath("py.typed").is_file()
