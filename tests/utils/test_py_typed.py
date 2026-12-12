import re
import sys
from importlib import resources
from pathlib import Path


def test_py_typed_marker_present():
    assert resources.files("dspy").joinpath("py.typed").is_file()


def test_py_typed_declared_in_package_data():
    pyproject_text = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib

        package_data = tomllib.loads(pyproject_text)["tool"]["setuptools"]["package-data"]["dspy"]
        assert "py.typed" in package_data
    else:
        match = re.search(r"\[tool\.setuptools\.package-data\].*?^dspy\s*=\s*\[([^\]]+)\]", pyproject_text, re.S | re.M)
        assert match is not None
        assert '"py.typed"' in match.group(1) or "'py.typed'" in match.group(1)
