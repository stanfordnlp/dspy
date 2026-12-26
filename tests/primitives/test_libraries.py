"""The libraries a module's code may import (``dspy.Libraries``), and how an interpreter is given them: what they
reach, what an environment resolves them to, how their API reads, what a sandbox gets of them, wheels, and values of
their classes."""

import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import logging
import pickle
import re
import shutil
import subprocess
import sys

import pydantic
import pytest

import dspy
from dspy.primitives import libraries, sandbox_bundle
from dspy.primitives.code_interpreter import CodeInterpreterError
from dspy.primitives.facade import HostValues, SandboxSession, _type_binding
from dspy.primitives.libraries import differences
from tests.primitives.library_fixtures import install, wheel, write

# Run by CI's Deno job (pytest -m deno --deno), which has Deno. Without --deno they are skipped.
deno_required = pytest.mark.deno


@pytest.fixture
def warnings_seen(caplog, monkeypatch):
    monkeypatch.setattr(logging.getLogger("dspy"), "propagate", True)  # so that caplog sees dspy's warnings
    caplog.set_level(logging.WARNING)
    return caplog


# -- naming libraries ---------------------------------------------------------------------------------------------------


def test_libraries_are_modules_classes_functions_or_their_names(shop):
    named = dspy.Libraries([shop, shop.Cart, shop.vat_rate, shop.Cart.add, "flexshop.receipts", "flexshop.cart:Line", shop])
    assert named.specs == (
        "flexshop", "flexshop.cart:Cart", "flexshop.vat:vat_rate", "flexshop.cart:Cart.add", "flexshop.receipts",
        "flexshop.cart:Line",
    )
    assert named.modules == ("flexshop", "flexshop.cart", "flexshop.vat", "flexshop.receipts")
    assert named.declaration() == list(named.specs) and named.wheels == ()
    assert dspy.Libraries(named) == named and hash(dspy.Libraries(named)) == hash(named)
    assert not dspy.Libraries() and named | dspy.Libraries(["json"]) == dspy.Libraries([*named.specs, "json"])
    assert pickle.loads(pickle.dumps(named)) == named


@pytest.mark.parametrize(
    "library, error, says",
    [
        (lambda: None, ValueError, "cannot be imported from"),  # no name an interpreter could import it by
        ("not a module", ValueError, "does not name a library"),
        ("flexshop:not a name", ValueError, "does not name a library"),
        (object(), TypeError, "stays on the host"),  # an object with state is a tool's business
    ],
)
def test_what_an_interpreter_could_not_import_is_refused(library, error, says):
    with pytest.raises(error, match=says):
        dspy.Libraries([library])
    with pytest.raises(TypeError, match="takes a list"):
        dspy.Libraries("flexshop")


# -- what libraries reach, and what an environment resolves them to ----------------------------------------------------


def test_reach_follows_imports_through_your_own_files_only(shop):
    files, packages = libraries.reach(["flexshop"])
    # Not reports.py, which nothing imports, and no package: this part of the project imports none.
    assert sorted(files) == ["flexshop/__init__.py", "flexshop/cart.py", "flexshop/vat.py"]
    assert packages == set()

    files, packages = libraries.reach(["flexshop.receipts"])
    # A package's parents are imported with it, and so is what they import. pydantic stands for itself: its files
    # are not followed. An import that nothing provides, like an optional one, is passed over.
    assert sorted(files) == ["flexshop/__init__.py", "flexshop/cart.py", "flexshop/receipts/__init__.py", "flexshop/vat.py"]
    assert packages == {"pydantic"}
    assert libraries.missing(["flexshop", "flexshop.receipts", "flexshop.nope", "flexshop_not_installed_anywhere"]) == [
        "flexshop.nope", "flexshop_not_installed_anywhere",
    ]


def test_describe_and_verify_agree_until_something_changes(shop, tmp_path):
    record = json.loads(libraries.describe(["flexshop.receipts", "flexshop.cart:Cart"]))

    assert record["python"] == f"{sys.version_info.major}.{sys.version_info.minor}"
    # The packages the libraries reach, with what those require, as installed here.
    versions = dict(requirement.split("==") for requirement in record["requires"])
    assert versions["pydantic"] == pydantic.VERSION and "pydantic-core" in versions and "dspy" not in versions
    assert sorted(record["sources"]["flexshop"]) == [
        "flexshop/__init__.py", "flexshop/cart.py", "flexshop/receipts/__init__.py", "flexshop/vat.py",
    ]
    found = json.loads(libraries.verify(record))
    assert found == {"python": record["python"], "versions": versions, "hashes": record["sources"]["flexshop"]}

    vat = tmp_path / "flexshop" / "vat.py"
    vat.write_text(vat.read_text().replace("0.19", "0.21"))  # what it does, not how it is called
    (tmp_path / "flexshop" / "cart.py").unlink()
    record["requires"].append("flexshop-not-installed-anywhere==1.0")
    found = json.loads(libraries.verify(record))
    assert found["hashes"]["flexshop/vat.py"] != record["sources"]["flexshop"]["flexshop/vat.py"]
    assert found["hashes"]["flexshop/cart.py"] is None
    assert found["hashes"]["flexshop/__init__.py"] == record["sources"]["flexshop"]["flexshop/__init__.py"]
    assert found["versions"]["flexshop-not-installed-anywhere"] is None
    assert differences(record, found["python"], found["versions"], found["hashes"]) == [
        "flexshop-not-installed-anywhere is not installed", "flexshop/cart.py is gone", "flexshop/vat.py changed",
    ]


def test_a_hash_ignores_how_a_checkout_ends_its_lines(shop, tmp_path):
    record = json.loads(libraries.describe(["flexshop"]))
    vat = tmp_path / "flexshop" / "vat.py"
    vat.write_bytes(vat.read_bytes().replace(b"\n", b"\r\n"))
    assert json.loads(libraries.describe(["flexshop"])) == record


def test_differences_name_a_new_python_a_new_version_a_library_gone_and_only_the_first_files():
    record = {
        "python": "3.12.1",
        "requires": ["numpy==1.0"],
        "sources": {"gone": {"gone/a.py": "1"}, "shop": {f"shop/{i}.py": "1" for i in range(5)}},
    }
    hashes = {f"shop/{i}.py": "2" for i in range(5)}
    assert differences(record, "3.13.0", {"numpy": "2.0"}, hashes, limit=2) == [
        "Python is 3.13.0, was 3.12.1", "numpy is 2.0, was 1.0", "gone cannot be found",
        "shop/0.py changed", "shop/1.py changed", "and 3 more files",
    ]


RATES = '''
"""Rates, with no __all__."""
import json
from typing import Any

RATE = 0.19
LIMIT: int = 5
_HIDDEN = 1
loads = json.loads


class Cart:
    """A cart."""

    def add(self, sku: str) -> "Cart":
        """Add a line."""
        return self


def total(cart: Cart) -> int:
    """The total."""
    return 0


class _Unprintable:
    def __repr__(self):
        raise RuntimeError("no repr")


BROKEN = _Unprintable()
'''


def test_the_reference_of_a_library_without_all_has_what_its_own_source_defines(tmp_path, monkeypatch):
    (tmp_path / "flexrates.py").write_text(RATES)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        reference = libraries.reference(["flexrates"])
    finally:
        sys.modules.pop("flexrates", None)
    assert "flexrates.RATE = 0.19" in reference and "flexrates.LIMIT = 5" in reference
    assert "class flexrates.Cart()" in reference and "def flexrates.total(cart: flexrates.Cart) -> int" in reference
    # Not what it imported, its private names, or a value that cannot be shown.
    assert not any(name in reference for name in ("loads", "Any", "_HIDDEN", "_Unprintable", "BROKEN"))


def test_a_file_named_like_a_wheel_without_its_metadata_is_refused(tmp_path):
    import zipfile

    path = tmp_path / "notawheel-1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("notawheel.py", "VALUE = 1\n")
    with pytest.raises(ValueError, match=r"has no \.dist-info/METADATA, so it is not a wheel"):
        libraries.wheel_contents(path)


def test_an_installed_package_is_its_version_and_a_project_installed_from_its_folder_is_its_files(shop, tmp_path):
    info = tmp_path / "flexshop-0.3.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: flexshop\nVersion: 0.3.1\n")
    (info / "top_level.txt").write_text("flexshop\n")
    (info / "RECORD").write_text("flexshop/__init__.py,,\n")
    importlib.invalidate_caches()

    record = json.loads(libraries.describe(["flexshop"]))
    assert record["requires"] == ["flexshop==0.3.1"] and record["sources"] == {}
    assert libraries.reference(["flexshop"]).startswith("### flexshop 0.3.1\n")

    # Installed from a local folder, like a project into its own environment: the version says nothing of the code.
    (info / "direct_url.json").write_text(json.dumps({"url": tmp_path.as_uri(), "dir_info": {"editable": True}}))
    record = json.loads(libraries.describe(["flexshop"]))
    assert record["requires"] == [] and "flexshop/vat.py" in record["sources"]["flexshop"]
    assert libraries.reference(["flexshop"]).startswith("### flexshop\n")

    # conda records the folder it built a package in the same way, and the package is still an installed one.
    (info / "INSTALLER").write_text("conda\n")
    record = json.loads(libraries.describe(["flexshop"]))
    assert record["requires"] == ["flexshop==0.3.1"] and record["sources"] == {}


def test_a_library_is_documented_from_its_own_api(shop):
    reference = libraries.reference(["flexshop", "flexshop.vat:vat_rate"])

    assert reference.startswith("### flexshop\n\nimport flexshop\n# flexshop: the shop's own pricing abstractions.")
    assert "class flexshop.Cart(country: str, lines: list[flexshop.cart.Line] = <factory>)\n" in reference
    assert "    def add(sku: str, qty: int, unit_cents: int) -> flexshop.cart.Cart\n        # Add a line" in reference
    assert "class flexshop.Country(*values)\n    # members: DE, FR" in reference or "    # members: DE, FR" in reference
    assert "_audit" not in reference and "flexshop.field" not in reference  # private, and what it imported
    # A class has what its bases in the library give it, once, as the class nearest to it defines it.
    assert "    def is_empty() -> bool\n        # Whether it has no line." in reference
    assert reference.count("    def gross_cents() -> int\n") == 1 and "Net plus VAT" in reference
    # What a base from elsewhere gives it is named, not listed.
    receipt = libraries.reference(["flexshop.receipts:Receipt"])
    assert "    # inherits from pydantic.main.BaseModel" in receipt and "model_dump" not in receipt
    # One function, named on its own: how to import it, and its whole docstring.
    assert (
        "### flexshop.vat.vat_rate\n\nfrom flexshop.vat import vat_rate\ndef vat_rate(country: str) -> float\n"
        "    # The standard VAT rate of a country, by ISO code.\n    #\n    # Unknown countries raise KeyError."
    ) in reference


def test_a_long_reference_is_cut_with_a_way_to_get_the_rest(shop, monkeypatch):
    monkeypatch.setattr(libraries, "REFERENCE_CHARS", 120)
    reference = libraries.reference(["flexshop"])
    assert len(reference) < 400 and reference.endswith("to have it documented in full.")


# -- what a sandbox gets of them ------------------------------------------------------------------------------------------


@deno_required
def test_the_sandbox_gets_what_the_libraries_reach_and_no_more(shop):
    interpreter = dspy.PythonInterpreter()
    interpreter.provide(["flexshop.receipts"])
    probe = """
import importlib.metadata, importlib.util
from dspy.primitives import libraries
found = {name: importlib.util.find_spec(name) is not None for name in ["flexshop.cart", "flexshop.receipts", "flexshop.reports"]}
[found, importlib.metadata.version("typing_extensions"), libraries.describe(["flexshop.receipts"])]
"""
    with interpreter:
        found, extensions, record = interpreter.execute(probe)
    assert found == {"flexshop.cart": True, "flexshop.receipts": True, "flexshop.reports": False}
    # A pure-Python package that needs nothing is this environment's copy. The record has the versions the sandbox
    # runs, which for pydantic is Pyodide's build where its compiled core differs from this environment's.
    assert extensions == importlib_version("typing_extensions")
    assert any(requirement.startswith("pydantic==") for requirement in json.loads(record)["requires"])


def importlib_version(name):
    import importlib.metadata

    return importlib.metadata.version(name)


def test_only_the_imports_a_module_always_runs_are_bound(tmp_path, monkeypatch):
    (tmp_path / "flexbound").mkdir()
    (tmp_path / "flexbound" / "__init__.py").write_text(
        "import tqdm\n"
        "from . import helpers\n"
        "\n"
        "class Cart:\n"
        "    import yaml\n"
        "\n"
        "try:\n"
        "    import requests\n"
        "except ImportError:\n"
        "    requests = None\n"
        "\n"
        "if False:\n"
        "    import cloudpickle\n"
        "\n"
        "def later():\n"
        "    import jsonschema\n"
    )
    (tmp_path / "flexbound" / "helpers.py").write_text("import diskcache\n")  # always imported, through the package
    monkeypatch.syspath_prepend(str(tmp_path))
    assert libraries.reach(["flexbound"])[1] == {"tqdm", "yaml", "requests", "cloudpickle", "jsonschema", "diskcache"}
    assert libraries.bound(["flexbound"]) == {"tqdm", "yaml", "diskcache"}


def test_a_library_this_environment_lacks_is_refused_for_the_sandbox(shop, monkeypatch):
    monkeypatch.setattr(sandbox_bundle, "_distributions", lambda: [])
    with pytest.raises(sandbox_bundle.SandboxBundleError, match=r"flexshop\.nope cannot be imported in this environment"):
        sandbox_bundle._library_plan({}, ("flexshop.nope",))


def test_a_compiled_library_is_refused_for_the_sandbox_and_one_it_only_imports_is_left_out(shop, monkeypatch, warnings_seen):
    monkeypatch.setattr(sandbox_bundle, "_distributions", lambda: [])
    # pydantic_core is compiled. Pyodide ships a build of it, but say it did not.
    with pytest.raises(sandbox_bundle.SandboxBundleError, match="pydantic_core cannot run in the Pyodide sandbox"):
        sandbox_bundle._library_plan({}, ("pydantic_core",))

    # flexshop.receipts imports pydantic, which needs it: the import may be optional, so the rest is still planned.
    needed, files, own = sandbox_bundle._library_plan({}, ("flexshop.receipts",))
    assert "The Pyodide sandbox has no build of" in warnings_seen.text and "pydantic-core" in warnings_seen.text
    # For the bundle: the package, from this environment, with the metadata that says which version it is.
    names = {name for _, name in files}
    assert "pydantic/__init__.py" in names and not any(name.startswith("flexshop") for name in names)
    assert any(name.endswith(".dist-info/METADATA") and name.startswith("pydantic-") for name in names)
    assert needed == []
    # For an archive of their own: your files, which change more often than any package.
    assert sorted(name for _, name in own) == [
        "flexshop/__init__.py", "flexshop/cart.py", "flexshop/receipts/__init__.py", "flexshop/vat.py",
    ]


def test_a_compiled_package_a_library_always_imports_is_refused_and_one_it_may_import_left_out(
    shop, tmp_path, monkeypatch, warnings_seen
):
    monkeypatch.setattr(sandbox_bundle, "_distributions", lambda: [])
    # pydantic_core is compiled. Pyodide ships a build of it, but say it did not.
    (tmp_path / "flexshop" / "fast.py").write_text("import pydantic_core\n")
    (tmp_path / "flexshop" / "checkout.py").write_text("from flexshop import fast\n")  # through the project's own code
    (tmp_path / "flexshop" / "maybe.py").write_text(
        "try:\n    import pydantic_core\nexcept ImportError:\n    pydantic_core = None\n\n\n"
        "def speed():\n    import pydantic_core\n"
    )
    for module in ("flexshop.fast", "flexshop.checkout"):
        refusal = f"{module} cannot run in the Pyodide sandbox: it always imports pydantic_core"
        with pytest.raises(sandbox_bundle.SandboxBundleError, match=re.escape(refusal)):
            sandbox_bundle._library_plan({}, (module,))
    sandbox_bundle._library_plan({}, ("flexshop.maybe",))  # the import may be an optional one: left out, with a warning
    assert "The Pyodide sandbox has no build of pydantic-core" in warnings_seen.text


def test_only_the_code_the_libraries_import_is_copied(shop, tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_bundle, "_distributions", lambda: [])
    # Files next to the code may hold anything, and a link may point anywhere: none of it leaves the host.
    secret = tmp_path / "credentials.json"
    secret.write_text('{"key": "local"}')
    (tmp_path / "flexshop" / "rates.json").write_text('{"CH": 0.081}')
    (tmp_path / "flexshop" / "config.json").symlink_to(secret)
    if shutil.which("git"):  # tracked by git or not
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        subprocess.run(["git", "add", "flexshop"], cwd=tmp_path, check=True)
    _, files, own = sandbox_bundle._library_plan({}, ("flexshop",))
    assert files == []
    assert sorted(name for _, name in own) == ["flexshop/__init__.py", "flexshop/cart.py", "flexshop/vat.py"]


def test_a_plan_is_made_again_when_a_file_it_followed_changes(shop, tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_bundle, "_distributions", lambda: [])
    first = sandbox_bundle._library_plan({}, ("flexshop",))
    assert sandbox_bundle._library_plan({}, ("flexshop",)) is first
    vat = tmp_path / "flexshop" / "vat.py"
    vat.write_text(vat.read_text() + "\nfrom flexshop import reports\n")
    again = sandbox_bundle._library_plan({}, ("flexshop",))
    assert "flexshop/reports.py" in {name for _, name in again[2]}
    assert "flexshop/reports.py" not in {name for _, name in first[2]}

    # A file it listed that is gone is not listed again.
    (tmp_path / "flexshop" / "reports.py").unlink()
    vat.write_text(vat.read_text().replace("\nfrom flexshop import reports\n", ""))
    assert "flexshop/reports.py" not in {name for _, name in sandbox_bundle._library_plan({}, ("flexshop",))[2]}


def test_a_plan_is_made_again_when_the_files_of_a_package_it_listed_change(shop, monkeypatch):
    monkeypatch.setattr(sandbox_bundle, "_distributions", lambda: [])
    times = {"now": 1}
    monkeypatch.setattr(sandbox_bundle, "_folder_times", lambda files: [times["now"]] if files else [])
    first = sandbox_bundle._library_plan({}, ("flexshop.receipts",))  # lists pydantic's files, from this environment
    assert first[1] and sandbox_bundle._library_plan({}, ("flexshop.receipts",)) is first
    times["now"] = 2  # as after the package was upgraded: a file added to, or gone from, one of its folders
    assert sandbox_bundle._library_plan({}, ("flexshop.receipts",)) is not first


def test_a_plan_is_made_again_when_a_module_an_import_names_appears(shop, tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_bundle, "_distributions", lambda: [])
    vat = tmp_path / "flexshop" / "vat.py"
    vat.write_text(vat.read_text() + "\ntry:\n    from flexshop import extras\nexcept ImportError:\n    extras = None\n")
    first = sandbox_bundle._library_plan({}, ("flexshop",))
    assert "flexshop/extras.py" not in {name for _, name in first[2]}
    (tmp_path / "flexshop" / "extras.py").write_text("RATE = 1\n")  # no file it listed changed: its folder did
    assert "flexshop/extras.py" in {name for _, name in sandbox_bundle._library_plan({}, ("flexshop",))[2]}


# -- giving an interpreter its libraries ---------------------------------------------------------------------------------


@deno_required
def test_an_interpreter_given_libraries_has_them_without_anything_else(shop):
    interpreter = dspy.PythonInterpreter()
    interpreter.provide(["flexshop"])  # no provide_dspy(), no module
    with interpreter:
        assert interpreter.execute("import flexshop\nflexshop.vat_rate('FR')") == 0.2


@pytest.mark.parametrize("make", [dspy.PythonInterpreter, dspy.LocalInterpreter])
def test_an_interpreter_takes_libraries_until_it_starts_and_then_only_those_it_has(shop, make):
    interpreter = make()
    interpreter.provide(["flexshop"])
    interpreter.provide([shop.Cart])  # until it starts, they add up
    assert interpreter.libraries == dspy.Libraries(["flexshop", "flexshop.cart:Cart"])
    if isinstance(interpreter, dspy.PythonInterpreter):
        interpreter.deno_command.append("--dspy-bundle=prepared")  # as once its sandbox is prepared, before it starts
    else:
        interpreter.start()
    try:
        interpreter.provide(["flexshop"])  # it has them: nothing to do
        with pytest.raises(CodeInterpreterError, match=r"started without flexshop\.receipts"):
            interpreter.provide(["flexshop", "flexshop.receipts"])  # not a SandboxBundleError, which RLM passes over
        assert interpreter.libraries == dspy.Libraries(["flexshop", "flexshop.cart:Cart"])
    finally:
        interpreter.shutdown()


def test_an_interpreter_with_libraries_needs_the_default_deno_command(shop):
    interpreter = dspy.PythonInterpreter(deno_command=["deno", "run", "runner.js"])
    interpreter.provide(["flexshop"])
    with pytest.raises(CodeInterpreterError, match="needs the default deno_command"):
        interpreter.start()


def test_a_local_worker_imports_the_libraries_from_where_they_are(shop):
    interpreter = dspy.LocalInterpreter()
    interpreter.provide(["flexshop"])  # on the path here, not installed: the isolated worker would not see it
    with interpreter:
        assert interpreter.execute("import flexshop\nflexshop.vat_rate('DE')") == 0.19


class _Recording:
    """An interpreter that records the libraries it is given."""

    def __init__(self):
        self.tools, self.given = {}, []

    def provide(self, libraries):
        self.given.append(libraries)

    def start(self):
        pass

    def execute(self, code, variables=None):
        return None

    def shutdown(self):
        pass


class _Bare(_Recording):
    """One without provide, taken to have the libraries in its own environment."""

    provide = None


def test_a_session_gives_its_interpreters_the_libraries_and_one_without_provide_is_left_as_it_is():
    made = []

    def factory():
        made.append(_Recording())
        return made[-1]

    shop_libraries = dspy.Libraries(["flexshop"])
    session = SandboxSession({}, interpreter_factory=factory, libraries=shop_libraries)
    interpreter = _Recording()
    session.install(interpreter, import_dspy=False)
    assert interpreter.given == [shop_libraries]
    handle = session._serve_interpreter("create")  # for a module the sandboxed code builds, like a dspy.RLM
    session._serve_interpreter("provide", id=handle)
    assert made[0].given == [shop_libraries]
    session.close()

    SandboxSession({}, libraries=shop_libraries).install(_Bare(), import_dspy=False)  # nothing to call, no error
    plain = _Recording()
    SandboxSession({}).install(plain, import_dspy=False)
    assert plain.given == []  # no libraries, nothing given


def test_a_value_of_a_library_class_crosses_as_an_object_of_it(shop):
    from flexshop.receipts import Receipt

    cart = shop.Cart("DE").add("pen", 2, 500)
    plain, theirs = HostValues(), HostValues(libraries=("flexshop",))
    assert "ref" not in json.dumps(plain.encode(cart))  # the user's: plain data, the JSON its type writes
    assert "ref" in json.dumps(theirs.encode(cart))  # a library's: an object of its class in the sandbox
    assert _type_binding(Receipt) == {"schema": _type_binding(Receipt)["schema"]}
    assert _type_binding(Receipt, ("flexshop",))["import"] == "flexshop.receipts.Receipt"


# -- wheels ------------------------------------------------------------------------------------------------------------


def test_a_wheel_is_named_by_its_file(shop, tmp_path):
    built = wheel(tmp_path)
    named = dspy.Libraries(["flexshop", str(built), built])
    assert named.specs == ("flexshop", "flexwheel") and named.wheels == (built.resolve(),)
    # without the version, so an upgrade still loads
    assert named.declaration() == ["flexshop", "flexwheel", "flexwheel.whl"]
    assert libraries.wheel_contents(built) == ("flexwheel", ["flexwheel"], [])
    with pytest.raises(CodeInterpreterError, match="installs no wheels: install the package of"):
        dspy.LocalInterpreter().provide([built])  # it runs this environment's Python
    install(tmp_path, "flexwheel")
    importlib.invalidate_caches()
    interpreter = dspy.LocalInterpreter()
    interpreter.provide([built])  # which has the package now
    with interpreter:
        assert interpreter.execute("import flexwheel\nflexwheel.VALUE") == 1
    with pytest.raises(FileNotFoundError, match="is not there"):
        dspy.Libraries([tmp_path / "gone-1.0-py3-none-any.whl"])
    with pytest.raises(ValueError, match="not named as a wheel is"):
        dspy.Libraries(["flexwheel.whl"])


def test_a_wheel_on_its_own_stands_for_its_modules(tmp_path):
    built = wheel(tmp_path)
    assert dspy.Libraries([built]) == dspy.Libraries(["flexwheel", built])
    assert dspy.Libraries(["flexwheel:VALUE", built]).specs == ("flexwheel:VALUE",)  # what you name of it is what counts
    assert dspy.Libraries(["flexwheel.rates", built]).specs == ("flexwheel.rates",)
    import zipfile

    other = tmp_path / "py_yamlish-1.0-py3-none-any.whl"  # named unlike what it installs, with a private module
    with zipfile.ZipFile(other, "w") as archive:
        archive.writestr("py_yamlish-1.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: py_yamlish\nVersion: 1.0\n")
        archive.writestr("yamlish/__init__.py", "")
        archive.writestr("_yamlish/__init__.py", "")
    assert dspy.Libraries([other]).specs == ("yamlish",)

    # One whose import brings no code: you name its modules, before a model or an optimizer runs without knowing them.
    empty = wheel(tmp_path, "flexempty", source="")
    with zipfile.ZipFile(empty, "a") as archive:
        archive.writestr("flexempty/rates.py", "RATE = 0.19\n")
    with pytest.raises(ValueError, match=r"flexempty imports no code of its own\. Name the modules in it"):
        dspy.Libraries([empty])
    assert dspy.Libraries([empty, "flexempty.rates"]).specs == ("flexempty.rates",)


def test_a_value_of_a_wheels_class_crosses_as_that_class(site, tmp_path):
    installed, _ = site
    source = "from dataclasses import dataclass\n\n\n@dataclass\nclass Cart:\n    cents: int\n"
    install(installed, "flexsite_cart", files={"flexsite_cart/__init__.py": source})
    importlib.invalidate_caches()
    cart = importlib.import_module("flexsite_cart").Cart(4)
    session = SandboxSession({}, libraries=[wheel(tmp_path, "flexsite_cart", source=source)])
    assert session.encode(cart)["import"] == "flexsite_cart.Cart"


def test_a_wheel_built_for_another_platform_is_refused(tmp_path):
    lock = {"crc32c": {"file_name": "crc32c-2.7-cp313-cp313-pyemscripten_2025_0_wasm32.whl"}}
    sandbox_bundle._check_wheels(lock, (wheel(tmp_path), wheel(tmp_path, "fast", platform="pyemscripten_2025_0_wasm32")))
    host = wheel(tmp_path, "native", platform="macosx_11_0_arm64")
    with pytest.raises(sandbox_bundle.SandboxBundleError, match=r"built for macosx_11_0_arm64.*`pyodide build`"):
        sandbox_bundle._check_wheels(lock, (host,))


def test_what_a_wheel_installs_is_left_to_it(shop, tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_bundle, "_distributions", lambda: [])
    (tmp_path / "flexshop" / "fast.py").write_text("import flexwheel\n")
    provided = sandbox_bundle._provided((wheel(tmp_path),))
    assert provided == (("flexwheel", ("flexwheel",), ()),)
    # A library that only the wheel has is not looked for here, and neither is what the project imports of it.
    with pytest.raises(sandbox_bundle.SandboxBundleError, match="flexwheel cannot be imported in this environment"):
        sandbox_bundle._library_plan({}, ("flexwheel",))
    needed, files, own = sandbox_bundle._library_plan({}, ("flexshop.fast", "flexwheel"), provided)
    assert needed == [] and files == []
    assert "flexshop/fast.py" in {name for _, name in own}

    # A checkout of it here, like the source the wheel was built from, stays here: its files would replace the wheel's.
    (tmp_path / "flexwheel").mkdir()
    (tmp_path / "flexwheel" / "__init__.py").write_text("VALUE = 0\n")
    importlib.invalidate_caches()
    sandbox_bundle._library_plans.clear()  # the plans above, made before it was here
    _, _, own = sandbox_bundle._library_plan({}, ("flexshop.fast",))
    assert "flexwheel/__init__.py" in {name for _, name in own}  # without the wheel, it is your own code
    _, _, own = sandbox_bundle._library_plan({}, ("flexshop.fast", "flexwheel"), provided)
    assert not any(name.startswith("flexwheel") for _, name in own)


def test_a_wheel_of_a_package_the_sandbox_has_already_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_bundle, "_plan", lambda deno_dir, packages: ({}, ["pydantic"], []))
    monkeypatch.setattr(sandbox_bundle, "_folder_times", lambda files: [])
    monkeypatch.setattr(sandbox_bundle, "_planned_at", {})  # what it records of the plan, kept from other tests
    with pytest.raises(sandbox_bundle.SandboxBundleError, match="already has pydantic"):
        sandbox_bundle._contents(tmp_path, None, (), (), (wheel(tmp_path, "pydantic"),))


@deno_required
def test_a_sandbox_installs_a_wheel_and_its_bundle_follows_what_the_wheel_holds(tmp_path):
    built = wheel(tmp_path)
    interpreter = dspy.PythonInterpreter()
    interpreter.provide([built])
    with interpreter:
        assert interpreter.execute("import flexwheel\nflexwheel.VALUE") == 1
    wheel(tmp_path, source="VALUE = 22\n")  # rebuilt under the same name and version
    interpreter = dspy.PythonInterpreter()
    interpreter.provide([built])
    with interpreter:
        assert interpreter.execute("import flexwheel\nflexwheel.VALUE") == 22


@deno_required
def test_a_sandbox_installs_a_compiled_wheel_built_for_its_pyodide(tmp_path):
    # mmh3 is compiled, and dspy's bundle does not have it: Pyodide's own build of it stands for one of yours.
    probe = dspy.PythonInterpreter()
    lock = sandbox_bundle._pyodide_lock(probe._deno_dir)
    built = tmp_path / sandbox_bundle._fetch_wheel(tmp_path, lock["mmh3"], probe._deno_dir)
    assert libraries.wheel_platform(built) != "any"
    interpreter = dspy.PythonInterpreter()
    interpreter.provide([built])
    with interpreter:
        assert interpreter.execute("import mmh3\nmmh3.hash('foo')") == -156908512


# -- your own code in more than one folder, and a failed start ----------------------------------------------------------


def test_a_local_interpreter_has_your_modules_from_every_folder_the_libraries_lead_to(tmp_path, monkeypatch):
    for name, source in {
        "services/shopservice/__init__.py": "import shopcommon\n\ndef rate():\n    return shopcommon.RATE\n",
        "shared/shopcommon/__init__.py": "RATE = 7\n",
    }.items():
        (tmp_path / name).parent.mkdir(parents=True)
        (tmp_path / name).write_text(source)
    monkeypatch.syspath_prepend(tmp_path / "services")
    monkeypatch.syspath_prepend(tmp_path / "shared")

    interpreter = dspy.LocalInterpreter()
    interpreter.provide(["shopservice"])
    try:
        assert interpreter.execute("import shopservice\nshopservice.rate()") == 7
    finally:
        interpreter.shutdown()


def test_a_folder_without_code_of_its_own_is_refused_for_the_sandbox(tmp_path, monkeypatch):
    (tmp_path / "shopspace").mkdir()
    (tmp_path / "shopspace" / "rates.py").write_text("RATE = 7\n")
    monkeypatch.syspath_prepend(tmp_path)

    for source in (None, '"""The shop."""\n\n__version__ = "1.0"\n'):  # no __init__.py, and one that defines nothing
        if source:
            (tmp_path / "shopspace" / "__init__.py").write_text(source)
        with pytest.raises(sandbox_bundle.SandboxBundleError, match=r"shopspace imports no code .* 'shopspace\.<module>'"):
            sandbox_bundle._library_plan({}, ("shopspace",))
    (tmp_path / "shopspace" / "__init__.py").write_text("")
    with pytest.raises(ImportError, match=r"Name the modules in it .* 'shopspace\.<module>'"):
        libraries.reference(["shopspace"])  # an optimizer would read nothing about it
    (tmp_path / "shopspace" / "__init__.py").unlink()
    _, _, sources = sandbox_bundle._library_plan({}, ("shopspace.rates",))
    assert [name for _, name in sources] == ["shopspace/rates.py"]


@deno_required
def test_a_start_that_failed_to_prepare_the_libraries_can_be_made_again(shop, monkeypatch):
    prepare = sandbox_bundle.prepare_libraries

    def fails(*args, **kwargs):
        raise sandbox_bundle.SandboxBundleError("timed out")

    interpreter = dspy.PythonInterpreter()
    interpreter.provide([shop])
    try:
        monkeypatch.setattr(sandbox_bundle, "prepare_libraries", fails)
        with pytest.raises(sandbox_bundle.SandboxBundleError, match="timed out"):
            interpreter.start()
        monkeypatch.setattr(sandbox_bundle, "prepare_libraries", prepare)
        assert interpreter.execute("from flexshop import vat_rate\nvat_rate('DE')") == 0.19
    finally:
        interpreter.shutdown()


# -- what a name resolves to, and what comes with it --------------------------------------------------------------------


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A folder of installed packages behind a project's folder, both on the path."""
    for name in ("site", "project"):
        (tmp_path / name).mkdir()
        monkeypatch.syspath_prepend(str(tmp_path / name))
    monkeypatch.setattr(sandbox_bundle, "_library_plans", {})
    yield tmp_path / "site", tmp_path / "project"
    for name in [name for name in sys.modules if name.split(".")[0].startswith("flexsite")]:
        del sys.modules[name]


def _sandboxed(names, code):
    interpreter = dspy.PythonInterpreter()
    interpreter.provide(names)
    with interpreter:
        return interpreter.execute(code)


def test_a_project_module_named_like_an_installed_package_is_the_projects(site):
    installed, project = site
    install(installed, "flexsite_utils", files={"flexsite_utils/__init__.py": "WHO = 'installed'\n"})
    write(project, {"flexsite_utils.py": "WHO = 'project'\n"})
    importlib.invalidate_caches()

    record = json.loads(libraries.describe(["flexsite_utils"]))
    assert record["requires"] == [] and "flexsite_utils.py" in record["sources"]["flexsite_utils"]
    _, files, own = sandbox_bundle._library_plan({}, ("flexsite_utils",))
    assert files == [] and [path.read_text() for path, _ in own] == ["WHO = 'project'\n"]
    interpreter = dspy.LocalInterpreter()
    interpreter.provide(["flexsite_utils"])
    with interpreter:
        assert interpreter.execute("import flexsite_utils\nflexsite_utils.WHO") == "project"


@deno_required
def test_a_sandbox_has_both_parts_of_a_namespace_an_installed_package_shares_with_the_project(site):
    installed, project = site
    install(installed, "flexsite_core", files={"flexsite/core/__init__.py": "RATE = 7\n"})
    write(project, {"flexsite/mine/__init__.py": "from flexsite.core import RATE\n\nDOUBLE = RATE * 2\n"})
    importlib.invalidate_caches()

    record = json.loads(libraries.describe(["flexsite.mine"]))
    assert record["requires"] == ["flexsite-core==1.0"]
    assert _sandboxed(["flexsite.mine"], "import flexsite.mine\nflexsite.mine.DOUBLE") == 14


def test_an_installed_package_gives_the_files_it_lists_and_not_the_projects(site):
    installed, project = site
    install(installed, "flexsite_pkg", files={"flexsite_pkg/__init__.py": "", "flexsite_tests/__init__.py": ""})
    write(project, {"flexsite_tests/__init__.py": "", "flexsite_tests/secret.py": "KEY = 1\n"})
    importlib.invalidate_caches()

    files = sandbox_bundle._files(importlib.metadata.distribution("flexsite_pkg"))
    assert sorted(name for _, name in files) == ["flexsite_pkg/__init__.py", "flexsite_tests/__init__.py"]
    assert all(path.is_relative_to(installed) for path, _ in files)


def test_a_required_extra_brings_what_it_requires(site):
    installed, _ = site
    install(installed, "flexsite_app", requires=["flexsite-model[mail]>=1", 'flexsite-dev; extra == "dev"'])
    install(installed, "flexsite_model", requires=['flexsite-mail; extra == "mail"', 'flexsite-docs; extra == "docs"'])
    for name in ("flexsite_mail", "flexsite_docs", "flexsite_dev"):
        install(installed, name)
    importlib.invalidate_caches()

    assert set(libraries.closure(["flexsite-app"])) == {"flexsite-app", "flexsite-model", "flexsite-mail"}


def test_a_wheel_brings_what_it_requires(site, tmp_path, monkeypatch, warnings_seen):
    installed, _ = site
    install(installed, "flexsite_helper")
    importlib.invalidate_caches()
    lock = {"numpy": {"depends": [], "file_name": "numpy.whl", "version": "2"}}
    monkeypatch.setattr(sandbox_bundle, "_distributions", lambda: [])
    built = wheel(tmp_path, requires=["flexsite-helper>=1", "numpy", "flexsite-gone", 'winonly; sys_platform == "win32"'])

    needed, files, _ = sandbox_bundle._library_plan(lock, (), sandbox_bundle._provided((built,)))
    assert "numpy" in needed and "flexsite_helper/__init__.py" in {name for _, name in files}
    assert "no build of flexsite-gone, which flexwheel can import" in warnings_seen.text


def test_a_library_gets_pyodides_build_of_a_package_asked_for_by_name(site, monkeypatch):
    installed, _ = site
    install(installed, "flexsite_helper")
    importlib.invalidate_caches()
    lock = {"flexsite-helper": {"depends": [], "file_name": "helper.whl", "version": "9"}}
    monkeypatch.setattr(sandbox_bundle, "_distributions", lambda: [])

    needed, files, _ = sandbox_bundle._library_plan(lock, ("flexsite_helper",))
    assert needed == [] and "flexsite_helper/__init__.py" in {name for _, name in files}
    needed, files, _ = sandbox_bundle._library_plan(lock, ("flexsite_helper",), (), ("flexsite-helper",))
    assert needed == ["flexsite-helper"] and files == []


def test_a_local_interpreter_has_packages_that_only_this_processes_path_has(site):
    installed, project = site
    install(installed, "flexsite_vendored", files={"flexsite_vendored.py": "RATE = 7\n"})
    write(project, {"flexsite_uses.py": "from flexsite_vendored import RATE\n"})
    importlib.invalidate_caches()

    interpreter = dspy.LocalInterpreter()
    interpreter.provide(["flexsite_uses"])
    with interpreter:
        assert interpreter.execute("import flexsite_uses\nflexsite_uses.RATE") == 7


def test_a_local_interpreter_does_not_start_without_a_library_it_cannot_import():
    interpreter = dspy.LocalInterpreter()
    interpreter.provide(["flexshop_not_installed_anywhere"])
    with pytest.raises(CodeInterpreterError, match="flexshop_not_installed_anywhere cannot be imported"):
        interpreter.start()


def test_a_projects_own_compiled_module_needs_a_wheel(site):
    _, project = site
    suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
    write(project, {"flexsite_fast/__init__.py": "from flexsite_fast._core import run\n", f"flexsite_fast/_core{suffix}": ""})
    importlib.invalidate_caches()
    with pytest.raises(sandbox_bundle.SandboxBundleError, match=r"always imports flexsite_fast\._core, compiled .*`pyodide build`"):
        sandbox_bundle._library_plan({}, ("flexsite_fast",))
    # Named on its own too, though this environment has it: a local worker can import it.
    with pytest.raises(sandbox_bundle.SandboxBundleError, match=r"flexsite_fast\._core cannot run in the Pyodide sandbox"):
        sandbox_bundle._library_plan({}, ("flexsite_fast._core",))
    assert libraries.missing(["flexsite_fast._core", "flexsite_fast._gone"]) == ["flexsite_fast._gone"]


def test_a_snapshot_changes_with_a_package_or_a_file_of_the_record(site):
    installed, project = site
    install(installed, "flexsite_dep")
    write(project, {"flexsite_app.py": "import flexsite_dep\n", "flexsite_other.py": "X = 1\n"})
    importlib.invalidate_caches()
    record = json.loads(libraries.describe(["flexsite_app"]))
    before = libraries.snapshot(record)
    write(project, {"flexsite_other.py": "X = 22\n"})
    assert libraries.snapshot(record) == before  # not of the record

    write(project, {"flexsite_app.py": "import flexsite_dep  # edited\n"})
    edited = libraries.snapshot(record)
    shutil.rmtree(installed / "flexsite_dep-1.0.dist-info")
    install(installed, "flexsite_dep", version="2.0")
    importlib.invalidate_caches()
    upgraded = libraries.snapshot(record)
    (project / "flexsite_app.py").unlink()
    assert len({str(found) for found in (before, edited, upgraded, libraries.snapshot(record))}) == 4


def test_the_reference_passes_over_a_name_that_fails_to_import(site):
    _, project = site
    write(project, {"flexsite_lazy.py": """
        __all__ = ["rate", "Plot"]


        def rate() -> float:
            return 0.19


        def __getattr__(name):
            raise ImportError(f"{name} needs a plotting package")
    """})
    importlib.invalidate_caches()
    reference = libraries.reference(["flexsite_lazy"])
    assert "def flexsite_lazy.rate() -> float" in reference and "Plot" not in reference


def test_a_project_module_named_like_the_standard_librarys_is_refused(site, monkeypatch):
    _, project = site
    write(project, {"profile.py": "WHO = 'project'\n"})
    spec = importlib.util.spec_from_file_location("profile", project / "profile.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "profile", module)
    with pytest.raises(ValueError, match="has the name of a standard library module"):
        dspy.Libraries([module])
    assert dspy.Libraries([json]).specs == ("json",)
