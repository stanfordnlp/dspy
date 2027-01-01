"""Libraries that code run by an interpreter may import, such as a ``dspy.Flex`` module's own: which they are
(``Libraries``), what they reach, what an environment resolves them to, and how their API reads.

Everything here uses only the standard library and describes the Python environment it runs in. The host uses
``reach`` to choose what a sandbox needs. ``describe``, ``verify`` and ``reference`` are run inside the interpreter
(``dspy.Flex`` does), so that the versions, file hashes and signatures are those of the code that will run: a Pyodide
sandbox has its own Python and its own builds of many packages, and a remote one may share nothing with the host.

A library is named by a module (``shopkit.pricing``) or, for one class or function of it, in the form of a packaging
entry point (``shopkit.cart:Cart``). An interpreter that installs packages also takes wheel files.
"""

from __future__ import annotations

import ast
import contextlib
import email
import enum
import functools
import hashlib
import importlib
import importlib.machinery
import importlib.metadata as metadata
import importlib.util
import inspect
import io
import json
import os
import re
import sys
import types
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

# The length of each library's API reference, in characters.
REFERENCE_CHARS = 8000


class Libraries:
    """What generated code may import, besides dspy and the standard library.

    ```python
    dspy.Libraries([shopkit, shopkit.cart.Cart, "shopkit.pricing", "wheels/fastcrc-1.0-....whl"])
    ```

    Each entry is a module, a class, a function, or the name of one (``"shopkit.pricing"``, ``"shopkit.cart:Cart"``).
    It can also be the path of a ``.whl`` file, for a compiled package that Pyodide does not have. Build one with
    ``pyodide build``. It adds its top-level modules to the list, unless you name the modules of it yourself.

    A module is given its libraries like its tools, and gives them to each interpreter before it starts. Code that needs
    your network, credentials or state should be a tool instead.
    """

    def __init__(self, libraries: Iterable[Any] = ()) -> None:
        if isinstance(libraries, Libraries):
            specs, wheels = list(libraries.specs), list(libraries.wheels)
        elif isinstance(libraries, (str, os.PathLike)) or not isinstance(libraries, Iterable):
            raise TypeError(f"Libraries takes a list, like [{libraries!r}]")
        else:
            specs, wheels = [], []
            for library in libraries:
                if isinstance(library, os.PathLike) or (isinstance(library, str) and library.endswith(".whl")):
                    wheels.append(_wheel_file(library))
                else:
                    specs.append(spec_of(library))
            named = {module_of(spec).split(".")[0] for spec in specs}
            specs += [module for wheel in wheels for module in _wheel_modules(wheel, named)]
        self.specs: tuple[str, ...] = tuple(dict.fromkeys(specs))
        self.wheels: tuple[Path, ...] = tuple(dict.fromkeys(wheels))

    @property
    def modules(self) -> tuple[str, ...]:
        """The modules the libraries are imported from, each once."""
        return tuple(dict.fromkeys(module_of(spec) for spec in self.specs))

    def declaration(self) -> list[str]:
        """The libraries as a module saves them with its state: each spec, and each wheel by the name of what it
        installs, as in ``shopkit.whl``. Which libraries they are is part of the task; their versions are not
        (``describe``, ``wheel_changes``)."""
        return [*self.specs, *(f"{wheel_name(wheel.name)}.whl" for wheel in self.wheels)]

    def beyond(self, others: Libraries) -> list[str]:
        """Those of the libraries that an interpreter given ``others`` does not have, as they were given."""
        return [spec for spec in self.specs if spec not in others.specs and not _leads_to(others.modules, module_of(spec))] + [
            wheel.name for wheel in self.wheels if wheel not in others.wheels
        ]

    def __or__(self, other: Libraries) -> Libraries:
        return Libraries([*self.specs, *other.specs, *self.wheels, *other.wheels])

    def __bool__(self) -> bool:
        return bool(self.specs or self.wheels)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Libraries) and (self.specs, self.wheels) == (other.specs, other.wheels)

    def __hash__(self) -> int:
        return hash((self.specs, self.wheels))

    def __repr__(self) -> str:
        return f"Libraries({[*self.specs, *(str(wheel) for wheel in self.wheels)]!r})"


def spec_of(library: Any) -> str:
    """How code names ``library``: a module's name, or ``module:qualified.name`` for a class or function of one."""
    if isinstance(library, str):
        module, _, attribute = library.partition(":")
        named = all(part.isidentifier() for part in module.split("."))
        if not named or (":" in library and not all(part.isidentifier() for part in attribute.split("."))):
            raise ValueError(
                f"{library!r} does not name a library: use a module's name, like 'shopkit.pricing', or "
                "'module:name' for a class or function of it."
            )
        return library
    if isinstance(library, types.ModuleType):
        _refuse_standard_name(library.__name__)
        return library.__name__
    module, name = getattr(library, "__module__", None), getattr(library, "__qualname__", None)
    if not (inspect.isclass(library) or inspect.isroutine(library)) or not isinstance(module, str) or not isinstance(name, str):
        raise TypeError(
            f"libraries takes modules, classes and functions, or their names, not {library!r}. An object with "
            "state, like a client, stays on the host: pass what the code may call on it as tools."
        )
    found: Any = sys.modules.get(module)
    for part in name.split("."):
        found = getattr(found, part, None)
    if module == "__main__" or (found is not library and found != library):  # a bound method is made anew each time
        raise ValueError(
            f"{name} cannot be imported from {module}, so an interpreter cannot import it either. Define it in a "
            "module that can be imported."
        )
    _refuse_standard_name(module)
    return f"{module}:{name}"


def _refuse_standard_name(module: str) -> None:
    """Refuse a project's module named like one of the standard library, which an interpreter would import instead."""
    top = module.split(".")[0]
    file = getattr(sys.modules.get(top), "__file__", None)
    if top not in sys.stdlib_module_names or not file:
        return
    if not Path(file).resolve().is_relative_to(Path(os.__file__).resolve().parent):
        raise ValueError(
            f"{file} has the name of a standard library module, which an interpreter imports instead. Rename it."
        )


def module_of(spec: str) -> str:
    """The module a library's spec imports."""
    return spec.partition(":")[0]


def import_line(spec: str) -> str:
    """How code imports the library ``spec`` names, as one line: ``import shopkit``, or ``from shopkit.cart import
    Cart`` for a class or function of a module."""
    module, _, attribute = spec.partition(":")
    return f"from {module} import {attribute.split('.')[0]}" if attribute else f"import {module}"


def _wheel_file(path: str | os.PathLike) -> Path:
    found = Path(path).expanduser().resolve()
    parts = found.name.removesuffix(".whl").split("-")
    if found.suffix != ".whl" or len(parts) not in (5, 6):
        raise ValueError(f"{path} is not named as a wheel is, like 'shopkit-1.0-py3-none-any.whl'.")
    if not found.is_file():
        raise FileNotFoundError(f"The wheel {path} is not there.")
    return found


def wheel_platform(wheel: Path) -> str:
    """The platform a wheel was built for, by its file name: ``any`` for pure Python."""
    return wheel.name.removesuffix(".whl").split("-")[-1]


def wheel_name(file_name: str) -> str:
    """The distribution a wheel installs, by its file name, normalized."""
    return normalize(file_name.split("-")[0])


def wheel_changes(recorded: dict[str, str], wheels: Iterable[Path]) -> list[str]:
    """How ``wheels`` differ from those ``recorded``, each a file name with its ``wheel_digest``, in words. A wheel
    stands for the recorded one that installs the same distribution, whatever its version."""
    given = {wheel_name(wheel.name): wheel for wheel in wheels}
    changes = []
    for name, was in recorded.items():
        wheel = given.get(wheel_name(name))
        if wheel is None or not wheel.is_file():
            changes.append(f"{name} is gone")
        elif wheel_digest(wheel) != was:
            changes.append(f"{name} changed" if wheel.name == name else f"{wheel.name}, was {name}")
    return changes


def _wheel_modules(wheel: Path, named: set[str]) -> list[str]:
    """The top-level modules that a wheel stands for: none if one of them is among those ``named``, else the one named
    like its distribution, or else its public ones. A package whose import brings no code is refused, as a project's
    own is (``hollow``): neither a model nor an optimizer would learn what is in it."""
    name, tops, _ = wheel_contents(wheel)
    if named.intersection(tops):
        return []
    modules = [top for top in tops if normalize(top) == name] or [top for top in tops if not top.startswith("_")]
    with zipfile.ZipFile(wheel) as archive:
        code = [name for name in archive.namelist() if name.endswith((".py", ".so"))]
        for module in modules:
            init = f"{module}/__init__.py"
            others = any(name.startswith(f"{module}/") and name != init for name in code)
            if others and (init not in code or _defines_nothing(zipfile.Path(archive, init))):
                raise ValueError(f"{wheel.name}: {NAME_ITS_MODULES.format(module)}")
    return modules


def wheel_contents(wheel: Path) -> tuple[str, list[str], list[str]]:
    """The distribution a wheel installs, by normalized name, its top-level modules, and what it requires."""
    stat = wheel.stat()
    return _read_wheel(wheel, stat.st_size, stat.st_mtime_ns)


@functools.lru_cache(maxsize=64)
def _read_wheel(wheel: Path, size: int, modified: int) -> tuple[str, list[str], list[str]]:
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        info = next((name.split("/")[0] for name in names if name.endswith(".dist-info/METADATA")), None)
        if info is None:
            raise ValueError(f"{wheel.name} has no .dist-info/METADATA, so it is not a wheel.")
        listed = archive.read(f"{info}/top_level.txt").decode().split() if f"{info}/top_level.txt" in names else []
        requires = email.message_from_bytes(archive.read(f"{info}/METADATA")).get_all("Requires-Dist") or []
    if not listed:
        listed = sorted({
            name.split("/")[0].split(".")[0] if "/" not in name else name.split("/")[0]
            for name in names
            if not name.split("/")[0].endswith((".dist-info", ".data")) and (name.endswith((".py", ".so")) or "/" in name)
        })
    name = normalize(info.removesuffix(".dist-info").rpartition("-")[0])
    return name, [top for top in listed if top.isidentifier()], requires


def wheel_digest(wheel: Path) -> str:
    """A hash of a wheel's contents, which names what it installs better than its version does."""
    stat = wheel.stat()
    key = (str(wheel), stat.st_size, stat.st_mtime_ns)
    if key not in _digests:
        _digests[key] = hashlib.sha256(wheel.read_bytes()).hexdigest()
    return _digests[key]


_digests: dict[tuple[str, int, int], str] = {}


# -- what libraries reach ---------------------------------------------------------------------------------------------


def reach(modules: Iterable[str], elsewhere: Iterable[str] = ()) -> tuple[dict[str, Path], set[str]]:
    """What importing ``modules`` leads to in this environment, read from their source without importing them.

    Returns the source files of code that no installed package provides (a project's own), by their path relative
    to the folder of their top-level package, and the top-level names of the installed packages they import, with the
    full names of the project's own compiled modules.
    Imports are followed through the project's own files only: an installed package stands for itself and for what
    its metadata requires (``requirements``). An import inside a function counts. An import by a computed name is
    not seen: name such a module among ``modules``. An import of a top-level module that comes from ``elsewhere``,
    like a wheel, is passed over, even where this environment has a copy of it.
    """
    return _walk(modules, elsewhere, bound=False)


def bound(modules: Iterable[str], elsewhere: Iterable[str] = ()) -> set[str]:
    """The top-level names of the installed packages that importing ``modules`` always imports: those a module imports
    outside any function, ``if`` or ``try``, followed through the project's own modules the same way (see ``reach``).
    An import elsewhere may be an optional one; these are not."""
    return _walk(modules, elsewhere, bound=True)[1]


def _walk(modules: Iterable[str], elsewhere: Iterable[str], bound: bool) -> tuple[dict[str, Path], set[str]]:
    elsewhere = set(elsewhere)
    known = providers()
    tops: dict[str, tuple[bool, list[Path]]] = {}
    files: dict[str, Path] = {}
    packages: set[str] = set()
    seen: set[str] = set()
    todo = list(modules)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        parts = name.split(".")
        if parts[0] in elsewhere:
            continue
        if parts[0] not in tops:
            tops[parts[0]] = _resolve(parts[0], known)
        installed, roots = tops[parts[0]]
        own = 0  # how much of the name is the project's own code
        for depth in range(1, len(parts) + 1):  # importing a.b.c runs a and a.b first
            found = _source_file(roots, parts[:depth])
            if found is None:
                if depth == own + 1 and _compiled_file(roots, parts[:depth]):
                    packages.add(".".join(parts[:depth]))
                    own = depth
                continue
            own = depth
            key, path = found
            if key in files:
                continue
            files[key] = path
            module = ".".join(parts[:depth])
            todo += _imports(path, module if path.name == "__init__.py" else module.rpartition(".")[0], bound)
        if installed and own < min(2, len(parts)):  # in a shared namespace, ``acme.app`` can be yours and ``acme.core`` not
            packages.add(parts[0])
    return files, packages


def _resolve(top: str, providers: dict[str, list[str]]) -> tuple[bool, list[Path]]:
    """Whether an installed package provides the top-level module ``top`` here, and where the project's own code of it
    is, if any. It is both for a namespace that packages and the project share, and neither for the standard library,
    for dspy itself, which every interpreter of a dspy program has, and for a module that is not here."""
    if top in sys.stdlib_module_names or top == "dspy":
        return False, []
    try:
        spec = importlib.util.find_spec(top)
    except (ImportError, ValueError, AttributeError):
        spec = None
    places: list[Path] = []
    if spec is not None and spec.submodule_search_locations:
        places = [Path(location) for location in spec.submodule_search_locations]
    elif spec is not None and spec.origin and spec.origin.endswith(".py"):
        places = [Path(spec.origin)]
    packages = [metadata.distribution(name) for name in providers.get(top, ()) if not _from_directory(name)]
    theirs = {Path(package.locate_file(name)).resolve() for package in packages for name in (top, f"{top}.py")}
    own = [place for place in places if place.resolve() not in theirs]
    return bool(packages) and (not places or len(own) < len(places)), own


def _from_directory(distribution: str) -> bool:
    """Whether a distribution was installed from a local directory, like a project into its own environment: its
    version says nothing about the code, which is the project's own (PEP 610 records where an install came from)."""
    try:
        found = metadata.distribution(distribution)
        origin = json.loads(found.read_text("direct_url.json") or "{}")
    except (metadata.PackageNotFoundError, ValueError):
        return False
    if (found.read_text("INSTALLER") or "").strip() == "conda":  # it records the folder it built each package in
        return False
    return isinstance(origin, dict) and "dir_info" in origin


def providers() -> dict[str, list[str]]:
    """The installed distributions that provide each top-level module."""
    if sys.version_info >= (3, 11):
        return dict(metadata.packages_distributions())
    out: dict[str, list[str]] = {}  # before 3.11, packages_distributions misses distributions without a top_level.txt
    for dist in metadata.distributions():
        tops = set((dist.read_text("top_level.txt") or "").split()) or {
            file.parts[0] if len(file.parts) > 1 else file.stem
            for file in dist.files or ()
            if file.suffix == ".py" and not file.parts[0].endswith((".dist-info", ".data", ".egg-info"))
        }
        for top in tops:
            out.setdefault(top, []).append(dist.metadata["Name"])
    return out


def _source_file(roots: list[Path], parts: list[str]) -> tuple[str, Path] | None:
    """The source file of the module ``parts`` name, below the top-level module's ``roots``, with its path relative
    to the folder the top-level module is in."""
    for root in roots:
        if root.suffix == ".py":  # a top-level module in one file
            if len(parts) == 1:
                return root.name, root
            continue
        base = root.joinpath(*parts[1:])
        for path in (base / "__init__.py", base.with_suffix(".py")):
            if path.is_file() and (path.name == "__init__.py" or len(parts) > 1):
                return Path(parts[0], *path.relative_to(root).parts).as_posix(), path
    return None


def _compiled_file(roots: list[Path], parts: list[str]) -> bool:
    """Whether the module ``parts`` name is an extension module below ``roots``."""
    names = [parts[-1] + suffix for suffix in importlib.machinery.EXTENSION_SUFFIXES]
    return len(parts) > 1 and any(root.joinpath(*parts[1:-1], name).is_file() for root in roots for name in names)


def _imports(path: Path, package: str, bound: bool = False) -> list[str]:
    """The modules the source file at ``path`` imports, anywhere in it or, if ``bound``, where importing it always
    runs the import (``_always_run``), by their absolute names. What a ``from`` import names may be a module too, so
    each is listed as one."""
    try:
        tree = ast.parse(path.read_bytes())
    except (OSError, SyntaxError, ValueError):
        return []
    out: list[str] = []
    for node in _always_run(tree.body) if bound else ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            target = node.module
            if node.level:  # relative to the package the file is in
                base = package.split(".") if package else []
                base = base[: len(base) - node.level + 1]
                if not base:
                    continue
                target = ".".join([*base, node.module] if node.module else base)
            if target:
                out.append(target)
                out += [f"{target}.{alias.name}" for alias in node.names if alias.name != "*"]
    return out


def _always_run(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """The statements of a module's ``body`` that importing it always runs: those at its top level and in a class or
    ``with`` body there, not those in a function, an ``if``, a ``try`` or a loop."""
    for node in body:
        yield node
        if isinstance(node, (ast.ClassDef, ast.With, ast.AsyncWith)):
            yield from _always_run(node.body)


def missing(modules: Iterable[str]) -> list[str]:
    """Those of ``modules`` that this environment cannot import, going by its files and installed packages."""
    known = providers()
    absent = []
    for module in modules:
        parts = module.split(".")
        installed, roots = _resolve(parts[0], known)
        always = parts[0] in sys.stdlib_module_names or parts[0] == "dspy"  # every interpreter has these
        if not (installed or always or _exists(roots, parts) or _compiled_file(roots, parts)):
            absent.append(module)
    return absent


NAME_ITS_MODULES = "{0} imports no code of its own. Name the modules in it that the code may import, like '{0}.<module>'."


def hollow(modules: Iterable[str]) -> list[str]:
    """Those of ``modules`` that are a package of the project's whose import brings no code, where none of its modules
    is named either: a folder without an ``__init__.py``, or one whose ``__init__.py`` defines and imports nothing."""
    modules, known = list(modules), providers()
    out = []
    for module in modules:
        parts = module.split(".")
        installed, roots = _resolve(parts[0], known)
        if installed or any(other.startswith(f"{module}.") for other in modules):
            continue
        found = _source_file(roots, parts)
        if found is None:
            if _exists(roots, parts):
                out.append(module)
        elif found[1].name == "__init__.py" and _defines_nothing(found[1]):
            if any(path != found[1] for path in found[1].parent.rglob("*.py")):
                out.append(module)
    return out


def _defines_nothing(path: Path | zipfile.Path) -> bool:
    """Whether a source file has only comments, docstrings and private names, like ``__version__``."""
    try:
        body = ast.parse(path.read_bytes()).body
    except (OSError, SyntaxError, ValueError):
        return False
    return all(
        isinstance(node, (ast.Expr, ast.Pass))
        or (isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id.startswith("_") for t in node.targets))
        for node in body
    )


@functools.lru_cache(maxsize=256)
def _leads_to(modules: tuple[str, ...], module: str) -> bool:
    """Whether importing ``modules`` leads to all that importing ``module`` does."""
    (files, packages), (more_files, more_packages) = reach(modules), reach([module])
    return bool(more_files or more_packages) and more_files.keys() <= files.keys() and more_packages <= packages


def with_types(libraries: Libraries, types: Iterable[type]) -> Libraries:
    """``libraries`` with the module of each of ``types`` that is from one of their packages, where they do not lead to
    it themselves: importing a package does not import every module in it."""
    tops = {module.split(".")[0] for module in libraries.modules}
    modules = [t.__module__ for t in types if t.__module__.split(".")[0] in tops]
    if not modules:
        return libraries
    reached = reach(libraries.modules)[0].keys()
    return libraries | Libraries([module for module in modules if reach([module])[0].keys() - reached])


def requirements(tops: Iterable[str], required: Iterable[str] = ()) -> dict[str, str]:
    """The installed distributions that provide the top-level modules ``tops`` and those their metadata requires, at
    any depth, by normalized name, with the version each has here. dspy's own are left out: an interpreter has the
    dspy of its host, whose version dspy saves with every program. ``required`` adds those that requirements name."""
    known = providers()
    own = {normalize(name) for name in known.get("dspy", ())}
    names = [*(name for top in tops for name in known.get(top, ())), *required]
    return {name: dist.version for name, dist in closure(names, own).items()}


def closure(names: Iterable[str], skip: Iterable[str] = ()) -> dict[str, metadata.Distribution]:
    """The installed distributions that the requirements ``names`` name and every one those require, at any depth, by
    normalized name, but for those to ``skip`` and what only they require. One that is not installed is passed over:
    this platform does not need it."""
    skip, seen = set(skip), set()
    found: dict[str, metadata.Distribution] = {}
    todo = [required for name in names for required in parse_requirements([name])]
    while todo:
        name, extras = todo.pop()
        if name in skip or (name, extras) in seen:
            continue
        seen.add((name, extras))
        try:
            found[name] = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        todo += parse_requirements(found[name].requires or (), extras)
    return found


def parse_requirements(requirements: Iterable[str], extras: Iterable[str] = ()) -> list[tuple[str, frozenset[str]]]:
    """The distributions a distribution's ``requirements`` name when it is installed with ``extras``, each by its
    normalized name with the extras asked of it, as in ``pydantic[email]>=2``."""
    out = []
    for requirement in requirements:
        name, asked = re.match(r"\s*([\w.-]+)\s*(?:\[([^\]]*)\])?", requirement).groups()
        only_for = {normalize(extra) for extra in re.findall(r"\bextra\s*==\s*['\"]([^'\"]+)", requirement)}
        if not only_for or only_for & set(extras):
            asks = frozenset(normalize(extra.strip()) for extra in (asked or "").split(",") if extra.strip())
            out.append((normalize(name), asks))
    return out


def normalize(name: str) -> str:
    """A distribution's name as package indexes compare it."""
    return re.sub(r"[-_.]+", "-", name).lower()


# -- what an environment resolves them to -----------------------------------------------------------------------------


def describe(libraries: list[str], required: Iterable[str] = ()) -> str:
    """What the ``libraries`` (their specs) resolve to in this environment, as JSON: its Python version, each
    installed package they reach with its version, as a requirement (``name==version``), and a hash of each source
    file of a project's own code they reach. ``required`` adds packages, by the requirements of a wheel that is not
    installed here. Nothing is imported."""
    modules = [module_of(spec) for spec in libraries]
    if absent := missing(modules):
        raise ImportError(f"{', '.join(absent)} cannot be imported in this interpreter.")
    files, packages = reach(modules)
    sources: dict[str, dict[str, str]] = {}
    for key, path in sorted(files.items()):
        sources.setdefault(key.split("/")[0].removesuffix(".py"), {})[key] = _digest(path)
    return json.dumps({
        "python": _python(),
        "requires": sorted(f"{name}=={version}" for name, version in requirements(packages, required).items()),
        "sources": sources,
    })


def verify(record: dict[str, Any]) -> str:
    """What this environment has of what ``record`` (from ``describe``) lists, as JSON: its Python version, each
    package's version here, and each source file's hash here, ``None`` for one that is not here. Nothing is imported
    and no import is followed: a file that imports something new has changed itself."""
    versions: dict[str, str | None] = {}
    for requirement in record.get("requires") or ():
        name = requirement.partition("==")[0]
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    known = providers()
    hashes: dict[str, str | None] = {}
    for top, files in (record.get("sources") or {}).items():
        _, roots = _resolve(top, known)
        for key in files:
            path = _locate(roots, key)
            hashes[key] = _digest(path) if path is not None else None
    return json.dumps({"python": _python(), "versions": versions, "hashes": hashes})


def snapshot(record: dict[str, Any]) -> list[Any]:
    """What changes when something that ``record`` (from ``describe``) lists changes in this environment: each package's
    version, and each source file's size and time of change. Much cheaper than ``verify``, which tells what changed."""
    found: list[Any] = []
    for requirement in record.get("requires") or ():
        try:
            found.append(metadata.version(requirement.partition("==")[0]))
        except metadata.PackageNotFoundError:
            found.append(None)
    for top, files in (record.get("sources") or {}).items():
        _, roots = _resolve(top, {})  # which packages are installed takes long to list, and does not matter here
        for key in files:
            path = _locate(roots, key)
            stat = path.stat() if path is not None else None
            found.append((stat.st_size, stat.st_mtime_ns) if stat is not None else None)
    return found


def differences(
    record: dict[str, Any], python: str | None, versions: dict[str, Any], hashes: dict[str, Any], limit: int = 10
) -> list[str]:
    """How an environment with this ``python``, these ``versions`` of packages and ``hashes`` of source files differs
    from the libraries' part of ``record``, in words. At most ``limit`` files are named."""
    changes = []
    if python != record.get("python"):
        changes.append(f"Python is {python}, was {record.get('python')}")
    for requirement in record.get("requires") or ():
        name, _, was = requirement.partition("==")
        if versions.get(name) is None:
            changes.append(f"{name} is not installed")
        elif versions[name] != was:
            changes.append(f"{name} is {versions[name]}, was {was}")
    files: list[str] = []
    for top, recorded in (record.get("sources") or {}).items():
        gone = [key for key in recorded if hashes.get(key) is None]
        if recorded and len(gone) == len(recorded):
            changes.append(f"{top} cannot be found")
            continue
        files += [f"{key} is gone" for key in gone]
        files += [f"{key} changed" for key, was in recorded.items() if hashes.get(key) not in (None, was)]
    if len(files) > limit:
        files = [*files[:limit], f"and {len(files) - limit} more files"]
    return changes + files


def _exists(roots: list[Path], parts: list[str]) -> bool:
    """Whether the module ``parts`` name is below ``roots``: a source file, or a folder (a package without one)."""
    return _source_file(roots, parts) is not None or any(
        root.suffix != ".py" and root.joinpath(*parts[1:]).is_dir() for root in roots
    )


def _locate(roots: list[Path], key: str) -> Path | None:
    """The source file recorded as ``key``, its path relative to the folder of its top-level module."""
    for root in roots:
        path = root if root.suffix == ".py" else root.joinpath(*key.split("/")[1:])
        if path.is_file() and (root.suffix != ".py" or root.name == key):
            return path
    return None


def _digest(path: Path) -> str:
    # Line endings differ between checkouts of the same commit.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def _python() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


# -- how their API reads ----------------------------------------------------------------------------------------------


def reference(libraries: list[str]) -> str:
    """An API reference of the ``libraries`` (their specs) as this environment has them, for whoever writes code
    against them: how to import each, its docstring, and its public functions and classes with their signatures and
    the first paragraph of their docstrings. A library named as one class or function gets that one, in full."""
    parts, named = [], [module_of(spec) for spec in libraries]
    with contextlib.redirect_stdout(io.StringIO()):  # a library may print as it is imported
        for spec in libraries:
            module_name, _, attribute = spec.partition(":")
            try:
                module = importlib.import_module(module_name)
            except Exception as e:
                raise ImportError(f"{module_name} cannot be imported in this interpreter: {type(e).__name__}: {e}") from e
            if attribute:
                value: Any = module
                for name in attribute.split("."):
                    value = getattr(value, name)
                head = attribute.split(".")[0]
                lines = [f"from {module_name} import {head}", *_api(attribute, value, doc_chars=4000)]
                title = f"{module_name}.{attribute}"
            else:
                lines = [f"import {module_name}", *_comment(_doc(module, 4000))]
                for name in _public_names(module):
                    try:
                        value = getattr(module, name)
                    except Exception:  # one it imports when asked for, from a package that is not here
                        continue
                    lines.extend(_api(f"{module_name}.{name}", value))
                if len(lines) == 1 and hasattr(module, "__path__"):  # a package that says nothing of what is in it
                    if not any(other.startswith(f"{module_name}.") for other in named):
                        raise ImportError(NAME_ITS_MODULES.format(module_name))
                title = module_name
            parts.append(f"### {title}{_version(module_name)}\n\n{_truncate(lines, REFERENCE_CHARS)}")
    return "\n\n".join(parts)


def _version(module: str) -> str:
    """The version of the installed package that provides ``module``, to follow its name, if one does."""
    parts, known = module.split("."), providers()
    installed, roots = _resolve(parts[0], known)
    if not installed or _exists(roots, parts):
        return ""
    names = known[parts[0]]
    with contextlib.suppress(metadata.PackageNotFoundError):
        return f" {metadata.version(names[0])}" if len(names) == 1 else ""
    return ""


def _public_names(module: types.ModuleType) -> list[str]:
    if isinstance(listed := getattr(module, "__all__", None), (list, tuple)):
        return [name for name in listed if isinstance(name, str) and not name.startswith("__")]
    root = module.__name__.split(".")[0]
    assigned = _assigned_names(module)
    names = []
    for name, value in vars(module).items():
        if name.startswith("_") or isinstance(value, types.ModuleType):
            continue
        # What the module defines, not what it imported from elsewhere (``import json``, ``from typing import Any``).
        if callable(value):
            defined_in = getattr(value, "__module__", None)
            if isinstance(defined_in, str) and defined_in.split(".")[0] == root:
                names.append(name)
        elif assigned is None or name in assigned:
            names.append(name)
    return names


def _assigned_names(module: types.ModuleType) -> set[str] | None:
    """The names the module's own source assigns at its top level, or ``None`` without source."""
    try:
        tree = ast.parse(inspect.getsource(module))
    except (OSError, TypeError, SyntaxError):
        return None
    names = set()
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        names |= {target.id for target in targets if isinstance(target, ast.Name)}
    return names


def _api(qualified: str, value: Any, doc_chars: int = 800) -> list[str]:
    if inspect.isclass(value):
        lines = [f"class {qualified}{_signature(value, returns=False)}", *_comment(_doc(value, doc_chars), "    ")]
        if issubclass(value, enum.Enum):
            lines.append(f"    # members: {', '.join(member.name for member in value)}")
            return lines
        attributes, elsewhere = _interface(value)
        if elsewhere:  # what those give it is theirs to document
            lines.append(f"    # inherits from {', '.join(elsewhere)}")
        for name, attribute in attributes.items():
            function = attribute.__func__ if isinstance(attribute, (staticmethod, classmethod)) else attribute
            if name.startswith("_") or not callable(function):
                continue
            lines.append(f"    def {name}{_signature(function, drop_self=not isinstance(attribute, staticmethod))}")
            lines.extend(_comment(_doc(function, doc_chars), "        "))
        return lines
    if callable(value):
        return [f"def {qualified}{_signature(value)}", *_comment(_doc(value, doc_chars), "    ")]
    try:
        text = repr(value)
    except Exception:
        return []
    return [f"{qualified} = {text if len(text) <= 80 else text[:77] + '...'}"]


def _interface(cls: type) -> tuple[dict[str, Any], list[str]]:
    """What a class has as its library defines it: its own attributes and those of its bases in the same library,
    where the class nearest to it wins, and the names of the classes from elsewhere that those derive from."""
    library = (cls.__module__ or "").split(".")[0]
    attributes: dict[str, Any] = {}
    elsewhere: list[str] = []
    for base in cls.__mro__:
        if base is object or (base.__module__ or "").split(".")[0] != library:
            continue
        for name, attribute in vars(base).items():
            attributes.setdefault(name, attribute)
        for parent in base.__bases__:
            if parent is object or (parent.__module__ or "").split(".")[0] == library:
                continue
            named = parent.__qualname__ if parent.__module__ == "builtins" else f"{parent.__module__}.{parent.__qualname__}"
            if named not in elsewhere:
                elsewhere.append(named)
    return attributes, elsewhere


def _signature(value: Any, drop_self: bool = False, returns: bool = True) -> str:
    try:
        signature = inspect.signature(value, eval_str=True)
    except Exception:
        try:
            signature = inspect.signature(value)
        except (TypeError, ValueError):
            return "(...)"
    parameters = list(signature.parameters.values())
    if drop_self and parameters and parameters[0].name in ("self", "cls"):
        signature = signature.replace(parameters=parameters[1:])
    if not returns:
        signature = signature.replace(return_annotation=inspect.Signature.empty)
    return str(signature)


def _doc(value: Any, limit: int = 800) -> str:
    """The docstring it defines itself (not one inherited from ``object``), cut at ``limit`` characters."""
    doc = (value.__doc__ if isinstance(value.__doc__, str) else "") if not inspect.ismodule(value) else value.__doc__
    doc = inspect.cleandoc(doc or "")
    return doc if len(doc) <= limit else doc[: limit - 3].rstrip() + "..."


def _comment(text: str, indent: str = "") -> list[str]:
    return [f"{indent}# {line}".rstrip() for line in text.splitlines()]


def _truncate(lines: list[str], max_chars: int) -> str:
    out, size = [], 0
    for index, line in enumerate(lines):
        if size + len(line) + 1 > max_chars:
            out.append(
                f"# ... {len(lines) - index} more lines. Name a class or a function among the libraries to have "
                "it documented in full."
            )
            break
        out.append(line)
        size += len(line) + 1
    return "\n".join(out)
