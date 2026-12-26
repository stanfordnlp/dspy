"""Archives the Deno runner starts Pyodide from, built once on the host under ``<dspy cache dir>/sandbox``.

Pyodide otherwise compiles every module it imports, its own standard library included, on every start. A Deno run
that executes no sandboxed code byte-compiles each archive once, so sandboxes start in a fraction of the time:

- ``stdlib.zip``: Pyodide's standard library, which every ``PythonInterpreter`` starts from. It depends only on the
  Pyodide release.
- ``dspy-<digest>.zip``, for sandboxes whose code imports dspy (``PythonInterpreter.provide_dspy``), which have no
  network to install packages with. It holds dspy and every package its installed metadata says it needs, each as
  this environment has it where it can (``_origin``), otherwise as Pyodide builds it (checked against Pyodide's lock
  file), and the packages of Pyodide's ``PythonInterpreter(sandbox_packages=...)`` asks for, by default Pillow, for
  ``dspy.Image.to_pil``. The libraries an interpreter is given (``PythonInterpreter.provide``) add the installed
  packages they reach, and a warning names each of those whose version there differs from this environment's, and
  their wheels, unpacked as they are. There is one per set of sources, packages and wheels.
- ``dspy-<digest>-<stamp>.snap``: the memory of a sandbox that has installed that bundle and imported dspy, which a
  new one restores instead of doing both. There is one per bundle and standard library archive.
- ``dspy-libraries-<digest>.libs``: the Python source files of the user's own code that those libraries reach, and
  nothing else of it. They change far more often than dspy does, so they are an archive of their own, a few
  kilobytes that a sandbox unpacks after it starts: editing one of them rebuilds neither the bundle nor its snapshot.

``DSPY_SANDBOX_CACHE=0`` or ``PythonInterpreter(sandbox_cache=False)`` turns the cache off, for environments where
writing files is unwelcome: nothing is written under the cache directory. Pyodide then starts from its own standard
library, and a sandbox that imports dspy, which needs the bundle, gets one built in a temporary directory of the
process, removed when it exits, and no snapshot.
"""

from __future__ import annotations

import atexit
import contextlib
import fnmatch
import functools
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
from pathlib import Path

from dspy.primitives import libraries as _libraries
from dspy.primitives.deno_utils import deno_subprocess_env
from dspy.utils.caching import DSPY_CACHEDIR
from dspy.utils.exceptions import DSPyError

logger = logging.getLogger(__name__)


def _pinned_pyodide(runner: Path = Path(__file__).parent / "runner.js") -> str | None:
    """The Pyodide release runner.js imports, where it is pinned: upgrading Pyodide there also moves the cache.
    ``None`` where the runner can't be read, which then can't start an interpreter either, so that ``import dspy``
    still works there."""
    try:
        return re.search(r"npm:pyodide@([\w.-]+)/", runner.read_text()).group(1)
    except (OSError, AttributeError):
        return None


PYODIDE_VERSION = _pinned_pyodide()
_CDN = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/"
# Bump when the bundle layout changes.
_FORMAT = 3
# dspy's package data, as pyproject.toml's [tool.setuptools.package-data] declares it for builds, relative to the
# package. A checkout outside a git work tree still bundles it, with its Python source.
_DSPY_PACKAGE_DATA = (
    "primitives/*.js",
    "clients/model_metadata/snapshot.json.gz",
    "clients/model_metadata/LICENSE",
    "clients/model_metadata/provenance.json",
    "_vendor/lm15-LICENSE",
    "_vendor/lm15-provenance.txt",
    "_vendor/UPDATING.md",
    "_vendor/lm15/py.typed",
)
_COMPILED = {".so", ".pyd", ".dylib"}
_lock = threading.Lock()
_failed: dict[tuple, tuple[str, float]] = {}
_RETRY_AFTER = 60.0
_refused: set[str] = set()  # snapshots a sandbox of this process could not restore


class SandboxBundleError(DSPyError):
    """A sandbox archive could not be prepared (for example, the dspy bundle offline before its first download)."""


def sandbox_cache_env_enabled() -> bool:
    """Whether interpreters may write the sandbox cache, unless ``DSPY_SANDBOX_CACHE`` turns it off (``0``,
    ``false``, ``no`` or ``off``)."""
    return os.environ.get("DSPY_SANDBOX_CACHE", "").strip().lower() not in ("0", "false", "no", "off")


@functools.cache
def scratch_root() -> Path:
    """A temporary directory of this process for the dspy bundle when the cache is off, removed when it exits."""
    root = Path(tempfile.mkdtemp(prefix="dspy-sandbox-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    return root


def bundle_root() -> Path:
    return Path(DSPY_CACHEDIR) / "sandbox" / f"pyodide-{PYODIDE_VERSION}"


def prepare_stdlib(deno_command: list[str], deno_dir: str | None, runner: str) -> Path:
    """Return the byte-compiled standard library, building it if it is missing. Thread-safe."""
    with _lock:
        return _guarded(_prepare_stdlib, tuple(deno_command), deno_dir, runner)


def prepare_bundle(
    deno_command: list[str],
    deno_dir: str | None,
    runner: str,
    root: Path | None = None,
    packages: tuple[str, ...] = (),
    libraries: tuple[str, ...] = (),
    wheels: tuple[Path, ...] = (),
) -> Path:
    """Return the dspy bundle for the current sources, with ``packages`` of Pyodide's and what they need, the
    installed packages the ``libraries`` (modules of this environment) reach, and the ``wheels`` (files built for this
    Pyodide), building it in ``root`` (by default the cache) if it is missing. ``prepare_libraries`` has the source
    files they reach. Thread-safe."""
    packages = tuple(sorted({_normalize(name) for name in packages}))  # one bundle, whatever their order or spelling
    libraries = tuple(sorted(set(libraries)))
    wheels = tuple(sorted({Path(wheel) for wheel in wheels}))
    with _lock:
        # Raised past _guarded: a name Pyodide doesn't have is a mistake to fix, not a bundle to start without.
        unknown = [name for name in packages if name not in _guarded(_pyodide_lock, deno_dir)]
        if unknown:
            raise ValueError(
                f"Pyodide {PYODIDE_VERSION} has no package named {', '.join(map(repr, unknown))}. sandbox_packages "
                f"takes names from https://pyodide.org/en/{PYODIDE_VERSION}/usage/packages-in-pyodide.html"
            )
        if wheels:
            # Raised past _guarded too: a wheel this Pyodide cannot install is a declaration to fix.
            _check_wheels(_guarded(_pyodide_lock, deno_dir), wheels)
        if libraries or wheels:
            # Raised past _guarded too: a library the sandbox cannot have is a declaration to fix.
            _library_plan(_guarded(_pyodide_lock, deno_dir), libraries, _provided(wheels), packages)
        return _guarded(
            _prepare_bundle, tuple(deno_command), deno_dir, runner, root or bundle_root(), packages, libraries, wheels
        )


def prepare_libraries(
    deno_command: list[str],
    deno_dir: str | None,
    runner: str,
    libraries: tuple[str, ...],
    root: Path | None = None,
    wheels: tuple[Path, ...] = (),
    packages: tuple[str, ...] = (),
) -> Path | None:
    """Return the archive of the source files of the user's own code that ``libraries`` (modules of this environment)
    reach, besides what the ``wheels`` install, building it in ``root`` (by default the cache) if it is missing, or
    ``None`` if they reach none. ``packages`` are the bundle's (``prepare_bundle``). Thread-safe."""
    packages = tuple(sorted({_normalize(name) for name in packages}))
    libraries = tuple(sorted(set(libraries)))
    provided = _provided(tuple(sorted({Path(wheel) for wheel in wheels})))
    with _lock:
        # Raised past _guarded, as in prepare_bundle.
        _, _, sources = _library_plan(_guarded(_pyodide_lock, deno_dir), libraries, provided, packages)
        if not sources:
            return None
        return _guarded(
            _prepare_libraries, tuple(deno_command), deno_dir, runner, root or bundle_root(), libraries, provided, packages
        )


def prepare_snapshot(deno_command: list[str], deno_dir: str | None, runner: str, bundle: Path, stdlib: Path) -> Path:
    """Return the snapshot of a sandbox started from ``stdlib`` that has installed ``bundle`` and imported dspy,
    building it if it is missing. Thread-safe."""
    with _lock:
        return _guarded(_prepare_snapshot, tuple(deno_command), deno_dir, runner, Path(bundle), Path(stdlib))


def discard_snapshot(snapshot: str | Path) -> None:
    """Delete a snapshot a sandbox could not restore, so that the next process builds a new one. This one builds no
    other in its place."""
    _refused.add(Path(snapshot).name)
    Path(snapshot).unlink(missing_ok=True)


@functools.cache
def sandbox_modules() -> frozenset[str]:
    """The top-level modules the dspy bundle provides, by this environment's metadata."""
    return frozenset(top for dist in _distributions() for top in _top_level(dist))


def _guarded(prepare, *args):
    # The archives are checked on every call, so a cleared cache gets rebuilt. A failed build is retried only after
    # _RETRY_AFTER seconds: callers in between fail fast (or fall back) instead of each paying for another attempt,
    # and a long-running process recovers once the cause, like a network outage, goes away.
    key = (prepare.__name__, *args)
    failed = _failed.get(key)
    if failed is not None and time.monotonic() - failed[1] < _RETRY_AFTER:
        raise SandboxBundleError(failed[0])
    try:
        result = prepare(*args)
    except Exception as e:
        message = str(e) if isinstance(e, SandboxBundleError) else f"Preparing the Pyodide sandbox failed: {e}"
        _failed[key] = (message, time.monotonic())
        if isinstance(e, SandboxBundleError):
            raise
        raise SandboxBundleError(message) from e
    _failed.pop(key, None)
    return result


def _prepare_stdlib(deno_command: tuple[str, ...], deno_dir: str | None, runner: str) -> Path:
    target = bundle_root() / "stdlib.zip"
    if not target.exists():
        _build(deno_command, deno_dir, runner, target, "--dspy-build")
    return target


def _prepare_bundle(
    deno_command: tuple[str, ...],
    deno_dir: str | None,
    runner: str,
    root: Path,
    packages: tuple[str, ...] = (),
    libraries: tuple[str, ...] = (),
    given: tuple[Path, ...] = (),
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    # The digest covers the wheels and the files, so each set of packages, libraries and wheels has its own. A wheel
    # given by name and version could be rebuilt with other code: its contents are in the digest.
    wheels, files = _contents(root, deno_dir, packages, libraries, given)
    stamp = [
        _FORMAT,
        PYODIDE_VERSION,
        wheels,
        [(wheel.name, _libraries.wheel_digest(wheel)) for wheel in given],
        [(name, path.stat().st_size, path.stat().st_mtime_ns) for path, name in files],
    ]
    target = root / f"dspy-{hashlib.sha256(json.dumps(stamp).encode()).hexdigest()[:16]}.zip"
    if target.exists():
        os.utime(target)  # in use: keep it from being pruned
        return target
    source = root / f"source.{os.getpid()}.{threading.get_ident()}.zip"
    try:
        with zipfile.ZipFile(source, "w") as archive:
            for wheel in [root / name for name in wheels] + list(given):  # a wheel is installed by unpacking it
                with zipfile.ZipFile(wheel) as contents:
                    for item in contents.infolist():
                        archive.writestr(item, contents.read(item))
            for path, name in files:
                archive.write(path, name)
        _build(deno_command, deno_dir, runner, target, "--dspy-build", {"--dspy-build-from": source})
    finally:
        source.unlink(missing_ok=True)
    _prune(root, keep=target)
    return target


def _prepare_libraries(
    deno_command: tuple[str, ...],
    deno_dir: str | None,
    runner: str,
    root: Path,
    libraries: tuple[str, ...],
    provided: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (),
    packages: tuple[str, ...] = (),
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _, _, sources = _library_plan(_pyodide_lock(deno_dir), libraries, provided, packages)
    stamp = [_FORMAT, PYODIDE_VERSION, [(name, path.stat().st_size, path.stat().st_mtime_ns) for path, name in sources]]
    target = root / f"dspy-libraries-{hashlib.sha256(json.dumps(stamp).encode()).hexdigest()[:16]}.libs"
    if target.exists():
        os.utime(target)  # in use: keep it from being pruned
        return target
    source = root / f"source.{os.getpid()}.{threading.get_ident()}.zip"
    try:
        with zipfile.ZipFile(source, "w") as archive:
            for path, name in sources:
                archive.write(path, name)
        _build(deno_command, deno_dir, runner, target, "--dspy-build", {"--dspy-build-from": source})
    finally:
        source.unlink(missing_ok=True)
    _prune(root, keep=target)
    return target


def _prepare_snapshot(
    deno_command: tuple[str, ...], deno_dir: str | None, runner: str, bundle: Path, stdlib: Path
) -> Path:
    # The snapshot's memory refers to the standard library archive, so a rebuilt one needs a new snapshot. A new runner
    # or dspy source already makes a new bundle.
    stamp = hashlib.sha256(json.dumps([stdlib.stat().st_size, stdlib.stat().st_mtime_ns]).encode()).hexdigest()[:8]
    target = bundle.with_name(f"{bundle.stem}-{stamp}.snap")
    if target.name in _refused:
        raise SandboxBundleError(f"A sandbox could not restore {target.name}")
    if target.exists():
        os.utime(target)  # in use: keep it from being pruned
        return target
    inputs = {"--dspy-stdlib": stdlib, "--dspy-bundle": bundle}
    _build(deno_command, deno_dir, runner, target, "--dspy-build-snapshot", inputs)
    _prune(bundle.parent, keep=target)
    return target


def _build(
    deno_command: tuple[str, ...],
    deno_dir: str | None,
    runner: str,
    target: Path,
    mode: str,
    inputs: dict[str, Path] | None = None,
):
    """Have the runner write ``target``: with ``--dspy-build``, the byte-compiled archive of ``--dspy-build-from``
    (by default Pyodide's standard library), and with ``--dspy-build-snapshot``, a snapshot. ``inputs`` maps the
    runner's flags to the archives it reads. The run executes no sandboxed code and may write only a temporary file,
    which then replaces ``target``."""
    inputs = inputs or {}
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    args = [
        *deno_command,
        f"--allow-read={','.join(str(p) for p in (deno_dir, runner, *inputs.values()) if p)}",
        f"--allow-write={temp}",
        runner,
        "",
        *([f"--dspy-deno-dir={deno_dir}"] if deno_dir else []),
        *(f"{flag}={path}" for flag, path in inputs.items()),
        f"{mode}={temp}",
    ]
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=600, env=deno_subprocess_env())
        if result.returncode != 0:
            raise SandboxBundleError(f"Building a Pyodide sandbox archive failed:\n{result.stdout}\n{result.stderr}")
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def _contents(
    root: Path,
    deno_dir: str | None,
    packages: tuple[str, ...],
    libraries: tuple[str, ...] = (),
    given: tuple[Path, ...] = (),
) -> tuple[list[str], list[tuple[Path, str]]]:
    """The Pyodide wheels and the files of this environment that make up the bundle, next to the ``given`` wheels."""
    lock, needed, files = _plan(deno_dir, packages)
    if _planned_at.setdefault((deno_dir, packages), _folder_times(files)) != _folder_times(files):
        # A file was added, removed or renamed in a folder the plan lists files from: list them again.
        _plan.cache_clear()
        lock, needed, files = _plan(deno_dir, packages)
        _planned_at[deno_dir, packages] = _folder_times(files)
    more: list[str] = []
    provided = _provided(given)
    if libraries or provided:
        more, added, _ = _library_plan(lock, libraries, provided, packages)
        listed = {arcname for _, arcname in files}
        needed = sorted({*needed, *more})
        files = files + [(path, arcname) for path, arcname in added if arcname not in listed]
    # A package the bundle has from this environment, with its metadata, is installed: not from a wheel as well.
    copied = {
        _normalize(name.split("/")[0].removesuffix(".dist-info").rpartition("-")[0])
        for _, name in files
        if ".dist-info/" in name
    }
    needed = [name for name in needed if name not in copied]
    # A wheel installs its own files: one for a package the bundle has already would put two versions in one place.
    if clash := sorted({name for name, _, _ in provided} & {*copied, *needed}):
        raise SandboxBundleError(
            f"The sandbox already has {', '.join(clash)}, which dspy or the other libraries need: a wheel of it would "
            "replace that version. Leave the wheel out."
        )
    if more:  # what the libraries' code meets, except for the versions you asked for
        requested = _with_depends(lock, list(packages))
        _warn_of_versions(lock, [name for name in more if name not in copied and name not in requested])
    return [_fetch_wheel(root, lock[name], deno_dir) for name in needed], files


def _provided(wheels: tuple[Path, ...]) -> tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]:
    """What each wheel installs, its distribution and its top-level modules, which the libraries' plan then leaves to
    it, and what it requires, which the plan adds."""
    out = []
    for wheel in wheels:
        name, tops, requires = _libraries.wheel_contents(Path(wheel))
        out.append((name, tuple(tops), tuple(requires)))
    return tuple(sorted(out))


def _check_wheels(lock: dict, wheels: tuple[Path, ...]) -> None:
    """Refuse a wheel this Pyodide cannot install: one built for another platform, like the host's."""
    platforms = {info["file_name"].removesuffix(".whl").split("-")[-1] for info in lock.values()
                 if str(info.get("file_name", "")).endswith(".whl")} | {"any"}
    for wheel in wheels:
        platform = _libraries.wheel_platform(Path(wheel))
        if platform not in platforms:
            raise SandboxBundleError(
                f"{Path(wheel).name} is built for {platform}, and the sandbox runs Pyodide {PYODIDE_VERSION}, whose "
                f"wheels are built for {', '.join(sorted(platforms - {'any'}))}. Build it for this Pyodide with "
                "`pyodide build` (from the pyodide-build package) in the package's source."
            )


# The packages whose other version in the sandbox this process has warned of.
_warned: set[str] = set()


def _warn_of_versions(lock: dict, needed: list[str]) -> None:
    """Warn, once per package, of each Pyodide build the libraries reach whose version this environment has another
    of."""
    differ = []
    for name in needed:
        try:
            here = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
        there = lock[name].get("version")
        if here != there and name not in _warned:
            _warned.add(name)
            differ.append(f"{name} {there} ({here} here)")
    if differ:
        logger.warning(
            "The Pyodide sandbox has other versions than this environment of packages your libraries reach: %s. "
            "Pyodide %s has only these builds of them, or of a compiled package they need, so code there may behave "
            "differently. Install these versions here, or use an interpreter that runs this environment's Python, "
            "like dspy.LocalInterpreter.",
            ", ".join(differ),
            PYODIDE_VERSION,
        )


# The modification times of the folders each plan's files are in, when it was made.
_planned_at: dict[tuple[str | None, tuple[str, ...]], list[int | None]] = {}


def _folder_times(files: list[tuple[Path, str]]) -> list[int | None]:
    """The modification times of the folders the files are in, from each file's up to its package's own."""
    folders = {path.parents[level] for path, name in files for level in range(max(1, name.count("/")))}
    times = []
    for folder in sorted(folders):
        try:
            times.append(folder.stat().st_mtime_ns)
        except OSError:  # removed
            times.append(None)
    return times


@functools.cache
def _plan(deno_dir: str | None, packages: tuple[str, ...] = ()) -> tuple[dict, list[str], list[tuple[Path, str]]]:
    """Which packages come from Pyodide and which files from this environment, once per process and again when the
    files' folders change (see ``_contents``). The files' sizes and times are read on every call, so an edited file
    still makes a new bundle."""
    lock = _pyodide_lock(deno_dir)
    origins = _requested(lock, packages)
    shipped, files = list(packages), []
    for dist in _distributions():
        origin, _ = _origin(dist.metadata["Name"], lock, origins)
        if origin == "pyodide":
            shipped.append(dist.metadata["Name"])
        elif origin == "env":
            files += _files(dist) + _metadata_files(dist)
            shipped += _stdlib_parts(lock, dist.metadata["Name"])
    return lock, _with_depends(lock, shipped), files


def _requested(lock: dict, packages: tuple[str, ...]) -> dict[str, tuple[str | None, bool]]:
    """The ``_origin`` of the ``packages`` asked for by name, and of what they need: Pyodide's builds, even if this
    environment has its own."""
    origins: dict[str, tuple[str | None, bool]] = {}
    for name in _with_depends(lock, list(packages)):
        try:
            same = lock[name].get("version") == metadata.version(name)
        except metadata.PackageNotFoundError:  # not installed here: nothing to differ from
            same = True
        origins[name] = ("pyodide", same)
    return origins


def _stdlib_parts(lock: dict, name: str) -> list[str]:
    """The parts of the standard library Pyodide ships apart, like sqlite3 and ssl, that its build of ``name``
    depends on, which a copy of this environment's needs as well."""
    depends = lock.get(_normalize(name), {}).get("depends", [])
    return [part for part in depends if lock.get(_normalize(part), {}).get("package_type") == "cpython_module"]


def _origin(name: str, lock: dict, origins: dict[str, tuple[str | None, bool]]) -> tuple[str | None, bool]:
    """Where a sandbox gets this environment's distribution ``name`` from, and whether it has this environment's
    version there. It is a copy of this environment's files (``"env"``) if it is pure Python, has the metadata that
    tells the sandbox it is installed, is not too old for the packages of Pyodide that need it (``_outdated``), and
    everything it requires, at any depth, has the same version in the sandbox, so that it runs as it does here.
    Otherwise it is Pyodide's build (``"pyodide"``) if Pyodide ships one,
    else the copy anyway, or nothing (``None``) for compiled code Pyodide does not ship. ``origins`` keeps what is
    decided, by normalized name."""
    name = _normalize(name)
    if name not in origins:
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:  # not installed here: nothing to differ from
            return None, True
        origins[name] = ("env", True)  # while what it requires is decided, for a cycle back to it
        pure = bool(_files(dist))
        listed = bool(_metadata_files(dist))
        current = pure and listed and not _outdated(lock, dist)
        requires = _libraries.parse_requirements(dist.requires or ())
        if not (current and all(_origin(required, lock, origins)[1] for required, _ in requires)):
            if name in lock:
                origins[name] = ("pyodide", lock[name].get("version") == dist.version)
            else:
                origins[name] = ("env", True) if pure else (None, False)
    return origins[name]


def _outdated(lock: dict, dist: metadata.Distribution) -> bool:
    """Whether Pyodide has a newer version of ``dist`` that other packages of it depend on, and so may need."""
    def release(version: str) -> list[int]:
        return [int(number) for number in re.findall(r"\d+", version)[:4]]

    name = _normalize(dist.metadata["Name"])
    needed = any(name in map(_normalize, info.get("depends", ())) for info in lock.values())
    return needed and release(dist.version) < release(lock.get(name, {}).get("version") or "0")


def _with_depends(lock: dict, names: list[str]) -> list[str]:
    """Pyodide's packages ``names`` and what they depend on by Pyodide's lock file."""
    needed: list[str] = []
    names = list(names)
    while names:
        name = _normalize(names.pop())
        if name not in needed:
            needed.append(name)
            names += lock[name]["depends"]
    return sorted(needed)


# What each set of libraries adds to a sandbox, with what it was made from, to tell when to make it again (``_made_from``).
_library_plans: dict[tuple[tuple, tuple, tuple], tuple[tuple[list, list], tuple[list[str], list, list]]] = {}

# How to have a compiled package Pyodide does not ship in the sandbox, for the errors that meet one.
_BUILD_A_WHEEL = (
    "Build a wheel of it for Pyodide {version} with `pyodide build` (from the pyodide-build package) in its source and "
    "add the .whl file to the module's libraries, or use an interpreter that runs this environment's Python, like "
    "dspy.LocalInterpreter."
)


def _library_plan(
    lock: dict,
    libraries: tuple[str, ...],
    provided: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (),
    packages: tuple[str, ...] = (),
) -> tuple[list[str], list[tuple[Path, str]], list[tuple[Path, str]]]:
    """What the ``libraries`` (modules of this environment) add to a sandbox, going by what they reach
    (``dspy.primitives.libraries.reach``): to the bundle, the Pyodide packages and the files of this environment's
    pure-Python ones, and, for an archive of their own, the Python source files of the user's own code. Only code
    the libraries import is copied: a data file next to it may hold anything, so it stays on the host. A library
    that the sandbox cannot have raises a ``SandboxBundleError`` that says why, and so does a package it cannot have
    that importing a library always imports (``bound``). Any other package one of them imports that it cannot have
    is left out, with a warning: the import may be an optional one. What the ``provided`` wheels
    install (``_provided``) is theirs: a module of one is not looked for here, and neither is its distribution. What
    they require is added, as this environment or else Pyodide has it. The ``packages`` asked for are Pyodide's
    (``_requested``)."""
    key = (libraries, provided, packages)
    kept = _library_plans.get(key)
    if kept is not None and kept[0] == _made_from(kept[1]):
        return kept[1]
    from_wheels = {name for name, _, _ in provided}
    wheel_tops = {top for _, tops, _ in provided for top in tops}
    required = [requirement for _, _, requires in provided for requirement in requires]
    here = tuple(module for module in libraries if module.split(".")[0] not in wheel_tops)
    if absent := _libraries.missing(here):
        raise SandboxBundleError(
            f"{', '.join(absent)} cannot be imported in this environment, so the Pyodide sandbox cannot have it. "
            "Install it here, or use an interpreter whose own environment has it."
        )
    if bare := _libraries.hollow(here):
        raise SandboxBundleError(_libraries.NAME_ITS_MODULES.format(bare[0]))
    sources, tops = _libraries.reach(here, wheel_tops)  # a copy here of what a wheel installs would replace it
    providers = _libraries.providers()
    own = {_normalize(dist.metadata["Name"]) for dist in _distributions()}  # in the bundle already
    origins = {**_requested(lock, packages), **dict.fromkeys(from_wheels, ("wheel", True))}
    shipped: list[str] = []
    files: list[tuple[Path, str]] = []
    left_out = {top for top in tops if "." in top}  # the project's own compiled modules, built for this Python
    reached = _libraries.closure([*(name for top in tops for name in providers.get(top, ())), *required], from_wheels)
    for requirement in [*required, *(needed for dist in reached.values() for needed in dist.requires or ())]:
        marker = requirement.partition(";")[2]
        for name, _ in _libraries.parse_requirements([requirement]):
            if name in reached or name in from_wheels or (marker and "python" not in marker):
                continue  # one that is not installed here for another reason than Python's version is not needed
            if name in lock:
                shipped.append(name)
            elif requirement in required and not marker:
                left_out.add(name)
    for name, dist in reached.items():
        origin, _ = _origin(name, lock, origins)
        if origin == "pyodide":
            shipped.append(name)
        elif name in own:
            continue
        elif origin == "env":
            files += _files(dist) + _metadata_files(dist)
            shipped += _stdlib_parts(lock, name)
        else:
            left_out.add(name)
    declared = {module.split(".")[0] for module in here}
    refused = sorted(
        top for top in declared & tops
        if all(_normalize(name) in left_out for name in providers.get(top, ()))
    )
    if refused:
        raise SandboxBundleError(
            f"{', '.join(refused)} cannot run in the Pyodide sandbox: it has compiled code that Pyodide does not "
            f"ship. {_BUILD_A_WHEEL.format(version=PYODIDE_VERSION)}"
        )
    for module in here:  # without a package it always imports, a library cannot even be imported
        lacking = sorted(
            top for top in _libraries.bound([module], wheel_tops)
            if top in left_out or (providers.get(top) and all(_normalize(name) in left_out for name in providers[top]))
        )
        if lacking:
            raise SandboxBundleError(
                f"{module} cannot run in the Pyodide sandbox: it always imports {', '.join(lacking)}, compiled code "
                f"that Pyodide does not ship. {_BUILD_A_WHEEL.format(version=PYODIDE_VERSION)}"
            )
    if left_out:
        logger.warning(
            "The Pyodide sandbox has no build of %s, which %s can import: code that imports it there fails. If it is "
            "needed: %s",
            ", ".join(sorted(left_out)),
            ", ".join([*libraries, *sorted(from_wheels)]),
            _BUILD_A_WHEEL.format(version=PYODIDE_VERSION),
        )
    plan = _with_depends(lock, shipped), files, [(path, name) for name, path in sorted(sources.items())]
    _library_plans[key] = _made_from(plan), plan
    return plan


def _made_from(plan: tuple[list[str], list[tuple[Path, str]], list[tuple[Path, str]]]) -> tuple[list, list]:
    """What a library plan's lists depend on, as it is now. The source files it lists are those their own imports
    lead to, so their sizes and times tell when an import was added or dropped. A file added to, renamed in or
    removed from a folder it lists files of, the packages' among them, shows in the folder's time, as for the
    bundle's own files (``_folder_times``)."""
    sources = []
    for path, _ in plan[2]:
        try:
            stat = path.stat()
            sources.append((str(path), stat.st_size, stat.st_mtime_ns))
        except OSError:  # gone
            sources.append((str(path), 0, 0))
    return sources, _folder_times([*plan[1], *plan[2]])


def _metadata_files(dist: metadata.Distribution) -> list[tuple[Path, str]]:
    """What ``importlib.metadata`` reads a distribution's name, version, modules and entry points from."""
    return [
        (Path(dist.locate_file(file)), file.as_posix())
        for file in dist.files or ()
        if len(file.parts) == 2 and file.parts[0].endswith(".dist-info")
        and file.name in ("METADATA", "RECORD", "entry_points.txt", "top_level.txt")
        and Path(dist.locate_file(file)).is_file()
    ]


def _distributions() -> list[metadata.Distribution]:
    """dspy's distribution and every one it requires, at any depth, from this environment's metadata."""
    from dspy.utils.lazy_import import _detect_dspy_dist

    # The distribution that installed the dspy package, whatever its name (a fork, or a renamed release build).
    return list(_libraries.closure(metadata.packages_distributions().get("dspy") or [_detect_dspy_dist()]).values())


def _top_level(dist: metadata.Distribution) -> set[str]:
    """A distribution's top-level modules, from its own metadata."""
    listed = (dist.read_text("top_level.txt") or "").split() or [
        file.parts[0].removesuffix(".py") for file in dist.files or ()
        if file.suffix == ".py" and not file.parts[0].endswith((".dist-info", ".data"))
    ]
    tops = {top for top in listed if top.isidentifier() and not top.startswith("__")}  # not an editable install's finder
    return tops or {_normalize(dist.metadata["Name"]).replace("-", "_")}  # an editable install lists no modules


def _files(dist: metadata.Distribution) -> list[tuple[Path, str]]:
    """A pure-Python distribution's modules, from where they are imported here (the host's own dspy, be it a checkout
    or an install). An install's RECORD lists them when they are imported from it, otherwise they are found on disk. A
    compiled distribution is left out: Pyodide cannot run it."""
    out = []
    for top in sorted(_top_level(dist)):
        spec = importlib.util.find_spec(top)
        if spec is None:
            continue
        if spec.submodule_search_locations:
            places, name = [Path(place).resolve() for place in spec.submodule_search_locations], top
        elif spec.origin and spec.origin.endswith(".py"):
            places, name = [Path(spec.origin).resolve()], f"{top}.py"
        else:
            return []
        # A wheel install's RECORD lists each file (an egg-info's listing can be out of date).
        recorded = [file for file in dist.files or () if file.parts[0] == name] if dist.read_text("RECORD") else []
        where = places[0]
        # dspy itself is the one imported here, which may be a checkout rather than what is installed.
        if recorded and (top != "dspy" or Path(dist.locate_file(name)).resolve() in places):
            paths = [(Path(dist.locate_file(file)), file.as_posix()) for file in recorded]
        elif where.is_file():
            paths = [(where, name)]
        else:
            data = _DSPY_PACKAGE_DATA if top == "dspy" else ()
            paths = [(path, f"{top}/{path.relative_to(where).as_posix()}") for path in _shipped(where, data)]
        if any(path.suffix in _COMPILED for path, _ in paths):
            return []
        out += [(path, arcname) for path, arcname in paths
                if "__pycache__" not in path.parts and path.suffix != ".pyc"]
    return out


def _shipped(where: Path, data: tuple[str, ...] = ()) -> list[Path]:
    """The files of a package directory on disk to bundle: its Python source, unless git ignores it, and the other
    files git tracks, such as package data. Hidden files are left out. Outside a git work tree, so is anything but
    Python source and the declared package ``data`` (globs relative to ``where``), since local files like credentials
    may sit next to it. An installed package lists its own."""
    tracked, untracked = _git_files(where), _git_files(where, "--others", "--exclude-standard")
    shipped = []
    for path in sorted(where.rglob("*")):
        relative = path.relative_to(where)
        if not path.is_file() or any(part.startswith(".") for part in relative.parts):
            continue
        if tracked is None or untracked is None:
            keep = path.suffix == ".py" or any(fnmatch.fnmatchcase(relative.as_posix(), pattern) for pattern in data)
        else:
            keep = relative.as_posix() in tracked or (path.suffix == ".py" and relative.as_posix() in untracked)
        if keep:
            shipped.append(path)
    return shipped


def _git_files(where: Path, *options: str) -> set[str] | None:
    """The files below ``where`` that ``git ls-files`` lists with ``options``, or ``None`` outside a git work tree."""
    try:
        listed = subprocess.run(
            ["git", "-C", str(where), "ls-files", "-z", *options], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):  # no git
        return None
    return set(listed.stdout.split("\0")) - {""} if listed.returncode == 0 else None


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _prune(root: Path, keep: Path, count: int = 3, min_age: float = 3600) -> None:
    """Remove bundles and snapshots beyond the ``count`` most recently used of each that no process has used for
    ``min_age`` seconds, e.g. those built from earlier dspy sources. Other processes build and replace files here at
    the same time: their temporary files are left alone, a file that is gone by the time it is looked at is skipped,
    and pruning never fails the build it follows."""
    kinds: dict[str, list[tuple[float, Path]]] = {}
    for path in root.glob("dspy-*"):
        if path.suffix != ".tmp" and (used := _last_used(path)):
            kinds.setdefault(path.suffix, []).append((used, path))
    for found in kinds.values():
        found.sort(reverse=True)
        for _, old in [(used, path) for used, path in found if path != keep][count - 1 :]:
            # Read again right before: another process may have just taken it into use.
            if (used := _last_used(old)) and time.time() - used > min_age:
                with contextlib.suppress(OSError):
                    shutil.rmtree(old, ignore_errors=True) if old.is_dir() else old.unlink(missing_ok=True)


def _last_used(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:  # removed or replaced by another process meanwhile
        return None


@functools.cache
def _pyodide_lock(deno_dir: str | None) -> dict:
    local = _npm_dir(deno_dir) / "pyodide-lock.json" if deno_dir else None
    if local is not None and local.exists():
        data = local.read_text()
    else:
        data = _download(_CDN + "pyodide-lock.json").decode()
    return {_normalize(name): info for name, info in json.loads(data)["packages"].items()}


def _npm_dir(deno_dir: str) -> Path:
    return Path(deno_dir) / "npm" / "registry.npmjs.org" / "pyodide" / PYODIDE_VERSION


def _fetch_wheel(root: Path, info: dict, deno_dir: str | None) -> str:
    name = info["file_name"]
    target = root / name
    if not target.exists():
        cached = _npm_dir(deno_dir) / name if deno_dir else None
        data = cached.read_bytes() if cached is not None and cached.exists() else _download(_CDN + name)
        if hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise SandboxBundleError(f"{name} does not match the hash in Pyodide's lock file")
        temp = target.with_name(f"{name}.{os.getpid()}.{threading.get_ident()}.tmp")
        temp.write_bytes(data)
        os.replace(temp, target)
    return name


def _download(url: str) -> bytes:
    import requests

    # A transient connection failure should not poison the bundle's failure cache.
    # Retry only the download, before publishing any bytes or recording a failed build.
    for attempt in range(3):
        try:
            with requests.get(url, timeout=60) as response:
                response.raise_for_status()
                return response.content
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
