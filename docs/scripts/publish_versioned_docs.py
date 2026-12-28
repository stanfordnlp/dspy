#!/usr/bin/env python3
"""Publish a prebuilt documentation site through Zensical's Mike version store."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from contextlib import contextmanager
from html import escape
from pathlib import Path

RELEASE_VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?$")
STABLE_VERSION = re.compile(r"^\d+\.\d+\.\d+$")
DEFAULT_BRANCH = "versioned-docs"
LEGACY_REDIRECTS_MANIFEST = ".dspy-legacy-redirects.json"
VERSION_PATH = "/:version(\\d+\\.\\d+(?:\\.\\d+(?:(?:a|b|rc)\\d+)?)?)"
HOST_CONFIG = (
    json.dumps(
        {
            "framework": None,
            "installCommand": "",
            "buildCommand": "true",
            "outputDirectory": ".",
            "redirects": [
                # Serve the root redirect from the host so crawlers without JavaScript reach Current.
                {"source": "/", "destination": "/current/", "permanent": True},
                {
                    "source": VERSION_PATH,
                    "destination": "/:version/",
                    "permanent": True,
                },
                {
                    "source": "/:path((?:.*/)?[^./]+)",
                    "destination": "/:path/",
                    "permanent": True,
                },
            ],
            "headers": [
                {
                    "source": "/(.*).md",
                    "headers": [{"key": "Content-Type", "value": "text/markdown; charset=utf-8"}],
                },
                # Keep release snapshots out of search indexes so they do not compete with Current.
                {
                    "source": VERSION_PATH + "/(.*)",
                    "headers": [{"key": "X-Robots-Tag", "value": "noindex"}],
                },
            ],
        },
        indent=2,
    )
    + "\n"
)
ROBOTS_TXT = "User-agent: *\nAllow: /\n\nSitemap: https://dspy.ai/current/sitemap.xml\n"
HOST_FILES = {"vercel.json": HOST_CONFIG, "robots.txt": ROBOTS_TXT}


def version_tuple(version: str) -> tuple[int, int, int, int, int]:
    match = RELEASE_VERSION.fullmatch(version)
    if not match or int(match.group(1)) < 3:
        raise argparse.ArgumentTypeError("expected an X.Y.Z release version at or after 3.0.0")
    major, minor, patch, prerelease, prerelease_number = match.groups()
    phase = {"a": 0, "b": 1, "rc": 2, None: 3}[prerelease]
    return int(major), int(minor), int(patch), phase, int(prerelease_number or 0)


@contextmanager
def working_directory(path: Path):
    original = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(original)


def tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    paths = sorted(
        (item for item in root.rglob("*") if item.is_file()),
        key=lambda item: item.relative_to(root).as_posix(),
    )
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def deployed_tree_digest(repository: Path, branch: str, identifier: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(repository), "ls-tree", "-r", "-z", branch, "--", identifier],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0 or not result.stdout:
        return None
    digest = hashlib.sha256()
    for record in result.stdout.rstrip(b"\0").split(b"\0"):
        metadata, path = record.split(b"\t", 1)
        object_id = metadata.split()[2]
        relative = path.decode().removeprefix(f"{identifier}/")
        digest.update(relative.encode())
        digest.update(subprocess.check_output(["git", "-C", str(repository), "cat-file", "blob", object_id.decode()]))
    return digest.hexdigest()


def branch_file(repository: Path, branch: str, path: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(repository), "show", f"{branch}:{path}"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout if result.returncode == 0 else None


def require_current_renderer(repository: Path, branch: str, renderer: str) -> None:
    inventory_text = branch_file(repository, branch, "versions.json")
    inventory = json.loads(inventory_text) if inventory_text else []
    current = next((entry for entry in inventory if entry.get("version") == "current"), None)
    actual = current.get("properties", {}).get("renderer") if current else None
    if actual != renderer:
        raise RuntimeError(f"production Current renderer is {actual!r}, expected {renderer!r}")


def monotonic_aliases(repository: Path, branch: str, identifier: str, aliases: list[str]) -> list[str]:
    """Do not let a delayed older patch move a minor alias backward."""
    inventory_text = branch_file(repository, branch, "versions.json")
    if not inventory_text:
        return aliases
    requested = version_tuple(identifier)
    inventory = json.loads(inventory_text)
    holders = {
        alias: version_tuple(entry["version"])
        for entry in inventory
        if STABLE_VERSION.fullmatch(entry["version"])
        for alias in entry.get("aliases", [])
    }
    return [alias for alias in aliases if alias not in holders or holders[alias] <= requested]


def redirect_document(target: str) -> str:
    encoded = json.dumps(target)
    escaped = escape(target, quote=True)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<link rel="canonical" href="{escaped}">'
        f"<script>location.replace({encoded}+location.search+location.hash)</script>"
        f'<noscript><meta http-equiv="refresh" content="0; url={escaped}"></noscript>'
        f'</head><body><a href="{escaped}">Continue to the documentation</a></body></html>'
    )


def legacy_redirects(site: Path, identifier: str) -> dict[str, str]:
    redirects = {}
    for page in sorted(site.rglob("*.html")):
        relative = page.relative_to(site)
        if relative == Path("index.html"):
            continue
        if relative.name == "index.html":
            route = relative.parent.as_posix().strip("/")
            if not route:
                continue
            destination = f"/{identifier}/{route}/"
        else:
            route = relative.as_posix()
            destination = f"/{identifier}/{route}"
        top_level = route.split("/", 1)[0]
        if top_level == "current" or RELEASE_VERSION.fullmatch(top_level) or re.fullmatch(r"\d+\.\d+", top_level):
            continue
        redirects[relative.as_posix()] = redirect_document(destination)
    return redirects


def write_legacy_redirects(repository: Path, branch: str, site: Path, identifier: str) -> None:
    from mike import git_utils

    redirects = legacy_redirects(site, identifier)
    previous_text = branch_file(repository, branch, LEGACY_REDIRECTS_MANIFEST)
    previous = set(json.loads(previous_text)) if previous_text else set()
    manifest = json.dumps(sorted(redirects), indent=2) + "\n"
    if previous_text == manifest:
        return
    with git_utils.Commit(branch, "Update unversioned documentation redirects") as commit:
        commit.delete_files(sorted(previous - redirects.keys()))
        for path, document in redirects.items():
            commit.add_file(git_utils.FileInfo(path, document))
        commit.add_file(git_utils.FileInfo(LEGACY_REDIRECTS_MANIFEST, manifest))


def release_inventory(repository: Path, branch: str):
    """Require readable Mike inventory for an existing deployment branch."""
    from mike.versions import Versions

    exists = subprocess.run(
        ["git", "-C", str(repository), "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"],
        capture_output=True,
    )
    if exists.returncode == 1:
        return Versions()
    exists.check_returncode()
    try:
        inventory = branch_file(repository, branch, "versions.json")
        if inventory is None:
            raise ValueError("missing or unreadable versions.json")
        entries = json.loads(inventory)
        if not isinstance(entries, list):
            raise ValueError("expected a version inventory list")
        if any(not isinstance(entry["aliases"], list) for entry in entries):
            raise ValueError("expected an aliases list")
        return Versions.from_json(entries)
    except (TypeError, ValueError, KeyError) as error:
        raise RuntimeError(f"invalid Mike inventory on {branch}: {error}") from error


def publish_stable(
    repository: Path, site: Path, identifier: str, aliases: list[str], package_source: str, branch: str
) -> bool:
    """Publish a stable snapshot and prune its prereleases in one Mike commit."""
    from mike import commands, git_utils

    versions = release_inventory(repository, branch)
    if not (site / "index.html").is_file():
        raise RuntimeError("release site is missing index.html")
    prerelease = re.compile(re.escape(identifier) + r"(?:a|b|rc)[0-9]+")
    superseded = [str(entry.version) for entry in versions if prerelease.fullmatch(str(entry.version))]
    if any(versions[version].aliases for version in superseded):
        raise RuntimeError("superseded prereleases unexpectedly own aliases")
    minor = identifier.rsplit(".", 1)[0]
    if versions.find(identifier) not in (None, (identifier,)):
        raise RuntimeError("unexpected stable version ownership")
    holder = versions.find(minor)
    if holder and (len(holder) != 2 or not STABLE_VERSION.fullmatch(holder[0]) or holder[0].rsplit(".", 1)[0] != minor):
        raise RuntimeError("unexpected stable minor alias ownership")
    aliases = monotonic_aliases(repository, branch, identifier, aliases)

    deployed = deployed_tree_digest(repository, branch, identifier)
    if versions.find(identifier) and not deployed:
        raise RuntimeError(f"invalid Mike inventory: empty snapshot {identifier}")
    if deployed and deployed != tree_digest(site):
        raise RuntimeError(f"immutable Mike snapshot {identifier} already exists with different content")
    if deployed:
        if not set(aliases).issubset(versions[identifier].aliases):
            raise RuntimeError(f"invalid Mike inventory: missing stable alias for {identifier}")
        if not superseded:
            return False
    else:
        info = versions.add(identifier, identifier, aliases, update_aliases=True)
        info.set_property("renderer", "zensical")
        info.set_property("package_source", package_source)
    versions.difference_update(superseded)

    with working_directory(repository):
        # Mike's deploy/delete commands each commit independently. Use their
        # primitives so aliases, inventory and pruning share one transaction.
        with git_utils.Commit(branch, f"Publish DSPy documentation {identifier}") as commit:
            commit.delete_files(superseded)
            if not deployed:
                commit.delete_files(sorted(info.aliases))
                template = commands._redirect_template()
                for file in git_utils.walk_real_files(str(site)):
                    canonical = file.copy(identifier, str(site))
                    commit.add_file(canonical)
                    for alias in sorted(info.aliases):
                        commands._add_redirect_to_commit(
                            commit, template, file.copy(alias, str(site)).path, canonical.path, True
                        )
                commit.add_file(commands.make_nojekyll())
                commit.add_file(git_utils.FileInfo("vercel.json", HOST_CONFIG))
            commit.add_file(commands.versions_to_file_info(versions))
    return True


def publish_site(
    *,
    repository: Path,
    site: Path,
    identifier: str,
    aliases: list[str],
    package_source: str,
    branch: str = DEFAULT_BRANCH,
    required_current_renderer: str | None = None,
) -> bool:
    from mike import commands, git_utils

    if required_current_renderer:
        require_current_renderer(repository, branch, required_current_renderer)
    current = identifier == "current"
    if not current:
        version_tuple(identifier)
        if STABLE_VERSION.fullmatch(identifier):
            return publish_stable(repository, site, identifier, aliases, package_source, branch)
        # Intentional corrections to existing snapshots require deployment review.
        aliases = monotonic_aliases(repository, branch, identifier, aliases)
        deployed = deployed_tree_digest(repository, branch, identifier)
        if deployed:
            if deployed != tree_digest(site):
                raise RuntimeError(f"immutable Mike snapshot {identifier} already exists with different content")
            return False

    config = {"site_dir": str(site), "use_directory_urls": True}
    message = f"Publish DSPy documentation {identifier}"
    with working_directory(repository):
        with commands.deploy(
            config,
            identifier,
            "Current" if current else identifier,
            aliases,
            update_aliases=True,
            alias_type=commands.AliasType.redirect,
            branch=branch,
            message=message,
            set_props=[("renderer", "zensical"), ("package_source", package_source)],
        ):
            pass
        root = branch_file(repository, branch, "index.html")
        if current and (root is None or f"url={identifier}/" not in root):
            commands.set_default(
                identifier,
                branch=branch,
                message=f"Set default documentation to {identifier}",
            )
        if current:
            write_legacy_redirects(repository, branch, site, identifier)
        changed = {path: data for path, data in HOST_FILES.items() if branch_file(repository, branch, path) != data}
        if changed:
            with git_utils.Commit(branch, "Configure static documentation hosting") as commit:
                for path, data in changed.items():
                    commit.add_file(git_utils.FileInfo(path, data))
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--identifier", required=True)
    parser.add_argument("--alias", action="append", default=[])
    parser.add_argument(
        "--package-source",
        choices=("pypi-wheel", "workflow-wheel", "tag-built-wheel", "working-tree"),
        required=True,
    )
    parser.add_argument("--branch", default=DEFAULT_BRANCH)
    parser.add_argument("--require-current-renderer")
    args = parser.parse_args()
    changed = publish_site(
        repository=args.repository.resolve(),
        site=args.site.resolve(),
        identifier=args.identifier,
        aliases=args.alias,
        package_source=args.package_source,
        branch=args.branch,
        required_current_renderer=args.require_current_renderer,
    )
    print("published" if changed else "already published")


if __name__ == "__main__":
    main()
