"""Resolve package re-exports on first use, without proxying classes or functions."""

from importlib import import_module


def exports(namespace, modules, *, submodules=""):
    """Build PEP 562 hooks. Keep incidental submodule attributes out of star imports."""
    sources = {}
    for module, names in modules.items():
        for name in names.split() if isinstance(names, str) else names:
            sources[name] = module
    public = list(sources)
    for name in submodules.split():
        sources[name] = ""

    def resolve(name):
        if name not in sources:
            raise AttributeError(f"module {namespace['__name__']!r} has no attribute {name!r}")
        module = sources[name]
        value = getattr(import_module(module), name) if module else import_module(f"{namespace['__name__']}.{name}")
        namespace[name] = value
        return value

    def names():
        return sorted(namespace.keys() | sources.keys() | set(public))

    return public, resolve, names
