import ast
import inspect
from collections.abc import Callable
from types import CodeType, FrameType, ModuleType, TracebackType

_SourceObject = ModuleType | type[object] | Callable[..., object] | TracebackType | FrameType | CodeType


def getsource(obj: _SourceObject) -> str:
    """Like `inspect.getsource`, but also finds classes defined in notebook cells."""
    try:
        return inspect.getsource(obj)
    except (TypeError, OSError):
        if not isinstance(obj, type):
            raise
    # Notebook classes lack a module file, but their methods point to the cached cell.
    for _, member in inspect.getmembers(obj, inspect.isfunction):
        if member.__qualname__ != f"{obj.__qualname__}.{member.__name__}":
            continue
        lines, index = inspect.findsource(member)
        for node in ast.walk(ast.parse("".join(lines))):
            if not isinstance(node, ast.ClassDef) or node.name != obj.__name__:
                continue
            if node.end_lineno and node.lineno <= index + 1 <= node.end_lineno:
                start = node.decorator_list[0] if node.decorator_list else node
                return "".join(lines[start.lineno - 1 : node.end_lineno])
    raise TypeError(f"Source for {obj!r} not found")
