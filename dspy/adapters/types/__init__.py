from typing import TYPE_CHECKING

# Media types use lm15's part constructors. Finish loading their parent package first.
from dspy import lm15 as _lm15
from dspy._lazy import exports

if TYPE_CHECKING:
    from dspy.adapters.types.audio import Audio
    from dspy.adapters.types.base_type import Type
    from dspy.adapters.types.bounding_box import BoundingBox
    from dspy.adapters.types.code import Code
    from dspy.adapters.types.file import File
    from dspy.adapters.types.history import History
    from dspy.adapters.types.image import Image
    from dspy.adapters.types.reasoning import Reasoning
    from dspy.adapters.types.tool import Tool, ToolCallResults, ToolCalls

__all__, __getattr__, __dir__ = exports(
    globals(),
    {
        "dspy.adapters.types.audio": "Audio",
        "dspy.adapters.types.base_type": "Type",
        "dspy.adapters.types.bounding_box": "BoundingBox",
        "dspy.adapters.types.code": "Code",
        "dspy.adapters.types.file": "File",
        "dspy.adapters.types.history": "History",
        "dspy.adapters.types.image": "Image",
        "dspy.adapters.types.reasoning": "Reasoning",
        "dspy.adapters.types.tool": "Tool ToolCallResults ToolCalls",
    },
    submodules="audio base_type bounding_box citation code decision file history image reasoning tool",
)
