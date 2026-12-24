from typing import TYPE_CHECKING

from dspy._lazy import exports

if TYPE_CHECKING:
    from dspy.adapters.base import Adapter, Prompt
    from dspy.adapters.chat_adapter import ChatAdapter
    from dspy.adapters.json_adapter import JSONAdapter
    from dspy.adapters.two_step_adapter import TwoStepAdapter
    from dspy.adapters.types import (
        Audio,
        BoundingBox,
        Code,
        File,
        History,
        Image,
        Reasoning,
        Tool,
        ToolCallResults,
        ToolCalls,
        Type,
    )
    from dspy.adapters.xml_adapter import XMLAdapter

__all__, __getattr__, __dir__ = exports(
    globals(),
    {
        "dspy.adapters.base": "Adapter Prompt",
        "dspy.adapters.chat_adapter": "ChatAdapter",
        "dspy.adapters.json_adapter": "JSONAdapter",
        "dspy.adapters.two_step_adapter": "TwoStepAdapter",
        "dspy.adapters.types": "Audio BoundingBox Code File History Image Reasoning Tool ToolCallResults ToolCalls Type",
        "dspy.adapters.xml_adapter": "XMLAdapter",
    },
    submodules="base chat_adapter decision decision_state json_adapter two_step_adapter types utils xml_adapter",
)
