from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable, get_args

import pydantic
from pydantic_core import PydanticUndefined

import dspy
from dspy.adapters.types.tool import Tool, ToolCallResults, ToolCalls, _to_json_default
from dspy.adapters.utils import annotation_allows_none, apply_output_field_defaults
from dspy.primitives.module import Module
from dspy.primitives.prediction import Prediction
from dspy.signatures.signature import ensure_signature
from dspy.utils.exceptions import AdapterParseError, ContextWindowExceededError, format_error_for_lm

logger = logging.getLogger(__name__)

# Keys ReAct attaches to every returned `Prediction` alongside the user's output fields.
# A user signature that declares any of these as an output would collide with the keyword
# expansion at the `Prediction(**final_outputs, history=..., termination_reason=...)` call sites.
_RESERVED_PREDICTION_KEYS = frozenset({"history", "termination_reason"})

# Internal input field names ReAct injects into its inner Predict signature. A user
# input with one of these names would be silently overwritten by `_make_react_signature`
# and replaced or popped out of the caller's kwargs by `forward`/`aforward`, so it must be rejected.
_RESERVED_INPUT_KEYS = frozenset({"history", "tools", "turn_budget"})

# Per-turn input that tells the model where it is in its turn budget. Each turn's value is
# stored in that turn's history event, so replay rebuilds the exact request that was sent and
# every request stays a prefix of the next one for provider prompt caching.
_TURN_BUDGET_FIELD = "turn_budget"
_FINAL_TURN_BUDGET = "No turns remain. Call `submit` now with your final outputs."

if TYPE_CHECKING:
    from dspy.signatures.signature import Signature


class ReAct(Module):
    """An agent that interleaves reasoning and tool calls to fulfill a signature.

    The model selects tools, observes their results, and calls ``submit`` with the
    final outputs. Supports native function calling and text-based tool calls.
    Predictions include the declared outputs, conversation history, and termination
    reason.

    Args:
        signature: The signature defining the agent's inputs and outputs.
        tools: Functions, callable objects, or ``dspy.Tool`` instances available to the agent.
        max_iters: Maximum number of tool-calling turns before a final submit attempt. Every call
            shows the model its current turn and how many remain.
    """

    def __init__(self, signature: type[Signature], tools: list[Callable | Tool], max_iters: int = 20):
        super().__init__()
        self.signature = ensure_signature(signature)
        self.max_iters = max_iters

        reserved_outputs = _RESERVED_PREDICTION_KEYS.intersection(self.signature.output_fields)
        if reserved_outputs:
            names = ", ".join(f"`{name}`" for name in sorted(reserved_outputs))
            raise ValueError(
                f"Output field name(s) {names} are reserved by ReAct and attached to every "
                "returned Prediction. Rename these output fields on your signature."
            )

        reserved_inputs = _RESERVED_INPUT_KEYS.intersection(self.signature.input_fields)
        if reserved_inputs:
            names = ", ".join(f"`{name}`" for name in sorted(reserved_inputs))
            raise ValueError(
                f"Input field name(s) {names} are reserved by ReAct for its internal "
                "conversation history, tool list, and turn budget. Rename these input fields on your signature."
            )

        user_tools = [tool if isinstance(tool, Tool) else Tool(tool) for tool in tools]
        self.tools = {tool.name: tool for tool in user_tools}
        if "submit" in self.tools:
            raise ValueError("`submit` is reserved by ReAct as the final-output tool.")
        self.tools["submit"] = self._make_submit_tool()

        self.react = dspy.Predict(self._make_react_signature())

    def _make_submit_tool(self) -> Tool:
        output_fields = self.signature.output_fields
        required_names = [
            name
            for name, field in output_fields.items()
            if field.is_required() and not annotation_allows_none(field.annotation)
        ]

        def submit(**kwargs):
            missing = [name for name in required_names if name not in kwargs]
            if missing:
                raise ValueError(f"Missing required final output field(s): {', '.join(missing)}")
            return apply_output_field_defaults(self.signature, kwargs)

        arg_types = {name: field.rebuild_annotation() for name, field in output_fields.items()}
        args = {
            name: _json_schema_for_annotation(annotation)
            for name, annotation in arg_types.items()
        }
        for name, field in output_fields.items():
            if description := field.json_schema_extra.get("desc"):
                args[name]["description"] = description
            if field.default is not PydanticUndefined:
                json_default = _to_json_default(field.default)
                try:
                    json.dumps(json_default, allow_nan=False)
                except (TypeError, ValueError):
                    pass
                else:
                    args[name]["default"] = json_default
            elif field.is_required() and annotation_allows_none(field.annotation):
                args[name]["default"] = None
        return _SubmitTool(
            func=submit,
            name="submit",
            desc="Submit the final outputs for the task.",
            args=args,
            arg_types=arg_types,
            required_args=required_names,
        )

    def _make_react_signature(self) -> type[Signature]:
        fields = {}
        for name, field in self.signature.input_fields.items():
            fields[name] = (
                _optional_annotation(field.annotation),
                dspy.InputField(desc=field.json_schema_extra.get("desc")),
            )

        fields["history"] = (dspy.History, dspy.InputField())
        fields["tools"] = (list[dspy.Tool], dspy.InputField())
        fields[_TURN_BUDGET_FIELD] = (
            str,
            dspy.InputField(desc="Your current turn and how many turns remain before you must submit."),
        )
        fields["next_thought"] = (dspy.Reasoning, dspy.OutputField())
        fields["tool_calls"] = (dspy.ToolCalls, dspy.OutputField())

        inputs = ", ".join(f"`{name}`" for name in self.signature.input_fields)
        outputs = ", ".join(f"`{name}`" for name in self.signature.output_fields)
        tool_names = ", ".join(f"`{name}`" for name in self.tools)
        instructions = "\n".join(
            [
                self.signature.instructions,
                f"You are an Agent. Use the supplied tools to produce {outputs} from {inputs}.",
                "Call tools when more information is needed.",
                f"When the final answer is ready, call `submit` with {outputs}.",
                f"The available tools are: {tool_names}.",
            ]
        ).strip()

        return dspy.Signature(fields, instructions)

    def forward(self, **input_args):
        max_iters = input_args.pop("max_iters", self.max_iters)
        history = _coerce_history(input_args.pop("history", None))
        pending_inputs = {name: input_args[name] for name in self.signature.input_fields if name in input_args}

        break_reason = "max_iters"
        for turn_index in range(max_iters):
            turn_inputs = {**pending_inputs, **self._turn_budget_inputs(turn_index, max_iters)}
            try:
                pred = self.react(
                    history=history,
                    tools=list(self.tools.values()),
                    **turn_inputs,
                )
                tool_calls = _coerce_tool_calls(getattr(pred, "tool_calls", None))
            except (AdapterParseError, ValueError) as err:
                logger.warning("Ending ReAct loop after parse failure: %s", format_error_for_lm(err, traceback_frames=5))
                break_reason = "parse_error"
                break
            except ContextWindowExceededError:
                logger.warning("Ending ReAct loop after context window exceeded.")
                break_reason = "context_window_exceeded"
                break

            if not tool_calls.tool_calls:
                break_reason = "empty_tool_calls"
                break

            tool_calls = _ensure_tool_call_ids(tool_calls, turn_index)
            tool_call_results, final_outputs = self._execute_tool_calls(tool_calls)
            event = self._history_event(turn_inputs, pred, tool_calls, tool_call_results)
            if final_outputs is not None:
                event.update(final_outputs)
            _append_history_event(history, event)
            pending_inputs = {}

            if final_outputs is not None:
                return Prediction(**final_outputs, history=history, termination_reason="submit")

        return self._forced_submit(history, pending_inputs, break_reason, max_iters)

    async def aforward(self, **input_args):
        max_iters = input_args.pop("max_iters", self.max_iters)
        history = _coerce_history(input_args.pop("history", None))
        pending_inputs = {name: input_args[name] for name in self.signature.input_fields if name in input_args}

        break_reason = "max_iters"
        for turn_index in range(max_iters):
            turn_inputs = {**pending_inputs, **self._turn_budget_inputs(turn_index, max_iters)}
            try:
                pred = await self.react.acall(
                    history=history,
                    tools=list(self.tools.values()),
                    **turn_inputs,
                )
                tool_calls = _coerce_tool_calls(getattr(pred, "tool_calls", None))
            except (AdapterParseError, ValueError) as err:
                logger.warning("Ending ReAct loop after parse failure: %s", format_error_for_lm(err, traceback_frames=5))
                break_reason = "parse_error"
                break
            except ContextWindowExceededError:
                logger.warning("Ending ReAct loop after context window exceeded.")
                break_reason = "context_window_exceeded"
                break

            if not tool_calls.tool_calls:
                break_reason = "empty_tool_calls"
                break

            tool_calls = _ensure_tool_call_ids(tool_calls, turn_index)
            tool_call_results, final_outputs = await self._aexecute_tool_calls(tool_calls)
            event = self._history_event(turn_inputs, pred, tool_calls, tool_call_results)
            if final_outputs is not None:
                event.update(final_outputs)
            _append_history_event(history, event)
            pending_inputs = {}

            if final_outputs is not None:
                return Prediction(**final_outputs, history=history, termination_reason="submit")

        return await self._aforced_submit(history, pending_inputs, break_reason, max_iters)

    def _turn_budget_inputs(self, turn_index: int | None, max_iters: int | None) -> dict[str, str]:
        """Build the per-call turn budget input; ``turn_index=None`` marks the forced final submit."""
        # Agents pickled before this field existed skip `__init__` and keep their old signature.
        if _TURN_BUDGET_FIELD not in self.react.signature.input_fields:
            return {}
        if turn_index is None:
            return {_TURN_BUDGET_FIELD: _FINAL_TURN_BUDGET}
        turn = turn_index + 1
        remaining = max_iters - turn
        after = "this is your last turn" if remaining == 0 else f"{remaining} more after this one"
        return {_TURN_BUDGET_FIELD: f"Turn {turn} of {max_iters} ({after})."}

    def _execute_tool_calls(self, tool_calls: ToolCalls) -> tuple[ToolCallResults, dict[str, Any] | None]:
        values = []
        is_errors = []
        final_outputs = None

        for tool_call in tool_calls.tool_calls:
            if tool_call.name not in self.tools:
                values.append(f"Unknown tool: {tool_call.name}")
                is_errors.append(True)
                continue

            try:
                value = self.tools[tool_call.name](**(tool_call.args or {}))
                values.append(value)
                is_errors.append(False)
                if tool_call.name == "submit" and isinstance(value, dict):
                    final_outputs = value
            except Exception as err:
                values.append(f"Execution error in {tool_call.name}: {format_error_for_lm(err, traceback_frames=5)}")
                is_errors.append(True)

        final_outputs = _reject_submit_after_failures(tool_calls, values, is_errors, final_outputs)
        return ToolCallResults.from_tool_calls_and_values(tool_calls, values, is_errors), final_outputs

    async def _aexecute_tool_calls(self, tool_calls: ToolCalls) -> tuple[ToolCallResults, dict[str, Any] | None]:
        values = []
        is_errors = []
        final_outputs = None

        for tool_call in tool_calls.tool_calls:
            if tool_call.name not in self.tools:
                values.append(f"Unknown tool: {tool_call.name}")
                is_errors.append(True)
                continue

            try:
                value = await self.tools[tool_call.name].acall(**(tool_call.args or {}))
                values.append(value)
                is_errors.append(False)
                if tool_call.name == "submit" and isinstance(value, dict):
                    final_outputs = value
            except Exception as err:
                values.append(f"Execution error in {tool_call.name}: {format_error_for_lm(err, traceback_frames=5)}")
                is_errors.append(True)

        final_outputs = _reject_submit_after_failures(tool_calls, values, is_errors, final_outputs)
        return ToolCallResults.from_tool_calls_and_values(tool_calls, values, is_errors), final_outputs

    def _history_event(
        self,
        pending_inputs: dict[str, Any],
        pred: Prediction,
        tool_calls: ToolCalls,
        tool_call_results: ToolCallResults,
    ) -> dict[str, Any]:
        event = dict(pending_inputs)
        if hasattr(pred, "next_thought") and pred.next_thought is not None:
            event["next_thought"] = pred.next_thought
        if tool_calls.tool_calls:
            if tool_call_results.tool_call_results:
                tool_calls = tool_calls.model_copy(update={"tool_call_results": tool_call_results})
            event["tool_calls"] = tool_calls
        return event

    def _forced_submit(
        self,
        history: dspy.History,
        pending_inputs: dict[str, Any],
        break_reason: str,
        turn_index: int,
    ) -> Prediction:
        turn_inputs = {**pending_inputs, **self._turn_budget_inputs(None, None)}
        try:
            pred = self.react(
                history=history,
                tools=list(self.tools.values()),
                config={
                    "tool_choice": {"type": "function", "function": {"name": "submit"}},
                    "reasoning_effort": None,
                },
                **turn_inputs,
            )
            tool_calls = _ensure_tool_call_ids(_coerce_tool_calls(getattr(pred, "tool_calls", None)), turn_index)
        except (AdapterParseError, ValueError, ContextWindowExceededError) as err:
            logger.warning("Forced submit failed: %s", format_error_for_lm(err, traceback_frames=5))
            raise

        submit_calls = ToolCalls(tool_calls=[call for call in tool_calls.tool_calls if call.name == "submit"])
        if not submit_calls.tool_calls:
            raise ValueError(f"ReAct failed to produce final outputs after {break_reason}: no submit call.")

        tool_call_results, final_outputs = self._execute_tool_calls(submit_calls)
        event = self._history_event(turn_inputs, pred, submit_calls, tool_call_results)
        if final_outputs is not None:
            event.update(final_outputs)
        _append_history_event(history, event)

        if final_outputs is not None:
            return Prediction(**final_outputs, history=history, termination_reason="forced_submit")

        errors = "\n".join(str(result.value) for result in tool_call_results.tool_call_results if result.is_error)
        raise ValueError(
            f"ReAct failed to produce final outputs after {break_reason}: submit failed.\n{errors}"
        )

    async def _aforced_submit(
        self,
        history: dspy.History,
        pending_inputs: dict[str, Any],
        break_reason: str,
        turn_index: int,
    ) -> Prediction:
        turn_inputs = {**pending_inputs, **self._turn_budget_inputs(None, None)}
        try:
            pred = await self.react.acall(
                history=history,
                tools=list(self.tools.values()),
                config={
                    "tool_choice": {"type": "function", "function": {"name": "submit"}},
                    "reasoning_effort": None,
                },
                **turn_inputs,
            )
            tool_calls = _ensure_tool_call_ids(_coerce_tool_calls(getattr(pred, "tool_calls", None)), turn_index)
        except (AdapterParseError, ValueError, ContextWindowExceededError) as err:
            logger.warning("Forced submit failed: %s", format_error_for_lm(err, traceback_frames=5))
            raise

        submit_calls = ToolCalls(tool_calls=[call for call in tool_calls.tool_calls if call.name == "submit"])
        if not submit_calls.tool_calls:
            raise ValueError(f"ReAct failed to produce final outputs after {break_reason}: no submit call.")

        tool_call_results, final_outputs = await self._aexecute_tool_calls(submit_calls)
        event = self._history_event(turn_inputs, pred, submit_calls, tool_call_results)
        if final_outputs is not None:
            event.update(final_outputs)
        _append_history_event(history, event)

        if final_outputs is not None:
            return Prediction(**final_outputs, history=history, termination_reason="forced_submit")

        errors = "\n".join(str(result.value) for result in tool_call_results.tool_call_results if result.is_error)
        raise ValueError(
            f"ReAct failed to produce final outputs after {break_reason}: submit failed.\n{errors}"
        )


class _SubmitTool(Tool):
    _required_args: tuple[str, ...] | None = pydantic.PrivateAttr(default=None)

    def __init__(self, *, required_args: list[str] | None = None, **kwargs: Any):
        super().__init__(**kwargs)
        self._required_args = tuple(required_args) if required_args is not None else None

    def as_function_tool(self):
        function_tool = super().as_function_tool()
        if self._required_args is None:
            return function_tool
        return replace(
            function_tool,
            parameters={**function_tool.parameters, "required": list(self._required_args)},
        )


def _json_schema_for_annotation(annotation: Any) -> dict[str, Any]:
    try:
        return pydantic.TypeAdapter(annotation).json_schema()
    except Exception:
        return {"type": "string"}


def _optional_annotation(annotation: Any) -> Any:
    if type(None) in get_args(annotation):
        return annotation
    try:
        return annotation | None
    except TypeError:
        return annotation


def _coerce_history(history: Any) -> dspy.History:
    if history is None:
        return dspy.History(messages=[])
    if isinstance(history, dspy.History):
        return history
    return dspy.History.model_validate(history)


def _coerce_tool_calls(tool_calls: Any) -> ToolCalls:
    if tool_calls is None:
        return ToolCalls(tool_calls=[])
    return ToolCalls.model_validate(tool_calls)


def _ensure_tool_call_ids(tool_calls: ToolCalls, turn_index: int) -> ToolCalls:
    ensured = []
    for call_index, tool_call in enumerate(tool_calls.tool_calls):
        if tool_call.id is None:
            tool_call = tool_call.model_copy(update={"id": f"call_{turn_index}_{call_index}"})
        ensured.append(tool_call)
    return ToolCalls(tool_calls=ensured)


def _reject_submit_after_failures(
    tool_calls: ToolCalls,
    values: list[Any],
    is_errors: list[bool],
    final_outputs: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Reject `submit` if another call in the same turn failed, regardless of call order.

    Replaces the `submit` result in `values` and `is_errors` in place, so the model sees why.
    """
    calls = tool_calls.tool_calls
    failed = [call.name for call, is_error in zip(calls, is_errors, strict=True) if is_error and call.name != "submit"]
    if final_outputs is None or not failed:
        return final_outputs

    names = ", ".join(failed)
    for index, call in enumerate(calls):
        if call.name == "submit" and not is_errors[index]:
            values[index] = (
                f"Submission rejected: {names} failed in the same turn. Review the errors, then retry "
                "or call `submit` with outputs that reflect what happened."
            )
            is_errors[index] = True
    return None


def _append_history_event(history: dspy.History, event: dict[str, Any]) -> None:
    if event:
        history.messages.append(event)
