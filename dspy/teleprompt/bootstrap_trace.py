import logging
from dataclasses import dataclass
from types import MethodType
from typing import Any, Callable, TypedDict

from pydantic_core import PydanticUndefined

import dspy
from dspy.evaluate.evaluate import Evaluate
from dspy.primitives.example import Example
from dspy.primitives.module import Module
from dspy.primitives.prediction import Prediction
from dspy.utils.callback import ACTIVE_CALL_ID, BaseCallback
from dspy.utils.exceptions import AdapterParseError, LMError

logger = logging.getLogger(__name__)


@dataclass
class FailedPrediction:
    completion_text: str
    format_reward: float | None = None


class _ParseFailureRecorder(BaseCallback):
    """Remembers which predictor raised each adapter parse error, since the trace omits failed calls."""

    def __init__(self):
        self.calls = {}
        self.failures = {}

    def on_module_start(self, call_id, instance, inputs):
        if isinstance(instance, dspy.Predict):
            self.calls[call_id] = instance, inputs["kwargs"]

    def on_adapter_format_start(self, call_id, instance, inputs):
        # Refine adds its hint after the predictor starts.
        parent = ACTIVE_CALL_ID.get()
        if parent in self.calls and "inputs" in inputs:
            self.calls[parent] = self.calls[parent][0], inputs["inputs"]

    def on_module_end(self, call_id, outputs, exception=None):
        call = self.calls.pop(call_id, None)
        if call is not None and isinstance(exception, AdapterParseError):
            predictor, inputs = call
            # Walk out through retry copies by path. Sibling predictors can share a stage and signature.
            attempt = predictor
            for parent in reversed(dspy.settings.caller_modules or []):
                if isinstance(parent, (dspy.BestOfN, dspy.Refine)):
                    originals = dict(parent.module.named_predictors())
                    for name, child in attempt.named_predictors():
                        # A Refine feedback call is not a copy of the wrapped predictor.
                        if child is predictor and name in originals and originals[name].stage == child.stage:
                            predictor = originals[name]
                            break
                attempt = parent
            self.failures.setdefault(exception, (predictor, inputs))


class TraceData(TypedDict):
    example_ind: int
    example: Example
    prediction: Prediction
    trace: list[tuple[Any, dict[str, Any], Prediction]]
    score: float | None


def bootstrap_trace_data(
    program: Module,
    dataset: list[Example],
    metric: Callable | None = None,
    num_threads: int | None = None,
    raise_on_error=True,
    capture_failed_parses=False,
    failure_score: float = 0,
    format_failure_score: float = -1,
    log_format_failures: bool = False,
    callback_metadata: dict[str, Any] | None = None,
    capture_crashes: bool = False,
) -> list[TraceData]:
    # Return a list of dicts with the following keys: example_ind, example, prediction, trace, and score
    # (if metric != None)
    evaluator = Evaluate(
        devset=dataset,
        num_threads=num_threads,
        display_progress=True,
        provide_traceback=False,  # TODO(check with team)
        max_errors=len(dataset) * 10,  # TODO(check with team)
        failure_score=failure_score,
    )

    def wrapped_metric(example, prediction, trace=None):
        prediction, _ = prediction
        if isinstance(prediction, FailedPrediction):
            return prediction.format_reward if prediction.format_reward is not None else format_failure_score
        return metric(example, prediction, trace) if metric else True

    # Use `object.__getattribute__` to bypass the custom hook `Module.__getattribute__` so that we avoid
    # the warning that `forward` is not accessed through `__call__`.
    original_forward = object.__getattribute__(program, "forward")

    def patched_forward(program_to_use: Module, **kwargs):
        # A root Predict calls its saved forward directly, outside the module callbacks.
        recorder = None if isinstance(program_to_use, dspy.Predict) else _ParseFailureRecorder()
        callbacks = dspy.settings.callbacks
        if recorder is not None:
            callbacks = [*callbacks, recorder]
        with dspy.context(trace=[], callbacks=callbacks):
            try:
                return original_forward(**kwargs), dspy.settings.trace.copy()
            except AdapterParseError as e:
                completion_str = e.lm_response
                parsed_result = e.parsed_result
                failed_signature = e.signature
                if recorder is None:
                    found_pred, inputs = program_to_use, kwargs
                else:
                    found_pred, inputs = recorder.failures.get(e, (None, kwargs))
                failed_inputs = {
                    k: inputs.get(k, field.default)
                    for k, field in failed_signature.input_fields.items()
                    if k in inputs or field.default is not PydanticUndefined
                }

                present = list(parsed_result.keys()) if parsed_result else None
                expected = list(failed_signature.output_fields.keys())

                if found_pred is None:
                    matches = [p for p in program_to_use.predictors() if p.signature == failed_signature]
                    if len(matches) == 1:
                        found_pred = matches[0]
                if not any(found_pred is p for p in program_to_use.predictors()):
                    raise ValueError(f"Failed to find the predictor for the failed signature: {failed_signature}")

                trace = dspy.settings.trace.copy()
                # Trace is Tuple[signature, inputs, prediction outputs]
                if present:
                    failed_pred = FailedPrediction(
                        completion_text=completion_str,
                        format_reward=format_failure_score
                        + (failure_score - format_failure_score) * (len(present) / len(expected)),
                    )
                else:
                    failed_pred = FailedPrediction(completion_text=completion_str, format_reward=format_failure_score)

                trace.append(
                    (
                        found_pred,
                        failed_inputs,
                        failed_pred,
                    )
                )

                if log_format_failures:
                    logging.warning(
                        "Failed to parse output for example. This is likely due to the LLM response not following "
                        "the adapter's formatting."
                    )

                return failed_pred, trace
            except LMError:
                raise
            except Exception as e:
                if not capture_crashes:
                    raise
                logger.warning("Program raised on an example; capturing it as a failed prediction: %s: %s",
                               type(e).__name__, e)
                return FailedPrediction(completion_text=f"{type(e).__name__}: {e}"), dspy.settings.trace.copy()

    program.forward = MethodType(patched_forward, program)

    try:
        results = evaluator(
            program,
            metric=wrapped_metric,
            callback_metadata=callback_metadata,
        ).results
    finally:
        program.forward = original_forward

    data = []
    for example_ind, (example, prediction, score) in enumerate(results):
        try:
            prediction, trace = prediction
        except ValueError as ve:
            # TODO(GRPO Team): Often during GRPO bootstrapping, the LLM response does not follow dspy formatting. This
            # leads to a value error. To reproduce this issue, try Qwen/Qwen2.5-Coder-0.5B-Instruct with MATH dataset.
            # Proposal(Lakshya): We should capture the incorrectly-formatted LLM response, and store it in the trace,
            # and pass it to in the GRPO group with a high-negative user-configurable score.
            logger.warning(
                "Failed to unpack prediction and trace. This is likely due to the LLM response not following "
                "dspy formatting."
            )
            if raise_on_error:
                raise ve
            else:
                continue
        data_dict = {"example": example, "prediction": prediction, "trace": trace, "example_ind": example_ind}
        if metric:
            data_dict["score"] = score
        data.append(data_dict)

    return data
