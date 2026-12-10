"""Adapter routing and ``Predict.fields`` validation across decision, extraction, and generative LMs."""

from __future__ import annotations

import warnings

from dspy.adapters.decision_state import DecisionState
from dspy.adapters.types.decision import Choice, Noul, Score


def _has_extraction_field_overrides(fields) -> bool:
    return bool(
        isinstance(fields, dict) and any(isinstance(cfg, dict) and "null_threshold" in cfg for cfg in fields.values())
    )


def _is_cleared_extraction_fields(signature, fields) -> bool:
    from dspy.adapters.types.decision import decision_type

    return bool(fields) and all(
        name in signature.output_fields
        and isinstance(cfg, dict)
        and not cfg
        and decision_type(signature.output_fields[name]) is None
        for name, cfg in fields.items()
    )


def validate_predict_fields(signature, fields) -> None:
    """Validate ``Predict.fields`` for either extraction calibration or decision calibration."""
    if not fields:
        return
    if not isinstance(fields, dict):
        raise ValueError("Predict `fields` must be a mapping of output names to configuration.")
    from dspy.adapters.extraction import has_extraction_annotations, validate_extraction_fields

    if (
        _has_extraction_field_overrides(fields)
        or has_extraction_annotations(signature)
        or _is_cleared_extraction_fields(signature, fields)
    ):
        validate_extraction_fields(signature, fields)
        return
    DecisionState(signature, fields)


def resolve_adapter(lm, adapter, signature, fields, declared_signature=None):
    """Resolve backend translation before a chat adapter starts capability planning."""
    if getattr(lm, "supports_extraction_requests", False) is True:
        from dspy.adapters.extraction import ExtractionAdapter

        return ExtractionAdapter(adapter, signature, native=True, field_overrides=fields)

    from dspy.adapters.decision import DecisionAdapter
    from dspy.adapters.extraction import (
        ExtractionAdapter,
        has_extraction_annotations,
        has_nested_extraction_annotations,
    )

    for name in has_nested_extraction_annotations(signature):
        warnings.warn(
            f"Extraction evidence wrapping is not implemented for nested output {name!r}. "
            "Use top-level Extracted[T] output fields instead.",
            UserWarning,
            stacklevel=2,
        )

    is_extraction_sig = has_extraction_annotations(signature)
    is_extraction_fields = _has_extraction_field_overrides(fields)
    is_cleared_extraction = isinstance(fields, dict) and _is_cleared_extraction_fields(signature, fields)
    system_one = getattr(lm, "supports_decision_requests", False) is True
    decision_fields = {} if (is_extraction_fields or is_extraction_sig or is_cleared_extraction) else fields
    state = DecisionState(signature, decision_fields, system_one=system_one, declared_signature=declared_signature)
    for name, field in signature.output_fields.items():
        if name not in state.types and any(
            kind.extract_custom_type_from_annotation(field.rebuild_annotation()) for kind in (Noul, Choice, Score)
        ):
            warnings.warn(
                f"Decision evidence decoding is not implemented for nested output {name!r}. "
                "The LM generates values and confidence directly; thresholds, cuts, and weights are not applied. "
                "Use top-level decision output fields instead.",
                UserWarning,
                stacklevel=2,
            )
    if (system_one or state.types) and (is_extraction_sig or is_extraction_fields):
        raise ValueError(
            "Mixing decision outputs (Noul/Choice/Score) and extraction annotations or calibration "
            "(Extracted/ExtractionField/null_threshold) in one signature is not supported."
        )
    if callable(with_decisions := getattr(adapter, "with_decisions", None)):
        # The adapter translates decisions where its LM runs, like a sandboxed predictor's host.
        return with_decisions(fields)
    if system_one or state.types:
        return DecisionAdapter(adapter, state, system_one)
    if is_extraction_sig or is_extraction_fields:
        if is_extraction_fields:
            warnings.warn(
                "Extraction `null_threshold` calibration in `Predict.fields` is not applied on generative LMs "
                "(generative LMs do not return `p_null`).",
                UserWarning,
                stacklevel=2,
            )
        return ExtractionAdapter(adapter, signature, native=False, field_overrides=fields)
    return adapter
