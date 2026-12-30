"""Typed extraction values and field metadata shared across extraction and generative LMs."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Annotated, Any, Generic, TypeVar

from pydantic import ConfigDict, Field, field_validator, model_serializer
from pydantic.json_schema import SkipJsonSchema

from dspy.adapters.types.base_type import Type
from dspy.utils.annotation import experimental

T = TypeVar("T")

ExtractionProbability = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


def is_unit_probability(value: Any) -> bool:
    """Return True when ``value`` is a finite int/float (not bool) in ``[0.0, 1.0]``."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and 0.0 <= float(value) <= 1.0
    )


def _check_span(span: tuple[int, int] | None) -> tuple[int, int] | None:
    if span is None:
        return None
    start, end = span
    if start < 0 or end < start:
        raise ValueError(f"Extraction span must satisfy 0 <= start <= end, got {span!r}.")
    return (start, end)


@experimental
class Extracted(Type, Generic[T]):
    """An extracted typed value with optional provider evidence (span, confidence, ``p_null``).

    Use ``Extracted[str]`` or ``Extracted[float]`` when you want provider metadata alongside
    ``.value``. Use ``Extracted[str | None]`` to retain ``p_null`` and ``guess`` even when the
    extracted value is ``None``, or ``Extracted[str] | None`` to receive plain ``None`` when
    absent.

    On generative LMs (XMLAdapter / ChatAdapter / JSONAdapter), ``ExtractionAdapter`` requests
    the plain underlying type ``T`` and wraps the parsed value in ``Extracted(value=...)`` with
    metadata left as ``None``, so the same signature benchmarks extraction models against frontier
    LLMs.
    """

    model_config = ConfigDict(extra="forbid")

    value: T
    span: SkipJsonSchema[tuple[int, int] | None] = Field(default=None)
    spans: SkipJsonSchema[list[tuple[int, int] | None] | None] = Field(default=None)
    p_null: SkipJsonSchema[ExtractionProbability | None] = Field(default=None)
    confidence: SkipJsonSchema[ExtractionProbability | None] = Field(default=None)
    confidences: SkipJsonSchema[list[ExtractionProbability | None] | None] = Field(default=None)
    guess: SkipJsonSchema[Any] = Field(default=None)
    unit: SkipJsonSchema[str | None] = Field(default=None)

    @field_validator("span")
    @classmethod
    def _validate_span(cls, v: tuple[int, int] | None) -> tuple[int, int] | None:
        return _check_span(v)

    @field_validator("spans")
    @classmethod
    def _validate_spans(cls, v: list[tuple[int, int] | None] | None) -> list[tuple[int, int] | None] | None:
        if v is None:
            return None
        return [_check_span(item) for item in v]

    def format(self) -> str:
        """Render as compact JSON when an Extracted value is passed into a downstream input field."""
        return json.dumps(self.model_dump(mode="json"), ensure_ascii=False)

    @model_serializer(mode="wrap")
    def _serialize_extracted(self, handler: Any) -> dict[str, Any]:
        # Match _Decision: ordinary structured JSON, omitting absent metadata while keeping `value`.
        data: dict[str, Any] = handler(self)
        return {key: val for key, val in data.items() if val is not None or key == "value"}


@experimental
@dataclass(frozen=True)
class ExtractionField:
    """Numeric/duration extraction constraints attached via ``Annotated[T, ExtractionField(...)]``.

    Use ``dspy.OutputField(desc=...)`` for field instructions and ``int`` vs ``float`` to
    specify integer vs floating-point numbers. For per-field null calibration, set
    ``predict.fields[field_name] = {"null_threshold": ...}`` on the ``dspy.Predict`` module
    (parallel to ``Noul`` thresholds) so calibrated thresholds reuse DSPy's response cache
    and persist across ``save()`` and ``load()``.
    """

    unit: str | None = None
    decimals: int | None = None

    def __post_init__(self) -> None:
        if self.unit is not None and (not isinstance(self.unit, str) or not self.unit):
            raise ValueError("ExtractionField.unit must be a non-empty string.")
        if self.decimals is not None:
            if isinstance(self.decimals, bool) or not isinstance(self.decimals, int) or self.decimals < 0:
                raise ValueError("ExtractionField.decimals must be a non-negative integer.")
