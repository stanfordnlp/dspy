import dataclasses
import itertools
import json
import re
import secrets
from collections.abc import Callable
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Optional, TypeVar, get_args, get_origin

import pydantic

# Load the package before any vendored submodule on concurrent first use.
from dspy.lm15 import Response, TextPart  # isort: skip
from dspy._vendor.lm15.serde import part_from_dict, part_to_dict
from dspy._vendor.lm15.types import Part, _is_part, _MediaMixin
from dspy.clients.base_lm import BaseLM

if TYPE_CHECKING:
    from dspy.signatures.signature import Signature

CUSTOM_TYPE_START_IDENTIFIER = "<<CUSTOM-TYPE-START-IDENTIFIER>>"
CUSTOM_TYPE_END_IDENTIFIER = "<<CUSTOM-TYPE-END-IDENTIFIER>>"
_MARKER_PATTERN = re.compile(rf"{CUSTOM_TYPE_START_IDENTIFIER}(.*?){CUSTOM_TYPE_END_IDENTIFIER}", re.DOTALL)

# While `render_with_part_tokens` runs, `serialize_model` puts a short token behind the marker instead of the
# JSON-encoded parts (multi-MB for inline media), and `parts_from_text` swaps the parts back. Holds the
# render's nonce (random per process, numbered per render) and its token -> parts table.
_part_tokens: ContextVar[tuple[str, dict[str, tuple[Part, ...]]] | None] = ContextVar("dspy_part_tokens", default=None)
_PROCESS_NONCE = str(secrets.randbits(64))
_render_ids = itertools.count()


class TypeFormatError(TypeError):
    """A `dspy.Type.format()` implementation returned something adapters cannot send."""


class Type(pydantic.BaseModel):
    """Base class to support creating custom types for DSPy signatures.

    This is the parent class of DSPy custom types, e.g, dspy.Image. Subclasses implement `format` to
    return either a string or a list of `dspy.lm15` content parts (`ImagePart`, `AudioPart`,
    `DocumentPart`, ...). Adapters place those parts in the user message exactly where the field
    value appears in the rendered prompt.

    Examples:

        ```python
        from dspy import Type
        from dspy.lm15 import ImagePart

        class Image(Type):
            url: str

            def format(self) -> list:
                return [ImagePart(url=self.url)]
        ```
    """

    def format(self) -> list[Part] | str:
        raise NotImplementedError

    @classmethod
    def description(cls) -> str:
        """Description of the custom type"""
        return ""

    @classmethod
    def extract_custom_type_from_annotation(cls, annotation):
        """Extract all custom types from the annotation.

        This is used to extract all custom types from the annotation of a field, while the annotation can
        have arbitrary level of nesting. For example, we detect `Tool` is in `list[dict[str, Tool]]`.
        """
        # Direct match. Nested type like `list[dict[str, Event]]` passes `isinstance(annotation, type)` in python 3.10
        # while fails in python 3.11. To accommodate users using python 3.10, we need to capture the error and ignore it.
        try:
            if isinstance(annotation, type) and issubclass(annotation, cls):
                return [annotation]
        except TypeError:
            pass

        origin = get_origin(annotation)
        if origin is None:
            return []

        result = []
        # Recurse into all type args
        for arg in get_args(annotation):
            result.extend(cls.extract_custom_type_from_annotation(arg))

        return result

    @pydantic.model_serializer(mode="wrap")
    def _serialize(self, handler: pydantic.SerializerFunctionWrapHandler, info: pydantic.SerializationInfo):
        # A dump meant to be validated back (``round_trip``), like a user model's crossing a sandbox, keeps the fields;
        # any other dump is the prompt rendering.
        return handler(self) if info.round_trip else self.serialize_model()

    def serialize_model(self):
        formatted = self.format()
        if isinstance(formatted, list):
            if not all(_is_part(part) for part in formatted):
                raise TypeFormatError(
                    f"{type(self).__name__}.format() must return a string or dspy.lm15 content parts; "
                    "OpenAI-style content dictionaries are no longer accepted (DSPy 3.5)."
                )
            scope = _part_tokens.get()
            if scope is not None and all(map(_round_trips, formatted)):
                nonce, parts_by_token = scope
                # A JSON string literal, so the token gains backslashes wherever the real payload would.
                token = f'"{nonce}-{len(parts_by_token)}"'
                parts_by_token[token] = tuple(formatted)
                return f"{CUSTOM_TYPE_START_IDENTIFIER}{token}{CUSTOM_TYPE_END_IDENTIFIER}"
            payload = json.dumps([part_to_dict(part) for part in formatted], ensure_ascii=False)
            return f"{CUSTOM_TYPE_START_IDENTIFIER}{payload}{CUSTOM_TYPE_END_IDENTIFIER}"
        return formatted

    @classmethod
    def adapt_to_native_lm_feature(
        cls,
        signature: type["Signature"],
        field_name: str,
        lm: BaseLM,
        lm_kwargs: dict[str, Any],
    ) -> type["Signature"]:
        """Adapt the custom type to the native LM feature if possible.

        When the LM and configuration supports the related native LM feature, e.g., native tool calling, native
        reasoning, etc., we adapt the signature and `lm_kwargs` to enable the native LM feature.

        Args:
            signature: The DSPy signature for the LM call.
            field_name: The name of the field in the signature to adapt to the native LM feature.
            lm: The LM instance.
            lm_kwargs: The keyword arguments for the LM call, subject to in-place updates if adaptation if required.

        Returns:
            The adapted signature. If the custom type is not natively supported by the LM, return the original
            signature.
        """
        return signature

    @classmethod
    def is_streamable(cls) -> bool:
        """Whether the custom type is streamable."""
        return False

    @classmethod
    def parse_stream_chunk(cls, chunk) -> Optional["Type"]:
        """
        Parse a stream chunk into the custom type.

        Args:
            chunk: A listener-facing stream chunk (`chunk.choices[0].delta`).

        Returns:
            A custom type object or None if the chunk is not for this custom type.
        """
        return None

    @classmethod
    def parse_lm_response(cls, response: Response) -> Optional["Type"]:
        """Read the native representation of this type out of an lm15 `Response`.

        Args:
            response: The model's `dspy.lm15.Response`.

        Returns:
            A custom type object, or None when the response carries nothing for it.
        """
        return None


def parts_from_text(text: str) -> tuple[Part, ...]:
    """Expand the custom-type markers in rendered text into lm15 content parts.

    Adapters render every field value into one string. A `dspy.Type` whose
    `format()` returns content parts serializes them behind a marker, so that
    the parts land in the user message exactly where the field appears.
    """
    merged: list[Part] = []
    # Captured marker payloads alternate with the surrounding prompt text.
    for index, chunk in enumerate(_MARKER_PATTERN.split(text)):
        if not chunk and index % 2 == 0:
            continue
        values = _payload_values(chunk.strip()) if index % 2 else [chunk]
        for value in values:
            if isinstance(value, dict):
                part = part_from_dict(value)
            else:
                part = value if not isinstance(value, str) and _is_part(value) else TextPart(str(value))
            # Only coalesce plain text; continuation metadata belongs to its original part.
            if (
                merged
                and isinstance(part, TextPart)
                and isinstance(merged[-1], TextPart)
                and not part.continuation
                and not merged[-1].continuation
            ):
                merged[-1] = TextPart(merged[-1].text + part.text)
            else:
                merged.append(part)
    return tuple(merged) or (TextPart(""),)


def _payload_values(payload: str) -> list[Any]:
    scope = _part_tokens.get()
    if scope is not None:
        parts_by_token = scope[1]
        # The token as rendered, or JSON-encoded once (a list or dict value), which the payload parser also accepts.
        parts = parts_by_token.get(payload) or parts_by_token.get(payload.replace('\\"', '"'))
        if parts is not None:
            return list(parts)
    return _values_from_payload(payload)


def _round_trips(part: Part) -> bool:
    """Whether `part_from_dict(part_to_dict(part))` rebuilds an equal part, so a token can stand in for its JSON."""
    plain = isinstance(part, TextPart) or (isinstance(part, _MediaMixin) and part.path is None)
    return plain and not part.continuation


_T = TypeVar("_T")


def render_with_part_tokens(render: Callable[[], _T]) -> _T:
    """Run an adapter's prompt rendering with content parts passed through the text as tokens.

    Returns what `render()` returns with the JSON payload encoding; tokens just skip encoding and decoding
    the parts. If any token is left in the result, i.e. it landed somewhere `parts_from_text` does not read
    (assistant text, say), the rendering is redone without tokens.
    """
    if _part_tokens.get() is not None:
        return render()
    nonce = f"{_PROCESS_NONCE}.{next(_render_ids)}"
    parts_by_token: dict[str, tuple[Part, ...]] = {}
    reset = _part_tokens.set((nonce, parts_by_token))
    try:
        result = render()
    finally:
        _part_tokens.reset(reset)
    if parts_by_token and _mentions(result, f"{nonce}-"):
        result = render()
    return result


def _mentions(value: Any, needle: str) -> bool:
    if isinstance(value, str):
        return needle in value
    if isinstance(value, (list, tuple)):
        return any(_mentions(item, needle) for item in value)
    if isinstance(value, dict):
        return any(_mentions(key, needle) or _mentions(item, needle) for key, item in value.items())
    if isinstance(value, _MediaMixin):
        return False  # Media fields are never rendered text; skip scanning multi-MB base64.
    if dataclasses.is_dataclass(value):
        return any(_mentions(getattr(value, field.name), needle) for field in dataclasses.fields(value))
    return False


def _values_from_payload(payload: str) -> list[Any]:
    for parse in (json.loads, _parse_doubly_quoted_json):
        try:
            data = parse(payload)
            return data if isinstance(data, list) else [payload]
        except (ValueError, TypeError):
            continue
    return [payload]


def _parse_doubly_quoted_json(json_str: str) -> Any:
    """
    Parse a doubly quoted JSON string into a Python dict.
    `dspy.Type` can be json-encoded twice if included in either list or dict, e.g., `list[dspy.experimental.Document]`
    """
    return json.loads(json.loads(f'"{json_str}"'))


def split_data_uri(value: str) -> tuple[str, str] | None:
    """`data:<media_type>;base64,<payload>` -> (media_type, payload), else None."""
    if not value.startswith("data:"):
        return None
    head, sep, payload = value[5:].partition(",")
    if not sep or not head.endswith(";base64") or not payload:
        raise ValueError("A data URI must look like data:<media-type>;base64,<payload>")
    return head[: -len(";base64")], payload
