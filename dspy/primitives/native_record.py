"""Invocation-local capture for native assistant completions."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, fields
from enum import Enum, auto
from functools import wraps
from inspect import iscoroutinefunction
from pathlib import PosixPath, PurePosixPath, PureWindowsPath, WindowsPath
from struct import pack
from threading import current_thread
from typing import Any, get_args

from pydantic import BaseModel

from dspy._vendor.lm15.serde import message_to_dict
from dspy._vendor.lm15.types import ContinuationState, Part, TokenLogprob, TopLogprob
from dspy.lm15 import Message, Response

_NATIVE_RECORD_KEY = "__dspy_native_record__"
_UNAVAILABLE = object()
_MESSAGE_NODES = (Message, ContinuationState, *get_args(Part))


@dataclass(frozen=True, repr=False)
class OriginMetadata:
    provider: str | None = None
    reported_model: str | None = None
    route: str | None = None
    resolved_model: str | None = None

    @property
    def source_model(self) -> str | None:
        return self.resolved_model or self.reported_model

    @property
    def model_evidence(self) -> str | None:
        if self.resolved_model is not None:
            return "route-resolved"
        if self.reported_model is not None:
            return "provider-reported"
        return None


def _typed_key(value, *, hashed=False, message=False):
    """Type-aware comparison that preserves sequence and mapping order."""
    kind = type(value)
    if type(kind) is not type and type(kind) is not type(BaseModel):
        raise TypeError("Unsupported native snapshot type")
    if kind in (type(None), bool, int, str, bytes):
        return kind, value
    if kind is float:
        return kind, pack("!d", value)
    if kind is dict:
        entries = tuple(
            (_typed_key(key, hashed=True, message=message), _typed_key(item, message=message))
            for key, item in value.items()
        )
        if len({key for key, _ in entries}) != len(entries):
            raise ValueError("Ambiguous native snapshot mapping keys")
        return kind, entries
    if kind in (list, tuple):
        return kind, tuple(_typed_key(item, hashed=hashed, message=message) for item in value)
    if kind in (set, frozenset):
        members = frozenset(_typed_key(item, hashed=True, message=message) for item in value)
        if len(members) != len(value):
            raise ValueError("Ambiguous native snapshot set members")
        return kind, members
    if message and kind in (PosixPath, PurePosixPath, PureWindowsPath, WindowsPath):
        return kind, str(value)
    if kind in (_MESSAGE_NODES if message else (TokenLogprob, TopLogprob, OriginMetadata)):
        return kind, tuple(
            _typed_key(getattr(value, item.name), hashed=hashed, message=message) for item in fields(kind)
        )
    if (
        not hashed and not message and isinstance(value, BaseModel)
        and kind.__deepcopy__ is BaseModel.__deepcopy__
        and kind.__new__ is BaseModel.__new__
        and kind.__getattribute__ is BaseModel.__getattribute__
        and all(
            not cls.__dict__.get("__slots__")
            for cls in kind.__mro__ if cls is not BaseModel
        )
    ):
        return (
            kind,
            tuple(_typed_key(object.__getattribute__(value, name)) for name in (
                "__dict__", "__pydantic_extra__", "__pydantic_private__", "__pydantic_fields_set__",
            )),
        )
    raise TypeError("Unsupported native snapshot value")


def _snapshot_fields_match(actual, expected):
    try:
        return (
            type(actual) is dict and type(expected) is dict
            and all(type(key) is str for key in actual)
            and all(type(key) is str for key in expected)
            and actual.keys() == expected.keys()
            and all(_typed_key(actual[key]) == _typed_key(expected[key]) for key in expected)
        )
    except Exception:
        return False


def _clone_fields(value):
    key = _typed_key(value)
    clone = deepcopy(value)
    if _typed_key(clone) != key:
        raise ValueError("Lossy native snapshot")
    return clone


def _message_key(message):
    return _typed_key(message, message=True), _typed_key(message_to_dict(message))


def _clone_message(message):
    from dspy.primitives._native_record_codec import _decode_message, _encode_message

    clone = _decode_message(_encode_message(message))
    if _message_key(clone) != _message_key(message):
        raise ValueError("Lossy native message snapshot")
    return clone


@dataclass(frozen=True, repr=False)
class NativeRecord:
    message: Message
    input_snapshot: dict[str, Any]
    parsed_snapshot: dict[str, Any]
    origin: OriginMetadata
    _integrity: tuple = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "_integrity", self._content_key())

    def _content_key(self):
        return (
            _message_key(self.message), _typed_key(self.input_snapshot),
            _typed_key(self.parsed_snapshot), _typed_key(self.origin),
        )

    def is_intact(self):
        try:
            return self._content_key() == self._integrity
        except Exception:
            return False

    def clone_if_intact(self):
        """Return an independently owned record, or None for an invalid record."""
        try:
            if self.is_intact():
                return NativeRecord(
                    _clone_message(self.message), _clone_fields(self.input_snapshot),
                    _clone_fields(self.parsed_snapshot), _clone_fields(self.origin),
                )
        except Exception:
            pass
        return None


def _tool_output_matches(actual, expected):
    from dspy.adapters.types.tool import ToolCalls
    from dspy.primitives._native_record_codec import _encode_value

    if _snapshot_fields_match({"value": actual}, {"value": expected}):
        return True
    if (
        type(actual) is not ToolCalls or type(expected) is not ToolCalls
        or expected.tool_call_results is not None or actual.tool_call_results is None
    ):
        return False
    _encode_value(actual.tool_call_results)
    if type(actual.tool_call_results) not in (list, tuple, dict):
        from dspy.adapters.types.tool import ToolCallResults

        if type(actual.tool_call_results) is not ToolCallResults:
            return False
    stripped = _clone_fields(actual)
    stripped.__dict__["tool_call_results"] = None
    if "tool_call_results" in expected.model_fields_set:
        stripped.model_fields_set.add("tool_call_results")
    else:
        stripped.model_fields_set.discard("tool_call_results")
    return _snapshot_fields_match({"value": stripped}, {"value": expected})


def _history_field_mapping(record, source_to_current):
    source = record.input_snapshot.keys() | record.parsed_snapshot.keys()
    mapping = {} if source_to_current is None else source_to_current
    if type(mapping) is not dict or any(type(k) is not str or type(v) is not str for k, v in mapping.items()):
        raise ValueError("Invalid native History field mapping")
    current = {name: mapping.get(name, name) for name in source}
    if len(set(current.values())) != len(source) or _NATIVE_RECORD_KEY in current.values():
        raise ValueError("Conflicting native History field mapping")
    return current


def _validate_history_record(record, entry, *, source_to_current=None, allowed_extra_fields=()):
    """Validate the associated turn and return independent evidence for later use."""
    from dspy.primitives._native_record_codec import _valid_namespace, _valid_origin

    try:
        if (
            type(record) is not NativeRecord or type(entry) is not dict
            or any(type(key) is not str for key in entry) or entry.get(_NATIVE_RECORD_KEY) is not record
        ):
            return None
        detached = record.clone_if_intact()
        if (
            detached is None or detached.message.role != "assistant" or not _valid_origin(detached.origin)
            or not _valid_namespace(detached.input_snapshot, detached.parsed_snapshot)
        ):
            return None
        names = _history_field_mapping(detached, source_to_current)
        extra = set(allowed_extra_fields)
        if _NATIVE_RECORD_KEY in extra or extra.intersection(names.values()):
            return None
        if entry.keys() - {_NATIVE_RECORD_KEY} != set(names.values()) | extra:
            return None
        inputs = {key: entry[names[key]] for key in detached.input_snapshot}
        if not _snapshot_fields_match(inputs, detached.input_snapshot):
            return None
        if all(_tool_output_matches(entry[names[key]], value) for key, value in detached.parsed_snapshot.items()):
            return detached
    except Exception:
        pass
    return None


class _State(Enum):
    ACTIVE = auto()
    SEALED = auto()
    DISCARDED = auto()


def _task():
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None


@dataclass
class _Attempt:
    recorder: _Recorder
    adapter: object
    authorized: bool
    batch: tuple | None = None
    request_tool_field: str | None = None


class _Recorder:
    def __init__(self, adapter, inputs):
        self.adapter = adapter
        self._thread = current_thread()
        self._task = _task()
        self.state = _State.ACTIVE
        self.records: tuple[NativeRecord | None, ...] = ()
        self._accepted = None
        self._origins = {}
        self._inputs = {}
        if adapter is not None:
            for name, value in inputs.items():
                try:
                    self._inputs[name] = _clone_fields(value)
                except Exception:
                    self._inputs[name] = _UNAVAILABLE

    def owns_context(self):
        return self.state is _State.ACTIVE and self._thread is current_thread() and self._task is _task()

    def capture(self, response, row, *, request_tool_field=None):
        try:
            inputs = {name: value for name, value in self._inputs.items() if name != request_tool_field}
            if (
                all(value is not _UNAVAILABLE for value in inputs.values())
                and type(response) is Response and type(response.message) is Message
                and response.message.role == "assistant" and type(row) is dict
            ):
                evidence = self._origins.get(id(response))
                origin = evidence[1] if evidence is not None and evidence[0] is response else OriginMetadata()
                return NativeRecord(
                    _clone_message(response.message), _clone_fields(inputs),
                    _clone_fields(row), _clone_fields(origin),
                )
        except Exception:
            pass
        return None

    def seal(self, batch):
        if not self.owns_context():
            return
        accepted = self._accepted
        if accepted is not None:
            candidate, rows, records = accepted
            if (
                batch is candidate and len(batch) == len(rows) == len(records)
                and all(actual is expected for actual, expected in zip(batch, rows, strict=True))
                and self._contents_match(batch, records)
            ):
                self.records = records
                self.state = _State.SEALED
                self._clear_staged()
                return
        self.discard()

    @staticmethod
    def _contents_match(batch, records):
        try:
            return all(
                record is None or (
                    record.is_intact() and _typed_key(row) == record._integrity[2]
                )
                for row, record in zip(batch, records, strict=True)
            )
        except Exception:
            return False

    def _clear_staged(self):
        self._accepted = None
        self._origins.clear()
        self._inputs.clear()

    def discard(self):
        self.records = ()
        self.state = _State.DISCARDED
        self._clear_staged()


_recorder: ContextVar[_Recorder | None] = ContextVar("dspy_native_recorder", default=None)
_attempt: ContextVar[_Attempt | None] = ContextVar("dspy_native_attempt", default=None)


@contextmanager
def _record_native(adapter, inputs=None):
    recorder = _Recorder(adapter, {} if inputs is None else inputs)
    token = _recorder.set(recorder)
    attempt_token = _attempt.set(None)
    try:
        yield recorder
    except BaseException:
        recorder.discard()
        raise
    finally:
        _attempt.reset(attempt_token)
        _recorder.reset(token)
        if recorder.state is _State.ACTIVE:
            recorder.discard()


@contextmanager
def _adapter_attempt(adapter):
    recorder = _recorder.get()
    parent = _attempt.get()
    attempt = None
    if recorder is not None and recorder.owns_context():
        # Even a same-instance recursive call has a separate, unauthorized scope.
        attempt = _Attempt(recorder, adapter, parent is None and recorder.adapter is adapter)
    token = _attempt.set(attempt)
    try:
        yield attempt if attempt is not None and attempt.authorized else None
    finally:
        _attempt.reset(token)


def _record_adapter_attempt(fn):
    if iscoroutinefunction(fn):
        @wraps(fn)
        async def asynchronous(self, *args, **kwargs):
            with _adapter_attempt(self) as attempt:
                batch = await fn(self, *args, **kwargs)
                _adopt_batch(attempt, batch)
                return batch
        return asynchronous

    @wraps(fn)
    def synchronous(self, *args, **kwargs):
        with _adapter_attempt(self) as attempt:
            batch = fn(self, *args, **kwargs)
            _adopt_batch(attempt, batch)
            return batch
    return synchronous


def _adopt_batch(attempt, batch):
    if attempt is not None and attempt.batch is not None and batch is attempt.batch[0]:
        attempt.recorder._accepted = attempt.batch


@contextmanager
def _record_fallback(adapter, fallback):
    recorder = _recorder.get()
    if recorder is None or recorder.adapter is not adapter or not recorder.owns_context() or _attempt.get() is not None:
        yield
        return
    recorder._accepted = None
    recorder._origins.clear()
    recorder.adapter = fallback
    try:
        yield
    finally:
        recorder.adapter = adapter


def _active_attempt(adapter):
    attempt = _attempt.get()
    if (
        attempt is not None and attempt.adapter is adapter and attempt.authorized
        and attempt.recorder.owns_context()
    ):
        return attempt
    return None


def _stage_native(attempt, responses, batch, records):
    if (
        attempt is not None and _active_attempt(attempt.adapter) is attempt
        and len(responses) == len(batch) == len(records)
        and len({id(response) for response in responses}) == len(responses)
        and len({id(row) for row in batch}) == len(batch)
        and all(type(row) is dict for row in batch)
    ):
        attempt.batch = (batch, tuple(batch), tuple(records))


def _note_native_origin(response: Response, origin: OriginMetadata | None):
    attempt = _attempt.get()
    if origin is not None and attempt is not None and _active_attempt(attempt.adapter) is attempt:
        attempt.recorder._origins[id(response)] = (response, origin)
