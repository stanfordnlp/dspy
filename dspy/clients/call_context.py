"""Task-local progress for retry/fallback policy, never part of a model Request."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class StreamProgress:
    emitted: bool = False


_adapter_calls = ContextVar("dspy_adapter_stream_progress", default=())


@contextmanager
def adapter_fallback_scope():
    progress = StreamProgress()
    token = _adapter_calls.set((*_adapter_calls.get(), progress))
    try:
        yield progress
    finally:
        _adapter_calls.reset(token)


def stream_emitted():
    # A nested extraction call's visible output also prevents its parent from
    # replaying a program segment. Independent concurrent calls have own scopes.
    for progress in _adapter_calls.get():
        progress.emitted = True


_field_error_fallback = ContextVar("dspy_adapter_field_error_fallback", default=False)


@contextmanager
def adapter_field_error_fallback_scope():
    """Opt the current call into the JSONAdapter fallback for `AdapterFieldParseError`.

    `ChatAdapter` skips its JSONAdapter retry when the response is well-formed but a
    field value fails to parse or validate. Modules where one such value would end a
    multi-turn loop (ReAct) enable this scope around their inner calls so the retry
    still happens there, without changing single-call behavior.
    """
    token = _field_error_fallback.set(True)
    try:
        yield
    finally:
        _field_error_fallback.reset(token)


def field_error_fallback_enabled() -> bool:
    return _field_error_fallback.get()
