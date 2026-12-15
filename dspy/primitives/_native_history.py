"""Private positional evidence for alternatives to an ordinary request."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from itertools import pairwise
from threading import current_thread

from dspy.lm15 import Message, Request
from dspy.primitives.native_record import NativeRecord, _message_key, _task


@dataclass(frozen=True, repr=False)
class _HistoryAlternative:
    start: int
    stop: int
    record: NativeRecord


@dataclass(frozen=True, repr=False)
class _MessageAssociations:
    messages: tuple[Message, ...]
    keys: tuple
    alternatives: tuple[_HistoryAlternative, ...]


@dataclass(frozen=True, repr=False)
class _PreparedHistory:
    request: Request
    associations: _MessageAssociations


def _valid_ranges(messages, alternatives):
    stop = 0
    for alt in alternatives:
        if (
            type(alt) is not _HistoryAlternative
            or type(alt.start) is not int or type(alt.stop) is not int
            or not stop <= alt.start <= alt.stop <= len(messages)
            or any(message.role != "assistant" for message in messages[alt.start:alt.stop])
        ):
            return False
        stop = alt.stop
    return True


def _seal_associations(messages, alternatives):
    try:
        messages, alternatives = tuple(messages), tuple(alternatives)
        if not alternatives or not _valid_ranges(messages, alternatives):
            return None
        accepted = []
        for alt in alternatives:
            if type(alt.record) is NativeRecord:
                record = alt.record.clone_if_intact()
                if record is not None and record.message.role == "assistant":
                    accepted.append(replace(alt, record=record))
        if accepted:
            return _MessageAssociations(messages, tuple(map(_message_key, messages)), tuple(accepted))
    except Exception:
        pass
    return None


def _associations_match(association, messages, *, require_identity=True):
    try:
        return (
            type(association) is _MessageAssociations
            and len(messages) == len(association.messages)
            and (not require_identity or all(a is b for a, b in zip(messages, association.messages, strict=True)))
            and tuple(map(_message_key, messages)) == association.keys
            and _valid_ranges(messages, association.alternatives)
            and all(type(a.record) is NativeRecord and a.record.message.role == "assistant" and a.record.is_intact()
                    for a in association.alternatives)
        )
    except Exception:
        return False


def _rebase_associations(association, new_messages, boundaries):
    try:
        if association is None or not _associations_match(association, association.messages):
            return None
        if (
            len(boundaries) != len(association.messages) + 1
            or any(type(i) is not int or not 0 <= i <= len(new_messages) for i in boundaries)
            or any(a > b for a, b in pairwise(boundaries))
            or boundaries[-1] != len(new_messages)
        ):
            return None
        alternatives = []
        for alt in association.alternatives:
            start, stop = boundaries[alt.start], boundaries[alt.stop]
            old = association.messages[alt.start:alt.stop]
            new = new_messages[start:stop]
            if len(old) == len(new) and all(a is b for a, b in zip(old, new, strict=True)):
                alternatives.append(_HistoryAlternative(start, stop, alt.record))
        return _seal_associations(new_messages, alternatives)
    except Exception:
        return None


def _candidate_history(association, request):
    try:
        if _associations_match(association, request.messages):
            return _seal_associations(request.messages, association.alternatives)
    except Exception:
        pass
    return None


def _prepare_history(snapshot, association):
    try:
        if _associations_match(association, snapshot.messages, require_identity=False):
            sealed = _seal_associations(snapshot.messages, association.alternatives)
            if sealed is not None:
                return _PreparedHistory(snapshot, sealed)
    except Exception:
        pass
    return None


def _assemble_history_request(prepared_history, selected):
    try:
        if type(prepared_history) is not _PreparedHistory or type(selected) not in (set, frozenset):
            return None
        base, association = prepared_history.request, prepared_history.associations
        if not _associations_match(association, base.messages):
            return None
        if any(type(i) is not int or not 0 <= i < len(association.alternatives) for i in selected):
            return None
        if not selected:
            return base
        out = []
        cursor = 0
        for index, alt in enumerate(association.alternatives):
            out.extend(base.messages[cursor:alt.start])
            if index in selected:
                record = alt.record.clone_if_intact()
                if record is None:
                    return None
                out.append(record.message)
            else:
                out.extend(base.messages[alt.start:alt.stop])
            cursor = alt.stop
        out.extend(base.messages[cursor:])
        return replace(base, messages=tuple(out))
    except Exception:
        return None


@dataclass(repr=False)
class _HistoryFormatWitness:
    adapter: object
    original_signature: object
    processed_signature: object
    demos: object
    inputs: object
    thread: object
    task: object
    active: bool = True
    claimed: bool = False
    prompt: object = None
    associations: _MessageAssociations | None = None


@dataclass(repr=False)
class _RequestHistoryWitness:
    lm: object
    request: Request
    associations: _MessageAssociations | None
    thread: object
    task: object
    active: bool = True
    consumed: bool = False


_format_history = ContextVar("native_history_format", default=None)
_request_history = ContextVar("native_history_request", default=None)


def _owned(witness):
    return (
        witness is not None and witness.active
        and witness.thread is current_thread() and witness.task is _task()
    )


@contextmanager
def _history_format_scope(adapter, original, processed, demos, inputs, *, enabled):
    witness = None
    if enabled:
        try:
            witness = _HistoryFormatWitness(adapter, original, processed, demos, inputs, current_thread(), _task())
        except Exception:
            pass
    token = _format_history.set(witness)
    try:
        yield witness
    finally:
        if witness is not None:
            witness.active = False
            witness.adapter = witness.original_signature = witness.processed_signature = None
            witness.demos = witness.inputs = witness.prompt = witness.associations = None
            witness.thread = witness.task = None
        _format_history.reset(token)


def _claim_history_format(adapter, signature, demos, inputs):
    try:
        witness = _format_history.get()
        if (
            _owned(witness) and not witness.claimed and witness.adapter is adapter
            and witness.processed_signature is signature and witness.demos is demos and witness.inputs is inputs
        ):
            witness.claimed = True
            return witness
    except Exception:
        pass
    return None


def _publish_prompt_history(witness, prompt, alternatives):
    try:
        if _owned(witness) and _format_history.get() is witness and witness.claimed and witness.prompt is None:
            witness.prompt = prompt
            witness.associations = _seal_associations(prompt.messages, alternatives)
    except Exception:
        pass


def _take_prompt_history(witness, prompt):
    try:
        if _owned(witness) and _format_history.get() is witness and witness.prompt is prompt:
            association = witness.associations
            witness.associations = None
            if _associations_match(association, prompt.messages):
                return association
    except Exception:
        pass
    return None


@contextmanager
def _bind_request_history(lm, request, associations):
    witness = None
    try:
        if associations is not None and _associations_match(associations, request.messages):
            witness = _RequestHistoryWitness(lm, request, associations, current_thread(), _task())
    except Exception:
        pass
    token = _request_history.set(witness)
    try:
        yield
    finally:
        if witness is not None:
            witness.active = False
            witness.associations = witness.lm = witness.request = None
            witness.thread = witness.task = None
        _request_history.reset(token)


def _take_request_history(lm, request):
    try:
        witness = _request_history.get()
        if _owned(witness) and not witness.consumed and witness.lm is lm and witness.request is request:
            witness.consumed = True
            if _associations_match(witness.associations, request.messages):
                return witness.associations
    except Exception:
        pass
    return None

@dataclass(frozen=True, repr=False)
class _AsyncHistoryHandoff:
    lm: object
    request: Request
    associations: _MessageAssociations


def _take_async_request_history(lm, prompt, options):
    """Consume authorization in the owning task before offloading preparation."""
    try:
        if "request" in options:
            if prompt is not None:
                return None
            prompt = options["request"]
        if isinstance(prompt, Request):
            association = _take_request_history(lm, prompt)
            detached = _candidate_history(association, prompt)
            if detached is not None:
                return _AsyncHistoryHandoff(lm, prompt, detached)
    except Exception:
        pass
    return None


def _receive_async_request_history(handoff, lm, request):
    try:
        if (
            type(handoff) is _AsyncHistoryHandoff and handoff.lm is lm and handoff.request is request
            and _associations_match(handoff.associations, request.messages)
        ):
            return handoff.associations
    except Exception:
        pass
    return None
