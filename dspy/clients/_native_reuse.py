"""Offline, private evidence for hypothetical native History choices."""

import re
from dataclasses import dataclass, replace
from enum import Enum
from typing import NamedTuple

from dspy._vendor.lm15.adaptation import Adaptation
from dspy._vendor.lm15.providers.async_base import AsyncGeminiLM
from dspy._vendor.lm15.providers.base import _client_side_stop
from dspy._vendor.lm15.providers.gemini import GeminiLM
from dspy._vendor.lm15.router import ADAPTERS, ASYNC_ADAPTERS, _build_planning_lm, _routed_request
from dspy._vendor.lm15.serde import request_to_dict
from dspy._vendor.lm15.types import ContinuationState, ToolResultPart
from dspy.clients.backend_selection import select_backend
from dspy.clients.engines._source_evidence import (
    _GEMINI_ROUTE,
    _GEMINI_URL,
    _is_regular_gemini_surface,
    _model_identifier,
)
from dspy.clients.engines.lm15_engine import AsyncLM15Engine, LM15Engine, timeouts_for
from dspy.lm15 import (
    Message,
    Request,
    RouterConfig,
    TextPart,
    ThinkingPart,
    Timeouts,
    ToolCallPart,
    UnsupportedFeatureError,
)
from dspy.primitives._native_history import _assemble_history_request, _associations_match
from dspy.primitives.native_record import NativeRecord, _message_key, _typed_key


class _ReuseVerdict(Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


@dataclass(frozen=True, repr=False)
class _DestinationFacts:
    provider: str
    resolved_model: str
    route: str
    writer: str
    streaming: bool
    asynchronous: bool
    policy: str


class _SelectionKey(NamedTuple):
    engine: str
    model_type: str
    effective_model_type: str
    provider: str
    resolved_model: str
    adapter: str
    declared: bool
    endpoint: str
    route: str
    writer: str
    policy: str
    streaming: bool
    asynchronous: bool
    timeouts: Timeouts | None


@dataclass(frozen=True, repr=False)
class _PositionedCandidate:
    ordinal: int
    message_index: int


@dataclass(frozen=True, repr=False)
class _TurnDecision:
    ordinal: int
    verdict: _ReuseVerdict
    reason: str


@dataclass(frozen=True, repr=False)
class _HistoryChoices:
    baseline: Request
    request: Request
    selected: frozenset[int]
    decisions: tuple[_TurnDecision, ...]
    destination: _DestinationFacts | None
    preview_keys: tuple | None = None
    selection_key: _SelectionKey | None = None


@dataclass(frozen=True, repr=False)
class _DestinationContext:
    facts: _DestinationFacts
    request: Request
    keys: tuple
    provider: GeminiLM | AsyncGeminiLM
    writer: GeminiLM
    routed: Request
    selection_key: _SelectionKey


@dataclass(frozen=True)
class _ReportingCoverage:
    parts: frozenset[str] = frozenset()
    states: frozenset[tuple[str, str]] = frozenset()
    strict_exclusive: bool = False


@dataclass(frozen=True)
class _ModelRule:
    """Evidence for one exact model on regular Gemini GenerateContent."""

    documentation: str
    reported_models: frozenset[str]
    signed_part_types: frozenset[str]
    unsigned_tool_calls: bool
    requires_prefix_evidence: bool
    requires_thinking: bool


# Separate external gates. Neither mock wire equality nor a similar model
# name provides an entry in either table.
_REPORTING_BRANCHES: dict[tuple[str, str, bool, bool], _ReportingCoverage] = {}
_MODEL_RULES: dict[str, _ModelRule] = {}
_PATH = re.compile(
    r"messages\[(0|[1-9][0-9]*)\]\.parts\[(0|[1-9][0-9]*)\]"
    r"(?:\.continuation\[(0|[1-9][0-9]*)\])?", re.ASCII,
)
_WRITER = "lm15.GeminiLM"


class _OfflineTransport:
    """Borrowed inert transport for the throwaway planner."""

    def stream(self, request):
        raise RuntimeError("Native History preview attempted transport I/O")


def _request_keys(request):
    return (_typed_key(request_to_dict(request)), tuple(map(_message_key, request.messages)))


def _positioned_candidates(sidecar, selected, assembled):
    try:
        if not _associations_match(sidecar.associations, sidecar.request.messages):
            return None
        alternatives = sidecar.associations.alternatives
        if any(type(i) is not int or not 0 <= i < len(alternatives) for i in selected):
            return None
        old = 0
        expected, positioned = [], []
        for ordinal, alt in enumerate(alternatives):
            expected.extend(sidecar.request.messages[old:alt.start])
            if ordinal in selected:
                new = len(expected)
                actual = assembled.messages[new]
                if actual.role != "assistant" or _message_key(actual) != _message_key(alt.record.message):
                    return None
                positioned.append(_PositionedCandidate(ordinal, new))
                expected.append(actual)
            else:
                expected.extend(sidecar.request.messages[alt.start:alt.stop])
            old = alt.stop
        expected.extend(sidecar.request.messages[old:])
        if len(expected) != len(assembled.messages) or any(
            a is not b for a, b in zip(expected, assembled.messages, strict=True)
        ):
            return None
        original, proposed = request_to_dict(sidecar.request), request_to_dict(assembled)
        original.pop("messages")
        proposed.pop("messages")
        if _typed_key(original) == _typed_key(proposed):
            return tuple(positioned)
    except Exception:
        pass
    return None


def _required_native_items(message):
    """Return ordered (part index, state index) requirements, or unknown.

    An index of None denotes the part itself. The candidate grammar has no
    verified coverage for message-level state.
    """
    if type(message) is not Message or message.role != "assistant" or message.continuation:
        return None
    items = []
    signed = False
    for index, part in enumerate(message.parts):
        if type(part) not in (ThinkingPart, TextPart, ToolCallPart):
            return None
        items.append((index, None))
        if not part.continuation:
            if type(part) is ThinkingPart:
                return None
            continue
        if len(part.continuation) != 1:
            return None
        state = part.continuation[0]
        if (
            type(state) is not ContinuationState or state.provider != "gemini" or state.kind != "thought_signature"
            or type(state.data) is not dict or state.data.keys() != {"value"}
            or type(state.data["value"]) is not str or not state.data["value"]
        ):
            return None
        signed = True
        items.append((index, 0))
    return tuple(items) if signed else None


def _has_unproved_settings(request):
    cache = request.config.cache
    return bool(request.config.extensions) or (cache is not None and cache.resource is not None)


def _inspect_destination(lm, options, request, *, streaming, asynchronous):
    if type(lm.engine) is not str or lm.engine not in ("auto", "lm15") or request.model != lm.model:
        return None
    selection = select_backend(lm, options, request=request)
    resolution = selection.resolution
    if (
        not selection.native or resolution is None or resolution.declared
        or resolution.provider != "gemini" or resolution.adapter != "GeminiLM"
        or selection.model_type != "chat" or _model_identifier(resolution.model) is None
        or _has_unproved_settings(request)
    ):
        return None
    url = selection.clients.get("api_base") or selection.clients.get("base_url")
    config = RouterConfig(
        env={}, base_urls={"gemini": url} if url else None,
        timeouts=timeouts_for(selection.clients.get("timeout")),
    )
    facts = _DestinationFacts("gemini", resolution.model, _GEMINI_ROUTE, _WRITER,
                              streaming, asynchronous, config.adaptations)
    key = _selection_key(lm, request, selection, facts)
    if key is None:
        return None
    adapters = ASYNC_ADAPTERS if asynchronous else ADAPTERS
    provider = _build_planning_lm(resolution, config, adapters, _OfflineTransport())
    expected = AsyncGeminiLM if asynchronous else GeminiLM
    if type(provider) is not expected or provider.provider != "gemini":
        return None
    writer = provider._inner if asynchronous else provider
    routed = _routed_request(request, resolution)
    if (
        type(writer) is not GeminiLM or writer.provider != provider.provider or writer.base_url != provider.base_url
        or writer.base_url.rstrip("/") != _GEMINI_URL or not _is_regular_gemini_surface(writer, routed)
        or writer.adaptations != facts.policy or provider.adaptations != facts.policy
        or not getattr(provider.supports, "stream" if streaming else "complete")
    ):
        return None
    return _DestinationContext(facts, request, _request_keys(request), provider, writer, routed, key)


def _native_replay_available():
    return any(coverage.parts and coverage.states for coverage in _REPORTING_BRANCHES.values()) and any(
        rule.documentation and rule.reported_models for rule in _MODEL_RULES.values()
    )


def _selection_key(lm, request, selection, destination):
    """Project only effective nonsecret facts for the proven regular surface."""
    route = selection.resolution
    if (
        type(lm.engine) is not str or lm.engine not in ("auto", "lm15")
        or lm.model != request.model or not selection.native or route is None or route.declared
        or (route.provider, route.model, route.adapter) != (destination.provider, destination.resolved_model, "GeminiLM")
        or selection.model_type != "chat"
    ):
        return None
    endpoint = selection.clients.get("api_base") or selection.clients.get("base_url") or _GEMINI_URL
    if type(endpoint) is not str or endpoint.rstrip("/") != _GEMINI_URL:
        return None
    return _SelectionKey(
        lm.engine, lm.model_type, selection.model_type, route.provider, route.model, route.adapter, route.declared,
        _GEMINI_URL, destination.route, destination.writer, destination.policy, destination.streaming,
        destination.asynchronous, timeouts_for(selection.clients.get("timeout")),
    )


def _selected_positions_match(sidecar, choices):
    positions = _positioned_candidates(sidecar, choices.selected, choices.request)
    if not positions:
        return False
    supported = {d.ordinal for d in choices.decisions if d.verdict is _ReuseVerdict.SUPPORTED}
    return supported == choices.selected and all(
        check_model_reuse(sidecar.associations.alternatives[p.ordinal].record,
                          choices.destination, choices.request, p.message_index) is _ReuseVerdict.SUPPORTED
        for p in positions
    )


def _actual_target_matches(backend, provider, routed, binding):
    from dspy.clients.engines._source_evidence import _inspect_target

    destination = binding.destination
    if type(backend) is not (AsyncLM15Engine if destination.asynchronous else LM15Engine) or type(routed) is not Request:
        return False
    facts = _inspect_target(backend, provider, routed, asynchronous=destination.asynchronous)
    if facts is None or (facts.provider, facts.resolved_model, facts.route) != (
        destination.provider, destination.resolved_model, destination.route,
    ):
        return False
    writer = provider._inner if destination.asynchronous else provider
    return (
        destination.writer == _WRITER
        and provider.adaptations == writer.adaptations == backend.config.adaptations == destination.policy
        and backend.model_type == binding.selection_key.model_type
        and backend.config.timeouts == binding.selection_key.timeouts
        and getattr(provider.supports, "stream" if destination.streaming else "complete")
        and _request_keys(replace(routed, model=binding.request.model)) == binding.request_keys
    )


def _writer_coverage(facts):
    return _REPORTING_BRANCHES.get((facts.writer, facts.route, facts.streaming, facts.asynchronous), _ReportingCoverage())


def _preview_matches(context, request):
    try:
        facts = context.facts
        return (
            request is context.request and _request_keys(request) == context.keys
            and context.provider.adaptations == facts.policy
            and context.writer.base_url.rstrip("/") == _GEMINI_URL
            and context.provider.base_url == context.writer.base_url
            and context.routed.model == facts.resolved_model
            and context.writer.provider == facts.provider
        )
    except Exception:
        return False


def _preview_gemini(context, request):
    """Use the pinned provider planner and its actual stream-mode builder."""
    if not _preview_matches(context, request):
        return None
    facts, provider, routed = context.facts, context.provider, context.routed
    if facts.streaming:
        _, records = context.writer._build(routed, stream=True, policy=facts.policy, planning=True)
    else:
        records = provider.plan(routed)
        if _client_side_stop(records):
            return None  # complete can delegate to stream; that path is unproved here
    if not _preview_matches(context, request):
        return None
    return records


def _covers_item(part, state_index, coverage):
    return (
        part.type in coverage.parts if state_index is None
        else (part.type, part.continuation[state_index].kind) in coverage.states
    )


def _coverage_missing(request, positions, coverage):
    missing = set()
    for position in positions:
        message = request.messages[position.message_index]
        items = _required_native_items(message)
        if items is None or not all(_covers_item(message.parts[j], k, coverage) for j, k in items):
            missing.add(position.ordinal)
    return missing


def _positioned_item(field, request, positions):
    if type(field) is not str:
        return None
    match = _PATH.fullmatch(field)
    if match is None:
        return None
    try:
        i, j = (int(x) for x in match.group(1, 2))
        k = int(match[3]) if match[3] is not None else None
    except ValueError:
        return None
    if i >= len(request.messages) or j >= len(request.messages[i].parts):
        return None
    part = request.messages[i].parts[j]
    if k is not None and k >= len(part.continuation):
        return None
    return next((p.ordinal for p in positions if p.message_index == i), None), part, k


def _loss_ordinals(adaptations, request, positions, *, coverage):
    """Return affected ordinals, including unverifiable positioned evidence."""
    all_ordinals = {p.ordinal for p in positions}
    if type(adaptations) is not tuple:
        return all_ordinals
    losses = set()
    for adaptation in adaptations:
        if type(adaptation) is not Adaptation or type(adaptation.field) is not str:
            return all_ordinals
        if not adaptation.field.startswith(("message", "part", "continuation")):
            continue
        item = _positioned_item(adaptation.field, request, positions)
        if item is None:
            return all_ordinals
        ordinal, part, k = item
        if ordinal is not None:
            # A recognized substitution/drop is loss. Any other action or
            # unproved coverage at a candidate position is unverifiable.
            if not _covers_item(part, k, coverage) or adaptation.action != "satisfied":
                losses.add(ordinal)
    return losses


def _strict_loss_ordinal(exc, request, positions, *, coverage):
    if type(exc) is not UnsupportedFeatureError or exc.provider != "gemini" or not coverage.strict_exclusive:
        return None
    item = _positioned_item(exc.feature, request, positions)
    if item is not None:
        ordinal, part, k = item
        if ordinal is not None and _covers_item(part, k, coverage):
            return ordinal
    return None


def _tool_group_matches(request, message_index):
    calls = [p for p in request.messages[message_index].parts if type(p) is ToolCallPart]
    following = request.messages[message_index + 1:message_index + 2]
    if not calls:
        return not following or following[0].role != "tool"
    if not following or following[0].role != "tool" or len({p.id for p in calls}) != len(calls):
        return False
    results = following[0].parts
    return (
        len(results) == len(calls) and all(type(p) is ToolResultPart and type(p.is_error) is bool for p in results)
        and [(p.id, p.name) for p in calls] == [(p.id, p.name) for p in results]
    )


def _reuse_decision(record, destination, request, message_index):
    unknown, unsupported = _ReuseVerdict.UNKNOWN, _ReuseVerdict.UNSUPPORTED
    if type(record) is not NativeRecord or not record.is_intact() or type(destination) is not _DestinationFacts:
        return unknown, "unverified_evidence"
    origin = record.origin
    pairs = ((origin.provider, destination.provider), (origin.route, destination.route),
             (origin.resolved_model, destination.resolved_model))
    if any(source is not None and source != target for source, target in pairs):
        return unsupported, "different_destination"
    if any(source is None for source, _ in pairs):
        return unknown, "missing_origin"
    if (destination.provider, destination.route, destination.writer) != ("gemini", _GEMINI_ROUTE, _WRITER):
        return unsupported, "unsupported_surface"
    model = destination.resolved_model
    rule = _MODEL_RULES.get(model)
    if not rule or not rule.documentation or any(token in model.lower().split("-") for token in ("latest", "auto")):
        return unknown, "unverified_model_identity"
    if origin.reported_model not in rule.reported_models:
        return unknown, "unverified_reported_revision"
    if _has_unproved_settings(request) or rule.requires_prefix_evidence:
        return unknown, "unverified_prefix_or_settings"
    reasoning = request.config.reasoning
    if rule.requires_thinking and (reasoning is None or reasoning.effort == "off"):
        return unknown, "unverified_thinking_settings"
    if type(message_index) is not int or not 0 <= message_index < len(request.messages):
        return unknown, "unverified_position"
    if _message_key(request.messages[message_index]) != _message_key(record.message):
        return unknown, "changed_candidate"
    items = _required_native_items(record.message)
    if items is None:
        return unsupported, "unsupported_native_state"
    if any(
        (part.continuation and part.type not in rule.signed_part_types)
        or (type(part) is ToolCallPart and not part.continuation and not rule.unsigned_tool_calls)
        for part in record.message.parts
    ):
        return unknown, "unverified_signature_rule"
    if not _tool_group_matches(request, message_index):
        return unsupported, "unverified_tool_group"
    return _ReuseVerdict.SUPPORTED, "verified_reuse"


def check_model_reuse(record, destination, request, message_index):
    """Level 2 only. A supported result does not prove writer coverage."""
    try:
        return _reuse_decision(record, destination, request, message_index)[0]
    except Exception:
        return _ReuseVerdict.UNKNOWN


def _choose_native_history(lm, call, *, streaming):
    """Compute the monotone choice without credentials or dispatch."""
    baseline, sidecar = call.request, call._native_history
    if sidecar is None or sidecar.request is not baseline or not _associations_match(sidecar.associations, baseline.messages):
        return _HistoryChoices(baseline, baseline, frozenset(), (), None)
    try:
        baseline_keys = _request_keys(baseline)
    except Exception:
        return _HistoryChoices(baseline, baseline, frozenset(), (), None)
    alternatives = sidecar.associations.alternatives
    decisions = {}
    selected = set(range(len(alternatives)))
    mode = {"streaming": streaming, "asynchronous": call.asynchronous}
    declined_preview = False

    def withdraw(ordinals, reason, verdict=_ReuseVerdict.UNKNOWN):
        for ordinal in ordinals:
            decisions[ordinal] = _TurnDecision(ordinal, verdict, reason)
        selected.difference_update(ordinals)

    def still_bound():
        try:
            return _associations_match(sidecar.associations, baseline.messages) and _request_keys(baseline) == baseline_keys
        except Exception:
            return False

    withdraw({i for i in selected if _required_native_items(alternatives[i].record.message) is None},
             "unverified_native_items")
    while selected:
        if not still_bound():
            withdraw(set(selected), "changed_baseline")
            break
        assembled = _assemble_history_request(sidecar, selected)
        positions = _positioned_candidates(sidecar, selected, assembled) if assembled is not None else None
        if not positions:
            withdraw(set(selected), "unverified_positions")
            break
        try:
            context = _inspect_destination(lm, call.options, assembled, **mode)
        except UnsupportedFeatureError:
            declined_preview = True
            withdraw(set(selected), "unattributed_destination_refusal")
            break
        if context is None:
            withdraw(set(selected), "unverified_destination")
            break
        coverage = _writer_coverage(context.facts)
        try:
            adaptations = _preview_gemini(context, assembled)
        except UnsupportedFeatureError as exc:
            declined_preview = True
            ordinal = None
            if still_bound() and _preview_matches(context, assembled):
                ordinal = _strict_loss_ordinal(exc, assembled, positions, coverage=coverage)
            withdraw({ordinal} if ordinal is not None else set(selected), "writer_refusal")
            continue
        if not still_bound() or not _preview_matches(context, assembled):
            withdraw(set(selected), "changed_preview")
            break
        losses = _loss_ordinals(adaptations, assembled, positions, coverage=coverage)
        missing = _coverage_missing(assembled, positions, coverage)
        if losses or missing:
            declined_preview |= bool(losses)
            withdraw(losses, "writer_loss_or_unverified_evidence")
            withdraw(missing - losses, "writer_reporting_unproved")
            continue
        for position in positions:
            ordinal, index = position.ordinal, position.message_index
            try:
                verdict, reason = _reuse_decision(alternatives[ordinal].record, context.facts, assembled, index)
            except Exception:
                verdict, reason = _ReuseVerdict.UNKNOWN, "unverified_reuse"
            if verdict is not _ReuseVerdict.SUPPORTED:
                withdraw({ordinal}, reason, verdict)
                break
        else:
            complete = tuple(
                decisions.get(i) or _TurnDecision(i, _ReuseVerdict.SUPPORTED, "verified_reuse")
                for i in range(len(alternatives))
            )
            if not still_bound() or not _preview_matches(context, assembled):
                withdraw(set(selected), "changed_preview")
                break
            return _HistoryChoices(
                baseline, assembled, frozenset(selected), complete, context.facts, context.keys, context.selection_key,
            )

    if declined_preview and still_bound():
        ordinary = _inspect_destination(lm, call.options, baseline, **mode)
        if ordinary is not None:
            _preview_gemini(ordinary, baseline)
    return _HistoryChoices(baseline, baseline, frozenset(), tuple(decisions[i] for i in sorted(decisions)), None)
