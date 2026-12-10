import copy as copy_module
import importlib
import inspect
from typing import Any, Literal, TextIO

from dspy.clients.engines.base import AsyncEngine, Engine, validate_engines
from dspy.dsp.utils import settings
from dspy.lm15 import Request, Response
from dspy.utils.callback import BaseCallback, with_callbacks
from dspy.utils.inspect_history import pretty_print_history

MAX_HISTORY_SIZE = 10_000
GLOBAL_HISTORY = []
LM_CLASS_STATE_KEY = "_dspy_lm_class"
_BUILTIN_LM_CLASS_PATH = "dspy.clients.lm.LM"
# Serialized custom engines: {"class": "pkg.module:Qual.Name", "state": {...}}.
_ENGINE_CLASS_KEY = "class"
_ENGINE_STATE_KEY = "state"


def record_history(client, entry):
    """Record a client call in global, client, and calling-module histories."""
    if settings.disable_history:
        return
    if len(GLOBAL_HISTORY) >= MAX_HISTORY_SIZE:
        GLOBAL_HISTORY.pop(0)
    GLOBAL_HISTORY.append(entry)
    if settings.max_history_size == 0:
        return
    for owner in (client, *(settings.caller_modules or [])):
        if len(owner.history) >= settings.max_history_size:
            owner.history.pop(0)
        owner.history.append(entry)


def _import_lm_class(class_path: str) -> type:
    parts = class_path.split(".")
    last_error = None

    for split_index in range(len(parts) - 1, 0, -1):
        module_name = ".".join(parts[:split_index])
        try:
            obj = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name == module_name or module_name.startswith(f"{exc.name}."):
                last_error = exc
                continue
            raise

        try:
            for attr in parts[split_index:]:
                obj = getattr(obj, attr)
        except AttributeError as exc:
            last_error = exc
            continue

        if not isinstance(obj, type):
            raise TypeError(f"Serialized LM class `{class_path}` did not resolve to a class.")
        return obj

    raise ImportError(f"Could not import serialized LM class `{class_path}`.") from last_error


def _engine_class_path(engine) -> str:
    cls = type(engine)
    return f"{cls.__module__}:{cls.__qualname__}"


def _dump_engine(engine, name: str) -> dict[str, Any]:
    dump = getattr(engine, "dump_state", None)
    load = getattr(type(engine), "load_state", None)
    if not callable(dump) or not callable(load):
        raise TypeError(
            f"{name}={type(engine).__name__} cannot be saved: a custom engine is saved when it implements "
            "dump_state() -> dict (JSON-serializable, no secrets) and the classmethod load_state(state) "
            "-> engine. Otherwise save the program without this LM and set it again after loading."
        )
    path = _engine_class_path(engine)
    # The path must lead back to this class when loading (pickle's rule): a
    # class defined inside a function or built dynamically would save fine
    # and never load.
    try:
        found = _import_engine_class(path)
    except (ImportError, TypeError, ValueError):
        found = None
    if found is not type(engine):
        raise TypeError(
            f"{name}={type(engine).__name__} cannot be saved: its class is not importable as `{path}`. "
            "Define the engine class at module level so a loader can import it."
        )
    state = dump()
    if not isinstance(state, dict):
        raise TypeError(f"{name}.dump_state() must return a dict, got {type(state).__name__}")
    import json

    try:
        json.dumps(state)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name}.dump_state() must return JSON-serializable data: {exc}") from exc
    return {_ENGINE_CLASS_KEY: path, _ENGINE_STATE_KEY: state}


def _import_engine_class(class_path: str) -> type:
    module_name, _, qualname = class_path.partition(":")
    if not module_name or not qualname:
        raise ValueError(f"Serialized engine class path must be 'module:QualName', got {class_path!r}")
    obj = importlib.import_module(module_name)
    for part in qualname.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError as exc:
            raise ImportError(f"Serialized engine class `{class_path}` cannot be imported: {exc}") from exc
    if not isinstance(obj, type):
        raise TypeError(f"Serialized engine `{class_path}` is not a class")
    return obj


def _load_engine(record, name: str, *, allow_custom_lm_class: bool):
    if not isinstance(record, dict) or _ENGINE_CLASS_KEY not in record:
        raise ValueError(f"Serialized {name} must be a selection string or a {{'class', 'state'}} record")
    class_path = record[_ENGINE_CLASS_KEY]
    if not allow_custom_lm_class:
        raise ValueError(
            f"Refusing to import custom serialized engine class `{class_path}`. "
            "Pass allow_unsafe_lm_state=True when loading trusted files to enable custom engines."
        )
    cls = _import_engine_class(class_path)
    load = getattr(cls, "load_state", None)
    if not callable(load):
        raise TypeError(f"Serialized engine `{class_path}` has no load_state(state) classmethod")
    engine = load(record.get(_ENGINE_STATE_KEY, {}))
    if not callable(getattr(engine, "complete", None)):
        raise TypeError(f"`{class_path}.load_state` must return an engine with complete(Request)")
    return engine


class BaseLM:
    """Base class for DSPy language models.

    Every LM executes through an *engine*: an object implementing
    `complete(Request) -> Response`, optionally `stream(Request)` yielding lm15
    stream events, plus an async counterpart with `async complete` and an async
    `stream`. `dspy.LM` selects its built-in engines from the model string; any
    other LM supplies engines directly. DSPy's LM layer owns response caching,
    retries, candidate fan-out, usage accounting, callbacks and history around
    that single-request contract, so engines never add a second layer of those.

    Calls speak lm15 objects: `lm(request)` returns one `dspy.lm15.Response`.
    Adapters call the LM separately for each candidate. `lm("text")` remains a
    convenience that renders one user message and returns a list of outputs.
    OpenAI-style `messages=` dictionaries and `forward()` implementations were
    removed in DSPy 3.5; see the migration guide at
    https://dspy.ai/community/normalized-lm-api-migration/.

    Persistent custom state belongs in dump_state/load_state. Runtime clients
    are shared by copy(), while DSPy history, callbacks and kwargs are isolated.
    """

    supports_decision_requests = False
    supports_extraction_requests = False
    _check_engines = staticmethod(validate_engines)

    def __init__(
        self,
        model: str,
        model_type: Literal["auto", "chat", "text", "responses"] = "chat",
        temperature: float | None = None,
        max_tokens: int | None = None,
        cache: bool = True,
        callbacks: list[BaseCallback] | None = None,
        num_retries: int = 3,
        engine: Engine | None = None,
        async_engine: AsyncEngine | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize a base language model.

        Args:
            model: The model identifier.
            model_type: The LM API type, such as `"chat"`, `"text"`, or
                `"responses"`.
            temperature: The default sampling temperature.
            max_tokens: The default maximum number of output tokens.
            cache: Whether requests should use DSPy's cache by default.
            callbacks: Optional instance-level callback handlers.
            num_retries: The default number of engine attempts after a
                transient failure.
            engine: An object implementing `complete(Request) -> Response`.
                Engines are borrowed; DSPy never closes them.
            async_engine: The async counterpart used by `acall`. Either engine
                may be omitted. Capability hints come from the sync engine
                when present, otherwise the async engine.
            **kwargs: Additional default generation options stored in
                `self.kwargs`, in the OpenAI vocabulary (`top_p`, `stop`,
                `reasoning_effort`, ...).
        """
        from dspy.clients.lm import LM, _refuse_client_settings

        # LM validates its effective selection before calling super (named
        # selections arrive here as None). Other LMs own custom engines only.
        if not isinstance(self, LM):
            _refuse_client_settings(engine, kwargs, where="dspy.BaseLM")
        validate_engines(engine, async_engine)
        self.model = model
        self.model_type = model_type
        self.cache = cache
        self.callbacks = list(callbacks or [])
        self.num_retries = num_retries
        self.kwargs = dict(temperature=temperature, max_tokens=max_tokens, **kwargs)
        self.history = []
        self._engine_spec: Engine | Literal["auto", "lm15", "litellm"] | None = engine
        self._async_engine_spec = async_engine

    @property
    def engine(self) -> Engine | Literal["auto", "lm15", "litellm"] | None:
        """The configured engine (an object, or a named selection on `dspy.LM`)."""
        return self._engine_spec

    @property
    def async_engine(self) -> AsyncEngine | None:
        """The configured async engine object, if any."""
        return self._async_engine_spec

    @property
    def _capability_engine(self) -> Engine | AsyncEngine | str | None:
        """Use sync declarations for a pair, or async declarations for async-only LMs."""
        return self.engine if self.engine is not None else self.async_engine

    @property
    def supports_function_calling(self) -> bool:
        """Whether the model supports function calling (tool use)."""
        return bool(getattr(self._capability_engine, "supports_function_calling", False))

    @property
    def supports_reasoning(self) -> bool:
        """Whether the model supports native reasoning (extended thinking)."""
        return bool(getattr(self._capability_engine, "supports_reasoning", False))

    @property
    def supports_response_schema(self) -> bool:
        """Whether the model supports structured output via response schema."""
        return bool(getattr(self._capability_engine, "supports_response_schema", False))

    @property
    def supported_params(self) -> set[str]:
        """Set of supported OpenAI-style generation option names for the model."""
        return set(getattr(self._capability_engine, "supported_params", ()) or ())

    @property
    def supported_tool_result_media(self) -> set[str]:
        """lm15 part types (e.g. ``"image"``) the model's API carries inside a tool result.

        Adapters move other media from tool results into a user message after them.
        """
        return set(getattr(self._capability_engine, "supported_tool_result_media", ()) or ())

    @with_callbacks
    def __call__(
        self,
        prompt: Request | str | None = None,
        *,
        cache: bool | None = None,
        rollout_id: Any = None,
        **options: Any,
    ) -> Response | list[str | dict[str, Any] | None]:
        """Run one model call.

        Args:
            prompt: A `dspy.lm15.Request`, or a string rendered as one user
                message with this LM's generation defaults.
            cache: Override this LM's response-cache setting for the call.
            rollout_id: Distinguish otherwise identical cached requests.
            **options: Generation options for a string prompt, in the OpenAI
                vocabulary (`temperature`, `max_tokens`, `n`, ...), plus
                client settings (`api_key`, `api_base`, ...) for this call.
                A `Request` accepts only the client settings; its `config`
                already holds the generation options.

        Returns:
            The `Response` for a `Request`; a list of outputs for a string.
        """
        from dspy.clients.execution import execute, finalize, prepare

        call = prepare(self, prompt, options, cache=cache, rollout_id=rollout_id)
        return finalize(self, call, execute(self, call))

    @with_callbacks
    async def acall(
        self,
        prompt: Request | str | None = None,
        *,
        cache: bool | None = None,
        rollout_id: Any = None,
        **options: Any,
    ) -> Response | list[str | dict[str, Any] | None]:
        """Async equivalent of `__call__`, with the same execution ownership."""
        import asyncio

        from dspy.clients.execution import aexecute, finalize, prepare

        # Canonical media snapshots may read local files. Context variables
        # propagate to the worker; callbacks/finalization stay on the caller.
        call = await asyncio.to_thread(prepare, self, prompt, options, cache=cache, rollout_id=rollout_id,
                                       asynchronous=True)
        return finalize(self, call, await aexecute(self, call))

    def dump_state(self) -> dict[str, Any]:
        """Return a sanitized reconstruction state for this LM.

        Subclasses whose state is captured by `BaseLM.__init__` can use this
        default. Subclasses with extra persistent state should override both
        `dump_state` and `load_state`.

        Returns:
            A dictionary that can be passed to `BaseLM.load_state`. The state
            excludes API keys.
        """
        filtered_kwargs = {key: value for key, value in self.kwargs.items() if key not in ("api_key", LM_CLASS_STATE_KEY)}
        state = {
            LM_CLASS_STATE_KEY: f"{type(self).__module__}.{type(self).__qualname__}",
            "model": self.model,
            "model_type": self.model_type,
            "cache": self.cache,
            "num_retries": getattr(self, "num_retries", 3),
            **filtered_kwargs,
        }

        if isinstance(self.engine, str):
            if self.engine != "auto":
                state["engine"] = self.engine
        else:
            state["engine"] = _dump_engine(self.engine, "engine") if self.engine is not None else None
            if self.async_engine is not None:
                state["async_engine"] = _dump_engine(self.async_engine, "async_engine")
        return state

    @classmethod
    def load_state(cls, state: dict[str, Any], *, allow_custom_lm_class: bool = False) -> "BaseLM":
        """Reconstruct an LM from `dump_state` output.

        Legacy states without a class marker load as `dspy.LM`. Custom LM
        classes must be importable by their module-qualified class path and are
        only loaded when `allow_custom_lm_class=True`.

        Args:
            state: Serialized LM state produced by `dump_state`.
            allow_custom_lm_class: If True, allow importing and loading custom
                `BaseLM` subclasses recorded in `state`. Enable only for trusted
                state.

        Returns:
            The reconstructed LM instance.

        Raises:
            ValueError: If `state` references a custom LM class and
                `allow_custom_lm_class` is False.
            ImportError: If the serialized LM class cannot be imported.
            TypeError: If the serialized class is not a `BaseLM` subclass.
        """
        state = dict(state)
        class_path = state.pop(LM_CLASS_STATE_KEY, None)

        if cls is BaseLM:
            if class_path is None:
                # Legacy saved programs did not record the concrete LM class.
                class_path = _BUILTIN_LM_CLASS_PATH

            if class_path != _BUILTIN_LM_CLASS_PATH and not allow_custom_lm_class:
                raise ValueError(
                    f"Refusing to import custom serialized LM class `{class_path}`. "
                    "Pass allow_unsafe_lm_state=True when loading trusted files to enable custom LM classes."
                )

            lm_cls = _import_lm_class(class_path)
            if not issubclass(lm_cls, BaseLM):
                raise TypeError(f"Serialized LM class `{class_path}` must be a subclass of dspy.BaseLM.")
            if lm_cls is not BaseLM:
                if "allow_custom_lm_class" in inspect.signature(lm_cls.load_state).parameters:
                    return lm_cls.load_state(state, allow_custom_lm_class=allow_custom_lm_class)
                return lm_cls.load_state(state)

        # Decode only after dispatch: a restored engine can itself be a dict.
        for name in ("engine", "async_engine"):
            record = state.get(name)
            if record is None or (name == "engine" and isinstance(record, str)):
                continue
            state[name] = _load_engine(record, name, allow_custom_lm_class=allow_custom_lm_class)
        return cls(**state)

    def copy(self, **kwargs):
        """Return a copy of the language model with updated parameters.

        The default implementation makes a shallow runtime copy. Engines,
        provider clients, sessions, and local model handles are preserved by
        reference. DSPy-owned mutable state is isolated for `history`, the
        `callbacks` list, and the `kwargs` dict. Other attributes are shared by
        reference. Subclasses with additional mutable DSPy-owned state should
        override this method.

        Supplying `engine` replaces the pair, dropping the old async engine
        unless `async_engine` is also supplied. Supplying only `async_engine`
        replaces or clears that side while preserving the sync engine.

        Args:
            **kwargs: Attribute or generation-option updates to apply to the
                copy. For example, `lm.copy(rollout_id=1, temperature=1.0)`
                returns an LM whose requests use a different rollout ID at
                non-zero temperature to bypass cache collisions.

        Returns:
            A copied LM instance.
        """

        from dspy.clients.lm import LM, _refuse_client_settings

        if "engine" in kwargs:
            spec = kwargs.pop("engine")
            async_spec = kwargs.pop("async_engine", None)
        else:
            spec = self.engine
            async_spec = kwargs.pop("async_engine", self.async_engine)
        self._check_engines(spec, async_spec)
        where = "LM.copy" if isinstance(self, LM) else "BaseLM.copy"
        _refuse_client_settings(spec, {**self.kwargs, **kwargs}, where=where)
        new_instance = copy_module.copy(self)
        new_instance._engine_spec = spec
        new_instance._async_engine_spec = async_spec
        new_instance.history = []
        new_instance.callbacks = list(getattr(self, "callbacks", []) or [])
        new_instance.kwargs = dict(getattr(self, "kwargs", {}) or {})

        for key, value in kwargs.items():
            if hasattr(new_instance, key):
                setattr(new_instance, key, value)
            if (key in new_instance.kwargs) or (not hasattr(self, key)):
                if value is None:
                    new_instance.kwargs.pop(key, None)
                else:
                    new_instance.kwargs[key] = value
        if hasattr(new_instance, "_warned_zero_temp_rollout"):
            new_instance._warned_zero_temp_rollout = False

        return new_instance

    def inspect_history(self, n: int = 1, file: "TextIO | None" = None) -> None:
        pretty_print_history(self.history, n, file=file)

    def update_history(self, entry):
        record_history(self, entry)


def inspect_history(n: int = 1, file: "TextIO | None" = None) -> None:
    """The global history shared across all LMs.

    Args:
        n: Number of recent entries to display. Defaults to 1.
        file: An optional file-like object to write output to. When
            provided, ANSI color codes are automatically disabled.
            Defaults to `None` (prints to stdout).
    """
    pretty_print_history(GLOBAL_HISTORY, n, file=file)
