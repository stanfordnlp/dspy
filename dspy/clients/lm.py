import logging
import re
import threading
import warnings
from typing import Any, Literal

from dspy.clients.engines.base import AsyncEngine, Engine, validate_engines
from dspy.clients.openai import OpenAIProvider
from dspy.clients.provider import Provider, ReinforceJob, TrainingJob
from dspy.clients.utils_finetune import TrainDataFormat
from dspy.lm15 import CacheConfig
from dspy.utils.callback import BaseCallback
from dspy.utils.exceptions import LMConfigurationError, LMUnsupportedFeatureError

from .base_lm import BaseLM

logger = logging.getLogger(__name__)


def _is_openai_reasoning_model(model: str) -> bool:
    model_family = model.split("/")[-1].lower() if "/" in model else model.lower()
    # Every gpt-5 generation, including dotted versions (gpt-5.6-luna), is a
    # reasoning family. The "-chat" variants are the documented exception.
    return re.match(
        r"^(?:o[1345](?:-(?:mini|nano|pro))?(?:-\d{4}-\d{2}-\d{2})?|gpt-5(?:\.\d+)*(?!-chat)(?:-.*)?)$",
        model_family,
    ) is not None


_ENGINE_SELECTIONS = ("auto", "lm15", "litellm")
# Serialized custom engines: {"class": "pkg.module:Qual.Name", "state": {...}}.
_ENGINE_CLASS_KEY = "class"
_ENGINE_STATE_KEY = "state"


def _check_engines(engine, async_engine) -> None:
    """Validate named selections and custom engine pairs for construction and copy."""
    if isinstance(engine, str):
        if engine not in _ENGINE_SELECTIONS:
            raise ValueError("engine must be 'auto', 'lm15', 'litellm', or an engine object")
        if async_engine is not None:
            raise ValueError("async_engine is only used with a custom engine object")
        return
    if engine is None and async_engine is None:
        raise TypeError("Supply a custom engine or async_engine implementing complete(Request) -> Response")
    validate_engines(engine, async_engine)


def _refuse_client_settings(engine, kwargs, *, where: str = "dspy.LM") -> None:
    """A custom engine owns its connection: api_key, api_base, timeout and the
    other client settings have no way to reach it, so they are refused rather
    than dropped (dspy#10409 follow-up: the Fireworks custom engine ran with
    the engine's key while the LM said another). Applied at construction, on
    copy(), and to every call's own keyword arguments — the same rule at
    each door, before any cache lookup."""
    if isinstance(engine, str):
        return
    from dspy.clients.backend_selection import CLIENT_KEYS

    present = sorted(key for key in kwargs if key in CLIENT_KEYS and kwargs[key] is not None)
    if present:
        raise ValueError(
            f"{where}: {present} configure a connection DSPy owns; a custom engine owns its own. "
            "Configure them on the engine, or for an HTTP provider declare it with "
            "dspy.lm15.register_provider(...) and drop engine="
        )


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
    import importlib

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


class LM(BaseLM):
    """
    A language model supporting chat or text completion requests for use with DSPy modules.

    `lm(request)` runs one `dspy.lm15.Request` and returns a `dspy.lm15.Response`;
    adapters call it once per candidate. `lm("hello")` is a convenience
    that renders one user message with this LM's generation defaults and returns
    a list of outputs. Custom backends are engines passed with `engine=`; see
    https://dspy.ai/community/normalized-lm-api-migration/.
    """

    _check_engines = staticmethod(_check_engines)

    def __init__(
        self,
        model: str,
        model_type: Literal["auto", "chat", "text", "responses"] = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
        cache: bool = True,
        callbacks: list[BaseCallback] | None = None,
        num_retries: int = 3,
        provider: Provider | None = None,
        finetuning_model: str | None = None,
        launch_kwargs: dict[str, Any] | None = None,
        train_kwargs: dict[str, Any] | None = None,
        use_developer_role: bool = False,
        engine: Engine | Literal["auto", "lm15", "litellm"] | None = "auto",
        async_engine: AsyncEngine | None = None,
        prompt_cache: CacheConfig | None = None,
        **kwargs,
    ):
        """Create a new language model instance for use with DSPy modules and programs.

        Args:
            model: The model to use. This should be a string of the form
                `"provider/model"` supported by lm15, a registered provider, or optional LiteLLM. For example,
                `"openai/gpt-4o"`.
            model_type: 'auto' (default) uses lm15's native provider API family, independently of engine
                selection. OpenAI and Azure use Responses; other providers keep their native dialect.
                'chat', 'responses', and 'text' retain explicit API selection. Unresolved compatibility
                routes use Chat Completions. Custom engines own their protocol.
            temperature: The sampling temperature to use when generating responses.
            max_tokens: The maximum number of tokens to generate per response.
            cache: Whether to cache the model responses for reuse to improve performance
                and reduce costs.
            callbacks: A list of callback functions to run before and after each request.
            num_retries: The number of times to retry a request if it fails transiently due to
                network error, rate limiting, etc. Requests are retried with exponential
                backoff.
            engine: 'auto' prefers lm15 for representable requests; 'litellm' preserves the compatibility backend;
                'lm15' refuses unsupported mappings rather than selecting LiteLLM. A custom engine implements
                complete(Request) -> Response and optionally stream(Request). Engines are borrowed and own
                their connection: api_key, api_base, timeout and the other client settings are refused with a
                custom engine, at construction and on every call.
            async_engine: Async counterpart when supplying a custom engine object. The pair is one unit:
                copy(engine=...) replaces both unless async_engine= is given too.
                Pass engine=None for an async-only custom LM. Capability hints come from the sync
                engine when present, otherwise the async engine; each call mode requires its own engine.
            prompt_cache: Optional lm15 CacheConfig for provider-side prompt caching on ordinary calls.
                Separate from DSPy's response cache. Requires native lm15 or a canonical custom engine;
                may incur cache-write/storage charges. A call-time value overrides this default, and None
                removes it. Explicit Request calls use only Request.config.cache. No cache resource is created.
            provider: The training/launch provider. This does not select the inference engine.
            finetuning_model: The model to finetune. In some providers, the models available for finetuning is different
                from the models available for inference.
            rollout_id: Optional integer used to differentiate cache entries for otherwise
                identical requests. Different values bypass DSPy's caches while still caching
                future calls with the same inputs and rollout ID. Note that `rollout_id`
                only affects generation when `temperature` is non-zero. This argument is
                stripped before sending requests to the provider.
        """
        _check_engines(engine, async_engine)
        _refuse_client_settings(engine, kwargs)
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a non-empty string")
        _, separator, rest = model.partition("/")
        if separator and not rest:
            # "openai/" selected LiteLLM silently and failed at call time.
            raise ValueError(f"model {model!r} has a provider prefix but no model id after it")
        if isinstance(num_retries, bool) or not isinstance(num_retries, int) or num_retries < 0:
            raise ValueError("num_retries must be a nonnegative integer")
        if prompt_cache is not None:
            if not isinstance(prompt_cache, CacheConfig):
                raise TypeError("prompt_cache must be a dspy.lm15.CacheConfig or None")
            kwargs["prompt_cache"] = prompt_cache
        # The declared providers this LM routes with, bound now and kept for
        # its life (copies share them): selection, capabilities, pricing and
        # both engines read one tuple, so a later registration cannot split them.
        from dspy.lm15 import registered_providers

        self._providers = registered_providers()
        self._engine_store = {}
        self._engine_lock = threading.RLock()
        self._warned_zero_temp_rollout = False
        super().__init__(
            model=model,
            model_type=model_type,
            temperature=temperature,
            max_tokens=max_tokens,
            cache=cache,
            num_retries=num_retries,
            callbacks=callbacks,
            engine=None if isinstance(engine, str) else engine,
            async_engine=async_engine,
            **kwargs,
        )
        if _is_openai_reasoning_model(self.model):
            if (temperature and temperature != 1.0) or (max_tokens and max_tokens < 16000):
                raise LMConfigurationError(
                    "OpenAI's reasoning models require passing temperature=1.0 or None and max_tokens >= 16000 or None to "
                    "`dspy.LM(...)`, e.g., dspy.LM('openai/gpt-5', temperature=1.0, max_tokens=16000)",
                    model=self.model,
                    provider=self._provider_name,
                )
            self.kwargs = dict(temperature=temperature, max_completion_tokens=max_tokens, **kwargs)
        if self.kwargs.get("rollout_id") is None:
            self.kwargs.pop("rollout_id", None)
        if isinstance(engine, str):
            self._engine_spec = engine

        self.provider = provider or self.infer_provider()
        self.finetuning_model = finetuning_model
        self.launch_kwargs = launch_kwargs or {}
        self.train_kwargs = train_kwargs or {}
        self.use_developer_role = use_developer_role

        self._warn_zero_temp_rollout(self.kwargs.get("temperature"), self.kwargs.get("rollout_id"))

    @property
    def _provider_name(self) -> str:
        """Extract the provider name from the model string (e.g., 'openai' from 'openai/gpt-4o')."""
        if "/" in self.model:
            return self.model.split("/", 1)[0]
        return "openai"

    @property
    def supports_function_calling(self) -> bool:
        from dspy.clients.capabilities import capabilities

        return capabilities(self).function_calling

    @property
    def supports_reasoning(self) -> bool:
        from dspy.clients.capabilities import capabilities

        return capabilities(self).reasoning

    @property
    def supports_response_schema(self) -> bool:
        from dspy.clients.capabilities import capabilities

        return capabilities(self).response_schema

    @property
    def supports_decision_requests(self) -> bool:
        """Whether the engine accepts typed System One judgments instead of chat prompts."""
        from dspy.clients.backend_selection import resolve
        from dspy.lm15 import UnknownModelError, UnsupportedFeatureError

        if not isinstance(self.engine, str):
            return getattr(self._capability_engine, "supports_decision_requests", False) is True
        if self.engine == "litellm":
            return False
        try:
            return resolve(self).provider == "typesafe"
        except (UnknownModelError, UnsupportedFeatureError):
            return False

    @property
    def supported_params(self) -> set[str]:
        from dspy.clients.capabilities import capabilities

        return set(capabilities(self).params)

    @property
    def supported_tool_result_media(self) -> set[str]:
        from dspy.clients.capabilities import capabilities

        return set(capabilities(self).tool_result_media)

    def _warn_zero_temp_rollout(self, temperature: float | None, rollout_id):
        if not self._warned_zero_temp_rollout and rollout_id is not None and temperature == 0:
            warnings.warn(
                "rollout_id has no effect when temperature=0; set temperature>0 to bypass the cache.",
                stacklevel=3,
            )
            self._warned_zero_temp_rollout = True

    def _reap_closed_loops(self):
        """Drop async pools whose event loop has closed (under the engine lock).

        Their coroutines can no longer run, so they cannot be aclose()d; the
        engine is simply released, and lm15's pool finalizers close the sockets
        when it is collected. Called on close(), aclose(), and when a new
        loop's pool is created, so a long-lived LM used across many
        asyncio.run() calls does not keep one pool per finished loop.
        """
        dead = [key for key in self._engine_store if key[0] is not None and key[0].is_closed()]
        for key in dead:
            self._engine_store.pop(key)

    def _take_engines(self, loop):
        """Detach owned pools under the lock; run their cleanup outside it."""
        with self._engine_lock:
            self._reap_closed_loops()
            return [self._engine_store.pop(key) for key in list(self._engine_store) if key[0] is loop]

    def close(self):
        """Close owned synchronous engine pools after active calls have finished.

        Custom engines are borrowed. A live event loop's async pools must be
        closed with aclose() on that loop; pools of loops that have already
        closed are released here. Copies share owned pools; closing one
        releases those shared resources.
        """
        engines = self._take_engines(None)
        from contextlib import ExitStack

        with ExitStack() as cleanup:
            for engine in engines:
                cleanup.callback(engine.close)

    async def aclose(self):
        """Close this event loop's owned pools and the synchronous pools."""
        import asyncio
        from contextlib import AsyncExitStack

        engines = self._take_engines(asyncio.get_running_loop())
        try:
            async with AsyncExitStack() as cleanup:
                for engine in engines:
                    cleanup.push_async_callback(engine.aclose)
        finally:
            self.close()

    def __copy__(self):
        import types

        copied = object.__new__(type(self))
        copied.__dict__.update(self.__dict__)
        for cls in type(self).__mro__:
            for name, descriptor in vars(cls).items():
                if isinstance(descriptor, types.MemberDescriptorType) and hasattr(self, name):
                    setattr(copied, name, getattr(self, name))
        return copied

    def copy(self, **kwargs):
        if kwargs.get("prompt_cache") is not None and not isinstance(kwargs["prompt_cache"], CacheConfig):
            raise TypeError("prompt_cache must be a dspy.lm15.CacheConfig or None")
        copied = super().copy(**kwargs)

        if _is_openai_reasoning_model(copied.model):
            if "max_tokens" in kwargs and kwargs["max_tokens"] is None and "max_completion_tokens" not in kwargs:
                copied.kwargs.pop("max_completion_tokens", None)
            if "max_tokens" in copied.kwargs:
                max_tokens = copied.kwargs.pop("max_tokens")
                if "max_completion_tokens" in kwargs and kwargs["max_completion_tokens"] is None:
                    pass
                elif max_tokens is not None:
                    copied.kwargs["max_completion_tokens"] = max_tokens
                else:
                    copied.kwargs.setdefault("max_completion_tokens", None)
            temperature = copied.kwargs.get("temperature")
            max_tokens = copied.kwargs.get("max_completion_tokens")
            if (temperature and temperature != 1.0) or (max_tokens and max_tokens < 16000):
                raise LMConfigurationError(
                    "OpenAI's reasoning models require passing temperature=1.0 or None and max_tokens >= 16000 or None to "
                    "`dspy.LM(...)`, e.g., dspy.LM('openai/gpt-5', temperature=1.0, max_tokens=16000)",
                    model=copied.model,
                    provider=copied._provider_name,
                )
        else:
            if "max_completion_tokens" in kwargs and kwargs["max_completion_tokens"] is None and "max_tokens" not in kwargs:
                copied.kwargs.pop("max_tokens", None)
            if "max_completion_tokens" in copied.kwargs:
                max_completion_tokens = copied.kwargs.pop("max_completion_tokens")
                if "max_tokens" in kwargs and kwargs["max_tokens"] is None:
                    pass
                elif max_completion_tokens is not None and "max_tokens" not in kwargs:
                    copied.kwargs["max_tokens"] = max_completion_tokens
                else:
                    copied.kwargs.setdefault("max_tokens", None)

        copied._warn_zero_temp_rollout(copied.kwargs.get("temperature"), copied.kwargs.get("rollout_id"))
        return copied

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_engine_lock", None)
        state.pop("_engine_store", None)
        state.pop("_offline_route", None)
        state.pop("_native_hints", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._engine_spec = getattr(self, "_engine_spec", "auto")
        self._async_engine_spec = getattr(self, "_async_engine_spec", None)
        _check_engines(self._engine_spec, self._async_engine_spec)
        self._providers = getattr(self, "_providers", ())
        self._engine_lock = threading.RLock()
        self._engine_store = {}

    def launch(self, launch_kwargs: dict[str, Any] | None = None):
        self.provider.launch(self, launch_kwargs)

    def kill(self, launch_kwargs: dict[str, Any] | None = None):
        self.provider.kill(self, launch_kwargs)

    def finetune(
        self,
        train_data: list[dict[str, Any]],
        train_data_format: TrainDataFormat | None,
        train_kwargs: dict[str, Any] | None = None,
    ) -> TrainingJob:
        from dspy import settings as settings

        if not self.provider.finetunable:
            raise LMUnsupportedFeatureError(
                f"Provider {self.provider} does not support fine-tuning, please specify your provider by explicitly "
                "setting `provider` when creating the `dspy.LM` instance. For example, "
                "`dspy.LM('openai/gpt-4.1-mini-2025-04-14', provider=dspy.OpenAIProvider())`.",
                model=self.model,
                provider=self._provider_name,
                features=["finetuning"],
            )

        def thread_function_wrapper():
            return self._run_finetune_job(job)

        thread = threading.Thread(target=thread_function_wrapper)
        train_kwargs = train_kwargs or self.train_kwargs
        model_to_finetune = self.finetuning_model or self.model
        job = self.provider.TrainingJob(
            thread=thread,
            model=model_to_finetune,
            train_data=train_data,
            train_data_format=train_data_format,
            train_kwargs=train_kwargs,
        )
        thread.start()

        return job

    def reinforce(self, train_kwargs) -> ReinforceJob:
        # TODO(GRPO Team): Should we return an initialized job here?
        from dspy import settings as settings

        if not self.provider.reinforceable:
            raise LMUnsupportedFeatureError(
                f"Provider {self.provider} does not implement the reinforcement learning interface.",
                model=self.model,
                provider=self._provider_name,
                features=["reinforce"],
            )

        job = self.provider.ReinforceJob(lm=self, train_kwargs=train_kwargs)
        job.initialize()
        return job

    def _run_finetune_job(self, job: TrainingJob):
        # TODO(enhance): We should listen for keyboard interrupts somewhere.
        # Requires TrainingJob.cancel() to be implemented for each provider.
        try:
            model = self.provider.finetune(
                job=job,
                model=job.model,
                train_data=job.train_data,
                train_data_format=job.train_data_format,
                train_kwargs=job.train_kwargs,
            )
            lm = self.copy(model=model)
            job.set_result(lm)
        except Exception as err:
            logger.error(err)
            job.set_result(err)

    def infer_provider(self) -> Provider:
        if OpenAIProvider.is_provider_model(self.model):
            return OpenAIProvider()
        return Provider()

    def dump_state(self):
        """Return a sanitized reconstruction state for this LM.

        A custom engine is recorded as its class path and its own
        ``dump_state()``; the class must be importable by that path in the
        process that loads the state. A class defined in ``__main__`` (a
        script or notebook) loads only where ``__main__`` defines it again;
        for durable state define the engine in an importable module.

        Returns:
            A dictionary that can be passed to `BaseLM.load_state` to
            reconstruct this `LM`. The state excludes API keys.
        """
        state = super().dump_state()
        if state.get("prompt_cache") is not None:
            from dspy._vendor.lm15.serde import cache_config_to_dict

            state["prompt_cache"] = cache_config_to_dict(state["prompt_cache"])
        state.update(
            {
                "finetuning_model": self.finetuning_model,
                "launch_kwargs": self.launch_kwargs,
                "train_kwargs": self.train_kwargs,
            }
        )
        if self.use_developer_role:
            state["use_developer_role"] = self.use_developer_role
        if _is_openai_reasoning_model(self.model) and "max_completion_tokens" in state:
            state["max_tokens"] = state.pop("max_completion_tokens")
        return state

    @classmethod
    def load_state(cls, state: dict[str, Any], *, allow_custom_lm_class: bool = False):
        state = dict(state)
        if isinstance(state.get("prompt_cache"), dict):
            from dspy._vendor.lm15.serde import cache_config_from_dict

            state["prompt_cache"] = cache_config_from_dict(state["prompt_cache"])

        model = state.get("model")
        if isinstance(model, str) and _is_openai_reasoning_model(model) and "max_completion_tokens" in state:
            if "max_tokens" not in state:
                state["max_tokens"] = state["max_completion_tokens"]
            state.pop("max_completion_tokens")

        if not isinstance(state.get("engine", "auto"), str):
            if state["engine"] is not None:
                state["engine"] = _load_engine(state["engine"], "engine", allow_custom_lm_class=allow_custom_lm_class)
            if state.get("async_engine") is not None:
                state["async_engine"] = _load_engine(
                    state["async_engine"], "async_engine", allow_custom_lm_class=allow_custom_lm_class
                )
        elif state.get("async_engine") is not None:
            raise ValueError("Serialized async_engine without a custom engine")

        return super().load_state(state, allow_custom_lm_class=allow_custom_lm_class)
