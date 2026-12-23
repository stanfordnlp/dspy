import threading
from typing import TYPE_CHECKING as _TYPE_CHECKING

from dspy import predict, primitives, signatures
from dspy.__metadata__ import __name__, __version__, __description__, __url__, __author__, __author_email__
from dspy._lazy import exports as _exports
from dspy.utils.logging_utils import configure_dspy_loggers, disable_logging, enable_logging

# Static API tools cannot expand star imports from packages whose __all__ is built at runtime.
if _TYPE_CHECKING:
    from dspy import lm15 as lm15
    from dspy.adapters import (
        Adapter, Audio, BoundingBox, ChatAdapter, Code, File, History, Image, JSONAdapter, Reasoning,
        Tool, ToolCallResults, ToolCalls, TwoStepAdapter, Type, XMLAdapter,
    )
    from dspy.clients import (
        BaseLM, Embedder, LM, Provider, TrainingJob, configure_cache, disable_litellm_logging,
        enable_litellm_logging, inspect_history,
    )
    from dspy.dsp.colbertv2 import ColBERTv2
    from dspy.dsp.utils.settings import settings
    from dspy.evaluate import Evaluate
    from dspy.predict import (
        BestOfN, ChainOfThought, KNN, MultiChainComparison, Parallel, Predict, ReAct, ReActV2, Refine, RLM, majority,
    )
    from dspy.predict.flex import Flex
    from dspy.primitives import (
        BaseModule, CodeExecutionError, CodeInterpreter, CodeInterpreterError, Completions, Example, FinalOutput,
        InterpreterPool, Libraries, LocalInterpreter, Module, Prediction, PythonInterpreter, SandboxSerializable,
        resolve_interpreter_factory,
    )
    from dspy.retrievers import *
    from dspy.signatures import (
        InputField, OldField, OldInputField, OldOutputField, OutputField, Signature, SignatureMeta,
        ensure_signature, infer_prefix, make_signature,
    )
    from dspy.streaming.streamify import streamify
    from dspy.teleprompt import *
    from dspy.teleprompt import BootstrapFewShotWithRandomSearch as BootstrapRS
    from dspy.utils.asyncify import asyncify
    from dspy.utils.exceptions import (
        AdapterParseError, ContextWindowExceededError, DSPyError, LMAuthError, LMBillingError, LMCollectionLimitError,
        LMConfigurationError, LMError, LMInvalidRequestError, LMLockTimeoutError, LMNotConfiguredError, LMProviderError,
        LMRateLimitError, LMServerError, LMStreamAssemblyError, LMTimeoutError, LMTransportError, LMUnexpectedError,
        LMUnsupportedFeatureError, LMUnsupportedModelError, is_retryable_lm_error,
    )
    from dspy.utils.saving import load
    from dspy.utils.syncify import syncify
    from dspy.utils.usage_tracker import track_usage

    configure = settings.configure
    context = settings.context
    load_settings = settings.load

configure_dspy_loggers(__name__)
_cache_lock = threading.Lock()

__all__, _resolve, __dir__ = _exports(
    globals(),
    {
        "": "adapters clients dsp evaluate lm15 predict primitives propose retrievers signatures streaming teleprompt utils",
        "dspy.dsp.utils.settings": "settings",
        "dspy.dsp.colbertv2": "ColBERTv2",
        "dspy.predict": predict.__all__,
        "dspy.predict.flex": "Flex",
        "dspy.primitives": primitives.__all__,
        "dspy.retrievers": "Embeddings EmbeddingsWithScores Retrieve",
        "dspy.signatures": signatures.__all__,
        "dspy.teleprompt": (
            "AvatarOptimizer BetterTogether BootstrapFewShot BootstrapFinetune COPRO Ensemble GEPA KNNFewShot MIPROv2 "
            "BootstrapFewShotWithRandomSearch BootstrapFewShotWithOptuna LabeledFewShot InferRules SIMBA bootstrap_trace_data"
        ),
        "dspy.evaluate": "Evaluate",
        "dspy.clients": (
            "BaseLM LM Provider TrainingJob inspect_history Embedder enable_litellm_logging disable_litellm_logging configure_cache"
        ),
        "dspy.adapters": (
            "Adapter ChatAdapter JSONAdapter XMLAdapter TwoStepAdapter Image Audio BoundingBox File History Type Tool "
            "ToolCalls ToolCallResults Code Reasoning"
        ),
        "dspy.utils.exceptions": (
            "AdapterParseError ContextWindowExceededError DSPyError LMAuthError LMBillingError LMCollectionLimitError "
            "LMConfigurationError LMError LMInvalidRequestError LMLockTimeoutError LMNotConfiguredError LMProviderError "
            "LMRateLimitError LMServerError LMStreamAssemblyError LMTimeoutError LMTransportError LMUnexpectedError "
            "LMUnsupportedFeatureError LMUnsupportedModelError is_retryable_lm_error"
        ),
        "dspy.utils.asyncify": "asyncify",
        "dspy.utils.syncify": "syncify",
        "dspy.utils.saving": "load",
        "dspy.streaming.streamify": "streamify",
        "dspy.utils.usage_tracker": "track_usage",
    },
)
__all__ += [
    "BootstrapRS",
    "threading",
    "configure",
    "context",
    "load_settings",
    "configure_dspy_loggers",
    "disable_logging",
    "enable_logging",
]


def __getattr__(name):
    if name in ("configure", "context", "load_settings"):
        settings = _resolve("settings")
        globals().update(configure=settings.configure, context=settings.context, load_settings=settings.load)
        return globals()[name]
    if name == "BootstrapRS":
        globals()[name] = _resolve("BootstrapFewShotWithRandomSearch")
        return globals()[name]
    if name == "cache":
        from dspy.clients import _get_dspy_cache

        with _cache_lock:
            if "cache" not in globals():
                globals()["cache"] = _get_dspy_cache()
            return globals()["cache"]
    return _resolve(name)
