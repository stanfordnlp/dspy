---
sidebar_position: 998
---

# FAQs

## Why DSPy

### When should I use DSPy instead of plain API calls or other frameworks?

Plain API calls work well for a single, one-off prompt. Use DSPy when you want an AI system whose behavior you can evaluate, move across models, and improve systematically.

DSPy separates plain Python control flow, typed natural-language signatures, and data or metrics so you can swap modules and optimize prompts, code, or weights without rewriting the application. See [What DSPy is for](why-dspy/index.md) and [Principles of AI programming](why-dspy/principles.md).

### How do I convert an existing prompt into a DSPy program?

Split the prompt along its responsibilities. Put deterministic rules and control flow in Python, write typed signatures as you would for a perfect model, and drop output-format boilerplate and model-specific wording.

Adapters handle formatting and optimizers handle model-specific phrasing. Collect representative examples and a metric, then follow [Getting Started](getting-started/program-dont-prompt.md) to build and optimize the program. See [Principles of AI programming](why-dspy/principles.md) for the perfect-model test.

### What do DSPy optimizers tune?

Optimizers search over prompt instructions, few-shot demonstrations, module code (with [`dspy.Flex`](api/modules/Flex.md)), or model weights (with [`dspy.BootstrapFinetune`](api/optimizers/BootstrapFinetune.md)) to raise your metric. They change the implementation, not the task requirements in your signatures. See [Optimizers: choosing one](diving-deeper/choosing-an-optimizer.md).

## Signatures, Modules, and Metrics

### How do I get multiple or structured outputs?

List multiple output fields in an inline signature (for example, `"context, question -> answer, confidence: float"`) or declare typed `dspy.OutputField` attributes on a `dspy.Signature` subclass. DSPy supports Python primitives, `list`, `dict`, `Literal`, `Enum`, and Pydantic models. The default `XMLAdapter` formats and parses these fields automatically. See [Signatures in depth](diving-deeper/signatures-in-depth.md) and [Adapters](diving-deeper/adapters.md).

### How do I write a metric?

Write a Python function `metric(example, pred, trace=None)` that returns a `bool`, `int`, or `float`. For `dspy.GEPA`, a metric can also return a score with textual feedback (a `dspy.Prediction(score=..., feedback=...)`).

Read real program traces before finalizing your metric, account for rare severe failures alongside averages, and report final numbers on a held-out split using `dspy.Evaluate`. See [Metrics and evaluation](diving-deeper/metrics-and-evaluation.md).

### What happened to `dspy.Assert` and `dspy.Suggest`?

`dspy.Assert`, `dspy.Suggest`, and `activate_assertions` were removed. Enforce hard rules in plain Python. For inference-time output checks and retries, use [`dspy.BestOfN`](api/modules/BestOfN.md) (run up to `N` rollouts and return the highest-scoring result) or [`dspy.Refine`](api/modules/Refine.md) (generate feedback hints between attempts).

```python
import dspy

def one_word(args, pred) -> float:
    return 1.0 if len(pred.answer.split()) == 1 else 0.0

qa = dspy.Refine(
    module=dspy.ChainOfThought("question -> answer"),
    N=3,
    reward_fn=one_word,
    threshold=1.0,
)
```

See the [Output Refinement tutorial](tutorials/output_refinement/best-of-n-and-refine.md).

## Caching, Saving, and Runtime

### How do I save and load an optimized program?

Save program state to JSON (recommended), then instantiate the same program class and load the file:

```python
compiled_program.save("compiled_program.json")

loaded = MyProgram()
loaded.load("compiled_program.json")
```

To save both architecture and state, pass a directory path with `save_program=True` and restore it with `dspy.load(dir_path, allow_pickle=True)`. Whole-program saving uses `cloudpickle`, so load only files you trust. See [Saving and loading](diving-deeper/saving-and-loading.md).

### How do I turn off or configure the cache?

Disable caching per LM with `cache=False`, or globally with `dspy.configure_cache`:

```python
lm = dspy.LM("openai/gpt-5.4-nano", cache=False)

# Or disable both caches globally:
dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
```

To bypass a cached entry for one call while still caching the new response, pass a unique `rollout_id` and non-zero `temperature` in `config={"rollout_id": 1, "temperature": 1.0}`.

The on-disk cache defaults to `~/.dspy_cache` with a 30 GB limit. Override them with `DSPY_CACHEDIR` and `DSPY_CACHE_LIMIT` (in bytes) before importing `dspy`, or via `dspy.configure_cache(...)`. In read-only environments such as AWS Lambda, disable the disk cache or point `DSPY_CACHEDIR` to `/tmp`. See the [Cache tutorial](tutorials/cache/index.md).

### How do I run DSPy programs in parallel or asynchronously?

Pass `num_threads` to `dspy.Evaluate` and optimizers, or run batches with `dspy.Parallel(num_threads=...)`. For async applications, call `await module.acall(...)` on built-in modules, implement `aforward` on custom modules, or wrap synchronous modules with `dspy.asyncify`. See the [Async tutorial](tutorials/async/index.md).

### How do I handle context-length and provider errors?

Context-window overflows raise `dspy.ContextWindowExceededError`, a subclass of `dspy.LMInvalidRequestError`. Fix them by lowering `max_bootstrapped_demos`, `max_labeled_demos`, or the amount of retrieved context.

For other provider failures, catch `dspy.LMError` or a concrete subclass such as `dspy.LMRateLimitError`, `dspy.LMAuthError`, or `dspy.LMServerError`. See the [Errors API reference](api/utils/Errors.md).

### How do I inspect prompts or change DSPy's log level?

Call `dspy.inspect_history(n=1)` to print the most recent prompts and responses sent to your LM. Control log verbosity through Python's standard `logging` module:

```python
import logging

logging.getLogger("dspy").setLevel(logging.DEBUG)   # verbose logs
logging.getLogger("dspy").setLevel(logging.WARNING) # quieter logs
```
