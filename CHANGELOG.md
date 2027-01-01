# Changelog

This changelog tracks changes that affect upgrading DSPy: breaking API changes, changed defaults or behavior, saved-program and cache compatibility, deprecations with removal targets, and dependency changes. For full release notes, feature highlights, and complete PR lists, see [GitHub Releases](https://github.com/stanfordnlp/dspy/releases).

## What belongs in an entry

Add an entry under `## Unreleased` when your PR changes any of the following:

- **Breaking changes**: removed, renamed, or moved public APIs, changed signatures or return shapes, with a short before/after migration snippet.
- **Changed defaults & behavior**: defaults that change prompts or outputs without raising an error, changed execution order, new limits or reserved names, or changed exception types.
- **Saved state & caches**: changes that break loading saved programs, invalidate disk caches, or require re-evaluating optimized programs.
- **Deprecations**: newly deprecated APIs with their target removal version and replacement (also add them under `## Scheduled Removals`).
- **Dependencies**: new required dependencies, packages moved to or from optional extras, raised minimum versions, or narrowed bounds.

Skip internal refactors, documentation, routine bug fixes, additive features that preserve existing defaults, and Dependabot or model-metadata refreshes that do not change supported dependency ranges.

## Scheduled Removals

Active deprecations with planned removal versions:

### DSPy 3.6

- `dspy.ReActV2` (deprecated in 3.5): migrate directly to `dspy.ReAct`.

### DSPy 4.0

- `dspy.BootstrapFewShotWithOptuna` (deprecated in 3.6): use `dspy.BootstrapFewShotWithRandomSearch` for demo search, or `dspy.MIPROv2` for Optuna-backed instruction and demo-set tuning (neither reproduces choosing one demo per predictor from a single bootstrapped program). ([#11095](https://github.com/stanfordnlp/dspy/pull/11095))

## Unreleased

<!--
Add entries under the subsections below, creating a subsection if needed:
### Breaking Changes
### Changed Defaults & Behavior
### Saved State & Caches
### Deprecations
### Dependencies
-->

### Breaking Changes

- Removed `dspy.clients.databricks` (`DatabricksProvider` and `TrainingJobDatabricks`). Databricks Foundation Model Fine-tuning has reached end of life, and `LM.finetune()` has rejected `DatabricksProvider` since it was added in DSPy 2.5.29, because `Provider.__init__` marks every instance as not finetunable. Calling Databricks models through `dspy.LM("databricks/...")` and retrieving with `dspy.retrievers.DatabricksRM` are unaffected.
- Removed four undocumented helpers from `dspy.clients.utils_finetune`: `validate_data_format`, `find_data_errors_completion`, `find_data_error_chat`, and `find_data_error_chat_message`. If you called them directly, validate rows against your provider's schema before fine-tuning. DSPy's provider checks are unchanged.
- Removed `dspy.predict.avatar.Avatar` and `dspy.AvatarOptimizer`. Neither could be constructed since DSPy 2.6 because both required the removed `dspy.TypedPredictor`. Replace `Avatar(signature, tools)` with `dspy.ReAct(signature, tools)` using callable tools, and use `dspy.GEPA` or `dspy.MIPROv2` for optimization.
- Removed undocumented `dspy.dsp` helpers: `timestamp`, `file_tqdm`, `create_directory`, `batch`, `dotdict_lax`, `flatten`, `zipstar`, `zip_first`, `int_or_float`, `groupby_first_item`, `process_grouped_by_first_item`, `grouper`, `lengths2offsets`, `NullContextManager`, `load_batch_backgrounds`, `locate_answers`, `strip_accents`, unused `Tokens` annotation and slicing methods, `Tokenizer.shutdown`, `ColBERTv2RetrieverLocal`, `ColBERTv2RerankerLocal`, and `colbertv2_{get,post}_request_v2_wrapped`. For hosted retrieval, use `dspy.ColBERTv2(url)(query, k=k)` instead of the request wrappers, with `post_requests=True` for POST-only endpoints.
- Removed the deprecated `dspy.teleprompt.signature_opt` module. Replace `from dspy.teleprompt.signature_opt import SignatureOptimizer` with `from dspy.teleprompt import COPRO` and `SignatureOptimizer(...).compile(student, devset=data, ...)` with `COPRO(...).compile(student, trainset=data, ...)`.
- Removed `dspy.TwoStepAdapter` (deprecated in 3.5). Replace `dspy.TwoStepAdapter(extraction_lm)` with `dspy.JSONAdapter()` for models supporting structured outputs or `dspy.XMLAdapter()` otherwise. Re-evaluate prompts that relied on a separate extraction LM.

### Changed Defaults & Behavior

- `dspy.BestOfN` and `dspy.Refine` now respect `trace=None` and `max_trace_size` when publishing the winning attempt. `Refine` no longer includes internal feedback calls in the caller's trace.
- `JSONAdapter` now returns the declared `Literal` member when a JSON value compares equal but has a different type. For example, `true` and `1.0` now parse as the integer `1` for `Literal[1]`.
- With an explicit validation set and `report_train_scores=True`, `GRPO` now logs both scores as percentages (e.g., `50.0` instead of `0.5`), matching `Evaluate` and validation-only reporting.
- Reusing `dspy.Parallel` now reports failures only for the current call. Instead of reading `parallel.failed_examples` and `parallel.exceptions`, set `return_failed_examples=True` and unpack `results, failed_examples, exceptions = parallel(exec_pairs)`. The unused `error_count`, `error_lock`, and `cancel_jobs` attributes were also removed.
- `dspy.SIMBA` now includes the text of `dspy.Reasoning` values in feedback prompts instead of `<non-serializable: Reasoning>`.
- `llm_query` in `dspy.RLM` now raises a `TypeError` for a value whose only text is its memory address, such as a raw PIL image, instead of sending that text to the sub-LM. The default RLM prompt now shows how to pass an image: `dspy.Image(pil_image)`.
- `dspy.streamify` now uses the callbacks active when each stream starts, so later `dspy.configure(callbacks=...)` and `dspy.context(callbacks=...)` changes apply to existing wrappers.
- Importing DSPy optimizers no longer replaces Python's `inspect.getfile`. The instruction proposer, `dspy.Refine` and SIMBA find notebook class source through `dspy.utils.source.getsource` instead.
- LiteLLM chat stream errors now name the provider LiteLLM routed the call to and preserve any request ID, retry delay, and rate-limit headers supplied by the error event. The engine raises `AuthOperationError` instead of `TypeError` for `auth_operation` events.
- `JSONAdapter.format_field_with_value(fields)` now renders JSON when any field is an output. Pass `role="user"` to keep section markers. Built-in adapter prompts are unchanged.
- `dspy.syncify` now runs coroutines in a separate thread with the caller's context when an event loop is already running, such as in Jupyter. It no longer requires `nest_asyncio` or patches the caller's loop.
- `dspy.PythonInterpreter` now picks up added, removed or replaced tools and edits to `output_fields` on the next `execute()` call. Calling a removed tool raises `NameError` in the sandbox instead of reporting an unknown host tool. Replace the callable to change its signature. ([#11217](https://github.com/stanfordnlp/dspy/pull/11217))
- `dspy.BestOfN` and `dspy.Refine` now count failures separately for each call, raise immediately for `fail_count=0`, and raise the last error instead of returning `None` when every attempt fails.
- `dspy.SIMBA` now records each evaluated winner's `train_score` in `trial_logs` under its original batch index, not its position among sampled winners.
- `dspy.track_usage()` now gets the usage of items run by `dspy.Evaluate`, `dspy.Parallel` and `Module.batch` once all items are done, not after each item. The total includes slow items that were started again, and no longer changes later.
- `DataLoader.from_huggingface` now propagates `AttributeError` raised while reading a split instead of retrying the split names as rows and raising a misleading `TypeError`.
- OpenAI fine-tuning status checks and cancellation now propagate SDK errors instead of reporting transport failures as missing jobs or files. Polling no longer sleeps after observing a terminal status.
- Tool results in a `dspy.History` are now sorted into the order of their calls, by ID. Before, results in another order were dropped together with their calls (with native tool calling) or looked like the answers to other calls (without it).
- `dspy.Predict` with `n > 1` no longer sends a temperature if you set none. Before, it sent 0.7, which newer models reject. If you set 0.15 or lower, it is now raised to 1.0 instead of 0.7, so that the answers differ. This now includes an explicit `0.0` if the LM's default is higher.
- `dspy.MultiChainComparison` no longer sets `temperature=0.7` by default. Pass `temperature=0.7` to keep it. `rationale` is now a `dspy.Reasoning`, as in `dspy.ChainOfThought`: the model's native reasoning, or a short plan. It can be `None`.
- `Predict` and `Evaluate` now export nested examples and Pydantic models with fields such as `HttpUrl` to JSON instead of raising `TypeError`.
- `dspy.LM` now matches OpenAI Chat compatibility overrides against the resolved model, not the provider prefix. For example, `gateway/reasoner` uses the reasoning settings for `reasoner`, just as capability checks do.
- `dspy.LM` can now reload saved custom engines that subclass `dict` without mistaking the restored engine for a second serialized record.
- On first use, DSPy now requests the upstream LiteLLM model metadata map gzip-compressed (about 0.4 MB instead of 6.6 MB) and waits at most 2 seconds in total for it, DNS included. Previously the 5-second timeout applied to each socket operation, so a dropped connection cost 5 seconds and a slow link could take much longer. If the download doesn't finish in time, the bundled snapshot is used for the rest of the process, as it already was when the download failed. `LITELLM_LOCAL_MODEL_COST_MAP=True` still skips the download. ([#11204](https://github.com/stanfordnlp/dspy/pull/11204))
- `dspy.track_usage()` now counts LM calls made in the worker threads of `dspy.Evaluate`, `dspy.Parallel` and `Module.batch`. While an item runs, `dspy.settings.usage_tracker` holds only that item's usage, no longer what was used before it.
- `dspy.Flex` now rejects duplicate tool names, and tool names that its baseline can't use (keywords, input fields, `print`, `SUBMIT`, ...), when it is constructed. ([#11087](https://github.com/stanfordnlp/dspy/pull/11087))
- A `dspy.LMError` raised by a tool given to `dspy.Flex` or `dspy.RLM` now reaches sandboxed code as the same dspy error instead of a `RuntimeError`, so `except RuntimeError` no longer catches it. A tool called directly in a `dspy.LocalInterpreter` REPL still raises `RuntimeError`. ([#11087](https://github.com/stanfordnlp/dspy/pull/11087))
- The `dspy.PythonInterpreter` sandbox now uses your installed version of dspy's pure-Python dependencies where it can, instead of Pyodide's.

### Saved State & Caches

- `dspy.Flex` state now records the names of its tools, and loading it into a `Flex` that lacks one raises `ValueError` instead of failing when the code first runs. State saved before still loads. ([#11087](https://github.com/stanfordnlp/dspy/pull/11087))

### Deprecations

- `dspy.BootstrapFewShotWithOptuna` now emits `DeprecationWarning` and is scheduled for removal in DSPy 4.0. Use `dspy.BootstrapFewShotWithRandomSearch` for demo search or `dspy.MIPROv2` for Optuna-backed instruction and demo-set tuning. ([#11095](https://github.com/stanfordnlp/dspy/pull/11095))

## 3.5.1 (2026-12-18)

This patch removes `orjson` from DSPy's direct dependencies and raises the managed Deno runtime minimum to include a V8 security fix.

### Dependencies

- `orjson` is no longer a direct dependency; DSPy now uses standard-library JSON serialization. ([#11093](https://github.com/stanfordnlp/dspy/pull/11093))
- The `deno` extra now requires `deno>=2.9.9,<3.0.0` (was `>=2.4.5`), and release builds use [Deno 2.9.9](https://github.com/denoland/deno/releases/tag/v2.9.9). Its bundled V8 contains the [upstream `JSON.parse` fix](https://chromium.googlesource.com/v8/v8/+/c00d450dc6098c50b94569ec8ae8a5c0ca77cb7f) described in the [Node.js CVE-2026-143945 advisory](https://nodejs.org/en/blog/vulnerability/december-2026-json-parse-vulnerability). This upgrades the managed Deno runtime, not a separate Node.js installation. `dspy.PythonInterpreter` can still use an older system Deno from `PATH` or an explicit `deno_command`, so update those installations separately. ([#11138](https://github.com/stanfordnlp/dspy/pull/11138))

### Changed Defaults & Behavior

- Callback end handlers (`on_*_end`) now run in reverse order of start handlers (LIFO) so callbacks that set and reset `contextvars` unwind cleanly. Callbacks run across three tiers: process-wide callbacks registered with `dspy.utils.register_callback()`, global callbacks (`dspy.configure` / `dspy.context`), and local component callbacks. `dspy.retrievers.Embeddings` and `dspy.ColBERTv2` now trigger module callbacks, and `dspy.Embedder` triggers `on_embedding_start` / `on_embedding_end`. ([#11071](https://github.com/stanfordnlp/dspy/pull/11071))
- Signatures now reject malformed input/output field-role metadata with `ValueError` when inspecting the field, rather than accepting an unrecognized role. ([#11067](https://github.com/stanfordnlp/dspy/pull/11067))
- Public exports from `dspy` now load lazily. Missing optional dependencies may raise on first access to an export rather than at `import dspy` time. ([#11115](https://github.com/stanfordnlp/dspy/pull/11115))
- Bundled LiteLLM model metadata was refreshed to 1.114.1, and per-call cost estimates now use effective scheduled prices. Capability, context-limit, alias, and cost advice based on this metadata may change. ([#11122](https://github.com/stanfordnlp/dspy/pull/11122))

### Saved State & Caches

- Disk-cache keys for tested small finite floats such as `temperature=0.00001` again match 3.5.0 after the `orjson` removal, so existing entries are reused instead of silently repeating inference. Non-finite numbers and very large integers serialize differently and can change cache behavior. ([#11093](https://github.com/stanfordnlp/dspy/pull/11093), [#11141](https://github.com/stanfordnlp/dspy/pull/11141))
- Incompatible pickled disk-cache entries are now deleted and treated as misses instead of breaking subsequent calls; affected results will be recomputed. ([#11079](https://github.com/stanfordnlp/dspy/pull/11079))

## Earlier Releases

Releases through 3.5.0 are documented on [GitHub Releases](https://github.com/stanfordnlp/dspy/releases) and in the [DSPy 3.5 Upgrade Guide](https://dspy.ai/current/community/upgrading-to-3-5/).
