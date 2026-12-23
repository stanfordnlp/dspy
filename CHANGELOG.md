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
- `dspy.TwoStepAdapter` (deprecated in 3.5): replace with `dspy.JSONAdapter()` for models supporting structured outputs or `dspy.XMLAdapter()` otherwise, and re-evaluate prompts that relied on a separate extraction LM.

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

### Changed Defaults & Behavior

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
