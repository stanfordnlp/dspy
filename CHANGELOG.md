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

- Callback end handlers (`on_*_end`) now run in reverse order of start handlers (LIFO) so callbacks that set and reset `contextvars` unwind cleanly. Callbacks run across three tiers: process-wide callbacks registered with `dspy.utils.register_callback()`, global callbacks (`dspy.configure` / `dspy.context`), and local component callbacks. `dspy.retrievers.Embeddings` and `dspy.ColBERTv2` now trigger module callbacks, and `dspy.Embedder` triggers `on_embedding_start` / `on_embedding_end`. ([#11071](https://github.com/stanfordnlp/dspy/pull/11071))

### Saved State & Caches

- Disk-cache keys for small finite floats such as `temperature=0.00001` again match 3.5.0 after the `orjson` removal, so existing entries are reused instead of silently repeating inference. ([#11093](https://github.com/stanfordnlp/dspy/pull/11093))

### Dependencies

- The `deno` extra now requires `deno>=2.9.9,<3.0.0` (was `>=2.4.5`). Deno 2.9.9 is the first build whose V8 includes the upstream fix for the `JSON.parse` memory corruption behind CVE-2026-143945, which is reachable from code running in `dspy.PythonInterpreter`.

### Deprecations

- `dspy.BootstrapFewShotWithOptuna` now emits `DeprecationWarning` and is scheduled for removal in DSPy 4.0. Use `dspy.BootstrapFewShotWithRandomSearch` for demo search or `dspy.MIPROv2` for Optuna-backed instruction and demo-set tuning. ([#11095](https://github.com/stanfordnlp/dspy/pull/11095))

## Earlier Releases

Releases through 3.5.0 are documented on [GitHub Releases](https://github.com/stanfordnlp/dspy/releases) and in the [DSPy 3.5 Upgrade Guide](https://dspy.ai/current/community/upgrading-to-3-5/). Versions after 3.5.0 roll down from `Unreleased` above as they ship.
