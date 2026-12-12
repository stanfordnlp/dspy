# Built-in module variants

## Intent

Modules are inference strategies ("harnesses") over an unchanged signature (see [Principles of AI programming](../why-dspy/principles.md)). `Predict`, `ChainOfThought`, and `ReAct` cover most programs, and DSPy ships additional strategies for when one LM call is not enough, reasoning needs a Python runtime, you want to fan out across examples, or the module's structure itself is worth learning rather than hand-writing. This page groups those modules by role and shows when to reach for each.

Read this when a plain `Predict` or `ChainOfThought` isn't getting you there and you're deciding between sampling more, comparing drafts, executing code, running modules in parallel, or letting an optimizer discover the structure.

## Design decisions

### 1. These variants wrap the spine; they don't replace it

`BestOfN` and `Refine` take a module and sample it. `MultiChainComparison` consumes completions produced by an outer `Predict`. `RLM` holds internal `Predict` modules. These variants are inference strategies built on the spine, not parallel implementations of it. Before reaching for one, ask whether you need more of what `Predict` already does or something `Predict` cannot do at all.

### 2. Sampling-and-aggregating modules vary one thing: the rollout ID

Both `BestOfN` and `Refine` deep-copy the wrapped module per attempt and swap in an LM copy with `rollout_id = start + i` and `temperature=1.0`. DSPy threads the rollout ID into the LM cache key so the model resamples instead of replaying a cached response. Temperature is forced to 1.0 regardless of the LM's default because sampling is the point.

### 3. Reward functions are metrics graded at inference time

The signature `reward_fn(args, pred) -> float` mirrors the metric shape, without needing a gold example: it scores the prediction against the call's inputs. The same function shape is reusable as a training metric, but a reward is graded *now* and decides which sample to keep, while a metric is graded *later* and decides which program to keep.

### 4. `MultiChainComparison` expects pre-generated completions as its input

`forward(completions, **kwargs)` takes completions as a positional argument rather than producing them. The caller produces `M` samples through a separate `Predict` (typically with `n=M`) and hands them in. Splitting sampling from judging keeps the two concerns independent: the completions can come from different LMs, from cache, or from earlier signatures.

### 5. `RLM` ships with a Python interpreter

`RLM` relies on `PythonInterpreter`, which runs LM-generated code in a sandbox via Deno's WASM runtime. Deno isolation bounds untrusted code with no filesystem or network access by default. Each invocation gets a fresh interpreter, while iterations within that invocation share its state.

### 6. `Parallel` is a runner, not a `Module`

It exposes a `forward(exec_pairs)` method but isn't a `Module` subclass. It doesn't hold predictors, doesn't serialize, and doesn't appear in `named_predictors`. Keeping a batch runner outside the Module tree means optimizers and `dump_state` ignore it.

### 7. `dspy.Parallel` and `Module.batch` overlap on purpose

Both run modules in parallel using the same `ParallelExecutor` underneath. The difference is what they accept: `Module.batch(examples)` takes one module and many examples; `dspy.Parallel()(exec_pairs)` takes many `(module, example)` pairs. Use `Module.batch` for evaluating one program on a dataset, and reach for `Parallel` when the modules differ across examples.

### 8. `majority` is the no-LM aggregator

`majority` is a plain function with no LM call, no signature, and no `dspy.Module`. It tallies completions and returns the most-common normalized value (with `default_normalize` folding case and whitespace, while preserving non-string values when present). Pair it with a multi-sample `Predict` or with `BestOfN`'s `pred.completions` when the task has a discrete answer.

### 9. `RLM` gives generated code a sub-LM to call

`RLM` composes a code sandbox with built-in `llm_query` / `llm_query_batched` tools that let generated code call a separate sub-LM mid-execution. The mental model is a Python REPL the LM drives, with another LM available as a callable inside. `max_llm_calls` caps those sub-LM calls across the whole run.

### 10. `Flex` puts the module's code into the optimization search space

Every other DSPy module fixes its structure at construction time; `Flex` doesn't. It holds its implementation as source code (`module_src`) and marks that code as the optimizable parameter, so `dspy.GEPA` rewrites its entire implementation (how many predictors, which primitives, what runs in Python instead of an LM) against your metric, rather than only tuning instructions. Construct it from a signature like any module (it begins as a one-call `Predict` baseline, or `RLM` when given tools), then let optimization discover the decomposition. See [Flex: Optimizable module code](flex.md).

## API walkthrough

Grouped by what you're trying to do.

### Sampling and aggregating

For when one LM call has too much variance. Sample several, then pick or combine.

**`dspy.BestOfN(module, N, reward_fn, threshold, fail_count=None)`**
On `forward(**kwargs)`, `BestOfN` deep-copies the wrapped module per attempt, swaps in a fresh LM with `rollout_id = start + i` and `temperature=1.0`, and runs the call inside a `dspy.context(trace=[])` block so the per-attempt trace is isolated. It scores `reward_fn(kwargs, pred)`, keeps the best so far, and short-circuits when a reward meets `threshold`. After the loop, the winning attempt's trace is merged back into the parent `dspy.settings.trace`, so callers see the winning path rather than all `N`. Failures decrement `fail_count` (defaults to `N`); exhausting it re-raises.

**`dspy.Refine(module, N, reward_fn, threshold, fail_count=None)`**
Same shape as `BestOfN`, with feedback generation between attempts. After a failed attempt, `Refine` builds a snapshot (the module's source code, per-predictor signatures, per-predictor I/O from the trace, and the reward function's source) and feeds it to an internal `dspy.Predict(OfferFeedback)`. That call returns advice keyed by module name. On the next attempt, `Refine` wraps the active adapter so each sub-predictor's signature gains a `hint_` input field carrying its slice of the advice. The wrapping is scoped via `dspy.context(adapter=...)`, so the wrapped adapter exists only for that attempt and the hints don't leak into the final trace.

**`dspy.majority(prediction_or_completions, normalize=default_normalize, field=None)`**
A standalone function. Accepts a `Prediction` (it uses `prediction.completions`), a `Completions` object, or a plain list. The `field` defaults to the *last* output field of the signature (by convention, the answer). Values pass through `normalize` (lowercase and collapsed whitespace for strings) and the most-common normalized value wins; ties go to the earlier completion. Returns a single-completion `Prediction` wrapping the winner.

### Comparing pre-generated drafts

**`dspy.MultiChainComparison(signature, M=3, temperature=0.7, **config)`**
The constructor mutates the input signature: it prepends one output field (a synthesized `rationale`) and appends `M` input fields named `reasoning_attempt_1` through `reasoning_attempt_M`. It then builds an internal `Predict` over the modified signature. At call time, `forward(completions, **kwargs)` reads each completion's `rationale` (or `reasoning`) and the last output field, formats them as one-line attempt strings, and supplies them as the new inputs. The LM synthesizes one answer in the original output field. The number of supplied completions must equal `M`; an assertion enforces this.

### Generating and running code

For tasks where the answer is best computed, not narrated.

`RLM` accepts an `interpreter_factory` that is called once per invocation; DSPy shuts down the returned interpreter even when the invocation raises. `PythonInterpreter` is the public default, and `dspy.configure(interpreter_factory=...)` replaces it at each invocation. A module's own factory wins, unless it is `PythonInterpreter`.

**`dspy.RLM(signature, max_iters=20, max_llm_calls=50, max_output_chars=10_000, verbose=False, tools=None, sub_lm=None, interpreter_factory=PythonInterpreter, *, history_processor=None)`**
A REPL-style code agent that exposes built-in `llm_query` and `llm_query_batched` tools so generated code can call a separate `sub_lm` mid-execution. A shared counter across iterations enforces `max_llm_calls`; tool names are validated as Python identifiers; `SandboxSerializable` inputs encode into the sandbox so large contexts don't have to be re-marshalled each turn. Turns are tracked in ordered `dspy.History` (reusable across calls via `history=`), and if the loop ends without an explicit submission, the `extract` predictor produces the final outputs.

### Running modules in parallel

**`dspy.Parallel(num_threads=None, max_errors=None, access_examples=True, return_failed_examples=False, provide_traceback=None, disable_progress_bar=False, timeout=120, straggler_limit=3)`**
Wraps `ParallelExecutor` and submits each `(module, example)` pair to a thread pool. The example can be a `dspy.Example` (unpacked via `.inputs()` when `access_examples=True`), a `dict` (unpacked as kwargs), a tuple (unpacked positionally), or a list (passed through when the module is itself a `Parallel`). The executor snapshots the parent's `thread_local_overrides` and re-applies it inside each worker, so a surrounding `dspy.context(...)` is honored. Returns predictions in input order; with `return_failed_examples=True`, returns a `(results, failed_examples, exceptions)` tuple.

### Related modules covered elsewhere

**`dspy.KNN`** is a nearest-neighbor retrieval helper used with [`dspy.KNNFewShot`](../api/optimizers/KNNFewShot.md); see [`dspy.KNN`](../api/optimizers/KNN.md).

**`dspy.ReAct`** is the canonical structured-history tool-using loop and has its own page: [ReAct](react.md). The shared [tool-wrapping machinery](tools.md) is also used by `RLM`.

## Cross-links

- [Modules: composing your own](modules.md): every variant here is a `dspy.Module` (except `Parallel` and `majority`), so the composition rules apply.
- [Tools and MCP](tools.md): `RLM` and `ReAct` use the same tool-wrapping machinery.
- [ReAct](react.md): the dedicated agent-loop guide and migration from trajectory-based execution.
- [RLM: exploring large contexts with code](rlm.md): the deep dive on the REPL-driven module summarized above.
- [Flex: Optimizable module code](flex.md): the deep dive on the code-optimizable `Flex` module summarized above.
- [Settings and `context()`](settings-and-context.md): how `Parallel` and `Module.batch` snapshot the active overrides into each worker.
