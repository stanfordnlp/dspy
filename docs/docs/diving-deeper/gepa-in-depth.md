# GEPA in depth

## Intent

GEPA is DSPy's reflection-driven optimizer. Like other DSPy optimizers, it changes the implementation (predictor instructions, and `module_src` for `dspy.Flex` submodules) while leaving your signatures, tools, control flow, and metric intact (see [Principles of AI programming](../why-dspy/principles.md)). It maintains a population of candidate programs, scores each on a validation set, and uses a reflection LM to propose edits informed by natural-language feedback from your metric (`dspy.Prediction(score, feedback)`).

Read this when the selection guide has pointed you at GEPA and you want the full mechanics: how the budget translates into evaluations, how feedback reaches the reflection LM, what `auto` modes buy, and what `detailed_results` carries when you track stats.

## Design decisions

### 1. The metric is the feedback channel: return `Prediction(score, feedback)`, not a bare float

GEPA requires a five-argument metric `(gold, pred, trace, pred_name, pred_trace)` and reads `feedback` directly into the reflection prompt. Returning a bare float still runs, but the proposer sees only a generic score caption and concrete failure modes never reach it.

### 2. Reflection is the proposal mechanism, not the evaluation mechanism

`reflection_lm` is called once per mutation to read low-scoring traces and propose a new instruction (or `Flex` module). Evaluation runs through the LM configured on the program (via `dspy.configure(lm=...)` or `program.set_lm(...)`). Two roles, two budgets: reflection is rare and benefits from a strong LM, while evaluation is frequent and benefits from a fast, cheap one. Passing `reflection_lm=dspy.LM("openai/gpt-5.4")` while running the program on `openai/gpt-5.4-nano` or `openai/gpt-5.4-mini` is the standard configuration.

### 3. Only one of `auto`, `max_full_evals`, or `max_metric_calls` may be set

GEPA enforces this at construction. The three knobs express the same budget in different units: `auto` is a preset (`"light"` / `"medium"` / `"heavy"`), `max_full_evals` counts passes over `trainset + valset`, and `max_metric_calls` is the raw ceiling on metric invocations.

### 4. The Pareto frontier is the search space; the aggregate score is the winner

GEPA tracks every proposed candidate with per-example scores on `valset`. When picking the next program to mutate, it samples stochastically from the per-example Pareto frontier (candidates that score best on at least one validation example). When returning a winner from `.compile()`, it picks the candidate with the highest aggregate validation score. Keep a separate held-out `test` split untouched until after compilation to report unbiased performance.

### 5. Per-predictor feedback comes through `pred_name` and `pred_trace`

For each predictor GEPA updates, it calls the metric at module level (`pred_name=None`, `pred_trace=None`) for the aggregate score, and per predictor (`pred_name="my_predictor"`, `pred_trace=[(predictor, inputs, outputs)]`) for step-level feedback. Returning the same module-level score for both works fine; `warn_on_score_mismatch=True` (default) logs when the two diverge.

### 6. `skip_perfect_score=True` keeps reflection focused on what is broken

Examples scoring at `perfect_score` (default `1.0`) drop out of the reflective minibatch so the reflection LM focuses on failures rather than modifying working behavior. Lower `perfect_score` if your metric saturates below `1.0`.

### 7. `use_merge=True` combines successful candidates

When two candidates win on different examples, merging proposes a candidate that inherits components from both. Merging costs one re-evaluation per attempt, and `max_merge_invocations` (default `5`) caps the total; set it to `None` to disable.

### 8. The default `component_selector` is round-robin across predictors

On each iteration, GEPA picks one component to update. `"round_robin"` cycles through them, `"all"` updates every component at once (useful when predictors are tightly coupled), and a custom `ReflectionComponentSelector` lets you target specific predictors.

### 9. Threading is per-batch, not per-mutation

`num_threads` parallelizes metric evaluations inside each pass while the mutation loop runs serially. Adding threads helps when `valset` is large or the metric is slow, not when `reflection_lm` is the bottleneck.

### 10. `detailed_results` is the audit trail

When `track_stats=True`, the compiled program's `detailed_results` records every candidate, parent lineage, per-example validation scores, and discovery eval counts. Use it to verify whether GEPA spent its budget productively or stalled on near-duplicates.

### 11. The winner updates instructions on predictors and `module_src` on `Flex` submodules

`.compile()` returns a fresh `Module` with the winning instructions written into each predictor's `signature.instructions` (and winning `module_src` bound on any `dspy.Flex` submodules). Existing demos, callbacks, and program structure stay as the student had them. `program.save(path)` persists that learned state cleanly.

### 12. Reflection LM cost can dominate small runs

A `medium` budget on a 2-predictor, 100-example task runs roughly a dozen mutations, each making 1 to 3 reflection calls depending on minibatch size and components. With `openai/gpt-5.4` reflecting and `openai/gpt-5.4-nano` running the program, reflection tokens can exceed evaluation tokens, so budget accordingly.

## API walkthrough

Grouped by what you're trying to do.

### The optimizer

**`dspy.GEPA(metric, *, auto=None, max_full_evals=None, max_metric_calls=None, reflection_minibatch_size=3, candidate_selection_strategy="pareto", reflection_lm=None, skip_perfect_score=True, add_format_failure_as_feedback=False, instruction_proposer=None, code_proposer=None, component_selector="round_robin", use_merge=True, max_merge_invocations=5, num_threads=None, failure_score=0.0, perfect_score=1.0, log_dir=None, track_stats=False, use_wandb=False, use_mlflow=False, seed=0, ...)`**

Takes a five-argument feedback metric, exactly one budget parameter (`auto`, `max_full_evals`, or `max_metric_calls`), and either `reflection_lm` or a custom `instruction_proposer` (GEPA raises if both are omitted). `candidate_selection_strategy="current_best"` switches off Pareto sampling for greedy local search. `failure_score` is assigned when a call or metric raises; `perfect_score` sets the threshold for `skip_perfect_score`.

**`GEPA.compile(student, *, trainset, teacher=None, valset=None)`** → `dspy.Module`  
Runs the search (`teacher` is not yet supported and must remain `None`). `valset` defaults to `trainset` when omitted, which intentionally allows overfitting for inference-time search; pass a separate `valset` when optimizing for unseen inputs. Returns a fresh `Module` with `_compiled = True`.

### Budget translation

How each budget setting turns into LM calls.

**`auto`:** `"light"` / `"medium"` / `"heavy"` preset  
Maps to `num_candidates = 6 / 12 / 18` and derives `max_metric_calls` from `num_components` and `len(valset)`. On a 2-predictor, 100-example task: `light` = 1330 calls, `medium` = 1740, `heavy` = 2045.

**`max_full_evals`:** pass-count budget  
Sets `max_metric_calls = max_full_evals * (len(trainset) + len(valset))` (or `max_full_evals * len(trainset)` when `valset` is omitted).

**`max_metric_calls`:** raw cap  
Direct ceiling on metric invocations. Use this when you have measured per-call cost and want a hard cap.

### The reflective loop

**Metric shape:** `metric(gold, pred, trace, pred_name, pred_trace) -> dspy.Prediction(score, feedback)`  
GEPA validates at construction that `metric` accepts five arguments. Return `dspy.Prediction(score=..., feedback=...)` so `feedback` reaches the reflection prompt verbatim.

**`reflection_lm`:** the LM that proposes new instructions  
Required unless a custom `instruction_proposer` is supplied. Reads a minibatch of low-scoring traces and proposes revised instructions (or `Flex` code). Runs serially per mutation.

**`reflection_minibatch_size`:** examples shown to the reflection LM per mutation  
Default `3`. Larger minibatches give the proposer more evidence at the cost of longer reflection prompts.

**`instruction_proposer`:** the proposer that writes new instructions  
A callable matching the `gepa.ProposalFn` protocol: takes a `{predictor_name: current_instruction}` dict, a reflective dataset of low-scoring examples, and a list of components to update; returns `{predictor_name: new_instruction}`. Defaults to `InstructionProposer()` from `dspy.teleprompt.gepa`, which handles `dspy.Image` inputs and supports reference skills, extra guidance, replacement prompts, length caps, and compaction of long tool outputs. Pass a configured `InstructionProposer(...)` for those options; write a custom callable only when they don't cover your need. See [Custom Instruction Proposers](../api/optimizers/GEPA/GEPA_Advanced.md#custom-instruction-proposers).

**`code_proposer`:** custom proposer hook for `dspy.Flex` code components  
Receives the same `candidate` and `reflective_dataset` as `instruction_proposer`, plus `task_descriptions` (each component's signature) and `context_blurbs` (tools in scope and sandbox rules). Returns a full replacement `dspy.Module` source per component. Only `Flex` submodules route to it. See [Custom Code Proposers](../api/optimizers/GEPA/GEPA_Advanced.md#custom-code-proposers).

### Population dynamics

**`candidate_selection_strategy`:** `"pareto"` (default) or `"current_best"`  
`"pareto"` samples next-mutation candidates stochastically from the per-example Pareto frontier. `"current_best"` always mutates the highest-aggregate candidate.

**`component_selector`:** `"round_robin"` (default), `"all"`, or a custom `ReflectionComponentSelector`  
Chooses which component to update on each iteration.

**`use_merge` / `max_merge_invocations`**  
Merging combines components from two strong candidates into a new candidate. Costs one re-evaluation per merge; `max_merge_invocations` (default `5`) caps the total.

**`skip_perfect_score` / `perfect_score`**  
Examples at `perfect_score` (default `1.0`) drop out of the reflective minibatch.

### Inspecting the run

**`compiled_program.detailed_results`** (when `track_stats=True`) → `DspyGEPAResult`

- `candidates: list[Module]`: every proposed program
- `parents: list[list[int | None]]`: lineage (`None` for the seed, otherwise parent indices)
- `val_aggregate_scores: list[float]`: one aggregate score per candidate
- `val_subscores: list[dict[Any, float]]`: per-candidate scores keyed by validation instance ID
- `per_val_instance_best_candidates: dict[Any, set[int]]`: winning candidate indices per validation instance ID
- `discovery_eval_counts: list[int]`: metric calls consumed before each candidate appeared
- `best_idx: int`: index of the returned winner
- `best_candidate: Module`: the module returned by `.compile()`

Convert to a JSON-safe dict via `.to_dict()`.

**`log_dir`:** disk-side logging  
Writes per-iteration logs (candidates, scores, proposed instructions) to disk for post-mortem inspection.

**`use_wandb` / `use_mlflow`**  
Streams optimization progress to Weights & Biases or MLflow.

## Cross-links

- [Optimizers: choosing one](choosing-an-optimizer.md): the selection guide that recommends GEPA for feedback-rich tasks.
- [Metrics and evaluation](metrics-and-evaluation.md): the `Prediction(score, feedback)` shape GEPA expects and the LLM-judge pattern for building one.
- [Flex: Optimizable module code](flex.md): how GEPA evolves full module code when a program contains `dspy.Flex`.
- [BootstrapFewShot family](bootstrap-fewshot-family.md): the demo-tuning alternative; combine with GEPA via `BetterTogether` when both knobs need to turn.
