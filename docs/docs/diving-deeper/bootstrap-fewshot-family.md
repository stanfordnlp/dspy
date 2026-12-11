# BootstrapFewShot family

## Intent

The BootstrapFewShot family (`LabeledFewShot`, `BootstrapFewShot`, `BootstrapFewShotWithRandomSearch` aliased as `BootstrapRS`, `KNNFewShot`, and `InferRules`) tunes the in-context demonstrations attached to each predictor while keeping your signatures, control flow, and metric unchanged (see [Principles of AI programming](../why-dspy/principles.md)). All five populate each predictor's `demos` list; they differ in how demos are chosen: passive sampling, metric-filtered bootstrapping, random search across demo sets, KNN retrieval at inference time, or rule induction from bootstrapped traces.

Read this when you've picked a family member off the selection guide and want to understand how the variants relate, what each adds over the base, and what failure modes to watch for.

## Design decisions

### 1. Demos live on the predictor, not on the optimizer

Every variant in this family writes to `predictor.demos`, a plain Python list attached to each `Predict`. The optimizer compiles the demos; the predictor stores them. Once compiled, the optimizer can be discarded and `program.save("program.json")` persists the demos alongside instructions and signature metadata.

### 2. `LabeledFewShot` is the no-LM baseline

Random sample (or deterministic slice) of `trainset`, with no teacher, no metric, and no LM calls. Use it to verify whether demos alone help before paying for heavier search.

### 3. `BootstrapFewShot` filters traces through a metric

The teacher runs each training example, the metric judges each completion, and passing traces become demos. Every variant above the baseline uses some form of this loop. A strict metric yields fewer, cleaner demos; a loose metric admits noisier ones.

### 4. The teacher defaults to a deepcopy of the student

When you omit `teacher=`, `BootstrapFewShot` deep-copies `student` so it can attach `LabeledFewShot` demos to the teacher without leaking them into the student's compiled state. Passing a stronger model as `teacher=` (or via `teacher_settings={"lm": stronger_lm}`) is the standard upgrade path when single-LM bootstrapping plateaus.

### 5. `max_rounds` re-runs the teacher with a fresh rollout after the first attempt

Round 0 uses the configured LM. Each subsequent round (`round_idx > 0`) bumps `rollout_id` and forces `temperature=1.0`, bypassing the LM cache to draw a fresh sample. Keep `max_rounds` small (1 to 3) unless your metric is very stringent, because extra rounds increase compile-time LM calls linearly.

### 6. `max_bootstrapped_demos` caps bootstrapped slots; `max_labeled_demos` caps the combined total

The first `max_bootstrapped_demos` slots take traced and validated demos; remaining slots up to `max_labeled_demos` fill with raw labeled examples from the unbootstrapped portion of `trainset`. The default (`max_bootstrapped_demos=4, max_labeled_demos=16`) yields up to 4 bootstrapped plus up to 12 raw demos per predictor.

### 7. The example being bootstrapped is removed from the teacher's demos first

Before running the teacher on example `e`, `BootstrapFewShot` temporarily strips `e` from every predictor's demo list so the teacher cannot copy `e`'s answer from its own demos, then restores the list afterward.

### 8. `BootstrapRS` runs `BootstrapFewShot` many times and selects on a validation set

Three seeds are pinned baselines (zero-shot, labeled-only, unshuffled bootstrap), and `num_candidate_programs` additional seeds shuffle `trainset` and vary the bootstrap demo count. Each candidate is scored on `valset` (defaulting to `trainset` if omitted), and the highest-scoring candidate wins. Pass a separate `valset` and keep a held-out `test` split for final reporting.

### 9. `KNNFewShot` picks demos at inference time, not compile time

`trainset` is embedded once at construction. Each forward call embeds the new input, retrieves the `k` nearest training examples, and runs `BootstrapFewShot` on that micro-trainset before calling the program. Per-call demo selection handles heterogeneous input distributions at the cost of a mini-compilation on every call.

### 10. `InferRules` extracts readable rules from bootstrapped demos

On top of `BootstrapFewShot`, `InferRules` asks a teacher LM to read the bootstrapped demos and induce `num_rules` natural-language rules, then appends them to each predictor's signature instructions. Because the rules are plain text, you can inspect and audit them before saving.

### 11. A flaky metric corrupts demo selection

Every variant above `LabeledFewShot` relies on the metric to filter traces. If the metric is noisy, bootstrapped demos reflect metric variance as much as task quality. Make metrics deterministic where you can; when using an LLM judge, pair it with `BootstrapRS` and a separate validation split to average over noise.

### 12. Compiled state saves to JSON or pickle

`program.save("program.json")` writes each predictor's `demos` list and instructions to human-readable JSON; `program.save("program/", save_program=True)` pickles the entire program when the loading environment lacks your class definitions.

## API walkthrough

Grouped by family role.

### `LabeledFewShot`: the no-LM baseline

**`dspy.LabeledFewShot(k=16)`**  
**`.compile(student, *, trainset, sample=True)`**

No teacher, no metric, no LM calls. `.compile` selects up to `min(k, len(trainset))` examples (randomly seeded with `Random(0)` when `sample=True`, or first `k` when `sample=False`) and assigns them to each predictor's `demos`.

### `BootstrapFewShot`: the core bootstrapper

**`dspy.BootstrapFewShot(metric=None, metric_threshold=None, teacher_settings=None, max_bootstrapped_demos=4, max_labeled_demos=16, max_rounds=1, max_errors=None)`**  
**`.compile(student, *, teacher=None, trainset)`**

On `.compile`, the optimizer:

1. **Initializes the teacher.** Deep-copies `student` if no teacher is passed. If the teacher is uncompiled and `max_labeled_demos > 0`, applies `LabeledFewShot(k=max_labeled_demos)` so the teacher starts with examples.
2. **Walks the trainset.** For each example, runs up to `max_rounds` attempts, stripping the current example from teacher demos before each call and copying the LM with `rollout_id=round_idx, temperature=1.0` on retries (`round_idx > 0`).
3. **Scores via the metric.** Calls `metric(example, prediction, trace)`. When `metric_threshold` is not `None`, a score passes if `metric_val >= metric_threshold` (including `metric_threshold=0`); when `None`, the return value's truthiness decides. Exceeding `max_errors` raises.
4. **Extracts demos from passing traces.** Builds `dspy.Example(augmented=True, **inputs, **outputs)` for each predictor step in the trace.
5. **Assigns demos.** Gives each predictor up to `max_bootstrapped_demos` augmented demos, then fills remaining slots up to `max_labeled_demos` with unbootstrapped examples from `trainset`.

Returns a new compiled module; `student` is unmodified.

**`metric_threshold`** sets a numeric floor for float-returning metrics (`metric_val >= metric_threshold`). Leave it `None` to use Python truthiness.

**`teacher_settings`** is a dict applied via `dspy.context(...)` around teacher calls, such as `{"lm": dspy.LM("openai/gpt-5.4")}`.

### `BootstrapFewShotWithRandomSearch` (`BootstrapRS`): candidate search

**`dspy.BootstrapFewShotWithRandomSearch(metric, teacher_settings=None, max_bootstrapped_demos=4, max_labeled_demos=16, max_rounds=1, num_candidate_programs=16, num_threads=None, max_errors=None, stop_at_score=None, metric_threshold=None)`**  
**`.compile(student, *, teacher=None, trainset, valset=None, restrict=None, labeled_sample=True)`**

Evaluates three pinned baselines plus `num_candidate_programs` randomized seeds (`range(-3, num_candidate_programs)`):

- `seed=-3`: zero-shot (no demos).
- `seed=-2`: `LabeledFewShot(k=max_labeled_demos)` alone.
- `seed=-1`: `BootstrapFewShot` on the unshuffled trainset.
- `seed >= 0`: `BootstrapFewShot` on shuffled trainsets with sampled demo counts.

Each candidate is evaluated on `valset` (defaults to `trainset`). Returns the highest-scoring candidate, with `best_program.candidate_programs` holding the ranked list of `{"score", "subscores", "seed", "program"}` dicts.

`stop_at_score=N` short-circuits once a candidate's validation score reaches `N`. `num_threads` parallelizes candidate evaluation, not the bootstrap step.

### `KNNFewShot`: inference-time demo retrieval

**`dspy.KNNFewShot(k, trainset, vectorizer, **few_shot_bootstrap_args)`**  
**`.compile(student, *, teacher=None)`**

Embeds `trainset` at construction via `vectorizer` (`dspy.Embedder`) using `dspy.KNN(k, trainset, vectorizer)`. `.compile` overrides the student's `forward` so each call embeds the new input, retrieves the `k` nearest training examples, compiles a one-call program with `BootstrapFewShot(**few_shot_bootstrap_args)`, and runs it on the input.

### `InferRules`: rule extraction on top of bootstrap

**`dspy.InferRules(num_candidates=10, num_rules=10, num_threads=None, teacher_settings=None, **kwargs)`**  
**`.compile(student, *, teacher=None, trainset, valset=None)`**

Extends `BootstrapFewShot`. When `valset` is omitted, splits `trainset` 50/50 into train and validation sets. After running the base bootstrap once, it:

1. Copies the bootstrapped student `num_candidates` times.
2. For each copy, runs a `ChainOfThought` `RulesInductionProgram` over the demos to induce `num_rules` natural-language rules per predictor.
3. Appends the rules to each predictor's `signature.instructions`.
4. Evaluates each candidate on `valset` and returns the highest-scoring one.

## Cross-links

- [Optimizers: choosing one](choosing-an-optimizer.md): when each family member wins against optimizers outside the family.
- [Metrics and evaluation](metrics-and-evaluation.md): the metric contract every bootstrap variant uses.
- [Modules: composing your own](modules.md): `predictor.demos`, `_compiled` flags, and `deepcopy()` behavior.
- [GEPA in depth](gepa-in-depth.md): the reflective instruction optimizer; combine via `dspy.BetterTogether` when both knobs need to turn.
