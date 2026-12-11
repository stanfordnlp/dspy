# Optimizers: choosing one

## Intent

Optimizers are compilers that change the implementation (instructions, demonstrations, module code, or model weights) while keeping your signatures, control flow, and metric fixed (see [Principles of AI programming](../why-dspy/principles.md)). DSPy ships a dozen optimizers (teleprompters); this page covers what each one tunes, what it needs at compile time, what it costs, and when to pick it.

Read this once you have a working program, a metric, and train/validation/test splits, and you're deciding which optimizer to run. Deep dives on [GEPA](gepa-in-depth.md) and the [BootstrapFewShot family](bootstrap-fewshot-family.md) live alongside this page.

## Design decisions

### 1. Every optimizer tunes one or more of: instructions, demos, code, or weights

These four search spaces cover everything DSPy compiles. Instructions are the docstring on each predictor's signature. Demos are the in-context examples each predictor sees at call time. Code is the Python `Module` implementation inside a `dspy.Flex` submodule. Weights are the model parameters when the LM supports fine-tuning. Each optimizer targets one or two of these and leaves your task interface untouched.

### 2. `.compile()` returns a new copy; the original student isn't mutated

The first thing every optimizer does is `student.reset_copy()`, a deepcopy that also clears inherited `_compiled` flags. The compiled program is returned while the original stays untouched, so you can re-run `.compile()` on the same student with different optimizers, datasets, or budgets and compare on a validation split without state leaks.

### 3. `_compiled=True` freezes a compiled sub-module from outer optimizers

After `.compile()`, the optimizer sets `_compiled = True` on the returned module. When you embed that compiled module inside a larger program and optimize the outer program, `named_parameters()` skips the compiled child so its predictors stay fixed.

### 4. Every optimizer takes a `metric`, but the required metric shape varies

All optimizers read a numeric score per example. Most accept a bare float or boolean. GEPA requires a five-argument metric `(gold, pred, trace, pred_name, pred_trace)` and benefits from returning `dspy.Prediction(score, feedback)` so natural-language critiques reach its reflection LM.

### 5. GEPA is the only optimizer that reads `Prediction(score, feedback)` per predictor

Other instruction optimizers (COPRO, MIPROv2) treat the metric as a scalar black box: they only see which candidate scored higher. GEPA reads `feedback` from each metric call and feeds it into the next instruction or code proposal. When you don't have a feedback-rich metric, COPRO or MIPROv2 can give strong results on the same budget.

### 6. Prompt and code optimizers work with any LM; finetune optimizers need a tunable model

BootstrapFewShot, COPRO, MIPROv2, GEPA, and SIMBA mutate prompts, demos, or `Flex` code while leaving LM weights untouched, so any API provider works. `BootstrapFinetune` writes new model weights and requires an LM with a `.finetune()` method.

### 7. Demo-tuning tends to overfit; instruction-tuning tends to generalize

A demo set learned on 50 training examples reflects that specific trainset, so out-of-distribution inputs may not benefit. An instruction rewrite captures rules above the examples and often transfers better. When your dataset is small or skewed, prefer instruction optimization and verify on a held-out test split.

### 8. Start prompt-only and graduate to fine-tuning only when prompt-only plateaus

Prompt-only optimization costs LM tokens; fine-tuning adds training compute and hosting separate model weights. Treat fine-tuning as a later lever after prompt optimization plateaus or latency/cost demands smaller weights.

### 9. Compile once, save, and reload

`.compile()` spends LM calls once at build time. The output is a portable state file (`program.save("program.json")`), and inference against it costs only your runtime model calls.

### 10. You choose the optimizer

DSPy doesn't auto-select an optimizer for you. The `auto` knobs on MIPROv2 and GEPA control search budget within an optimizer, not which optimizer runs. Use the table at the end of this page to pick a starting point.

## A two-axis decision

Two questions narrow the field fast.

**What's the bottleneck: instructions, demos, code, or weights?**
If the prompt wording is wrong, try instruction optimizers (`COPRO`, `GEPA`, `MIPROv2`). If examples anchor format and edge cases better, try demo optimizers (`BootstrapFewShot`, `BootstrapRS`). If the decomposition itself is unclear, wrap the step in `dspy.Flex` and compile with `GEPA`. If the model itself is the limit and you can fine-tune it, try `BootstrapFinetune`.

**What's your compute budget?**
Baselines (`LabeledFewShot`, `BootstrapFewShot`) cost little or nothing. Search-based optimizers (`BootstrapRS`, `MIPROv2`, `GEPA`) spend more calls. Combined optimizers (`BetterTogether`) pay both bills.

## API walkthrough

Grouped by what each optimizer tunes.

### Start here

The fast baselines. Try one of these before reaching for heavier search.

**`dspy.LabeledFewShot(k=16)`**
No LM calls during `.compile()`. Samples up to `k` examples from the trainset (random by default, deterministic when `sample=False`) and attaches them as demos to each predictor. Use it as the baseline: if `LabeledFewShot` already meets your target, heavier search is unnecessary.

**`dspy.BootstrapFewShot(metric=None, metric_threshold=None, teacher_settings=None, max_bootstrapped_demos=4, max_labeled_demos=16, max_rounds=1)`**
Runs the program (or a `teacher` you supply) on training examples, scores each completion with the metric, and keeps passing traces as demos. Each predictor gets up to `max_bootstrapped_demos` bootstrapped traces plus raw labeled examples up to `max_labeled_demos` total. A safe first optimizer when your metric is reliable.

### Search across demo sets

When one bootstrap pass isn't enough.

**`dspy.BootstrapFewShotWithRandomSearch(metric, teacher_settings=None, max_bootstrapped_demos=4, max_labeled_demos=16, max_rounds=1, num_candidate_programs=16, num_threads=None, max_errors=None, stop_at_score=None, metric_threshold=None)`**
Aliased as `dspy.BootstrapRS`. Runs three pinned baselines plus `num_candidate_programs` randomized `BootstrapFewShot` runs, evaluates each on `valset`, and returns the highest-scoring candidate. `stop_at_score` short-circuits once a candidate meets a target.

**`dspy.KNNFewShot(k, trainset, vectorizer, **few_shot_bootstrap_args)`**
Selects demos at *inference* time rather than compile time. Embeds `trainset` at construction via `vectorizer` (`dspy.Embedder`); on each call, retrieves the `k` nearest training examples and runs `BootstrapFewShot` on them. Useful when no single static demo set generalizes across inputs.

### Optimize instructions (and `Flex` code)

When prompt wording or program structure is the bottleneck.

**`dspy.COPRO(prompt_model=None, metric=None, breadth=10, depth=3, init_temperature=1.4, track_stats=False)`**
A breadth-first proposer. At each of `depth` levels, COPRO uses `prompt_model` to generate `breadth` candidate instructions per predictor, scores them against the trainset, and keeps the best. Lightweight when demos are already strong and only wording needs tuning.

**`dspy.GEPA(metric, *, auto=None, max_full_evals=None, max_metric_calls=None, reflection_lm=None, skip_perfect_score=True, instruction_proposer=None, code_proposer=None, use_merge=True, num_threads=None, ...)`**
Evolutionary search guided by reflection. GEPA evaluates candidates across a Pareto frontier, reads per-predictor `feedback` from the metric, and uses `reflection_lm` to propose revised instructions (and revised `module_src` for `dspy.Flex` submodules). See [GEPA in depth](gepa-in-depth.md).

### Optimize instructions and demos together

**`dspy.MIPROv2(metric, prompt_model=None, task_model=None, teacher_settings=None, max_bootstrapped_demos=4, max_labeled_demos=4, auto="light", num_candidates=None, num_threads=None, init_temperature=1.0, track_stats=True)`**
Bayesian-optimization search over joint instruction and demo candidates. `prompt_model` proposes instructions while `task_model` runs the program. `auto` (`"light"` / `"medium"` / `"heavy"`) sets the proposal and evaluation budget. Strong when both instructions and demos need tuning together.

**`dspy.SIMBA(*, metric, bsize=32, num_candidates=6, max_steps=8, max_demos=4, prompt_model=None, teacher_settings=None, num_threads=None)`**
Mini-batch search. Each step samples a `bsize` minibatch, finds the worst-scoring examples, and uses `prompt_model` to propose either an instruction rule or a new demo targeting those failures.

**`dspy.InferRules(num_candidates=10, num_rules=10, num_threads=None, teacher_settings=None, **kwargs)`**
Extends `BootstrapFewShot`. After bootstrapping demos, asks a teacher LM to induce `num_rules` natural-language rules and appends them to each predictor's instructions. Useful when you want readable rules you can inspect.

### Fine-tune the weights

**`dspy.BootstrapFinetune(metric=None, multitask=True, train_kwargs=None, adapter=None, exclude_demos=False, num_threads=None)`**
Bootstraps passing traces, formats them as training data, and fine-tunes the student LM through its `.finetune()` method. `multitask=True` trains one model across all predictors; `False` trains a separate model per predictor.

### Compose optimizers

**`dspy.BetterTogether(metric, **optimizers)`**
A meta-optimizer that runs a sequence specified as a string like `"p -> w -> p"` (prompt optimization, then weight tuning, then prompt optimization again). The `optimizers` kwargs map letters to optimizer instances (`p=GEPA(...)`, `w=BootstrapFinetune(...)`). Defaults to `BootstrapRS` for `p` and `BootstrapFinetune` for `w`.

**`dspy.Ensemble(*, reduce_fn=None, size=None, deterministic=False)`**
Composes already-compiled programs into one module that runs each input through every program and reduces with `reduce_fn` (for example `dspy.majority`). Useful when several optimizer runs each produce a strong candidate.

### Specialized

**`dspy.AvatarOptimizer(metric, max_iters=10, lower_bound=0, upper_bound=1, max_positive_inputs=None, max_negative_inputs=None, optimize_for="max")`**
Partitions the trainset by metric into positive (high-scoring) and negative (low-scoring) examples, then asks an LM on each iteration to propose instruction edits explaining the difference.

## Selection cheat sheet

| Situation | Try |
|---|---|
| Just starting; no idea what helps | `BootstrapFewShot` |
| Demos vary in quality across attempts | `BootstrapFewShotWithRandomSearch` |
| Large trainset; inputs need different demos | `KNNFewShot` |
| Instructions look wrong; demos look fine | `COPRO` or `GEPA` |
| Both look weak; you have budget | `MIPROv2` or `GEPA` |
| Decomposition itself is unclear | `dspy.Flex` with `GEPA` |
| Failure cases share a pattern you can name | `SIMBA` or `InferRules` |
| Prompt-only has plateaued; the model is tunable | `BootstrapFinetune` |
| You want to combine prompt and weight tuning | `BetterTogether` |
| You have multiple competent programs to combine | `Ensemble` |
| Agent / tool-use task | `GEPA` or `AvatarOptimizer` |

## Cross-links

- [Metrics and evaluation](metrics-and-evaluation.md): the metric contract and `Prediction(score, feedback)` shape.
- [GEPA in depth](gepa-in-depth.md): full mechanics of reflective instruction and `Flex` code optimization.
- [BootstrapFewShot family](bootstrap-fewshot-family.md): `LabeledFewShot`, `BootstrapFewShot`, `BootstrapRS`, `KNNFewShot`, and `InferRules`.
- [`dspy.BootstrapFinetune` API reference](../api/optimizers/BootstrapFinetune.md) and the [Classification Finetuning tutorial](../tutorials/classification_finetuning/index.ipynb): weight tuning details.
