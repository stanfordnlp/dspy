# Metrics and evaluation

## Intent

Evaluation is part of the specification, not an afterthought or a single score to game: read real traces and group failures into kinds before writing metrics, decide how judgments combine into a verdict (rare severe failures can outweigh an average), select on one split and report on a held-out split, and fix the program, data, and threshold before reading scores (see [Principles of AI programming](../why-dspy/principles.md)). In DSPy, a metric is the callable that encodes those requirements for each prediction, and `dspy.Evaluate` is the harness that runs it across a dataset in parallel.

Read this when you're writing your own metric, swapping in an LLM-as-judge for a rule-based one, choosing knobs on `Evaluate`, or troubleshooting how an optimizer calls your metric.

## Design decisions

### 1. A metric is any callable that takes `(gold, pred, ...)` and returns a score

The contract is duck-typed. There is no base class to subclass and no decorator to register a metric. `Evaluate` calls whatever you pass it, and optimizers do the same, so any existing scoring function wraps as a DSPy metric in one line. The tradeoff is that a wrong return type fails at evaluation time rather than at registration.

### 2. The full optimizer-facing signature is `(gold, pred, trace=None, pred_name=None, pred_trace=None)`

`Evaluate` and most optimizers accept `(gold, pred)` or `(gold, pred, trace=None)`. Optimizers pass `trace` when the metric needs to inspect intermediate steps, and `dspy.GEPA` validates at construction that your metric accepts all five arguments `(gold, pred, trace, pred_name, pred_trace)` so it can request per-predictor scoring and feedback.

### 3. The return type can be `bool`, `float`, or `dspy.Prediction(score, feedback)`

`Evaluate` sums per-example scores and reports a percentage (`round(100 * sum(scores) / len(devset), 2)`), unpacking `.score` when a metric returns a `dspy.Prediction`. Simple metrics can return a bare `bool` or `float`, while GEPA metrics can attach a natural-language `feedback` field alongside `score`.

### 4. The `feedback` channel is for GEPA, not for `Evaluate`'s score

A metric can attach a natural-language explanation to every score; only GEPA's reflective loop reads it, while `Evaluate` averages `.score` and ignores `feedback`. Keeping score and critique separate lets the same metric serve both `Evaluate` and GEPA.

### 5. `trace` lets a metric behave one way during evaluation and another during optimization

The built-in `SemanticF1` and `CompleteAndGrounded` judges return the continuous F1 score when `trace is None` (evaluation) and a binarized `score >= threshold` when `trace is not None` (optimization). That lets one metric object give continuous insight during evaluation and clean pass/fail filtering during demo bootstrapping.

### 6. Built-in string metrics centralize on `normalize_text`

`EM`, `F1`, `HotPotF1`, and the metric-shaped wrappers all call `normalize_text` on both prediction and reference: NFD-unicode, lowercase, drop English articles (`a` / `an` / `the`), strip punctuation, and collapse whitespace. One canonical normalizer keeps token-level F1 and exact match operating on identical inputs, which matters because `answer_exact_match` switches between them based on `frac`.

### 7. LLM judges are `dspy.Module` subclasses, not plain functions

`SemanticF1` and `CompleteAndGrounded` subclass `dspy.Module` so they can be inspected, traced, and optimized like any other DSPy program. Wrapping a judge signature in a `Module` preserves trace and history automatically. Write a `dspy.Signature` whose outputs include `score: float` (and optionally `feedback: str`), then wrap it in a `Module` whose `forward` returns `Prediction(score=..., feedback=...)`.

### 8. `Evaluate` parallelizes through `ParallelExecutor`, not its own thread pool

The same executor backs `dspy.Parallel` and `Module.batch`, so settings propagation, error counting, straggler detection, and progress reporting share one implementation. A `dspy.context(lm=...)` block around an `Evaluate` call is honored inside every worker because `ParallelExecutor` snapshots and re-applies `thread_local_overrides`.

### 9. Metric failures get a `failure_score`, not an exception

When a metric raises (or returns `None`), `Evaluate` substitutes `failure_score` (default `0.0`) for that example and keeps going, so one bad example doesn't abort a large evaluation. `max_errors` caps how many failures the harness tolerates before stopping.

### 10. `EvaluationResult` is the single return shape

`.score` is the percentage aggregate (`round(100 * sum / n, 2)`), and `.results` is the list of `(example, prediction, score)` triples for inspecting failures by hand. The legacy `return_outputs` constructor kwarg was removed and raises `ValueError`. One return shape keeps callers consistent and gives you both the summary and the per-example results you need to diagnose failure modes.

## API walkthrough

Grouped by what you're trying to do.

### Metric anatomy

How DSPy calls your metric and what it expects back.

**The call signature:** `metric(gold, pred, trace=None, pred_name=None, pred_trace=None)`  
`gold` is the labeled `dspy.Example`; `pred` is the `dspy.Prediction` the program produced. `trace` is a list of `(predictor, inputs, outputs)` triples covering the whole execution, populated by optimizers when they want the metric to see intermediate steps. `pred_name` and `pred_trace` narrow that view to one predictor; GEPA uses these when scoring a single step of a multi-step program.

**`dspy.Prediction(score, feedback)`:** the score-with-feedback return shape  
A `Prediction` with a `score` field and an optional `feedback` field. `Evaluate` reads only `score`; GEPA reads both.

### Built-in metrics for strings and tokens

The standard library of rule-based metrics, in `dspy/evaluate/metrics.py`.

**`dspy.evaluate.normalize_text(s: str)` → `str`**  
NFD-unicode, lowercase, strip the English articles `a` / `an` / `the`, strip punctuation, collapse whitespace. The canonical normalization shared by every string-comparison metric below.

**`dspy.evaluate.EM(prediction, answers_list)` → `bool`**  
Exact match after `normalize_text` is applied to both sides. Returns `True` if any reference in `answers_list` matches. Raises if `answers_list` isn't a list.

**`dspy.evaluate.answer_exact_match(example, pred, trace=None, frac=1.0)` → `bool`**  
Reads `pred.answer` and `example.answer`, normalizes both, and dispatches to `EM` when `frac >= 1.0` or to F1-thresholded matching when `frac < 1.0`. Handles `example.answer` being a single string or a list of acceptable references.

**`dspy.evaluate.answer_passage_match(example, pred, trace=None)` → `bool`**  
Retrieval evaluation. Returns `True` if any passage in `pred.context` contains any reference from `example.answer`. Uses a DPR-style normalizer for passages while still using `normalize_text` for answers.

**`F1` / `HotPotF1`:** token-level scorers (internal)  
`F1` does token-level F1 over normalized strings, picking the max across references. `HotPotF1` adds one HotPotQA-specific rule: if either normalized side is `yes` / `no` / `noanswer` and the two disagree, return `0`. Both feed into `answer_exact_match` and are rarely called directly.

### LLM-as-judge metrics

For tasks where rule-based scoring cannot capture the right notion of correctness. Both live in `dspy/evaluate/auto_evaluation.py` and are `dspy.Module` subclasses.

**`dspy.evaluate.SemanticF1(threshold=0.66, decompositional=False)`**  
A Module. `forward(example, pred, trace=None)` runs a `ChainOfThought` over `SemanticRecallPrecision` (or the decompositional variant) and asks the LM for `precision` and `recall` against `example.response` and `pred.response`. Computes `f1_score(precision, recall)`. Returns the continuous score at eval time and a boolean (`f1 >= threshold`) when `trace is not None`.

**`dspy.evaluate.CompleteAndGrounded(threshold=0.66)`**  
Runs two `ChainOfThought` calls: one for completeness (does `pred.response` cover `example.response`?) and one for groundedness (is `pred.response` supported by `pred.context`?). Returns `f1_score(groundedness, completeness)` with the same trace-based binarization as `SemanticF1`. Designed for retrieval-augmented programs.

**The general LLM-judge pattern.** Write a `dspy.Signature` whose outputs include `score: float` (and optionally `feedback: str`). Wrap it in a `dspy.Module` whose `forward(example, pred, trace=None)` calls the judge predictor and returns `Prediction(score=..., feedback=...)`. Use the `trace is None` toggle when you want different behavior inside optimization.

### The Evaluate harness

The runner that takes a program, metric, and dataset and produces an `EvaluationResult`.

**`dspy.Evaluate(*, devset, metric=None, num_threads=None, display_progress=False, display_table=False, max_errors=None, provide_traceback=None, failure_score=0.0, timeout=120, straggler_limit=3, save_as_csv=None, save_as_json=None)`**  
Keyword-only constructor. `metric` can be passed here or deferred to the call. `display_table=N` truncates the displayed DataFrame to `N` rows; `display_table=True` shows all rows; `False` hides the table. `save_as_csv` / `save_as_json` write per-example results to disk for trace review and failure analysis. Passing the removed `return_outputs` kwarg raises `ValueError`.

**`Evaluate.__call__(program, metric=None, devset=None, ...)`** → `EvaluationResult`  
Submits `(program, example)` pairs to a `ParallelExecutor`. Each worker re-applies the parent's `thread_local_overrides`, runs `program(**example.inputs())`, and calls `metric(example, prediction)`. The aggregate `.score` is `round(100 * sum(scores) / len(devset), 2)`, unpacking `Prediction.score` when needed. Per-example results land in `.results` as `(example, prediction, score)` triples.

**`dspy.evaluate.EvaluationResult`**  
A `dspy.Prediction` subclass with `.score` (percentage aggregate) and `.results` (list of triples). `repr` prints the score and result count rather than dumping every example.

## Cross-links

- [Settings and `context()`](settings-and-context.md): how `Evaluate`'s workers inherit a `dspy.context(...)` override around the call.
- [Built-in module variants](built-in-module-variants.md): `dspy.Parallel` and `Module.batch` use the same `ParallelExecutor` under the hood.
- [Optimizers: choosing one](choosing-an-optimizer.md): every optimizer compiles against a metric defined here; GEPA reads the `Prediction(score, feedback)` shape documented above.
