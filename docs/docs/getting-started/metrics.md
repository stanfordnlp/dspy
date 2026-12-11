# Building metrics for evaluation and optimization

## Why optimizers need metrics

Before DSPy can improve our program automatically, we need to tell it what "better" means. That starts with a metric and a baseline evaluation. A metric is part of the specification, not just a single number to maximize: read real outputs and group failures into kinds before writing one (see [Principles of AI programming](../why-dspy/principles.md)).

*Optimizers* change the implementation (instructions, demonstrations, code, or weights) while leaving your requirements intact. [DSPy ships several](../diving-deeper/choosing-an-optimizer.md): some select few-shot demonstrations, others rewrite signature instructions, and a few optimize module code or fine-tune model weights. All of them run your program on examples and keep the version that scores best against your metric.

To decide what "better" means, an optimizer needs a *metric*: a Python function that scores a single prediction.

Outside DSPy, evaluation code often spends effort on structural checks (valid JSON, required fields, parsing). Typed signatures and adapters already handle structure, so DSPy metrics focus on task quality: did the haiku evoke the place, did the answer reach the right conclusion, did the agent do what we asked?

Most metrics combine one or more of these patterns:

- **Labeled data comparisons:** Compare the prediction against a gold output labeled by an expert. For example, a dataset of five-haiku arrays paired with one ideal pick lets you evaluate and optimize the ensemble judge.
- **Rule-based checks:** Evaluate verifiable properties in code, such as counting lines and syllables in a haiku or checking that it does not echo inputs verbatim.
- **[LLM judges](../diving-deeper/metrics-and-evaluation.md):** Evaluate with another, usually larger, model. You can ask a frontier model how well a smaller model's haiku evokes a place and season; the optimizer then bakes those judgments into the smaller model's instructions once, instead of calling the judge on every inference.

In this section we start with a simple rule-based metric to measure a baseline, then expand it in the next section for GEPA optimization.

## Preparing examples from the haiku dataset

We've created a dataset of example inputs by randomly grouping locations, seasons, and mood strings. [Click here to download the JSONL file](https://gist.github.com/dbreunig/b64412e6103d41889f3a87615008408d), containing 800 rows.

To prepare them for evaluation or optimization, convert each record into a `dspy.Example` object and split into `train`, `val`, and a held-out `test` set:

```py
import json

examples = []
with open("haiku_examples.jsonl") as f:
    for line in f:
        row = json.loads(line)
        examples.append(
            dspy.Example(
                location=row["location"],
                season=row["season"],
                mood=row["mood"],
            ).with_inputs("location", "season", "mood")
        )

n = len(examples)
train_end = int(n * 0.75)
val_end = int(n * 0.875)
train, val, test = examples[:train_end], examples[train_end:val_end], examples[val_end:]
```

`.with_inputs` tells DSPy which fields of an `Example` to pass to the program at call time. Here every field is an input because our metric grades the haiku by rule rather than against a reference answer. In a typical question-answering dataset, each row carries `(question, answer)`, you call `.with_inputs("question")`, and DSPy passes only `question` to the program while holding `answer` back for the metric. Keep `test` untouched until after you finish choosing your program and optimizer settings on `val`.

## Building our evaluation metric

A metric function for `dspy.Evaluate` accepts the original `example` and the program's `prediction`, and returns a boolean or float (typically between `0.0` and `1.0`, higher is better).

Start with one clear rule: check whether the haiku echoes the input season verbatim instead of evoking it through imagery:

```py
def haiku_score(example, prediction) -> float:
    """Penalize verbatim use of the input season string."""
    text = prediction.haiku.lower()
    if example.season.strip().lower() in text:
        return 0.0
    return 1.0
```

Run `dspy.Evaluate` on the validation split to get a baseline:

```py
evaluate = dspy.Evaluate(devset=val, metric=haiku_score)
baseline_score = evaluate(haiku_bot)
print(baseline_score)
```

`evaluate(haiku_bot)` returns an `EvaluationResult` whose `.score` is the percentage score (`0.0` to `100.0`) and whose `.results` holds every `(example, prediction, score)` triple so you can inspect individual failures.

Because avoiding the season word is our custom requirement rather than a universal haiku rule, an unoptimized model often fails it. Next, we use GEPA to optimize the program against a richer specification.

See [Metrics and evaluation](../diving-deeper/metrics-and-evaluation.md) for composite scoring, LLM judges, and test-set hygiene.

---

**Next:** [GEPA optimization →](gepa-optimization.md)
