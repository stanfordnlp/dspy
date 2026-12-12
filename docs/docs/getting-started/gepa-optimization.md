# Prompt Optimizing with GEPA

## Why we optimize prompts

Different language models respond differently to the same wording, and phrasing that works on today's model can break after a model update ([sometimes a model cannot stop talking about goblins](https://openai.com/index/where-the-goblins-came-from/)). Tuning prompts by hand for each model is slow, and the work does not transfer.

Optimizers replace that manual loop. They change the implementation (the instructions, demos, code, or weights) without changing your signature, control flow, or metric (see [Principles of AI programming](../why-dspy/principles.md)). Give DSPy a training set and a metric, and it generates candidate instructions, evaluates them, and keeps what scores best on your target model.

This often lets a smaller, cheaper model match or beat a hand-prompted frontier model. [Shopify converted a single-prompt GPT-5 task to DSPy](https://www.youtube.com/watch?v=bxToahwOVpY&t=1404s), moved to a small Qwen model, and optimized with GEPA, reporting ~75x lower cost and ~2x higher reliability. [Dropbox used DSPy and prompt optimizers](https://dropbox.tech/machine-learning/optimizing-dropbox-dash-relevance-judge-with-dspy) to move to a smaller model and double accuracy, labeling "10-100 times more data at the same cost." When a new model launches, rerun the optimizer against it to see whether switching is worth it.

## GEPA uses reflection to improve instructions

DSPy ships with [several prompt optimizers](../diving-deeper/choosing-an-optimizer.md). Here we use `dspy.GEPA`, which lets your metric return natural-language feedback alongside the score so the reflection LM sees *why* a prediction succeeded or failed:

```py
def haiku_score_gepa(example, prediction, trace=None, pred_name=None, pred_trace=None):
    """Penalize verbatim use of the input season string."""
    text = prediction.haiku.lower()
    if example.season.strip().lower() in text:
        return dspy.Prediction(
            score=0.0,
            feedback="Don't reference the input season verbatim.",
        )
    return dspy.Prediction(score=1.0, feedback="")
```

GEPA requires a five-argument metric `(gold, pred, trace, pred_name, pred_trace)`. Human labelers can attach notes explaining edge cases in labeled data, and LLM judges can explain why a prediction missed a criterion; GEPA threads that feedback directly into its next instruction proposal.

## Expanding our haiku metric

To test optimization on a richer specification, expand the metric to check multiple haiku properties:

- Line count (three lines)
- Syllable counts per line (5-7-5)
- No verbatim repetition of input terms
- No first-person pronouns
- Balanced parts of speech, few adjectives, and few articles
- Present tense

We use [spaCy](https://spacy.io/) for most of these checks. [The full metric code is available here](https://gist.github.com/dbreunig/228848f9b34bcdad6be37fc5f85ec1a0); drop `haiku_metric.py` next to your script and import `haiku_metric` to follow along.

## Compiling our optimization

Configure `dspy.GEPA` with the metric, a reflection LM, a budget, and thread count:

```py
from haiku_metric import haiku_metric

reflection_lm = dspy.LM("openai/gpt-5.4")

optimizer = dspy.GEPA(
    metric=haiku_metric,
    reflection_lm=reflection_lm,
    auto="light",
    num_threads=2,
)
```

`reflection_lm` is the model that reads low-scoring traces and proposes revised instructions. Using a stronger model such as `openai/gpt-5.4` for reflection while optimizing a smaller task model such as `openai/gpt-5.4-nano` is the common setup: reflection runs far fewer times than evaluation.

`auto` sets the search budget (`"light"`, `"medium"`, or `"heavy"`). `num_threads` controls parallel evaluation calls; adjust it to fit your provider's rate limits.

Compile the optimized program:

```py
optimized_haiku_bot = optimizer.compile(haiku_bot, trainset=train, valset=val)
```

### Choosing the training and validation sets

GEPA uses these two splits for different jobs. The `trainset` supplies examples for reflective prompt updates, while the `valset` tracks Pareto scores and selects the program returned by `compile`. Keep a final `test` set separate so you evaluate the compiled program on examples that influenced neither step.

There is no universal split ratio. For generalization, keep as much data as possible in `trainset` and make `valset` the smallest sample that still represents the downstream distribution. Every candidate is scored on the validation examples, so an unnecessarily large `valset` reduces how many candidate prompts GEPA can explore within a fixed metric-call budget.

If you omit `valset`, GEPA reuses `trainset` for selection. That can be useful for inference-time search, where the goal is to find the best output for the examples at hand, but it deliberately allows prompts to overfit those examples. Pass a separate validation set when you care about performance on unseen data.

Behind the scenes, `compile` runs an iterative loop until the budget runs out:

1. Runs the program on training examples with the task LM and scores each result with your metric.
2. Sends failing traces and metric feedback to `reflection_lm`, which proposes revised instructions.
3. Evaluates candidate instructions and keeps the strongest candidates across the validation Pareto frontier.

After compilation finishes, evaluate `optimized_haiku_bot` once on your held-out `test` split to measure generalization, then save the compiled state:

```py
optimized_haiku_bot.save("react_gpt_nano_haiku_optimized.json")
```

## GEPA's improved prompt

In DSPy 3.5, `dspy.ReAct` has one internal predictor (`react`) that decides which tools to call and submits the final typed output through `submit`. GEPA rewrites that predictor's instructions while leaving your signature fields, tools, and control flow unchanged.

Inspect the saved JSON file to see how your short seed docstring:

```
Write a classical haiku given the provided inputs.
```

grows into concrete instructions tailored to the task model and metric:

```
Write a classical haiku from three inputs:

Inputs:
- location
- season
- mood

Output requirements:
- Return only the haiku itself.
- Exactly 3 lines.
- No title, no labels, no explanation, no reasoning, no quotation marks.

Primary success criteria, in order:
1. Exact 5-7-5 syllable counts, one line per count.
2. Exactly 3 lines.
3. A concrete seasonal image or cue appropriate to the given season.
4. Do not repeat the input season or mood words verbatim.
5. Keep diction sparse and image-heavy, with strong noun/verb focus.

Haiku style requirements:
- Use a classical haiku approach: brief, image-centered, present tense, emotionally restrained.
- Evoke the location, season, and mood indirectly through concrete imagery rather than naming them outright.
- Build the poem around one small, observable moment tied to the location.
- Prefer concrete nouns and active present-tense verbs.
- Favor lexical density: most words should carry imagery or action.
- Keep adjectives very sparse; avoid piling on descriptors.
- Avoid abstraction, explanation, commentary, and explicit emotional naming.
- Do not use first-person pronouns.
- Keep article use minimal.

Location handling:
- Anchor the poem clearly in the given location with at least one concrete object, surface, sound, or visual detail from that place.
- If the location is unusual or man-made, pair one specific man-made image from the setting with one seasonal sign.
```

The same program optimizes into different instructions for different models, because GEPA adapts to each model's failure modes rather than hard-coding one model's quirks into your source code.

See [GEPA in depth](../diving-deeper/gepa-in-depth.md) for Pareto sampling, per-predictor feedback, `auto` budget translation, and the `detailed_results` audit trail.

---

**Next:** [Saving and loading →](saving-and-loading.md)
