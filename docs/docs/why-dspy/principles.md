# Principles of AI programming

These eight principles turn the ideas behind DSPy into concrete design habits, drawn from Omar Khattab's [MIT course on AI engineering](https://ai-eng.oasys-lab.org/). Every section uses one running example: a photo-library clean-up assistant that reviews thousands of photos, decides which ones to remove, and moves permitted candidates to Recently Deleted.

## 1. Build from three parts in the shape that fits each

A durable AI program has three parts, and each belongs in a different medium:

- **Symbolic code (plain Python)** owns composition, control flow, information flow between steps, and hard rules. A guarantee such as "never delete a favorited or shared photo" belongs in Python, not in a prompt.
- **Typed natural-language signatures (`dspy.Signature`)** own the semantic work. A signature is a function contract with typed `dspy.InputField` and `dspy.OutputField` declarations plus a concise docstring. It localizes ambiguity and separates what a step does from how an LM runs it. Write the docstring for a perfect model, never to appease a specific checkpoint.
- **Data and feedback (`dspy.Example` and metrics)** capture the input distribution and edge cases that are hard to spell out in prose.

```python
from dataclasses import dataclass
import dspy


@dataclass
class Photo:
    id: str
    caption: str
    has_duplicate: bool
    is_favorite: bool = False
    is_shared: bool = False


class ShouldDelete(dspy.Signature):
    """Decide whether a photo can be moved to Recently Deleted."""
    caption: str = dspy.InputField(desc="Short description of the photo")
    has_duplicate: bool = dspy.InputField(desc="Whether a sharper copy exists in the same burst")
    should_delete: bool = dspy.OutputField()
    reason: str = dspy.OutputField(desc="Brief reason for the decision")


class PhotoCleaner(dspy.Module):
    def __init__(self):
        super().__init__()
        self.judge = dspy.ChainOfThought(ShouldDelete)

    def forward(self, photo: Photo):
        # Hard rule in Python: never let the LM decide on protected photos.
        if photo.is_favorite or photo.is_shared:
            return dspy.Prediction(should_delete=False, reason="Protected photo")
        return self.judge(caption=photo.caption, has_duplicate=photo.has_duplicate)
```

## 2. Avoid premature optimization and promptese

Premature optimization means hard-coding at a lower level of abstraction than you can justify. "Promptese" (ALL-CAPS `MUST`, personas like "You are a world-class photo archivist", JSON-only warnings, and model-specific nudges) entangles your design with one checkpoint's limitations. In DSPy, adapters such as the default `XMLAdapter` handle formatting and parsing, and optimizers handle model-specific wording.

Compare a promptese signature against one written for a perfect model, with hard rules moved into Python:

```python
# Before: promptese and hard rules stuffed into the docstring
class PrompteseShouldDelete(dspy.Signature):
    """You are an expert photo archivist.
    YOU MUST NEVER delete favorited or shared photos.
    ALWAYS double-check has_duplicate before saying true!
    Return ONLY valid JSON with boolean should_delete and string reason. Do NOT add markdown."""
    caption: str = dspy.InputField()
    has_duplicate: bool = dspy.InputField()
    is_favorite: bool = dspy.InputField()
    is_shared: bool = dspy.InputField()
    should_delete: bool = dspy.OutputField()
    reason: str = dspy.OutputField()


# After: task intent only; hard rules live in PhotoCleaner.forward, formatting lives in the adapter
class CleanShouldDelete(dspy.Signature):
    """Decide whether a photo can be moved to Recently Deleted.
    Keep receipts until taxes are filed, and keep the clearest shot in each burst."""
    caption: str = dspy.InputField()
    has_duplicate: bool = dspy.InputField()
    should_delete: bool = dspy.OutputField()
    reason: str = dspy.OutputField()
```

The second version says only what the user wants. Protected photos never reach the LM at all, the adapter formats and parses `should_delete: bool`, and an optimizer can adapt the phrasing to any model later.

## 3. Apply the perfect-model test before editing an instruction

When an error makes you want to edit a signature docstring, ask one question first: would a perfect model need this instruction too?

- **If yes**, the change clarifies a requirement the model could not know ("keep receipts until my taxes are filed"). Put it in the signature docstring, a field description, or labeled examples.
- **If no**, the change corrects a mistake today's model made despite having the needed facts ("that photo had no duplicate, check `has_duplicate` first"). Keep it out of the signature and pass it as feedback to an optimizer instead.

Patching instructions to work around today's model creates technical debt that burdens even a stronger future model.

## 4. Put hard rules, soft rules, and edge cases in their own places

When you design an AI program, sort every requirement into one of three buckets:

- **Hard rules** belong in Python code (`PhotoCleaner.forward`, tool guards, and post-conditions), along with any modularity that defines what the system does. Moving deletions into Recently Deleted instead of permanent erasure is a code-level contract, not a prompt suggestion.
- **Soft rules** belong in `dspy.Signature` docstrings and field descriptions, stated plainly as you would state them to a perfect model.
- **Edge cases** belong in `dspy.Example` data, because even a perfect model cannot infer your personal convention for a blurry whiteboard photo holding a Wi-Fi password or an accidental screenshot of a boarding pass.

```python
trainset = [
    dspy.Example(
        photo=Photo("p1", "Blurry receipt from grocery store", has_duplicate=False),
        should_delete=False,
    ).with_inputs("photo"),
    dspy.Example(
        photo=Photo("p2", "Out-of-focus duplicate of sunset at the pier", has_duplicate=True),
        should_delete=True,
    ).with_inputs("photo"),
    dspy.Example(
        photo=Photo("p3", "Slightly blurry whiteboard with office Wi-Fi password", has_duplicate=False),
        should_delete=False,
    ).with_inputs("photo"),
]
```

## 5. Keep irreducible modularity and cut model-driven scaffolding

Modularity that expresses what you want is system design, and it is irreducible: separating burst deduplication in Python from the `ShouldDelete` semantic check lets you iterate, isolate changes, and assign credit when a failure happens. Reliable systems also subtract agency in the right places, so the LM chooses candidate photos while Python enforces what deletion is allowed to do.

Modularity that exists only to coax today's model into working (such as splitting one simple judgment into three extra LM calls because a checkpoint forgets one clause) is premature optimization. If you add temporary scaffolding to cope with a weak model, keep it localized behind a clean interface so you can remove it later.

## 6. Separate inference strategies from learning algorithms

DSPy separates how a signature runs at inference time from how the program improves from data:

- **Modules are inference strategies (harnesses).** `dspy.Predict`, `dspy.ChainOfThought`, `dspy.ReAct`, and `dspy.RLM` execute the same `dspy.Signature` in different ways, from a single call to tool loops or sandboxed code execution.
- **Optimizers are learning algorithms (compilers).** `dspy.GEPA`, `dspy.MIPROv2`, `dspy.BootstrapFewShot`, and `dspy.BootstrapFinetune` take your module, data, and metric, and search over instructions, demonstrations, optimizable module code (`dspy.Flex`), or model weights.

Your code, signatures, and data together define a learning problem. Optimizers change the implementation rather than your top-level requirements, and their main job is keeping your program effective as models and structure change, not always beating a hand-tuned prompt on a single frozen checkpoint.

```python
def cleanup_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    if pred.should_delete == gold.should_delete:
        return dspy.Prediction(score=1.0, feedback="Correct decision.")
    if pred.should_delete and not gold.should_delete:
        return dspy.Prediction(
            score=0.0,
            feedback=(
                f"Wrongly marked '{gold.photo.caption}' for deletion "
                f"(has_duplicate={gold.photo.has_duplicate}). Keep unique or useful photos."
            ),
        )
    return dspy.Prediction(
        score=0.0,
        feedback=f"Missed deletable photo '{gold.photo.caption}' (has_duplicate={gold.photo.has_duplicate}).",
    )


optimizer = dspy.GEPA(
    metric=cleanup_metric,
    auto="light",
    reflection_lm=dspy.LM("openai/gpt-5.4"),
)
compiled_cleaner = optimizer.compile(PhotoCleaner(), trainset=trainset, valset=valset)
```

## 7. Treat evaluation as engineering

A metric is part of the specification, and the deepest goal of evaluation is understanding your system and problem rather than chasing a single number. How you aggregate judgments into a verdict is itself a requirement: wrongly deleting 6 irreplaceable receipts or family photos out of 2,000 can matter far more than a 99% accuracy average.

Start by reading real traces before writing or changing a metric:

1. Run your unoptimized program on a small sample and inspect calls with `dspy.inspect_history(n=5)`.
2. Perform **open coding**: describe each failure in your own words without forcing categories early.
3. Perform **axial coding**: group those notes into recurring failure kinds (for instance, deleting unique screenshots with text, or ignoring `has_duplicate=False`). Those failure kinds are what your metric should measure.
4. Measure consistently with `dspy.Evaluate`, keeping a held-out split. Pick your program on a training and validation split, and report final quality on a separate test split after fixing the program, data, and pass threshold in advance.

```python
evaluator = dspy.Evaluate(devset=testset, metric=cleanup_metric, num_threads=4)
result = evaluator(compiled_cleaner)
false_deletes = [
    ex.photo.id for ex, pred, _ in result.results if pred.should_delete and not ex.should_delete
]
print(f"Score: {result.score:.1f}%, false deletes: {len(false_deletes)}")
```

Synthetic data is useful for discovering real failure modes early, but failure rates measured on synthetic data are far less reliable than rates on real user inputs.

## 8. Separate intent from tactics

Keep the interface stable and binding: your `dspy.Signature` contracts, Python control flow, tool permissions, and hard business rules express intent. Treat seed prompts, selected demonstrations, and model-specific tricks as replaceable tactics. Save compiled state separately with `compiled_cleaner.save("photo_cleaner.json")` and recompile when you move to a new model, rather than baking optimizer discoveries back into hand-edited source code.

Treat user feedback the same way: every critique is evidence with context, not an automatic global rule. Checking a failure against real traces and your held-out split keeps one noisy example from distorting the whole program. Future DSPy research explores tighter verification and learned requirements, while today these habits already keep your programs portable across models.

Next: read the [Guide for coding agents](for-agents.md) for a compact operational checklist, or start building in [Getting Started](../getting-started/program-dont-prompt.md).
