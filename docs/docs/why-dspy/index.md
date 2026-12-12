# What DSPy is for

Language models introduce a new computational primitive: inside ordinary software, you can request an operation by its meaning ("does this paper match my research interest?") rather than encoding every rule by hand. That is a higher level of abstraction than libraries or Python.

The difficulty is that models are grown from data, not engineered. Their behavior is hard to control, shifts every few months when providers ship new checkpoints, and depends on phrasing that rarely transfers across models. Engineering is the principled design of systems that meet their requirements under constraints by choosing trade-offs across quality, cost, latency, and complexity for a situated problem. Building reliable, maintainable software on top of shifting models requires keeping your problem specification separate from today's model quirks.

## Keep the program apart from the model

In traditional computing, a C program stays fixed while a compiler like GCC absorbs hardware changes: say what, not how, and keep the program apart from the machine it runs on. AI software needs the same split. Specify the task, measure it, and keep what depends on the model apart.

The goal is a durable program, not a prompt string tied to one checkpoint. DSPy is the layer that absorbs model changes. You write the structure, contracts, and metrics in Python, and DSPy compiles the prompts, demonstrations, or weights for whichever model you target today.

```python
import dspy

dspy.configure(lm=dspy.LM("openai/gpt-5.4-mini"))

class IsRelevant(dspy.Signature):
    """Decide whether a paper matches the reader's research interest."""
    interest: str = dspy.InputField()
    paper_abstract: str = dspy.InputField()
    relevant: bool = dspy.OutputField()

screen = dspy.ChainOfThought(IsRelevant)
result = screen(
    interest="inference-time scaling without training new weights",
    paper_abstract="We freeze the base weights and train a low-rank adapter for test-time search.",
)
print(result.relevant)
```

## Two kinds of failure, and what is worth building

When an AI program gets an example wrong, ask whether a perfect model would have answered differently given the same inputs. That question splits failures into two kinds:

- **Capability failure:** all needed information was present, and the model still got it wrong. Fix the implementation by changing the module, swapping the model, or optimizing.
- **Last-mile failure:** the model picked a convention you do not hold because the distinction was never stated. In the example above, a reader who says "without training new weights" might reject adapters too, while a model accepts them because the base weights stayed frozen. Supply the missing information through instructions, examples, or feedback.

Better general models shrink capability failures, but they do not fix the last mile, because your application's conventions are not in any model. What stays worth engineering is that situated last mile, reaching useful quality far below frontier cost (with a small model plus optimization, or a cascade), and adding structure that helps today's models while staying easy to remove when better models arrive.

## How DSPy maps onto the problem

DSPy gives each part of an AI system a distinct construct so you can change one without rewriting the others:

- **Signatures** (`dspy.Signature`) state what a semantic step takes and returns, with typed fields and a short task description. Adapters (such as the default `XMLAdapter`) format prompts and parse outputs, so formatting stays out of your instructions.
- **Modules** (`dspy.Predict`, `dspy.ChainOfThought`, `dspy.ReAct`, `dspy.RLM`, and custom `dspy.Module` subclasses) define how a signature runs and compose steps in plain Python.
- **Evaluation** (`dspy.Example`, metrics, `dspy.Evaluate`, and `dspy.inspect_history`) measures whether the program meets your requirements and exposes failure modes before you change anything.
- **Optimizers** (`dspy.GEPA`, `dspy.MIPROv2`, `dspy.BootstrapFewShot`, `dspy.BootstrapFinetune`) compile instructions, demonstrations, module code, or weights against your metric and data, so switching models becomes a recompile rather than a rewrite.

These ideas come from Omar Khattab's [MIT course on AI engineering](https://ai-eng.oasys-lab.org/). Read [Principles of AI programming](principles.md) for the full design model, [Guide for coding agents](for-agents.md) for terse working rules, or [Getting Started](../getting-started/program-dont-prompt.md) to build your first program.
