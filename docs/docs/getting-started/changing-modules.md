# Change inference strategies by changing the module

In the previous examples, `Predict` ran our signature in a single LM call. Modules are inference strategies over an unchanged signature, so swapping strategies takes one line (see [Principles of AI programming](../why-dspy/principles.md)):

```py
reasoning_haiku_bot = dspy.ChainOfThought(HaikuBot)
result = reasoning_haiku_bot(location="Bodega Bay", mood="mysterious", season="autumn")
print(result.haiku)
```

Which yields:

```
Fog curls over waves  
Leaves whisper, gulls glide at night  
Moon pierces deep mist
```

The signature `HaikuBot` and the call site stay identical. Only the module changed.

Behind the scenes, `ChainOfThought` prepends a `reasoning` output field of type `dspy.Reasoning`. On models with native reasoning, DSPy uses that native reasoning and returns a `dspy.Reasoning` object (or `None` if the provider does not return a reasoning summary). On models without native reasoning, it falls back to requesting a short plan before answering.

Print `result.reasoning` to inspect it when available:

```py
print(result.reasoning)
```

If you always want an explicit text reasoning field rather than native reasoning, pass `rationale_field_type=str`:

```py
reasoning_haiku_bot = dspy.ChainOfThought(HaikuBot, rationale_field_type=str)
```

`ChainOfThought` is one inference strategy. [Other built-in modules](../diving-deeper/built-in-module-variants.md) implement sampling and aggregation, code sandboxes, and tool-calling loops, which the next section explores.

---

**Next:** [Tools with ReAct →](react-and-tools.md)
