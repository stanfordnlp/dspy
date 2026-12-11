# Program, don't prompt

This tutorial walks through DSPy by building one program from scratch: a haiku writer that starts as four lines of Python and grows into a tool-using, metric-evaluated, GEPA-optimized agent. For the design model behind DSPy and why separating program intent from model-specific prompts matters, read [What DSPy is for](../why-dspy/index.md) and [Principles of AI programming](../why-dspy/principles.md).

## What we'll learn

- Install DSPy, configure a language model with `dspy.LM`, and run a first program with `dspy.Predict`.
- Expand signatures with multiple inputs, outputs, Python types, and class-based `dspy.Signature` definitions.
- Switch inference strategies by changing the module from `dspy.Predict` to `dspy.ChainOfThought`.
- Give a program Python tools with `dspy.ReAct`.
- Compose a custom `dspy.Module` that chains named sub-modules in Python.
- Write a metric function and run a baseline evaluation on `dspy.Example` data.
- Optimize signature instructions automatically with `dspy.GEPA`.
- Save an optimized program and reload it for later runs.

---

**Next:** [Setting up DSPy →](installation.md)
