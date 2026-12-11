# Where to go next

## Revisit the design principles

To see how these building blocks fit into maintainable AI systems (including hard versus soft rules, the perfect-model test, and evaluation workflow), read [What DSPy is for](../why-dspy/index.md) and [Principles of AI programming](../why-dspy/principles.md). If you work with a coding agent, point it at the [Guide for coding agents](../why-dspy/for-agents.md).

## Compose harder pipelines

If you want multi-step modules with branching control flow, [Modules: composing your own](../diving-deeper/modules.md) picks up where [Composing modules](composing-modules.md) left off.

## Build richer metrics and evaluations

Our haiku metric was intentionally simple. Real programs often combine rule checks, labeled examples, and LLM-as-judge rubrics. [Metrics and evaluation](../diving-deeper/metrics-and-evaluation.md) covers the metric contract, built-in judges, and `dspy.Evaluate`.

## Go deeper on optimizers

Read [GEPA in depth](../diving-deeper/gepa-in-depth.md) for Pareto sampling, per-predictor feedback, budget settings, and `detailed_results`. If GEPA does not fit your task, [Optimizers: choosing one](../diving-deeper/choosing-an-optimizer.md) compares `BootstrapFewShot`, `MIPROv2`, `BootstrapFinetune`, and the rest of DSPy's optimizers.

## Debug a run

Inspect LM calls and traces with [`dspy.inspect_history()`](../api/utils/inspect_history.md) and callbacks, covered in the [Debugging & Observability](../tutorials/observability/index.md) guide.

## Serve in production

Prepare programs for concurrent workloads with the [Async](../tutorials/async/index.md), [Streaming](../tutorials/streaming/index.md), [`dspy.Parallel`](../api/modules/Parallel.md), and [Deployment](../tutorials/deployment/index.md) guides.
