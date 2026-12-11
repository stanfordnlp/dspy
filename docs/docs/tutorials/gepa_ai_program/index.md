# Reflective Prompt Evolution with GEPA

`dspy.GEPA` optimizes prompts by reflecting on execution traces and optional textual feedback, then evolving a Pareto frontier of candidate prompts. It implements the method from [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457) using [gepa-ai/gepa](https://github.com/gepa-ai/gepa).

## `dspy.GEPA` Tutorials

### [GEPA for AIME (Math)](../gepa_aime/index.ipynb)
Optimize a single `dspy.ChainOfThought` math solver with `dspy.GEPA` and inspect how evolved instructions generalize to a held-out split.

### [GEPA for Structured Information Extraction for Enterprise Tasks](../gepa_facilitysupportanalyzer/index.ipynb)
Use predictor-level textual feedback to optimize a multi-field extraction and classification pipeline.

### [GEPA for Privacy-Conscious Delegation](../gepa_papillon/index.ipynb)
Combine an LLM-as-judge metric with decomposed textual feedback to optimize a multi-module delegation program.

### [GEPA for Code Backdoor Classification (AI control)](../gepa_trusted_monitor/index.ipynb)
Optimize a small classifier to spot backdoors in generated code using comparative feedback across positive and negative examples.
