<p align="center">
  <img align="center" src="docs/docs/static/img/dspy_logo.png" width="460px" />
</p>

## DSPy: Programming, not prompting, language models

[![PyPI Downloads](https://static.pepy.tech/personalized-badge/dspy?period=monthly)](https://pepy.tech/projects/dspy)

----

DSPy is a framework for programming language models rather than hand-tuning prompt strings. Language models let ordinary software request operations by meaning, but models are grown from data and shift every few months. DSPy separates what your system should do (Python control flow, typed `dspy.Signature` contracts, and evaluation data) from how today's model executes it (modules, adapters, and optimizers that compile prompts, demonstrations, code, or weights against your metric).

## Installation

```bash
pip install dspy
```

## Minimal example

```python
import dspy

dspy.configure(lm=dspy.LM("openai/gpt-5.4-mini"))

class ClassifyTicket(dspy.Signature):
    """Classify a support message by topic and urgency."""
    message: str = dspy.InputField()
    topic: str = dspy.OutputField()
    urgent: bool = dspy.OutputField()

classify = dspy.ChainOfThought(ClassifyTicket)
result = classify(message="My card was charged twice for order #4821.")
print(result.topic, result.urgent)
```

## Documentation

- [DSPy Docs](https://dspy.ai/)
- [What DSPy is for](https://dspy.ai/current/why-dspy/)
- [Principles of AI programming](https://dspy.ai/current/why-dspy/principles/)
- [Guide for coding agents](https://dspy.ai/current/why-dspy/for-agents/)
- [Getting Started tutorial](https://dspy.ai/current/getting-started/program-dont-prompt/)

Join the community on [Discord](https://discord.gg/XCGy2WDCQB).

## 📜 Citation & Reading More

If you're looking to understand the framework, please go to the [DSPy Docs at dspy.ai](https://dspy.ai).

If you're looking to understand the underlying research, this is a set of our papers:

**[Jul'25] [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457)**       
**[Jun'24] [Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs](https://arxiv.org/abs/2406.11695)**       
**[Oct'23] [DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines](https://arxiv.org/abs/2310.03714)**     
[Jul'24] [Fine-Tuning and Prompt Optimization: Two Great Steps that Work Better Together](https://arxiv.org/abs/2407.10930)     
[Jun'24] [Prompts as Auto-Optimized Training Hyperparameters](https://arxiv.org/abs/2406.11706)    
[Feb'24] [Assisting in Writing Wikipedia-like Articles From Scratch with Large Language Models](https://arxiv.org/abs/2402.14207)         
[Jan'24] [In-Context Learning for Extreme Multi-Label Classification](https://arxiv.org/abs/2401.12178)       
[Dec'23] [DSPy Assertions: Computational Constraints for Self-Refining Language Model Pipelines](https://arxiv.org/abs/2312.13382)   
[Dec'22] [Demonstrate-Search-Predict: Composing Retrieval & Language Models for Knowledge-Intensive NLP](https://arxiv.org/abs/2212.14024.pdf)

To stay up to date or learn more, follow [@DSPyOSS](https://twitter.com/DSPyOSS) on Twitter or the DSPy page on LinkedIn.

The **DSPy** logo is designed by **Chuyi Zhang**.

If you use DSPy or DSP in a research paper, please cite our work as follows:

```
@inproceedings{khattab2024dspy,
  title={DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines},
  author={Khattab, Omar and Singhvi, Arnav and Maheshwari, Paridhi and Zhang, Zhiyuan and Santhanam, Keshav and Vardhamanan, Sri and Haq, Saiful and Sharma, Ashutosh and Joshi, Thomas T. and Moazam, Hanna and Miller, Heather and Zaharia, Matei and Potts, Christopher},
  journal={The Twelfth International Conference on Learning Representations},
  year={2024}
}
@article{khattab2022demonstrate,
  title={Demonstrate-Search-Predict: Composing Retrieval and Language Models for Knowledge-Intensive {NLP}},
  author={Khattab, Omar and Santhanam, Keshav and Li, Xiang Lisa and Hall, David and Liang, Percy and Potts, Christopher and Zaharia, Matei},
  journal={arXiv preprint arXiv:2212.14024},
  year={2022}
}
```
