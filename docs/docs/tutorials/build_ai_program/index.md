# Build AI Programs with DSPy

These tutorials show how to compose signatures, modules, tools, and Python control flow into working applications.

## Core Applications

### [Managing Conversation History](../conversation_history/index.md)
Pass multi-turn context across calls with `dspy.History` and include conversation turns in few-shot examples.

### [Building AI Agents with DSPy](../customer_service_agent/index.ipynb)
Build a customer service agent with `dspy.ReAct` and typed Python tools.

### [Building AI Applications by Customizing DSPy Modules](../custom_module/index.ipynb)
Write custom `dspy.Module` subclasses that combine multiple predictors and plain Python control flow.

## Retrieval-Augmented Generation (RAG)

### [Retrieval-Augmented Generation (RAG)](../rag/index.ipynb)
Combine local embedding retrieval with a DSPy QA module, evaluate with `SemanticF1`, and optimize with `MIPROv2`.

### [Building RAG as Agent](../agents/index.ipynb)
Use `dspy.ReAct` to search and browse Wikipedia dynamically, then optimize the agent for recall.

### [Multi-Hop RAG](../multihop_search/index.ipynb)
Run iterative retrieval steps across multiple documents to answer multi-hop questions.

## Specialized Use Cases

### [Entity Extraction](../entity_extraction/index.ipynb)
Extract typed entities from text with structured signatures and optimize extraction accuracy.

### [Classification](../classification/index.md)
Categorize historical events with a small LM using a modular DSPy pipeline.

### [Decision-Making with Jev Types](../jev_decisions/index.md)
Build probability-backed boolean, scored, and categorical decisions with `Noul`, `Score`, and `Choice`, and calibrate thresholds with `ReAnchor`.

### [Privacy-Conscious Delegation](../papillon/index.md)
Combine a small local LM with an external model so private user details stay local while task quality stays high.

## Code Execution

### [Code execution with RLM](../../api/modules/RLM.md)
Explore large contexts and solve programmatic tasks inside a sandboxed Python interpreter with `dspy.RLM`.

## Multimodal Applications

### [Image Generation Prompt iteration](../image_generation_prompting/index.ipynb)
Iteratively revise image generation prompts against visual feedback using `dspy.Image`.

### [Audio](../audio/index.ipynb)
Pass audio inputs and outputs through DSPy signatures using `dspy.Audio`.
