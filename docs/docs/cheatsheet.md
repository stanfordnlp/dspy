---
sidebar_position: 999
---

# DSPy Cheatsheet

Snippets for frequent DSPy 3.5 patterns.

## DSPy Programs

### Forcing fresh LM outputs

DSPy caches LM calls. Provide a unique `rollout_id` and a non-zero `temperature` (such as `1.0`) to bypass an existing cache entry while caching the new result:

```python
predict = dspy.Predict("question -> answer")
predict(question="1+1", config={"rollout_id": 1, "temperature": 1.0})
```

### dspy.Signature

```python
class BasicQA(dspy.Signature):
    """Answer questions with short factoid answers."""

    question: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="often between 1 and 5 words")
```

### dspy.ChainOfThought

```python
generate_answer = dspy.ChainOfThought(BasicQA)

question = "What is the color of the sky?"
pred = generate_answer(question=question)
```

In DSPy 3.5, `pred.reasoning` is a `dspy.Reasoning` or `None` by default. Pass `rationale_field_type=str` to request an explicit text reasoning field.

### dspy.RLM

Use [RLM](api/modules/RLM.md) for sandboxed Python reasoning, with optional tools.

```python
rlm = dspy.RLM(BasicQA)

question = "Sarah has 5 apples. She buys 7 more apples from the store. How many apples does Sarah have now?"
result = rlm(question=question)

print(f"Question: {question}")
print(f"Answer: {result.answer}")
```

### dspy.ReAct

```python
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

react_module = dspy.ReAct(BasicQA, tools=[add])

question = "Sarah has 5 apples. She buys 7 more apples from the store. How many apples does Sarah have now?"
result = react_module(question=question)

print(f"Question: {question}")
print(f"Answer: {result.answer}")
```

### dspy.Retrieve

```python
colbertv2_wiki17_abstracts = dspy.ColBERTv2(url="http://20.102.90.50:2017/wiki17_abstracts")
dspy.configure(rm=colbertv2_wiki17_abstracts)

retriever = dspy.Retrieve(k=3)

query = "When was the first FIFA World Cup held?"
topK_passages = retriever(query).passages

for idx, passage in enumerate(topK_passages):
    print(f"{idx+1}]", passage, "\n")
```

### dspy.Parallel

```python
import dspy

parallel = dspy.Parallel(num_threads=2)
predict = dspy.Predict("question -> answer")
result = parallel(
    [
        (predict, dspy.Example(question="1+1").with_inputs("question")),
        (predict, dspy.Example(question="2+2").with_inputs("question")),
    ]
)
```

## DSPy Metrics

### Function as Metric

A custom metric is a Python function that accepts `(example, pred, trace=None)` and returns a number or boolean:

```python
def parse_integer_answer(answer, only_first_line=True):
    try:
        if only_first_line:
            answer = answer.strip().split("\n")[0]

        # Find the last token that has a number in it.
        answer = [token for token in answer.split() if any(c.isdigit() for c in token)][-1]
        answer = answer.split(".")[0]
        answer = "".join([c for c in answer if c.isdigit()])
        answer = int(answer)
    except (ValueError, IndexError):
        answer = 0

    return answer


def gsm8k_metric(gold, pred, trace=None) -> bool:
    return parse_integer_answer(str(gold.answer)) == parse_integer_answer(str(pred.answer))
```

### LLM as Judge

```python
class FactJudge(dspy.Signature):
    """Judge if the answer is factually correct based on the context."""

    context: str = dspy.InputField(desc="Context for the prediction")
    question: str = dspy.InputField(desc="Question to be answered")
    answer: str = dspy.InputField(desc="Answer for the question")
    factually_correct: bool = dspy.OutputField(desc="Is the answer factually correct based on the context?")

judge = dspy.ChainOfThought(FactJudge)

def factuality_metric(example, pred, trace=None) -> bool:
    factual = judge(context=example.context, question=example.question, answer=pred.answer)
    return factual.factually_correct
```

## DSPy Evaluation

```python
from dspy.evaluate import Evaluate

evaluate_program = Evaluate(
    devset=devset,
    metric=your_defined_metric,
    num_threads=NUM_THREADS,
    display_progress=True,
    display_table=num_rows_to_display,
)

result = evaluate_program(your_dspy_program)
```

## DSPy Optimizers

### GEPA

[GEPA](api/optimizers/GEPA/overview.md) reflects on execution traces and optional text feedback to evolve prompt instructions (or `dspy.Flex` code).

```python
import dspy

def metric_with_feedback(gold, pred, trace=None, pred_name=None, pred_trace=None):
    correct = gold.answer.strip().lower() == pred.answer.strip().lower()
    feedback = "Correct." if correct else f"Expected {gold.answer!r}, got {pred.answer!r}."
    return dspy.Prediction(score=1.0 if correct else 0.0, feedback=feedback)

optimizer = dspy.GEPA(
    metric=metric_with_feedback,
    auto="light",  # or "medium", "heavy", or max_metric_calls=...
    reflection_lm=dspy.LM("openai/gpt-5.4", temperature=1.0),
)

optimized_program = optimizer.compile(
    your_dspy_program,
    trainset=trainset,
    valset=valset,
)
```

### LabeledFewShot

```python
from dspy.teleprompt import LabeledFewShot

labeled_fewshot_optimizer = LabeledFewShot(k=8)
your_dspy_program_compiled = labeled_fewshot_optimizer.compile(
    student=your_dspy_program,
    trainset=trainset,
)
```

### BootstrapFewShot

```python
from dspy.teleprompt import BootstrapFewShot

fewshot_optimizer = BootstrapFewShot(
    metric=your_defined_metric,
    max_bootstrapped_demos=4,
    max_labeled_demos=16,
    max_rounds=1,
    max_errors=10,
)

your_dspy_program_compiled = fewshot_optimizer.compile(
    student=your_dspy_program,
    trainset=trainset,
)
```

#### Using another LM as teacher via `teacher_settings`

```python
from dspy.teleprompt import BootstrapFewShot

teacher_lm = dspy.LM("openai/gpt-5.4")
fewshot_optimizer = BootstrapFewShot(
    metric=your_defined_metric,
    max_bootstrapped_demos=4,
    max_labeled_demos=16,
    max_rounds=1,
    max_errors=10,
    teacher_settings=dict(lm=teacher_lm),
)

your_dspy_program_compiled = fewshot_optimizer.compile(
    student=your_dspy_program,
    trainset=trainset,
)
```

#### Bootstrapping from a previously compiled teacher

```python
your_dspy_program_compiledx2 = fewshot_optimizer.compile(
    your_dspy_program,
    teacher=your_dspy_program_compiled,
    trainset=trainset,
)
```

#### Saving and loading a compiled program

```python
save_path = "./v1.json"
your_dspy_program_compiledx2.save(save_path)
```

```python
loaded_program = YourProgramClass()
loaded_program.load(path=save_path)
```

### BootstrapFewShotWithRandomSearch

See [BootstrapFewShotWithRandomSearch](api/optimizers/BootstrapFewShotWithRandomSearch.md) for all parameters.

```python
from dspy.teleprompt import BootstrapFewShotWithRandomSearch

fewshot_optimizer = BootstrapFewShotWithRandomSearch(
    metric=your_defined_metric,
    max_bootstrapped_demos=2,
    num_candidate_programs=8,
    num_threads=NUM_THREADS,
)

your_dspy_program_compiled = fewshot_optimizer.compile(
    student=your_dspy_program,
    trainset=trainset,
    valset=devset,
)
```

### Ensemble

```python
from dspy.teleprompt import BootstrapFewShotWithRandomSearch
from dspy.teleprompt.ensemble import Ensemble

fewshot_optimizer = BootstrapFewShotWithRandomSearch(
    metric=your_defined_metric,
    max_bootstrapped_demos=2,
    num_candidate_programs=8,
    num_threads=NUM_THREADS,
)
your_dspy_program_compiled = fewshot_optimizer.compile(
    student=your_dspy_program,
    trainset=trainset,
    valset=devset,
)

ensemble_optimizer = Ensemble(reduce_fn=dspy.majority)
programs = [x["program"] for x in your_dspy_program_compiled.candidate_programs]
your_dspy_program_compiled_ensemble = ensemble_optimizer.compile(programs[:3])
```

### BootstrapFinetune

Use an existing program with LMs assigned as the teacher. Choose a training model
and a provider that supports fine-tuning, and install that provider's dependencies
and configure its credentials first. `model_to_finetune`, `finetuning_provider`,
and `provider_train_kwargs` below are provider-specific: inference support alone
does not imply fine-tuning support. Compiling generates teacher responses and
starts training, which can incur costs.

```python
import dspy

teacher = your_dspy_program
student = teacher.deepcopy()
student.set_lm(dspy.LM(model_to_finetune, provider=finetuning_provider))

# Training options belong on the optimizer, not compile().
finetune_optimizer = dspy.BootstrapFinetune(
    metric=your_defined_metric,
    train_kwargs=provider_train_kwargs,
)
finetune_program = finetune_optimizer.compile(
    student,
    teacher=teacher,
    trainset=trainset,
)
# The returned program already has its fine-tuned LMs assigned.
```

`trainset` contains `dspy.Example` objects with input keys set using
`.with_inputs(...)`. The metric filters teacher traces, so enough successful
examples must remain to meet the provider's training requirements. For example,
OpenAI uses `{"n_epochs": 2}` for training options; local training uses
`{"num_train_epochs": 2}`. Check provider availability before running a job.
Local models also need their inference server launched before using the compiled
program. See the [BootstrapFinetune API](api/optimizers/BootstrapFinetune.md).

### COPRO

See [COPRO](api/optimizers/COPRO.md) for all parameters.

```python
from dspy.teleprompt import COPRO

eval_kwargs = dict(num_threads=16, display_progress=True, display_table=0)

copro_teleprompter = COPRO(
    prompt_model=model_to_generate_prompts,
    metric=your_defined_metric,
    breadth=num_new_prompts_generated,
    depth=times_to_generate_prompts,
    init_temperature=prompt_generation_temperature,
)

compiled_program_optimized_signature = copro_teleprompter.compile(
    your_dspy_program,
    trainset=trainset,
    eval_kwargs=eval_kwargs,
)
```

### MIPROv2

See [MIPROv2](api/optimizers/MIPROv2.md) for manual hyperparameter configuration. `auto="light"` (or `"medium"` or `"heavy"`) chooses candidate and trial counts automatically.

#### Optimizing instructions and demos with MIPROv2

```python
from dspy.teleprompt import MIPROv2

teleprompter = MIPROv2(
    metric=gsm8k_metric,
    auto="light",  # "light", "medium", or "heavy"
)

optimized_program = teleprompter.compile(
    program.deepcopy(),
    trainset=trainset,
    max_bootstrapped_demos=3,
    max_labeled_demos=4,
)

optimized_program.save("mipro_optimized.json")

evaluate(optimized_program, devset=devset[:])
```

#### Optimizing instructions only with MIPROv2 (0-shot)

```python
from dspy.teleprompt import MIPROv2

teleprompter = MIPROv2(
    metric=gsm8k_metric,
    auto="light",
)

optimized_program = teleprompter.compile(
    program.deepcopy(),
    trainset=trainset,
    max_bootstrapped_demos=0,
    max_labeled_demos=0,
)

optimized_program.save("mipro_optimized.json")

evaluate(optimized_program, devset=devset[:])
```

### KNNFewShot

```python
from sentence_transformers import SentenceTransformer
from dspy import ChainOfThought, Embedder
from dspy.teleprompt import KNNFewShot

knn_optimizer = KNNFewShot(
    k=3,
    trainset=trainset,
    vectorizer=Embedder(SentenceTransformer("all-MiniLM-L6-v2").encode),
)

qa_compiled = knn_optimizer.compile(student=ChainOfThought("question -> answer"))
```

### BootstrapFewShotWithOptuna

Requires `pip install "dspy[optuna]"`.

```python
from dspy.teleprompt import BootstrapFewShotWithOptuna

fewshot_optuna_optimizer = BootstrapFewShotWithOptuna(
    metric=your_defined_metric,
    max_bootstrapped_demos=2,
    num_candidate_programs=8,
    num_threads=NUM_THREADS,
)

your_dspy_program_compiled = fewshot_optuna_optimizer.compile(
    student=your_dspy_program,
    trainset=trainset,
    valset=devset,
)
```

### SIMBA

SIMBA (Stochastic Introspective Mini-Batch Ascent) optimizes instructions and few-shot demonstrations over mini-batches.

```python
from dspy.teleprompt import SIMBA

simba = SIMBA(metric=your_defined_metric, max_steps=12, max_demos=10)

optimized_program = simba.compile(student=your_dspy_program, trainset=trainset)
```

## DSPy Tools and Utilities

### dspy.Tool

```python
import dspy

def search_web(query: str) -> str:
    """Search the web for information."""
    return f"Search results for: {query}"

tool = dspy.Tool(search_web)
result = tool(query="Python programming")
```

### dspy.streamify

```python
import asyncio
import dspy

predict = dspy.Predict("question -> answer")

stream_predict = dspy.streamify(
    predict,
    stream_listeners=[dspy.streaming.StreamListener(signature_field_name="answer")],
)

async def read_output_stream():
    output_stream = stream_predict(question="Why did a chicken cross the kitchen?")
    async for chunk in output_stream:
        print(chunk)

asyncio.run(read_output_stream())
```

### dspy.asyncify

```python
import asyncio
import dspy

dspy_program = dspy.ChainOfThought("question -> answer")
dspy_program = dspy.asyncify(dspy_program)

asyncio.run(dspy_program(question="What is DSPy?"))
```

### Track Usage

```python
import dspy

dspy.configure(track_usage=True)

result = dspy.ChainOfThought(BasicQA)(question="What is 2+2?")
print(f"Token usage: {result.get_lm_usage()}")
```

### dspy.configure_cache

```python
import dspy

dspy.configure_cache(
    enable_disk_cache=False,
    enable_memory_cache=False,
)
```

## DSPy `Refine` and `BestOfN`

### BestOfN

Runs a module up to `N` times with different rollout IDs (bypassing cache) and returns the first prediction that meets `threshold` or the highest-scoring prediction according to `reward_fn`.

```python
import dspy

qa = dspy.ChainOfThought("question -> answer")

def one_word_answer(args, pred):
    return 1.0 if len(pred.answer.split()) == 1 else 0.0

best_of_3 = dspy.BestOfN(module=qa, N=3, reward_fn=one_word_answer, threshold=1.0)
best_of_3(question="What is the capital of Belgium?").answer
# Brussels
```

### Refine

Runs a module up to `N` times with different rollout IDs and generates feedback hints from failed attempts to guide later attempts.

```python
import dspy

qa = dspy.ChainOfThought("question -> answer")

def one_word_answer(args, pred):
    return 1.0 if len(pred.answer.split()) == 1 else 0.0

refine = dspy.Refine(module=qa, N=3, reward_fn=one_word_answer, threshold=1.0)
refine(question="What is the capital of Belgium?").answer
# Brussels
```

#### Error Handling

By default, `BestOfN` and `Refine` tolerate up to `N` failed attempts (`fail_count=N`). Set `fail_count` lower to raise earlier:

```python
refine = dspy.Refine(
    module=qa,
    N=3,
    reward_fn=one_word_answer,
    threshold=1.0,
    fail_count=1,
)
refine(question="What is the capital of Belgium?")
# Raises if the first attempt fails.
```
