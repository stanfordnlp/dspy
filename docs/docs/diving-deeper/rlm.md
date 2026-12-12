# RLM: exploring large contexts with code

## Intent

`RLM`, or “Recursive Language Model”, is for tasks whose context is too large, too messy, or too unevenly relevant to feed to a model directly. Instead of putting the whole context in the prompt, `dspy.RLM` hands the model a Python REPL where the context lives as variables, then lets the model write code and call sub-LLMs to explore and manipulate the inputs. Try `dspy.RLM` when your program is suffering from context rot and/or you want the model to decide how to decompose the problem.

## Design decisions

### 1. RLM splits context into a variable space and a token space

A normal `Predict` call puts the whole context into the prompt, so every token competes for the model’s attention and accuracy falls as the context grows. `dspy.RLM` keeps the context in the REPL as variables and shows the model only metadata: each variable’s name, type, length, and a short preview. The model pulls pieces into the prompt on demand by writing `print()` and code. The model reads what it needs, when it needs it.

### 2. RLM drops into any signature as an inference-time strategy

`dspy.RLM` takes the same signature you'd hand `Predict` or `ChainOfThought`. The input fields become REPL variables and the output fields define what the model must submit and how each value is typed. Nothing about your task definition changes when you swap the module (see [Principles of AI programming](../why-dspy/principles.md)). You can try `dspy.RLM` on an existing program by editing one line and revert just as cheaply.

### 3. The LLM drives an iterative REPL loop

`dspy.RLM` is not a single call. `forward()` runs up to `max_iters` turns. On each turn the internal `generate_action` predictor sees the variable metadata and the ordered `dspy.History` of prior turns, then emits one Python code block. It uses native reasoning on supported LMs, or requests a short `plan` before the code otherwise. That plan is returned under the existing `reasoning` key. The code runs, its output joins the `dspy.History`, and the next turn begins. State persists across turns because the whole run shares one interpreter session.

Reasoning uses the same defaults as `ChainOfThought` and respects the LM's `reasoning_effort`. No separate reasoning-cache configuration is needed. Conversation history carries text, code, and execution results; it does not replay provider-native reasoning state across iterations, and passing `history=` into a subsequent call replays conversation evidence without restoring live Python variables.

### 4. Built-in `llm_query` tools give the loop its recursion

The recursion in an RLM is the model’s ability to call a model from inside its own code. `dspy.RLM` injects two functions into the sandbox, `llm_query(prompt)` for one call and `llm_query_batched(prompts)` for concurrent calls. For example, the outer model might use code to locate and slice relevant text, then hands a focused snippet to a sub-LLM for the semantic read. Results come back as Python values it can store and combine rather than as a text blob forced into the context window. One long-context question becomes many short-context ones.

### 5. A shared counter caps sub-LLM calls per run

Recursion is the expensive part, so `dspy.RLM` bounds it. `max_llm_calls` caps how many sub-LLM calls the model can make over a whole run; each prompt in a `llm_query_batched` list is counted individually, so `llm_query_batched([p1, p2, p3])` costs three budget units. Exceeding the cap raises an error that is fed back to the model, nudging it to aggregate in plain Python instead of spending more calls. The budget resets on each `forward()`, so a runaway loop cannot quietly fan out into hundreds of paid calls.

### 6. A separate `sub_lm` can handle the recursive calls

The model steering the loop and the model answering snippets need not be the same. `sub_lm` sets the model for `llm_query`, falling back to `dspy.settings.lm` when unset. A common split pairs a strong model for planning with a cheap model for extraction, since reading one snippet is simpler than orchestrating the whole search. You pay for the strong model only on the calls that need judgment.

### 7. Generated code runs in a pluggable interpreter

The default `PythonInterpreter` executes Python in a Deno and Pyodide WASM sandbox with no filesystem or network access. Each `forward()` creates one interpreter, uses it for the whole REPL loop, and shuts it down afterward. Supply `interpreter_factory=` to use another `CodeInterpreter`, or `dspy.configure(interpreter_factory=...)` to choose one for every code-executing module at once. A deployment that cannot run Deno replaces the default that way. `LocalInterpreter` offers ordinary CPython in a separate local process, but it is for trusted code because it retains the host user's filesystem, environment, credentials, network, and process authority.

### 8. `SandboxSerializable` loads large inputs into the sandbox once

Some inputs are not plain strings. A DataFrame, a parsed corpus, or a binary blob would be wasteful and lossy to re-marshal into code on every turn. `SandboxSerializable` lets an input define how it crosses into the sandbox through four hooks: `sandbox_setup()` for imports, `to_sandbox()` for the payload, `sandbox_assignment()` for the reconstruction, and `rlm_preview()` for the metadata the model sees. `dspy.RLM` runs this once at the start of `forward()`, so the value is rebuilt under its original name and stays live across turns. It crosses on the same path as dspy types, so the same value also works as a `dspy.Flex` input or a tool's result. The model works with a real pandas DataFrame rather than a stringified copy.

### 9. An extract pass salvages outputs when the loop ends early

A model can exhaust `max_iters` without ever submitting final outputs. Rather than return nothing, `dspy.RLM` falls back to a second predictor, the `extract` step, which reads the variable metadata and the full REPL history and produces the signature’s output fields directly. You get the best answer the trajectory supports even when the model never declared itself done.

### 10. RLM optimizes like any other module

The action and extract steps are ordinary `dspy.Predict` instances; `dspy.RLM` exposes them through `named_predictors` and compiles like any module. The task instructions, output-field descriptions, and tool docs are formatted into the action prompt when you construct the module, which is the surface an optimizer tunes. Running GEPA or MIPROv2 against a metric improves the loop’s behavior, not just the task instructions.

## API walkthrough

### Defining and running an RLM

**`dspy.RLM(signature, max_iters=20, max_llm_calls=50, max_output_chars=10_000, verbose=False, tools=None, sub_lm=None, interpreter_factory=PythonInterpreter, *, history_processor=None)`**
The constructor parses the signature and builds the two internal predictors, formatting your task instructions, input names, and output-field types into the action prompt and creating a separate extract signature for the fallback. The budgets, sandbox configuration, and optional `history_processor` (called on a copy of `dspy.History` before each iteration) are set here. RLM reserves `history`, `repl_entry`, `variables_info`, and `iteration` as input/output field names, plus `interpreter_factory` and `history_processor` as call-time runtime options.

**`__call__(**inputs, interpreter_factory=..., history_processor=...)` / `acall(**inputs, interpreter_factory=..., history_processor=...)`**
The public call validates the inputs against the signature, builds the variable list, opens the interpreter, and runs the loop. Pass `history=` from a previous result (alongside required inputs) to continue a conversation; input `history` is not mutated, and live Python variables are not restored. An optional zero-argument `interpreter_factory=` overrides the constructor and configured factories for this invocation, and `history_processor=` overrides the constructor's processor. `acall()` is the async twin. RLM creates one interpreter per call and shuts it down on success or failure.

### Programming the loop with built-in tools

The model writes these into its code blocks. You don’t call them, but knowing them tells you what the model can do.

**`llm_query(prompt)`**
One sub-LLM call. It sends the prompt to `sub_lm` or the configured LM, increments the counter, and returns the response text. The prompt may also be a list of strings and DSPy values such as images, sent as one multimodal message. It raises if the prompt is empty or the budget is spent.

**`llm_query_batched(prompts)`**
Concurrent sub-LLM calls over a list, run on an eight-worker thread pool and returned in input order. A failed call comes back as an `[ERROR] ...` string in its slot rather than aborting the batch. This beats a Python loop of `llm_query` when the model has many independent snippets to read.

**`SUBMIT(...)`**
Ends the run and returns the final outputs. RLM validates the submitted dict against the signature’s output fields and parses each value to its declared type. On a type error or a missing field it feeds the message back to the model for another attempt instead of failing the call.

**`print(...)`**
The only way the model sees a result. REPL stdout is captured, truncated to `max_output_chars`, and shown in the next turn’s history. A code block that computes without printing returns `(no output - did you forget to print?)`, which is why the instructions stress printing.

### Budgeting iterations and sub-LLM calls

**`max_iters`, `max_llm_calls`, `max_output_chars`**
Three independent limits. `max_iters` bounds REPL turns before the extract fallback fires. `max_llm_calls` bounds recursive sub-LLM calls across the whole run. `max_output_chars` bounds how much of each REPL output reaches the model, keeping a noisy print from flooding the prompt.

**`sub_lm`**
The model for `llm_query` and `llm_query_batched`. Left unset it falls back to `dspy.settings.lm`, so by default the loop and its sub-calls share one model.

### Extending the sandbox with tools and inputs

**`tools=[...]`**
A list of plain functions or `dspy.Tool` objects. RLM normalizes each to a `Tool`, rejects names that aren’t valid identifiers or that collide with the built-ins, and documents their signatures in the action prompt. The model calls them as ordinary Python inside its code.

**`interpreter_factory=...`**
A zero-argument callable that returns a fresh `CodeInterpreter` for one invocation. RLM may call the factory concurrently, and it always shuts down the returned interpreter. A class such as `PythonInterpreter` or `LocalInterpreter` is already a factory; use `functools.partial` or a callable provider object when construction needs configuration. RLM adds invocation-scoped tools to the returned interpreter's mutable `tools` dictionary, so remote sandboxes need a `CodeInterpreter` adapter that supports that protocol. `dspy.configure(interpreter_factory=...)` replaces the default on each `forward()`, so `dspy.context(interpreter_factory=...)` scopes the choice. If the active factory exposes an `execution_instructions` string, RLM refreshes it for each action call so the prompt matches the runtime executing the generated code.

**`__call__(**inputs, interpreter_factory=...)` / `acall(**inputs, interpreter_factory=...)`**
A per-invocation factory override, supplied by keyword. For example, `rlm(query=query, interpreter_factory=dspy.PythonInterpreter)` explicitly chooses PythonInterpreter even when another factory is configured. The factory must return a fresh interpreter; RLM injects tools and output metadata and always shuts it down. Its `execution_instructions` metadata controls the runtime guidance for that invocation without changing the shared predictor. Code-executing sub-agents that REPL code builds get fresh interpreters from this factory too. Live interpreter instances are no longer accepted at call time. The factory option is keyword-only, and `interpreter_factory` is reserved for runtime configuration rather than signature inputs.

**`dspy.SandboxSerializable`**
The base class for inputs that need custom loading. Implement `sandbox_setup`, `to_sandbox`, `sandbox_assignment`, and `rlm_preview`. It also defines a Pydantic schema hook, so a subclass can be a typed field in a signature, as in `data: DataFrame = dspy.InputField()`.

### Inspecting the trajectory

**`Prediction` fields: your output fields, `history`, `trajectory`, `final_reasoning`**
`forward()` returns a `Prediction` carrying the signature's output fields plus three debugging and continuation fields. `history` is a new `dspy.History` containing any input history plus one event per REPL iteration; pass it back as `history=` to continue the conversation (note that display truncation does not redact stored history). `trajectory` is a list of `{reasoning, code, output}` dicts for this call. `reasoning` and `final_reasoning` remain strings containing the returned native summary or fallback plan, or an empty string when no summary is available.

**`RLM.tools`**
A property returning the user-provided tools as a name-to-`Tool` dict, excluding the built-in `llm_query` and `llm_query_batched`. Use it to confirm what the model can call.

## Cross-links

- [Built-in module variants](built-in-module-variants.md): where RLM sits among the other non-`Predict` modules.
- [Tools and MCP](tools.md): the tool-wrapping machinery RLM reuses.
- [`dspy.RLM` API reference](../api/modules/RLM.md): full parameter table, built-in tool list, and worked examples.
