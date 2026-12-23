# dspy.Flex

`Flex` is a DSPy module whose implementation is *optimizable code* rather than a fixed prompt. You construct it from a signature, and it defaults to a thin baseline over that signature. What makes it different is what an optimizer is allowed to do with it: instead of only rewriting instructions, `dspy.GEPA` can rewrite the module's entire source — splitting the task into multiple predictors, folding deterministic steps into plain Python, and authoring its own helper functions. Being a `Flex` is what tells GEPA that the module's code is an optimizable parameter.

## When to Use Flex

Reach for `Flex` when you'd rather have the optimizer discover the program's structure than hand-write it. That's the case when:

- The best decomposition is **unknown or worth searching** — you have a metric and a dataset to judge candidate structures against.
- Parts of the task are **deterministic** and shouldn't cost an LM call — arithmetic, parsing, lookups, normalization.
- You want the optimizer to **trade accuracy against cost** — e.g. rewarding programs that answer clear cases in code and reserve the LM for genuinely hard ones.

## Basic Usage

```python
import dspy

dspy.configure(lm=dspy.LM("openai/gpt-5"))

# Construct Flex from a signature, like any module.
solve = dspy.Flex("invoice: str -> total_cents: int")

# Runs the baseline (a single dspy.Predict).
result = solve(invoice="2 widgets @ $3.50, shipping $1.00")
print(result.total_cents)
```

Out of the box, `solve` is just a `dspy.Predict` over the signature, wrapped in a module (with `tools`, it starts as a `dspy.RLM` instead — see [Tools](#tools)). The point of `Flex` is what happens when you optimize it (see [Optimizing with GEPA](#optimizing-with-gepa)): GEPA can replace that baseline with, say, a predictor that only extracts quantities and unit prices, and a line of Python that multiplies and sums them.

The generated code always runs through a `CodeInterpreter` (`interpreter_factory` defaults to the sandboxed `dspy.PythonInterpreter`), so the example above needs [Deno](https://deno.land/) installed — see [Interpreter Execution](#interpreter-execution).

## How Optimization Works

`dspy.GEPA` discovers `Flex` submodules by type. When GEPA compiles a program containing one or more `Flex` submodules, it treats each one as a **code component**: rather than proposing a new instruction string, its reflection model proposes a new *whole module source*, guided by the signature, any available tools, and your metric's feedback on failing examples. GEPA binds the candidate source, evaluates it, and keeps it if it advances the Pareto frontier — the same search GEPA runs for prompts, applied to code.

A broken candidate can't crash the optimization run. If the reflection model emits source that fails to bind, GEPA scores that candidate as a failure and moves on, rather than aborting the optimization.

## Optimizing with GEPA

You optimize a `Flex` the same way you optimize any DSPy program — hand it to `dspy.GEPA` with a metric and a trainset:

```python
import dspy

dspy.configure(lm=dspy.LM("openai/gpt-5-mini"))  # runs the program

def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    correct = getattr(pred, "total_cents", None) == gold.total_cents
    fb = "Correct." if correct else (
        f"Wrong total: got {getattr(pred, 'total_cents', None)}, expected {gold.total_cents}. "
        "Have the LM extract line items, then sum them in Python."
    )
    return dspy.Prediction(score=1.0 if correct else 0.0, feedback=fb)

solve = dspy.Flex("invoice: str -> total_cents: int")

optimized = dspy.GEPA(
    metric=metric,
    reflection_lm=dspy.LM("openai/gpt-5", temperature=1.0, max_tokens=8000),
    max_metric_calls=60,
).compile(solve, trainset=trainset, valset=valset)

print(optimized.module_src)  # the discovered program
```

The `metric` returns a `dspy.Prediction(score=..., feedback=...)` — a scalar plus natural-language feedback that GEPA reflects on to revise the module. For how to write an effective feedback metric, see [Implementing Feedback Metrics](../optimizers/GEPA/overview.md#implementing-feedback-metrics) in the GEPA guide and the [dspy.GEPA tutorials](../../tutorials/gepa_ai_program/index.md).

### Rewarding leaner programs with a trace-aware metric

A common goal with `Flex` is to push work out of the LM and into deterministic code. To optimize for that, your metric needs to see *how* an answer was produced, not just whether it was right. Declare a `program_trace` parameter and GEPA will pass the execution trace to the metric at scoring time, letting you penalize LM calls:

```python
LLM_CALL_PENALTY = 0.15

def metric(gold, pred, trace=None, pred_name=None, pred_trace=None, program_trace=None):
    correct = getattr(pred, "total_cents", None) == gold.total_cents
    n_calls = len(program_trace) if program_trace else 0
    score = max(0.0, (1.0 if correct else 0.0) - LLM_CALL_PENALTY * n_calls)
    fb = f"{'Correct' if correct else 'Wrong'} — used {n_calls} LM call(s). Settle clear cases in Python."
    return dspy.Prediction(score=score, feedback=fb)
```

The `program_trace` parameter is opt-in *by declaration*: only metrics that name it receive the trace. Keep the penalty small relative to correctness, so a decomposition has to *hold* accuracy to win.

## Interpreter Execution

`Flex` always runs its generated code through a `CodeInterpreter`. `interpreter_factory` defaults to `dspy.PythonInterpreter` (Deno/Pyodide) and must be a **zero-argument factory** returning a fresh interpreter; a bare instance is not accepted, so parallel evaluations receive isolated sessions. `dspy.configure(interpreter_factory=...)` replaces that default. A factory passed to `Flex` wins, unless it is `PythonInterpreter`. The factory is called once per forward, and once more for each code-executing module the generated code builds, which gets a fresh interpreter of its own. With the default interpreter, the optimizer-authored code runs inside the sandbox against the real `dspy`, and only provided-tool calls and LM calls go back to the host, which makes the real LM calls. Custom factories define their own trust boundary: `dspy.LocalInterpreter`, for example, separates process memory and stdout but retains the host user's filesystem, environment, credentials, network, and process authority. An in-process interpreter that runs code with `exec()` in the host works, but isolates nothing; use one only for trusted code.

Because the default builds a `PythonInterpreter`, *running* a `Flex` needs [Deno](https://deno.land/) installed; without it, the call raises.

```python
solve = dspy.Flex(
    "invoice: str -> total_cents: int",
    interpreter_factory=lambda: dspy.PythonInterpreter(),  # the default; swap in your own CodeInterpreter factory here
)
```

One call puts the same interpreter behind every code-executing module in the program — a
remote sandbox, say, or one for a host that cannot run Deno:

```python
dspy.configure(interpreter_factory=MyInterpreter)  # every module with no factory of its own
```

Each call owns and shuts down every interpreter session it creates, so a `Flex` holds no live sessions between calls.

## Tools

Pass `tools` and the baseline starts as a `dspy.RLM` instead of a `dspy.Predict`.

```python
def lookup_sku(code: str) -> dict:
    """Look up a product by SKU."""
    return catalog[code]

solve = dspy.Flex("order: str -> total_cents: int", tools=[lookup_sku])
```

The optimizer can then wire your tools into `dspy.RLM(..., tools=[...])` / `dspy.ReAct(..., tools=[...])`, or call them directly from `forward`.

## Using Several LMs

Pass `lms` to give the program more models than its default one. Each is a name and an LM, or a name and an `(LM, when to use it)` pair:

```python
dspy.configure(lm=dspy.LM("openai/gpt-5-mini"))  # runs every predictor

solve = dspy.Flex(
    "invoice: str -> total_cents: int",
    lms={"expert": (dspy.LM("openai/gpt-5"), "Expensive. Only for invoices with discounts or several currencies.")},
)
```

The code calls each one by name, as in `expert(prompt="...")`, which returns its text. Like `tools`, `lms` makes the baseline a `dspy.RLM`, whose LM decides at run time when to call them. When you optimize, GEPA's reflection LM reads the descriptions and writes the calls, and their conditions, into the code. Two things steer it: the description says when a model should be used, and your metric scores whether using it paid off.

Each entry of `program_trace` tells which LM ran the call. For a named LM, `predictor.lm` is the LM and `predictor.signature.__name__` is its name, which tells apart two entries on the same model. For a call on the default LM, `dspy.settings.lm`, `predictor.lm` is `None`. A metric can price each model differently:

```python
PRICE = {"openai/gpt-5-mini": 0.01, "openai/gpt-5": 0.10}

def metric(gold, pred, trace=None, pred_name=None, pred_trace=None, program_trace=None):
    correct = pred.total_cents == gold.total_cents
    models = [(predictor.lm or dspy.settings.lm).model for predictor, _, _ in program_trace or []]
    score = max(0.0, float(correct) - sum(PRICE[model] for model in models))
    return dspy.Prediction(score=score, feedback=f"{'Correct' if correct else 'Wrong'}. LM calls: {models}.")
```

## Your Own Libraries

The generated code can import your own code, such as your project's modules or your company's SDK. Pass it as `libraries`:

```python
import shopkit                      # a package of your project
from shopkit.cart import Cart

class Checkout(dspy.Signature):
    """Total an order."""
    order: str = dspy.InputField()
    cart: Cart = dspy.InputField()
    total_cents: int = dspy.OutputField()

checkout = dspy.Flex(Checkout, libraries=[shopkit])
```

Each entry can be:

- a module, such as `shopkit`
- a class or function, such as `Cart`, to show the optimizer only part of a large package
- a name, such as `"shopkit.pricing"` or `"shopkit.cart:Cart"`, for a library that only the interpreter has
- the path of a `.whl` file, for a compiled package that Pyodide doesn't have

How they are used:

- **The interpreter** can import your modules and everything they import. The sandbox gets code only, not data files. See [`dspy.Libraries`](../tools/Libraries.md).
- **The optimizer** reads an API reference of each library: its public functions and classes, with signatures and docstrings. Put advice on using a library in its module docstring.
- **Values** keep their class on the way in. If you pass a `Cart`, the code can call `cart.add(...)`. Results come back as the types your signature declares.

### When a library changes

Code written for one version of a library may break with another. So `dspy.GEPA` records what the code was validated against: the Python version, the package versions, and a hash of each of your own files and wheels.

```python
optimized = dspy.GEPA(...).compile(checkout, trainset=trainset, valset=valset)
optimized.environment
# {"python": "3.13",
#  "requires": ["regex==2024.11.6"],
#  "sources": {"shopkit": {"shopkit/cart.py": "ece11f4c56706929", "shopkit/vat.py": "cd0a1b3c5df5ba96", ...}}}
```

The record is saved with the program. If something changed, the first call warns once:

```text
dspy.Flex Checkout: its code was validated against another environment (shopkit/vat.py changed). Run your
evaluation again, then call pin(), or optimize it again.
```

- `check_environment()` returns the changes as a list. In CI, assert that it is empty.
- `pin()` accepts the current versions. Call it if your evaluation still passes.
- If your evaluation fails, optimize again. GEPA starts from the current code.

## Saving and Loading

A `Flex` serializes its `module_src`, so saving and loading a program restores the optimized code:

```python
optimized.save("solver.json")

restored = dspy.Flex("invoice: str -> total_cents: int")
restored.load("solver.json")  # rebinds the saved module_src
```

The interpreter is a **runtime dependency and is not serialized**. Reconstructing with `dspy.Flex(signature)` restores the configured sandbox automatically; if you optimized with an `interpreter_factory` passed to the constructor, pass the same one when you reconstruct the module before calling `load`. Tools aren't serialized either, only their names: pass them again, or `load` raises an error naming the missing ones.

The `lms` are saved with the code and restored, as a predictor's LM is: the model and its settings, but never an API key passed to it, so set the provider's key in the environment. To use another model, or one with its own key or endpoint, pass it under the same name, and it replaces the saved one:

```python
restored = dspy.Flex("invoice: str -> total_cents: int", lms={"expert": dspy.LM("openai/gpt-5", api_key=...)})
restored.load("solver.json")
```

`load` ignores a saved endpoint (`api_base`) with a warning and refuses a custom LM class, unless you trust the file and pass `allow_unsafe_lm_state=True`.

!!! warning "Credentials in saved files"
    Only `api_key` is left out of the saved state. Other credentials set on an LM, such as `aws_secret_access_key` or an `extra_headers` token, are written to the file, and `save(path, save_program=True)` pickles the API key too. Keep credentials in the environment if you share saved programs.

The saved file also lists your `libraries` by name. Pass the same ones when you rebuild the `Flex`, or `load` raises an error. If the program has a [record of their versions](#when-a-library-changes), it is saved too.

## Constructor Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `signature` | `str \| Signature` | required | Declares the module's inputs and outputs (e.g. `"invoice -> total_cents: int"`). |
| `tools` | `list[Callable \| dspy.Tool]` | `None` | Tools the generated code may call. With tools, the baseline is a `dspy.RLM`; without, a `dspy.Predict`. |
| `lms` | `dict[str, BaseLM \| tuple[BaseLM, str]]` | `None` | Extra LMs the generated code may call by name, each with an optional description of when to use it. With `lms`, the baseline is a `dspy.RLM`. |
| `libraries` | `dspy.Libraries \| list[module \| class \| function \| str]` | `()` | What the generated code may import besides dspy and the standard library. See [Your Own Libraries](#your-own-libraries). |
| `interpreter_factory` | `Callable[[], CodeInterpreter]` | `PythonInterpreter` | Zero-arg factory returning a fresh `CodeInterpreter` for each interpreter session; defaults to `dspy.PythonInterpreter` (needs Deno), and `dspy.configure(interpreter_factory=...)` replaces that default. A bare interpreter instance is not accepted. Supported Python, libraries, and security boundaries are interpreter-dependent. |
| `max_predictor_calls` | `int \| None` | `100` | Maximum number of LM calls the generated code can make in one `forward`, a guard against runaway loops. `None` removes the limit. |

## Notes

!!! note "Interpreter Requirements"
    `Flex` defaults to `dspy.PythonInterpreter`, which requires [Deno](https://deno.land/) for its Pyodide WASM sandbox — see the [RLM page](RLM.md#deno-installation) for installation notes. `dspy.LocalInterpreter` requires no additional runtime but is not a security sandbox.

## API Reference

<!-- START_API_REF -->
::: dspy.Flex
    handler: python
    options:
        members:
            - __init__
            - __call__
            - forward
            - module_src
            - signature
            - libraries
            - environment
            - pin
            - check_environment
            - deepcopy
            - dump_state
            - get_lm
            - inspect_history
            - load
            - load_state
            - named_parameters
            - named_predictors
            - named_sub_modules
            - parameters
            - predictors
            - reset
            - reset_copy
            - save
            - set_lm
        show_source: true
        show_root_heading: true
        heading_level: 3
        docstring_style: google
        show_root_full_path: true
        show_object_full_path: false
        separate_signature: false
        inherited_members: true
<!-- END_API_REF -->
