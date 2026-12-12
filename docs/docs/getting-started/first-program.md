# Writing our first DSPy program

In this tutorial we’re building a haiku-generating program, extending it in each section to introduce new DSPy concepts and capabilities.

Let’s start by writing the simplest version of our program and run it, then walk through everything DSPy is doing behind the scenes:

```py
haiku_signature = "subject -> haiku"
haiku_generator = dspy.Predict(haiku_signature)
result = haiku_generator(subject="computer science")
print(result.haiku)
```

The first line specifies our `Signature`. Signature is a core concept in DSPy, and it’s how we define our task. Similar to function signatures in programming, a DSPy Signature describes the inputs a function accepts and the outputs it returns. 

The simplest way to define a DSPy Signature is with a string of the form `"inputs -> outputs"`. In our case, we want to provide a `subject` and get back a `haiku`.

Because we are programming with language models, the names of our variables matter. They both define the interface for our program and give the model a hint at our intent. If we change `haiku` to `limerick`, the model would note our cue and produce a limerick instead. Additionally, our program’s output would be accessible as `result.limerick`, rather than `result.haiku`.

To turn our Signature into a callable function, we use `dspy.Predict`. `Predict` is a [DSPy `Module`](../diving-deeper/modules.md). A Signature states *what* we want; a Module picks *how* to run it, supplying an inference strategy over that unchanged signature (see [Principles of AI programming](../why-dspy/principles.md)).

`Predict` is the foundational Module. Calling `dspy.Predict(haiku_signature)` does three things:

1. Parses `"subject -> haiku"` into a Signature class with input and output fields defaulting to `str`.
2. Generates a default instruction string for the `Signature`: "Given the fields `subject`, produce the fields `haiku`."
3. Instantiates a `Predict` module with that `Signature`.

`haiku_generator` is now callable. Calling `haiku_generator(subject="computer science")` runs the following steps:

1. Checks DSPy settings to confirm an `LM` is configured.
2. Uses an [`Adapter`](../diving-deeper/adapters.md) (`XMLAdapter` by default) to render the `Signature` and inputs into messages for the `LM`.
3. Builds the prompt from the `Signature` instructions, field schema, formatting instructions, and provided input ("computer science").
4. Sends the messages to the `LM`. Caching is enabled by default, so identical calls return cached responses.
5. Parses the response with `XMLAdapter` to extract the output fields.
6. Returns a `Prediction` object whose fields are attributes (`result.haiku`).
7. Records the call in `LM` history, which you can inspect with `dspy.inspect_history()`.

Running `print(result.haiku)` produces:

```
Silent code unfolds
Logic threads through hidden paths
Bugs bloom, then resolve
```

Adapters handle formatting and parsing so your signature stays free of prompt templates and output-format instructions. Call `dspy.inspect_history(n=1)` to see the formatted prompt and response.

First, DSPy generated the system instructions:

```
Your input fields are:
1. `subject` (str):
Your output fields are:
1. `haiku` (str):
Output format (replace placeholders):
<haiku>
{haiku}
</haiku>
In adhering to this structure, your objective is: 
        Given the fields `subject`, produce the fields `haiku`.
```

`XMLAdapter` uses tags to delimit fields.

Next, the adapter templated our input into a user message:

```
<subject>
computer science
</subject>

Output format (replace placeholders):
<haiku>
{haiku}
</haiku>

Use this format for text outputs. Put field tags on separate lines. Write string values literally, without XML or JSON escaping.
```

DSPy sent both to the `lm`, which produced this response:

```
<haiku>
Silent code unfolds
Logic threads through hidden paths
Bugs bloom, then resolve
</haiku>
```

In DSPy, to produce a prompt you compose a signature and the messages are written for you.

---

**Next:** [Expanding signatures →](expanding-signatures.md)
