# Writing a class-based signature

## Adding instructional nuance with class-based signatures

A class-based signature details the same structure a string signature can, but adds a few levers for adding additional nuance. Here’s our haiku writer string signature rephrased as a class-based signature:

```py
class HaikuBot(dspy.Signature):
    """
    Write a classical haiku given the provided inputs.
    """
    location: str = dspy.InputField(desc="The setting of the poem")
    mood: str = dspy.InputField()
    haiku: str = dspy.OutputField()
```

We have the same fields (`location`, `mood`, and the `haiku` output) typed as strings, but we now have the ability to add descriptions to each. Field descriptions allow us to add nuance that might not fit within a field name.

Class-based signatures also let us write a docstring, the string at the start of the class, which DSPy uses as task instructions when preparing prompts.

We pass class-based signatures to modules just like we passed string signatures:

```py
haiku_bot = dspy.Predict(HaikuBot)
result = haiku_bot(location="a quiet library", mood="mysterious")
print(result.haiku)
```

This call sends similar instructions to the LM, now including the docstring and field descriptions in the system message:

```
Your input fields are:
1. `location` (str): The setting of the poem
2. `mood` (str):
Your output fields are:
1. `haiku` (str):
Output format (replace placeholders):
<haiku>
{haiku}
</haiku>
In adhering to this structure, your objective is: 
        Write a classical haiku given the provided inputs.
```

Write the docstring as you would for a perfect model: state the task clearly without promptese (no ALL-CAPS rules, personas, or output-format warnings). Adapters handle formatting and parsing, and optimizers handle model-specific phrasing (see [Principles of AI programming](../why-dspy/principles.md)).

Optimizers rewrite the docstring, not field names or field descriptions. Choose clear names and descriptions up front.

## Tightening signature fields with richer types

Sometimes a plain `str` is too loose. When a value should come from a small fixed set, pin it down in code so neither the caller nor the LM can drift outside it.

Python's `typing` module provides these constraints. Typing `season` as `Literal["spring", "summer", "autumn", "winter"]` restricts the field to those four values at call time and when parsing the LM's response:

```py
from typing import Literal

Season = Literal[
    "spring", "summer", "autumn", "winter",
]

class HaikuBot(dspy.Signature):
    """
    Write a classical haiku given the provided inputs.
    """
    location: str = dspy.InputField()
    mood: str = dspy.InputField()
    season: Season = dspy.InputField()
    haiku: str = dspy.OutputField()

haiku_bot = dspy.Predict(HaikuBot)
result = haiku_bot(location="Bodega Bay", mood="mysterious", season="autumn")
print(result.haiku)
```

This yields:

```
Fog drifts over waves,  
Crimson leaves swirl by the pier—  
Night whispers secrets.
```

If we pass `season="fall"`, DSPy logs a warning explaining the mismatch:

```
WARNING dspy.predict.predict: Type mismatch for field 'season': expected Literal['spring', 'summer', 'autumn', 'winter'] based on given Signature, but the provided value is incompatible: fall.
```

See [Signatures in depth](../diving-deeper/signatures-in-depth.md) for Pydantic constraints, dynamic signature edits, and richer type patterns.

---

**Next:** [Changing modules →](changing-modules.md)
