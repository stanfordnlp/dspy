import itertools
import types
import typing

import pydantic

import dspy
from dspy.utils.dummies import DummyLM


def placeholder(annotation):
    """A value of the given type, for filling output fields the benchmark can't script."""
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if annotation is bool:
        return True
    if annotation is int:
        return 1
    if annotation is float:
        return 0.5
    if origin is typing.Literal:
        return args[0]
    if origin in (list, set, tuple):
        return [placeholder(args[0])] if args else []
    if origin is dict:
        return {}
    if origin in (typing.Union, types.UnionType):
        return placeholder(next(arg for arg in args if arg is not type(None)))
    if isinstance(annotation, type) and issubclass(annotation, pydantic.BaseModel):
        return pydantic.TypeAdapter(annotation).validate_python("Paris")  # e.g. dspy.Reasoning
    return "Paris"


class PlaceholderAdapter(dspy.ChatAdapter):
    """Formats prompts for real but answers every signature with placeholder values.

    Optimizers call internal signatures whose outputs a scripted DummyLM can't anticipate. With this
    adapter they run their whole loop offline; the adapter benchmarks cover parsing separately.
    """

    def parse(self, signature, completion):
        return {name: placeholder(field.annotation) for name, field in signature.output_fields.items()}


def cycling_lm(answers: list[dict]) -> DummyLM:
    """A DummyLM that replays `answers` in a loop, so a benchmark can call the program repeatedly."""
    lm = DummyLM(answers)
    lm.answers = itertools.cycle(answers)
    return lm


def make_demos(n: int) -> list[dspy.Example]:
    return [
        dspy.Example(question=f"What is the capital of country {i}? " * 5, answer=f"City {i}. " * 20).with_inputs(
            "question"
        )
        for i in range(n)
    ]
