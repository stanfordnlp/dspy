import itertools

import dspy
from dspy.utils.dummies import DummyLM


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
