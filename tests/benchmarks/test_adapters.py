"""Formatting prompts and parsing LM responses."""

import base64

import pydantic
import pytest

import dspy
from dspy.adapters.baml_adapter import BAMLAdapter
from tests.benchmarks.utils import make_demos


class QA(dspy.Signature):
    """Answer the question."""

    question: str = dspy.InputField()
    history: dspy.History = dspy.InputField()
    answer: str = dspy.OutputField()


ADAPTERS = [dspy.ChatAdapter, dspy.JSONAdapter, dspy.XMLAdapter]


def history(turns):
    return dspy.History(messages=[{"question": f"Question {i}?", "answer": f"Answer {i}."} for i in range(turns)])


@pytest.mark.parametrize(("n_demos", "turns"), [(0, 0), (16, 0), (0, 50)], ids=["plain", "16-demos", "50-turn-history"])
@pytest.mark.parametrize("adapter_cls", ADAPTERS, ids=lambda cls: cls.__name__)
def test_format(benchmark, adapter_cls, n_demos, turns):
    adapter = adapter_cls()
    demos = make_demos(n_demos)
    inputs = {"question": "What is the capital of France?", "history": history(turns)}
    prompt = benchmark(adapter.format, QA, demos, inputs)
    assert len(prompt.messages) >= 1 + 2 * (n_demos + turns)


def data_uri(media_type, size, seed):
    return f"data:{media_type};base64,{base64.b64encode(bytes([seed]) * size).decode()}"


MEDIA = {
    "image": (list[dspy.Image], lambda i: dspy.Image(data_uri("image/png", 50_000, i))),
    "audio": (list[dspy.Audio], lambda i: dspy.Audio(data=base64.b64encode(bytes([i]) * 50_000).decode(), audio_format="wav")),
    "file": (list[dspy.File], lambda i: dspy.File(file_data=data_uri("application/pdf", 50_000, i), filename=f"{i}.pdf")),
}


@pytest.mark.parametrize("media", MEDIA)
@pytest.mark.parametrize("adapter_cls", [dspy.ChatAdapter, dspy.JSONAdapter], ids=lambda cls: cls.__name__)
def test_format_four_50kb_media(benchmark, adapter_cls, media):
    # Each item becomes its own multimodal content part carrying the full payload.
    annotation, make = MEDIA[media]
    signature = dspy.Signature({"items": (annotation, dspy.InputField()), "summary": (str, dspy.OutputField())})
    prompt = benchmark(adapter_cls().format, signature, [], {"items": [make(i) for i in range(4)]})
    parts = [part for message in prompt.messages for part in message.parts]
    assert sum(type(part).__name__ != "TextPart" for part in parts) == 4


class Hotel(pydantic.BaseModel):
    name: str
    stars: int = pydantic.Field(description="1 to 5")
    amenities: list[str]


class Itinerary(pydantic.BaseModel):
    city: str
    days: list[dict[str, str]]
    hotel: Hotel | None = None


class PlanTrip(dspy.Signature):
    """Plan a trip."""

    request: str = dspy.InputField()
    itinerary: Itinerary = dspy.OutputField()


@pytest.mark.parametrize("adapter_cls", [dspy.JSONAdapter, BAMLAdapter], ids=lambda cls: cls.__name__)
def test_format_nested_output_schema(benchmark, adapter_cls):
    prompt = benchmark(adapter_cls().format, PlanTrip, [], {"request": "Three days in Paris."})
    assert "amenities" in str(prompt.system)


def lookup(city: str) -> str:
    """Look up facts about a city."""
    return f"{city} is a city."


@pytest.mark.parametrize("native", [True, False], ids=["native-tools", "text-tools"])
def test_format_20_step_react_trajectory(benchmark, native):
    # Each ReAct turn re-renders every earlier step; signature-only work must not repeat per step.
    program = dspy.ReAct("question -> answer", tools=[lookup], max_iters=21)

    def step(thought, name, args):
        return {"next_thought": thought, "tool_calls": dspy.ToolCalls.from_dict_list([{"name": name, "args": args}])}

    lm = dspy.utils.DummyLM(
        [step(f"Step {i}.", "lookup", {"city": f"City {i}"}) for i in range(20)]
        + [step("Done.", "submit", {"answer": "Paris"})]
    )
    with dspy.context(lm=lm, adapter=dspy.XMLAdapter()):
        trajectory = program(question="What is the capital of France?").history
    adapter = dspy.XMLAdapter(use_native_function_calling=native)
    inputs = {
        "question": "What is the capital of France?",
        "history": trajectory,
        "tools": list(program.tools.values()),
        "turn_budget": "Turn 21 of 21.",
    }
    prompt = benchmark(adapter.format, program.react.signature, [], inputs)
    assert len(prompt.messages) > 40


COMPLETIONS = {
    dspy.ChatAdapter: "[[ ## answer ## ]]\nParis is the capital of France.\n\n[[ ## completed ## ]]",
    dspy.JSONAdapter: '{"answer": "Paris is the capital of France."}',
    dspy.XMLAdapter: "<answer>Paris is the capital of France.</answer>",
}


@pytest.mark.parametrize("adapter_cls", ADAPTERS, ids=lambda cls: cls.__name__)
def test_parse(benchmark, adapter_cls):
    adapter = adapter_cls()
    parsed = benchmark(adapter.parse, QA, COMPLETIONS[adapter_cls])
    assert parsed["answer"] == "Paris is the capital of France."
