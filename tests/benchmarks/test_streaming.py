"""Streaming a field through StreamListener and serializing chunks for a server response."""

import asyncio

import pytest

import dspy
from dspy.streaming import StreamResponse, streaming_response
from tests.test_utils.engines import patch_streaming

Chunk = dict


@pytest.mark.parametrize("n_chunks", [1000, 5000])
def test_stream_listener(benchmark, n_chunks):
    predict = dspy.Predict("question -> answer")

    async def fake_stream(*args, **kwargs):
        yield Chunk(model="gpt-4o-mini", choices=[Chunk(delta=Chunk(content="[[ ## answer ## ]]\n"))])
        for i in range(n_chunks):
            yield Chunk(model="gpt-4o-mini", choices=[Chunk(delta=Chunk(content=f"word{i} "))])
        yield Chunk(model="gpt-4o-mini", choices=[Chunk(delta=Chunk(content="\n\n[[ ## completed ## ]]"))])

    async def consume():
        # A StreamListener keeps its end-of-stream state, so each run needs a new one.
        listener = dspy.streaming.StreamListener(signature_field_name="answer")
        program = dspy.streamify(predict, stream_listeners=[listener])
        chunks = 0
        async for value in program(question="Tell me a long story."):
            chunks += isinstance(value, StreamResponse)
        return chunks

    def run():
        with dspy.context(lm=dspy.LM("openai/gpt-4o-mini", api_key="sk-test", cache=False), adapter=dspy.ChatAdapter()):
            return asyncio.run(consume())

    with patch_streaming(side_effect=fake_stream):
        assert benchmark(run) >= n_chunks // 2


def test_streaming_response(benchmark):
    predictions = [dspy.Prediction(answer=f"Answer {i}. " * 10, reasoning="Because. " * 30) for i in range(200)]

    async def stream():
        for prediction in predictions:
            yield prediction

    async def consume():
        return [chunk async for chunk in streaming_response(stream())]

    assert len(benchmark(lambda: asyncio.run(consume()))) == 201
