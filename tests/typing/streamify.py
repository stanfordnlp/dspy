"""Static contracts for DSPy's streaming wrappers. Checked by ty, not executed."""

from collections.abc import AsyncGenerator, Generator

from typing_extensions import assert_type

from dspy import Module, Prediction, streamify
from dspy.streaming import apply_sync_streaming, streaming_response


async def check_stream_modes(program: Module, enabled: bool) -> None:
    default = streamify(program)(question="hello")
    assert_type(default, AsyncGenerator[object, None])
    assert_type(streaming_response(default), AsyncGenerator[str, None])
    async for chunk in default:
        assert_type(chunk, object)

    sync = streamify(program, async_streaming=False)(question="hello")
    assert_type(sync, Generator[object, None, None])
    for item in sync:
        assert_type(item, object)

    assert_type(streamify(program, async_streaming=True)(), AsyncGenerator[object, None])
    assert_type(
        streamify(program, None, None, True, True, False)(),
        Generator[object, None, None],
    )
    assert_type(
        streamify(program, async_streaming=enabled)(),
        AsyncGenerator[object, None] | Generator[object, None, None],
    )


def check_stream_helpers(source: AsyncGenerator[Prediction, int]) -> None:
    # The bridge iterates without sending values back into the source.
    assert_type(apply_sync_streaming(source), Generator[Prediction, None, None])
    assert_type(streaming_response(source), AsyncGenerator[str, None])


async def check_invalid_calls(program: Module) -> None:
    # Unused ignores fail the check if a mode loses its type safety.
    streamify(program, async_streaming="false")  # ty: ignore[no-matching-overload]
    for _ in streamify(program)():  # ty: ignore[not-iterable]
        pass
    async for _ in streamify(program, async_streaming=False)():  # ty: ignore[not-iterable]
        pass
