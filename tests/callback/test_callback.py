import asyncio
import contextvars
import threading
import time

import cloudpickle
import numpy as np
import pytest

import dspy
from dspy.utils.callback import (
    ACTIVE_CALL_ID,
    BaseCallback,
    register_callback,
    unregister_callback,
    with_callbacks,
)
from dspy.utils.callback_context import _bind_active_call_id
from dspy.utils.dummies import DummyLM


@pytest.fixture(autouse=True)
def reset_settings():
    # Make sure the settings are reset after each test
    original_settings = dspy.settings.copy()

    yield

    dspy.configure(**original_settings)


class MyCallback(BaseCallback):
    """A simple callback that records the calls."""

    def __init__(self):
        self.calls = []

    def on_module_start(self, call_id, instance, inputs):
        self.calls.append({"handler": "on_module_start", "instance": instance, "inputs": inputs})

    def on_module_end(self, call_id, outputs, exception):
        self.calls.append({"handler": "on_module_end", "outputs": outputs, "exception": exception})

    def on_lm_start(self, call_id, instance, inputs):
        self.calls.append({"handler": "on_lm_start", "instance": instance, "inputs": inputs})

    def on_lm_end(self, call_id, outputs, exception):
        self.calls.append({"handler": "on_lm_end", "outputs": outputs, "exception": exception})

    def on_adapter_format_start(self, call_id, instance, inputs):
        self.calls.append({"handler": "on_adapter_format_start", "instance": instance, "inputs": inputs})

    def on_adapter_format_end(self, call_id, outputs, exception):
        self.calls.append({"handler": "on_adapter_format_end", "outputs": outputs, "exception": exception})

    def on_adapter_parse_start(self, call_id, instance, inputs):
        self.calls.append({"handler": "on_adapter_parse_start", "instance": instance, "inputs": inputs})

    def on_adapter_parse_end(self, call_id, outputs, exception):
        self.calls.append({"handler": "on_adapter_parse_end", "outputs": outputs, "exception": exception})

    def on_tool_start(self, call_id, instance, inputs):
        self.calls.append({"handler": "on_tool_start", "instance": instance, "inputs": inputs})

    def on_tool_end(self, call_id, outputs, exception):
        self.calls.append({"handler": "on_tool_end", "outputs": outputs, "exception": exception})

    def on_embedding_start(self, call_id, instance, inputs):
        self.calls.append({"handler": "on_embedding_start", "instance": instance, "inputs": inputs})

    def on_embedding_end(self, call_id, outputs, exception):
        self.calls.append({"handler": "on_embedding_end", "outputs": outputs, "exception": exception})


def test_bind_active_call_id_restores_context_after_exception():
    observed_call_ids = []

    def fail():
        observed_call_ids.append(ACTIVE_CALL_ID.get())
        raise ValueError("boom")

    token = ACTIVE_CALL_ID.set("parent-call")
    try:
        bound = _bind_active_call_id(fail)
    finally:
        ACTIVE_CALL_ID.reset(token)

    with pytest.raises(ValueError, match="boom"):
        bound()

    assert observed_call_ids == ["parent-call"]
    assert ACTIVE_CALL_ID.get() is None


@pytest.mark.asyncio
async def test_with_callbacks_wrappers_round_trip_through_cloudpickle():
    async def async_fn(self):
        return "async"

    sync_fn = cloudpickle.loads(cloudpickle.dumps(with_callbacks(lambda self: "sync")))
    async_fn = cloudpickle.loads(cloudpickle.dumps(with_callbacks(async_fn)))

    # Loaded wrappers must read the live registry, not a snapshot taken when they were pickled.
    callback = MyCallback()
    register_callback(callback)
    try:
        assert sync_fn(object()) == "sync"
        assert await async_fn(object()) == "async"
    finally:
        unregister_callback(callback)
    assert [call["handler"] for call in callback.calls] == ["on_module_start", "on_module_end"] * 2


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        ([1, "2", 3.0], {}),
        ([1, "2"], {"z": 3.0}),
        ([1], {"y": "2", "z": 3.0}),
        ([], {"x": 1, "y": "2", "z": 3.0}),
    ],
)
def test_callback_injection(args, kwargs):
    class Target(dspy.Module):
        @with_callbacks
        def forward(self, x: int, y: str, z: float) -> int:
            time.sleep(0.1)
            return x + int(y) + int(z)

    callback = MyCallback()
    dspy.configure(callbacks=[callback])

    target = Target()
    result = target.forward(*args, **kwargs)

    assert result == 6

    assert len(callback.calls) == 2
    assert callback.calls[0]["handler"] == "on_module_start"
    assert callback.calls[0]["inputs"] == {"x": 1, "y": "2", "z": 3.0}
    assert callback.calls[1]["handler"] == "on_module_end"
    assert callback.calls[1]["outputs"] == 6


def test_callback_injection_local():
    class Target(dspy.Module):
        @with_callbacks
        def forward(self, x: int, y: str, z: float) -> int:
            time.sleep(0.1)
            return x + int(y) + int(z)

    callback = MyCallback()

    target_1 = Target(callbacks=[callback])
    result = target_1.forward(1, "2", 3.0)

    assert result == 6

    assert len(callback.calls) == 2
    assert callback.calls[0]["handler"] == "on_module_start"
    assert callback.calls[0]["inputs"] == {"x": 1, "y": "2", "z": 3.0}
    assert callback.calls[1]["handler"] == "on_module_end"
    assert callback.calls[1]["outputs"] == 6

    callback.calls = []

    target_2 = Target()
    result = target_2.forward(1, "2", 3.0)

    # Other instance should not trigger the callback
    assert not callback.calls


def test_callback_error_handling():
    expected_error = ValueError("Error")

    class Target(dspy.Module):
        @with_callbacks
        def forward(self, x: int, y: str, z: float) -> int:
            time.sleep(0.1)
            raise expected_error

    callback = MyCallback()
    dspy.configure(callbacks=[callback])

    target = Target()

    with pytest.raises(ValueError, match="Error") as exc_info:
        target.forward(1, "2", 3.0)

    assert len(callback.calls) == 2
    assert callback.calls[0]["handler"] == "on_module_start"
    assert callback.calls[1]["handler"] == "on_module_end"
    assert callback.calls[1]["exception"] is exc_info.value is expected_error


@pytest.mark.parametrize("expected_error", [KeyboardInterrupt(), SystemExit()])
def test_callback_reports_and_propagates_base_exception(expected_error):
    class Target(dspy.Module):
        @with_callbacks
        def forward(self):
            raise expected_error

    callback = MyCallback()
    target = Target(callbacks=[callback])

    with pytest.raises(BaseException) as exc_info:
        target.forward()

    assert callback.calls[1]["handler"] == "on_module_end"
    assert callback.calls[1]["outputs"] is None
    assert callback.calls[1]["exception"] is exc_info.value is expected_error
    assert ACTIVE_CALL_ID.get() is None


@pytest.mark.asyncio
async def test_callback_reports_and_propagates_async_cancellation():
    started = asyncio.Event()

    class Target(dspy.Module):
        @with_callbacks
        async def run(self):
            started.set()
            await asyncio.Event().wait()

    callback = MyCallback()
    target = Target(callbacks=[callback])
    task = asyncio.create_task(target.run())
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert callback.calls[1]["handler"] == "on_module_end"
    assert callback.calls[1]["outputs"] is None
    assert isinstance(callback.calls[1]["exception"], asyncio.CancelledError)
    assert ACTIVE_CALL_ID.get() is None


def test_multiple_callbacks():
    class Target(dspy.Module):
        @with_callbacks
        def forward(self, x: int, y: str, z: float) -> int:
            time.sleep(0.1)
            return x + int(y) + int(z)

    callback_1 = MyCallback()
    callback_2 = MyCallback()
    dspy.configure(callbacks=[callback_1, callback_2])

    target = Target()
    result = target.forward(1, "2", 3.0)

    assert result == 6

    assert len(callback_1.calls) == 2
    assert len(callback_2.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_custom_adapter_mixin_keeps_local_and_global_callbacks(asynchronous):
    class FormatMixin:
        def format(self, signature, demos, inputs):
            return dspy.adapters.Prompt(messages=(dspy.lm15.Message.user(inputs["question"]),))

        def parse(self, signature, completion):
            return {"answer": int(completion)}

    class CustomAdapter(FormatMixin, dspy.ChatAdapter):
        pass

    class Engine:
        def complete(self, request):
            return dspy.lm15.Response(
                id="response", model=request.model,
                message=dspy.lm15.Message.assistant("42"), usage=dspy.lm15.Usage(),
                finish_reason="stop",
            )

    class AsyncEngine:
        async def complete(self, request):
            return Engine().complete(request)

    local, global_ = MyCallback(), MyCallback()
    with dspy.context(
        lm=dspy.LM("test/mixin", engine=Engine(), async_engine=AsyncEngine(), cache=False),
        adapter=CustomAdapter(callbacks=[local]), callbacks=[global_],
    ):
        predict = dspy.Predict("question -> answer: int")
        result = await predict.acall(question="6 * 7?") if asynchronous else predict(question="6 * 7?")

    assert result.answer == 42
    for callback in (local, global_):
        assert [call["handler"] for call in callback.calls if call["handler"].startswith("on_adapter_")] == [
            "on_adapter_format_start", "on_adapter_format_end", "on_adapter_parse_start", "on_adapter_parse_end",
        ]


@pytest.mark.parametrize("adapter", [None, dspy.ChatAdapter(), dspy.JSONAdapter()])
def test_callback_complex_module(adapter):
    callback = MyCallback()
    dspy.configure(
        lm=DummyLM({"How are you?": {"answer": "test output", "plan": "No more responses"}}),
        callbacks=[callback],
        adapter=adapter,
    )

    cot = dspy.ChainOfThought("question -> answer", n=3)
    result = cot(question="How are you?")
    assert result["answer"] == "test output"
    assert result["reasoning"] == "No more responses"

    assert len(callback.calls) == 18
    assert [call["handler"] for call in callback.calls] == [
        "on_module_start",
        "on_module_start",
        "on_adapter_format_start",
        "on_adapter_format_end",
        # Each candidate is a separate LM call (n=3).
        "on_lm_start",
        "on_lm_end",
        "on_lm_start",
        "on_lm_end",
        "on_lm_start",
        "on_lm_end",
        # Parsing will run per output (n=3)
        "on_adapter_parse_start",
        "on_adapter_parse_end",
        "on_adapter_parse_start",
        "on_adapter_parse_end",
        "on_adapter_parse_start",
        "on_adapter_parse_end",
        "on_module_end",
        "on_module_end",
    ]

@pytest.mark.asyncio
@pytest.mark.parametrize("adapter", [None, dspy.ChatAdapter(), dspy.JSONAdapter()])
async def test_callback_async_module(adapter):
    callback = MyCallback()
    with dspy.context(
        lm=DummyLM({"How are you?": {"answer": "test output", "plan": "No more responses"}}),
        callbacks=[callback],
        adapter=adapter,
    ):
        cot = dspy.ChainOfThought("question -> answer", n=3)
        result = await cot.acall(question="How are you?")
    assert result["answer"] == "test output"
    assert result["reasoning"] == "No more responses"

    assert len(callback.calls) == 18
    assert [call["handler"] for call in callback.calls] == [
        "on_module_start",
        "on_module_start",
        "on_adapter_format_start",
        "on_adapter_format_end",
        # Each candidate is a separate LM call (n=3).
        "on_lm_start",
        "on_lm_end",
        "on_lm_start",
        "on_lm_end",
        "on_lm_start",
        "on_lm_end",
        # Parsing will run per output (n=3)
        "on_adapter_parse_start",
        "on_adapter_parse_end",
        "on_adapter_parse_start",
        "on_adapter_parse_end",
        "on_adapter_parse_start",
        "on_adapter_parse_end",
        "on_module_end",
        "on_module_end",
    ]


def test_tool_calls():
    callback = MyCallback()
    dspy.configure(callbacks=[callback])

    def tool_1(query: str) -> str:
        """A dummy tool function."""
        return "result 1"

    def tool_2(query: str) -> str:
        """Another dummy tool function."""
        return "result 2"

    class MyModule(dspy.Module):
        def __init__(self):
            self.tools = [dspy.Tool(tool_1), dspy.Tool(tool_2)]

        def forward(self, query: str) -> str:
            query = self.tools[0](query=query)
            return self.tools[1](query=query)

    module = MyModule()
    result = module("query")

    assert result == "result 2"
    assert len(callback.calls) == 6
    assert [call["handler"] for call in callback.calls] == [
        "on_module_start",
        "on_tool_start",
        "on_tool_end",
        "on_tool_start",
        "on_tool_end",
        "on_module_end",
    ]


def test_active_id():
    # Test the call ID is generated and handled properly
    class CustomCallback(BaseCallback):
        def __init__(self):
            self.parent_call_ids = []
            self.call_ids = []

        def on_module_start(self, call_id, instance, inputs):
            parent_call_id = ACTIVE_CALL_ID.get()
            self.parent_call_ids.append(parent_call_id)
            self.call_ids.append(call_id)

    class Parent(dspy.Module):
        def __init__(self):
            self.child_1 = Child()
            self.child_2 = Child()

        def forward(self):
            self.child_1()
            self.child_2()

    class Child(dspy.Module):
        def forward(self):
            pass

    callback = CustomCallback()
    dspy.configure(callbacks=[callback])

    parent = Parent()
    parent()

    assert len(callback.call_ids) == 3
    # All three calls should have different call ids
    assert len(set(callback.call_ids)) == 3
    parent_call_id = callback.call_ids[0]
    assert callback.parent_call_ids == [None, parent_call_id, parent_call_id]


def test_registered_callback_survives_configure_and_context():
    callback = MyCallback()
    context_callback = MyCallback()

    class MyModule(dspy.Module):
        def forward(self, x):
            return x

    # Register from another thread: the registry is process-wide, unlike thread-local settings.
    thread = threading.Thread(target=lambda: register_callback(callback))
    thread.start()
    thread.join()
    register_callback(callback)
    try:
        dspy.configure(callbacks=[])
        with dspy.context(callbacks=[context_callback]):
            MyModule()(x=1)
    finally:
        unregister_callback(callback)

    # Registering twice still runs the callback once per call.
    assert [call["handler"] for call in callback.calls] == ["on_module_start", "on_module_end"]
    assert [call["handler"] for call in context_callback.calls] == ["on_module_start", "on_module_end"]

    MyModule()(x=2)
    assert len(callback.calls) == 2


def test_end_callbacks_unwind_contextvars_in_reverse_order():
    span = contextvars.ContextVar("span", default=None)
    events = []

    class SpanCallback(BaseCallback):
        def __init__(self, name):
            self.name = name
            self.tokens = {}

        def on_module_start(self, call_id, instance, inputs):
            events.append(f"start {self.name}")
            self.tokens[call_id] = span.set(self.name)

        def on_module_end(self, call_id, outputs, exception):
            events.append(f"end {self.name} (span={span.get()})")
            span.reset(self.tokens.pop(call_id))

    class MyModule(dspy.Module):
        def forward(self):
            return span.get()

    registered, global_, local = SpanCallback("registered"), SpanCallback("global"), SpanCallback("local")
    dspy.configure(callbacks=[global_])
    module = MyModule(callbacks=[local])

    register_callback(registered)
    try:
        assert module() == "local"
    finally:
        unregister_callback(registered)

    assert events == [
        "start registered",
        "start global",
        "start local",
        "end local (span=local)",
        "end global (span=global)",
        "end registered (span=registered)",
    ]
    assert span.get() is None


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_embedder_callbacks(asynchronous):
    def embed(texts):
        return [[float(len(text)), 1.0] for text in texts]

    local_callback = MyCallback()
    global_callback = MyCallback()
    embedder = dspy.Embedder(embed, caching=False, callbacks=[local_callback])

    with dspy.context(callbacks=[global_callback]):
        if asynchronous:
            result = await embedder.acall(["hi", "hello"], batch_size=1)
        else:
            result = embedder(["hi", "hello"], batch_size=1)

    for callback in (global_callback, local_callback):
        assert [call["handler"] for call in callback.calls] == ["on_embedding_start", "on_embedding_end"]
        assert callback.calls[0]["instance"] is embedder
        assert callback.calls[0]["inputs"] == {
            "inputs": ["hi", "hello"],
            "batch_size": 1,
            "caching": None,
            "kwargs": {},
        }
        assert callback.calls[1]["outputs"] is result
        assert callback.calls[1]["exception"] is None
    assert result.tolist() == [[2.0, 1.0], [5.0, 1.0]]


def test_retriever_callbacks(monkeypatch):
    def embed(texts):
        return np.array([[1.0, 0.0] if "cat" in text else [0.0, 1.0] for text in texts])

    local_callback = MyCallback()
    global_callback = MyCallback()
    dspy.configure(callbacks=[global_callback])

    retriever = dspy.retrievers.Embeddings(corpus=["cat", "dog"], embedder=embed, k=1, callbacks=[local_callback])
    retrieved = retriever("cat")

    monkeypatch.setattr("dspy.dsp.colbertv2.colbertv2_get_request", lambda url, query, k: [{"long_text": "doc"}])
    colbert = dspy.ColBERTv2(url="http://test")
    passages = colbert("query", k=1, simplify=True)

    assert retrieved.passages == ["cat"]
    assert passages == ["doc"]
    assert [call["handler"] for call in local_callback.calls] == ["on_module_start", "on_module_end"]
    assert local_callback.calls[0]["inputs"] == {"query": "cat"}
    assert [(call["handler"], call.get("instance")) for call in global_callback.calls] == [
        ("on_module_start", retriever),
        ("on_module_end", None),
        ("on_module_start", colbert),
        ("on_module_end", None),
    ]
    assert global_callback.calls[2]["inputs"] == {"query": "query", "k": 1, "simplify": True}
    assert global_callback.calls[3]["outputs"] == ["doc"]


def test_retriever_embeddings_preserves_caller_context():
    class RecordingCallback(BaseCallback):
        def __init__(self):
            self.events = []

        def on_module_start(self, call_id, instance, inputs):
            self.events.append(("module_start", call_id, ACTIVE_CALL_ID.get()))

        def on_embedding_start(self, call_id, instance, inputs):
            self.events.append(("embedding_start", call_id, ACTIVE_CALL_ID.get(), inputs["inputs"]))

    def embed(texts):
        return np.array([[1.0, 0.0] if "cat" in text else [0.0, 1.0] for text in texts])

    retriever = dspy.retrievers.Embeddings(
        corpus=["cat", "dog"],
        embedder=dspy.Embedder(embed, caching=False),
        k=1,
    )

    context_cb = RecordingCallback()
    with dspy.context(callbacks=[context_cb]):
        retriever("cat")

    assert [event[0] for event in context_cb.events] == ["module_start", "embedding_start"]
    module_call_id = context_cb.events[0][1]
    assert context_cb.events[1][2] == module_call_id
    assert context_cb.events[1][3] == ["cat"]

    global_cb = RecordingCallback()
    register_callback(global_cb)
    try:
        retriever("cat")
    finally:
        unregister_callback(global_cb)

    assert [event[0] for event in global_cb.events] == ["module_start", "embedding_start"]
    assert global_cb.events[1][2] == global_cb.events[0][1]
    assert global_cb.events[1][3] == ["cat"]


def test_retriever_embeddings_isolates_distinct_context_callbacks():
    class RecordingCallback(BaseCallback):
        def __init__(self):
            self.queries = []

        def on_embedding_start(self, call_id, instance, inputs):
            self.queries.append(list(inputs["inputs"]))

    def embed(texts):
        return np.array([[1.0, 0.0] if "cat" in text else [0.0, 1.0] for text in texts])

    retriever = dspy.retrievers.Embeddings(
        corpus=["cat", "dog"],
        embedder=dspy.Embedder(embed, caching=False),
        k=1,
    )

    cb1 = RecordingCallback()
    cb2 = RecordingCallback()
    barrier = threading.Barrier(2)
    errors = []

    def run_query(cb, query):
        try:
            with dspy.context(callbacks=[cb]):
                barrier.wait(timeout=2)
                retriever(query)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=run_query, args=(cb1, "cat"))
    t2 = threading.Thread(target=run_query, args=(cb2, "dog"))
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert not errors
    assert cb1.queries == [["cat"]]
    assert cb2.queries == [["dog"]]
