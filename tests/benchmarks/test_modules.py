"""Retrieval, batching, async calls, and the modules that wrap other modules."""

import asyncio
from types import SimpleNamespace

import pytest

import dspy
from dspy.clients.cache import Cache
from dspy.utils.dummies import DummyVectorizer
from tests.benchmarks.utils import PlaceholderAdapter, cycling_lm

CORPUS = [f"Passage {i} about the city number {i % 37} and its {i % 11} rivers." for i in range(500)]


def build_retriever(embedder, retriever_cls=dspy.retrievers.Embeddings):
    retriever = retriever_cls(corpus=CORPUS, embedder=embedder, k=5)
    # Each retriever starts an Unbatchify thread that polls on a timer. Valgrind counts every
    # thread, so stop it; searches then call the batch function directly (see conftest.py).
    retriever.search_fn.close()
    retriever.search_fn = lambda query: retriever._batch_forward([query])[0]
    return retriever


def test_build_embeddings_index_500(benchmark):
    # dspy.Embedder batches the corpus through the embedding function, as it would a hosted model.
    embedder = dspy.Embedder(DummyVectorizer(256), batch_size=100, caching=False)
    assert len(benchmark(build_retriever, embedder).corpus) == 500


class FakeEmbeddingClient:
    """Stands in for the OpenAI SDK client, returning JSON-style float lists like a hosted model."""

    def __init__(self):
        self.embeddings = self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def create(self, model, input, **kwargs):
        vectors = DummyVectorizer(256)(input)
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=v.tolist()) for i, v in enumerate(vectors)])


def test_embedder_cache_hit_500(benchmark, monkeypatch):
    # Re-embedding a corpus with a hosted model is served from the cache.
    monkeypatch.setattr(dspy, "cache", Cache(enable_disk_cache=False, enable_memory_cache=True, disk_cache_dir=""))
    monkeypatch.setattr(dspy.clients.embedding, "_embedding_client", lambda *args, **kwargs: FakeEmbeddingClient())
    embedder = dspy.Embedder("openai/text-embedding-3-small", api_key="fake-key", batch_size=100)
    embedder(CORPUS)  # primes the cache
    assert benchmark(embedder, CORPUS).shape == (500, 256)


@pytest.mark.parametrize("retriever_cls", [dspy.Embeddings, dspy.EmbeddingsWithScores], ids=lambda cls: cls.__name__)
def test_embeddings_search_500(benchmark, retriever_cls):
    retriever = build_retriever(DummyVectorizer(256), retriever_cls)
    assert len(benchmark(retriever, "rivers of city number 7").passages) == 5


def test_batch_50_examples(benchmark):
    program = dspy.Predict("question -> answer")
    examples = [dspy.Example(question=f"Question {i}?").with_inputs("question") for i in range(50)]
    lm = cycling_lm([{"answer": "Paris"}])

    def run():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            return program.batch(examples, num_threads=1, disable_progress_bar=True)

    assert len(benchmark(run)) == 50


def test_acall_10_concurrent(benchmark):
    program = dspy.Predict("question -> answer")
    lm = cycling_lm([{"answer": "Paris"}])

    async def gather():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            return await asyncio.gather(*(program.acall(question=f"Question {i}?") for i in range(10)))

    assert len(benchmark(lambda: asyncio.run(gather()))) == 10


class AsyncAnswer(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict("question -> answer")

    async def aforward(self, question):
        return await self.predict.acall(question=question)


def test_syncify_call(benchmark):
    # syncify runs the module's aforward on an event loop for each synchronous call.
    program = dspy.syncify(AsyncAnswer())
    lm = cycling_lm([{"answer": "Paris"}])

    def call():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            return program(question="What is the capital of France?")

    assert benchmark(call).answer == "Paris"


def test_best_of_3(benchmark):
    # The reward never reaches the threshold, so BestOfN runs all three attempts.
    program = dspy.BestOfN(dspy.Predict("question -> answer"), N=3, reward_fn=lambda args, pred: 0.5, threshold=1.0)
    lm = cycling_lm([{"answer": "Paris"}])

    def call():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            return program(question="What is the capital of France?")

    assert benchmark(call).answer == "Paris"


def test_multi_chain_comparison_3(benchmark):
    program = dspy.MultiChainComparison("question -> answer", M=3)
    completions = [dspy.Prediction(reasoning=f"Attempt {i}.", answer="Paris") for i in range(3)]
    lm = cycling_lm([{"rationale": "All agree.", "answer": "Paris"}])

    def call():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            return program(completions=completions, question="What is the capital of France?")

    assert benchmark(call).answer == "Paris"


def test_ensemble_of_5_with_majority(benchmark):
    programs = [dspy.Predict("question -> answer") for _ in range(5)]
    ensemble = dspy.Ensemble(reduce_fn=dspy.majority).compile(programs)
    lm = cycling_lm([{"answer": "Paris"}])

    def call():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            return ensemble(question="What is the capital of France?")

    assert benchmark(call).answer == "Paris"


def test_refine_3(benchmark):
    # Refine also asks the LM for feedback between attempts, so every signature gets placeholder answers.
    program = dspy.Refine(dspy.Predict("question -> answer"), N=3, reward_fn=lambda args, pred: 0.5, threshold=1.0)
    lm = cycling_lm([{"answer": "Paris"}])

    def call():
        with dspy.context(lm=lm, adapter=PlaceholderAdapter()):
            return program(question="What is the capital of France?")

    assert benchmark(call).answer == "Paris"
