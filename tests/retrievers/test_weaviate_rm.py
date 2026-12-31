import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

import dspy


class Query:
    __slots__ = ("calls", "tenant")

    def __init__(self, calls, tenant):
        self.calls = calls
        self.tenant = tenant

    def hybrid(self, *, query, limit, **kwargs):
        self.calls.append({"tenant": self.tenant, "query": query, "limit": limit, **kwargs})
        return SimpleNamespace(objects=[SimpleNamespace(properties={"content": f"passage for {query}"})])


class Collection:
    __slots__ = ("calls", "query")

    def __init__(self, calls, tenant=None):
        self.calls = calls
        self.query = Query(calls, tenant)

    def with_tenant(self, tenant):
        return Collection(self.calls, tenant)


@pytest.fixture
def retriever_factory():
    # Keep the optional SDK out of the ordinary test environment. These strict
    # stand-ins expose the v4 collection API, with no with_tenant on Query.
    sdk = ModuleType("weaviate")
    sdk.WeaviateClient = type("WeaviateClient", (), {})
    sdk.Client = type("Client", (), {})
    util = ModuleType("weaviate.util")
    util.get_valid_uuid = str
    path = Path(dspy.__file__).parent / "retrievers" / "weaviate_rm.py"
    spec = importlib.util.spec_from_file_location("weaviate_rm_under_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"weaviate": sdk, "weaviate.util": util}):
        spec.loader.exec_module(module)

    calls = []
    collection = Collection(calls)
    client = SimpleNamespace(collections=SimpleNamespace(get=lambda name: collection))

    def create(**kwargs):
        return module.WeaviateRM("Documents", weaviate_client=client, **kwargs)

    return create, calls, collection


@pytest.mark.parametrize(
    ("default_tenant", "runtime_kwargs", "expected_tenant"),
    [
        (None, {}, None),
        ("alpha", {}, "alpha"),
        (None, {"tenant_id": "alpha"}, "alpha"),
        ("alpha", {"tenant_id": "beta"}, "beta"),
        ("alpha", {"tenant_id": None}, None),
    ],
)
def test_tenant_selection(retriever_factory, default_tenant, runtime_kwargs, expected_tenant):
    create, calls, _ = retriever_factory
    retriever = create(tenant_id=default_tenant)

    passages = retriever("question", **runtime_kwargs)

    assert [passage.long_text for passage in passages] == ["passage for question"]
    assert calls == [{"tenant": expected_tenant, "query": "question", "limit": 3}]


def test_runtime_tenant_does_not_change_default(retriever_factory):
    create, calls, collection = retriever_factory
    retriever = create(tenant_id="alpha")

    retriever(["first", "second"], tenant_id="beta", k=2, alpha=0.5)
    retriever("third")

    assert calls == [
        {"tenant": "beta", "query": "first", "limit": 2, "alpha": 0.5},
        {"tenant": "beta", "query": "second", "limit": 2, "alpha": 0.5},
        {"tenant": "alpha", "query": "third", "limit": 3},
    ]
    assert retriever._weaviate_collection is collection
    assert retriever._tenant_id == "alpha"
    assert collection.query.tenant is None


def test_tenant_through_public_retrieve(retriever_factory):
    create, calls, _ = retriever_factory
    with dspy.context(rm=create(tenant_id="alpha")):
        prediction = dspy.Retrieve(k=2)("question", tenant_id="beta")

    assert prediction.passages == ["passage for question"]
    assert calls == [{"tenant": "beta", "query": "question", "limit": 2}]


def test_empty_queries_skip_search(retriever_factory):
    create, calls, _ = retriever_factory

    assert create(tenant_id="alpha")([""]) == []
    assert calls == []
