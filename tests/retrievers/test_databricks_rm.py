from unittest.mock import Mock

import pytest


def test_retrieve_document_uri(monkeypatch):
    sdk = pytest.importorskip("databricks.sdk")
    from dspy.retrievers.databricks_rm import DatabricksRM

    def query_index(*, columns, **kwargs):
        row = {"id": 7, "text": "a passage", "source": "s3://documents/7", "score": 0.9}
        names = [*columns, "score"]
        return Mock(
            as_dict=lambda: {
                "manifest": {"columns": [{"name": name} for name in names]},
                "result": {"data_array": [[row[name] for name in names]]},
            }
        )

    client = Mock()
    client.vector_search_indexes.query_index.side_effect = query_index
    monkeypatch.setattr(sdk, "WorkspaceClient", Mock(return_value=client))
    retriever = DatabricksRM("index", docs_uri_column_name="source")

    prediction = retriever("a query")

    assert prediction.docs == ["a passage"]
    assert prediction.doc_uris == ["s3://documents/7"]
