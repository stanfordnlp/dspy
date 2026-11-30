from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("use_sdk", [False, True], ids=["rest", "sdk"])
def test_retrieve_document_uri(monkeypatch, use_sdk):
    from dspy.retrievers import databricks_rm

    def result(columns):
        row = {"id": 7, "text": "a passage", "source": "s3://documents/7", "score": 0.9}
        names = [*columns, "score"]
        return {
            "manifest": {"columns": [{"name": name} for name in names]},
            "result": {"data_array": [[row[name] for name in names]]},
        }

    if use_sdk:
        sdk = pytest.importorskip("databricks.sdk")

        def query_index(*, columns, **kwargs):
            response = Mock()
            response.as_dict.return_value = result(columns)
            return response

        client = Mock()
        client.vector_search_indexes.query_index.side_effect = query_index
        monkeypatch.setattr(sdk, "WorkspaceClient", Mock(return_value=client))
    else:
        monkeypatch.setattr(databricks_rm, "_databricks_sdk_installed", False)

        def post(url, *, json, headers):
            response = Mock()
            response.json.return_value = result(json["columns"])
            return response

        monkeypatch.setattr(databricks_rm.requests, "post", post)
    retriever = databricks_rm.DatabricksRM(
        "index", databricks_endpoint="https://example.com", databricks_token="test", docs_uri_column_name="source"
    )

    prediction = retriever("a query")

    assert prediction.docs == ["a passage"]
    assert prediction.doc_uris == ["s3://documents/7"]
