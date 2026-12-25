from importlib.machinery import ModuleSpec
from unittest.mock import Mock, patch


def test_service_principal_uses_explicit_endpoint():
    sdk = Mock()
    sdk.__spec__ = ModuleSpec("databricks.sdk", None)
    client = sdk.WorkspaceClient.return_value
    client.vector_search_indexes.query_index.return_value.as_dict.return_value = {
        "manifest": {"columns": [{"name": "id"}, {"name": "text"}]},
        "result": {},
    }
    with patch.dict("sys.modules", {"databricks.sdk": sdk}):
        from dspy.retrievers.databricks_rm import DatabricksRM

        retriever = DatabricksRM(
            "idx",
            databricks_endpoint="https://explicit.invalid",
            databricks_client_id="client",
            databricks_client_secret="secret",
        )
        retriever.forward("q")

    sdk.WorkspaceClient.assert_called_once_with(
        host="https://explicit.invalid", client_id="client", client_secret="secret"
    )


def test_workspace_client_is_reused_until_credentials_change():
    sdk = Mock()
    sdk.__spec__ = ModuleSpec("databricks.sdk", None)
    client = sdk.WorkspaceClient.return_value
    client.vector_search_indexes.query_index.return_value.as_dict.return_value = {
        "manifest": {"columns": [{"name": "id"}, {"name": "text"}]},
        "result": {},
    }
    with patch.dict("sys.modules", {"databricks.sdk": sdk}):
        from dspy.retrievers.databricks_rm import DatabricksRM

        retriever = DatabricksRM("idx", databricks_endpoint="https://host.invalid", databricks_token="a")
        retriever.forward("q1")
        retriever.forward("q2")
        assert sdk.WorkspaceClient.call_count == 1

        retriever.databricks_token = "b"
        retriever.forward("q3")

    assert sdk.WorkspaceClient.call_count == 2
    sdk.WorkspaceClient.assert_called_with(host="https://host.invalid", token="b")
    assert client.vector_search_indexes.query_index.call_count == 3
