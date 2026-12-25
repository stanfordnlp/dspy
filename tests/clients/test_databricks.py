"""Test Databricks finetuning and deployment."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import dspy
from dspy.clients.databricks import (
    DatabricksProvider,
    TrainingJobDatabricks,
    _create_directory_in_databricks_unity_catalog,
)


def test_lm_finetune_tracks_databricks_run(monkeypatch):
    fm = Mock()
    fm.get.return_value.status.display_name = "Completed"
    monkeypatch.setitem(sys.modules, "databricks.model_training", SimpleNamespace(foundation_model=fm))
    monkeypatch.setattr(DatabricksProvider, "upload_data", Mock(return_value="/data/train.jsonl"))
    monkeypatch.setattr(DatabricksProvider, "deploy_finetuned_model", Mock())
    lm = dspy.LM("databricks/demo", provider=DatabricksProvider())
    kwargs = {"train_data_path": "/data", "register_to": "main.test.model", "deploy_timeout": 60}
    original = kwargs.copy()

    job = lm.finetune([], "chat", train_kwargs=kwargs)

    assert isinstance(job, TrainingJobDatabricks)
    assert job.result(timeout=5).model == "databricks/main_test_model"
    assert job.finetuning_run is fm.get.return_value
    assert job.status().display_name == "Completed"
    fm.create.assert_called_once_with(
        model="databricks/demo", train_data_path="/data/train.jsonl", register_to="main.test.model"
    )
    assert kwargs == original


@pytest.fixture(scope="module")
def workspace_client():
    try:
        from databricks.sdk import WorkspaceClient

        return WorkspaceClient()
    except Exception:
        pytest.skip("Databricks SDK not configured or credentials not available")


def test_create_directory_in_databricks_unity_catalog(workspace_client):
    w = workspace_client

    with pytest.raises(
        ValueError,
        match=(
            r"Databricks Unity Catalog path must be in the format '/Volumes/<catalog>/<schema>/<volume>/\.\.\.', "
            "but received: /badstring/whatever"
        ),
    ):
        _create_directory_in_databricks_unity_catalog(w, "/badstring/whatever")

    _create_directory_in_databricks_unity_catalog(w, "/Volumes/main/chenmoney/testing/dspy_testing")
    # Check that the directory was created successfully, otherwise `get_directory_metadata` will raise an exception.
    w.files.get_directory_metadata("/Volumes/main/chenmoney/testing/dspy_testing")


@pytest.mark.usefixtures("workspace_client")
def test_create_finetuning_job():
    fake_training_data = [
        {
            "messages": [
                {"role": "user", "content": "Hello, how are you?"},
                {"role": "assistant", "content": "I'm doing great, thank you!"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What is the capital of France?"},
                {"role": "assistant", "content": "Paris!"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What is the capital of Germany?"},
                {"role": "assistant", "content": "Berlin!"},
            ]
        },
    ]
    dspy.settings.experimental = True

    job = TrainingJobDatabricks()

    DatabricksProvider.finetune(
        job=job,
        model="meta-llama/Llama-3.2-1B",
        train_data=fake_training_data,
        train_data_format="chat",
        train_kwargs={
            "train_data_path": "/Volumes/main/chenmoney/testing/dspy_testing",
            "register_to": "main.chenmoney.finetuned_model",
            "task_type": "CHAT_COMPLETION",
            "skip_deploy": True,
        },
    )
    assert job.finetuning_run.status.display_name is not None


@pytest.mark.usefixtures("workspace_client")
def test_deploy_finetuned_model():
    dspy.settings.experimental = True
    model_to_deploy = "main.chenmoney.finetuned_model"

    DatabricksProvider.deploy_finetuned_model(
        model=model_to_deploy,
        data_format="chat",
    )

    lm = dspy.LM(model="databricks/main_chenmoney_finetuned_model")
    lm("what is 2 + 2?")
