from unittest.mock import patch

import pytest

import dspy
from dspy import Example
from dspy.predict import Predict
from dspy.teleprompt import BootstrapFinetune
from dspy.utils.dummies import DummyLM


# Define a simple metric function for testing
def simple_metric(example, prediction, trace=None):
    return example.output == prediction.output


examples = [
    Example(input="What is the color of the sky?", output="blue").with_inputs("input"),
    Example(input="What does the fox say?", output="Ring-ding-ding-ding-dingeringeding!").with_inputs("input"),
]
trainset = [examples[0]]


class TraceIdentityAdapter(dspy.ChatAdapter):
    def format_finetune_data(self, signature, demos, inputs, outputs):
        return {"inputs": inputs, "outputs": dict(outputs)}


def test_bootstrap_finetune_initialization():
    """Test BootstrapFinetune initialization with various parameters."""
    bootstrap = BootstrapFinetune(metric=simple_metric)
    assert bootstrap.metric == simple_metric, "Metric not correctly initialized"
    assert bootstrap.multitask is True, "Multitask should default to True"


class SimpleModule(dspy.Module):
    def __init__(self, signature):
        super().__init__()
        self.predictor = Predict(signature)

    def forward(self, **kwargs):
        return self.predictor(**kwargs)


class RoutedModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.preprocess = Predict("input -> output")
        self.answer = self.preprocess.deepcopy()

    def forward(self, input):
        if input == "full":
            self.preprocess(input="preprocess-first")
            self.preprocess(input="preprocess-second")
        return self.answer(input=f"answer-{input}")


@pytest.mark.parametrize(
    ("teacher_mode", "multitask"),
    [("student", False), ("multiple_teachers", False), ("rollout_wrappers", False), ("student", True)],
)
def test_compile_routes_calls_to_their_predictor(teacher_mode, multitask):
    inputs = ["preprocess-first", "preprocess-second", "answer-full", "answer-short"]
    student = RoutedModule()
    teachers = None
    if teacher_mode == "rollout_wrappers":

        def reward(*_):
            return 1.0

        student = dspy.Refine(module=student, N=1, reward_fn=reward, threshold=1.0)
        student = dspy.BestOfN(module=student, N=1, reward_fn=reward, threshold=1.0)
    lm = DummyLM({prompt: {"output": f"student/{prompt}"} for prompt in inputs})
    student.set_lm(lm)
    sources = ["student"]
    if teacher_mode == "multiple_teachers":
        teachers = []
        sources = ["teacher-a", "teacher-b"]
        for source in sources:
            teacher = RoutedModule()
            teacher.set_lm(DummyLM({prompt: {"output": f"{source}/{prompt}"} for prompt in inputs}))
            teachers.append(teacher)

    optimizer = BootstrapFinetune(multitask=multitask, adapter=TraceIdentityAdapter(), num_threads=2)
    dataset = [Example(input=route).with_inputs("input") for route in ("full", "short")]
    expected_jobs = {None: inputs} if multitask else {0: inputs[:2], 1: inputs[2:]}
    with patch.object(optimizer, "finetune_lms", return_value={(lm, index): lm for index in expected_jobs}) as submit:
        optimizer.compile(student, trainset=dataset, teacher=teachers)

    jobs = submit.call_args.args[0]
    assert set(jobs) == {(lm, index) for index in expected_jobs}
    for index, expected_inputs in expected_jobs.items():
        rows = jobs[lm, index]["train_data"]
        assert sorted((row["inputs"]["input"], row["outputs"]["output"]) for row in rows) == sorted(
            (prompt, f"{source}/{prompt}") for prompt in expected_inputs for source in sources
        )


def test_compile_rejects_missing_predictor_data_before_submitting_jobs():
    student = RoutedModule()
    lm = DummyLM([{"output": "answer"}])
    student.set_lm(lm)
    optimizer = BootstrapFinetune(multitask=False, adapter=TraceIdentityAdapter(), num_threads=2)

    with patch.object(optimizer, "finetune_lms", return_value={(lm, 0): lm, (lm, 1): lm}) as submit:
        with pytest.raises(ValueError, match=r"No fine-tuning data.*preprocess"):
            optimizer.compile(student, trainset=[Example(input="short").with_inputs("input")])
        submit.assert_not_called()


def test_compile_excludes_failed_parse_from_predictor_training_rows():
    student = RoutedModule()
    student.answer = Predict("input -> result")
    lm = DummyLM(
        {"preprocess": {"output": "ready"}, "answer-full": {"invalid": "bad"}, "answer-short": {"result": "ok"}}
    )
    student.set_lm(lm)
    optimizer = BootstrapFinetune(
        metric=lambda *_: True, multitask=False, adapter=TraceIdentityAdapter(), num_threads=2
    )
    dataset = [Example(input=route).with_inputs("input") for route in ("full", "short")]

    with (
        dspy.context(adapter=dspy.XMLAdapter(use_json_adapter_fallback=False)),
        patch.object(optimizer, "finetune_lms", return_value={(lm, 0): lm, (lm, 1): lm}) as submit,
    ):
        optimizer.compile(student, trainset=dataset)

    jobs = submit.call_args.args[0]
    assert len(jobs[lm, 0]["train_data"]) == 2
    assert jobs[lm, 1]["train_data"] == [{"inputs": {"input": "answer-short"}, "outputs": {"result": "ok"}}]


def test_compile_with_predict_instances():
    """Test BootstrapFinetune compilation with Predict instances."""
    # Create SimpleModule instances for student and teacher
    student = SimpleModule("input -> output")
    teacher = SimpleModule("input -> output")

    lm = DummyLM([{"output": "blue"}, {"output": "Ring-ding-ding-ding-dingeringeding!"}])
    dspy.configure(lm=lm)

    # Set LM for both student and teacher
    student.set_lm(lm)
    teacher.set_lm(lm)

    bootstrap = BootstrapFinetune(metric=simple_metric)

    # Mock the fine-tuning process since DummyLM doesn't support it
    with patch.object(bootstrap, "finetune_lms") as mock_finetune:
        mock_finetune.return_value = {(lm, None): lm}
        compiled_student = bootstrap.compile(student, teacher=teacher, trainset=trainset)

        assert compiled_student is not None, "Failed to compile student"
        assert hasattr(compiled_student, "_compiled") and compiled_student._compiled, "Student compilation flag not set"

        mock_finetune.assert_called_once()


def test_error_handling_missing_lm():
    """Test error handling when predictor doesn't have an LM assigned."""

    lm = DummyLM([{"output": "test"}])
    dspy.configure(lm=lm)

    student = SimpleModule("input -> output")
    # Intentionally NOT setting LM for the student module

    bootstrap = BootstrapFinetune(metric=simple_metric)

    # This should raise ValueError about missing LM and hint to use set_lm
    with pytest.raises(ValueError, match=r"does not have an LM assigned.*set_lm"):
        bootstrap.compile(student, trainset=trainset)
