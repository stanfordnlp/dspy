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
        return {"inputs": inputs, "outputs": outputs}


def make_two_predictor_trace():
    return [
        {
            "trace": [
                (Predict("input -> output"), {"input": "predictor-0"}, {"output": "zero"}),
                (Predict("input -> output"), {"input": "predictor-1"}, {"output": "one"}),
            ]
        }
    ]


def test_bootstrap_finetune_initialization():
    """Test BootstrapFinetune initialization with various parameters."""
    bootstrap = BootstrapFinetune(metric=simple_metric)
    assert bootstrap.metric == simple_metric, "Metric not correctly initialized"
    assert bootstrap.multitask == True, "Multitask should default to True"


class SimpleModule(dspy.Module):
    def __init__(self, signature):
        super().__init__()
        self.predictor = Predict(signature)

    def forward(self, **kwargs):
        return self.predictor(**kwargs)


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


@pytest.mark.parametrize("multitask", [True, False])
def test_only_repeated_calls_to_editable_predictor_train(multitask):
    class Program(dspy.Module):
        def __init__(self):
            self.fixed = Predict("input -> output")
            self.edit = Predict("input -> output")

        def forward(self, input):
            self.fixed(input="fixed")
            self.edit(input="first")
            return self.edit(input="second")

    student = Program()
    student.fixed.freeze()
    lm = DummyLM([{"output": "blue"}] * 3)
    student.set_lm(lm)
    optimizer = BootstrapFinetune(adapter=TraceIdentityAdapter(), multitask=multitask, exclude_demos=True)
    with pytest.raises(ValueError, match="shared"):
        optimizer.compile(student, trainset=trainset)
    original = student.fixed.lm = DummyLM([])
    teacher = Program()
    teacher.set_lm(DummyLM([{"output": "blue"}] * 3))
    teacher.freeze()
    trained = DummyLM([])
    key = (lm, None if multitask else 0)
    with patch.object(optimizer, "finetune_lms", return_value={key: trained}) as train:
        result = optimizer.compile(student, teacher=teacher, trainset=trainset)
    rows = train.call_args.args[0][key]["train_data"]
    assert sorted(row["inputs"]["input"] for row in rows) == ["first", "second"]
    assert result.fixed.lm is original and result.edit.lm is trained


@pytest.mark.parametrize("multitask", [True, False])
def test_calls_from_per_attempt_copies_train_their_original(multitask):
    class Program(dspy.Module):
        def __init__(self):
            signature = dspy.Signature("input -> output")
            self.first = Predict(signature)
            self.second = Predict(signature)

        def forward(self, input):
            self.first(input="first")
            return self.second(input="second")

    student = dspy.BestOfN(Program(), N=2, reward_fn=lambda args, pred: 1.0, threshold=1.0)
    lm = DummyLM([{"output": "blue"}] * 4)
    student.set_lm(lm)
    optimizer = BootstrapFinetune(adapter=TraceIdentityAdapter(), multitask=multitask, exclude_demos=True)
    keys = [(lm, None)] if multitask else [(lm, 0), (lm, 1)]
    with patch.object(optimizer, "finetune_lms", return_value=dict.fromkeys(keys, lm)) as train:
        optimizer.compile(student, trainset=trainset)
    data = train.call_args.args[0]
    rows = {key: sorted(row["inputs"]["input"] for row in data[key]["train_data"]) for key in keys}
    assert rows == ({(lm, None): ["first", "second"]} if multitask else {(lm, 0): ["first"], (lm, 1): ["second"]})


FLEX_SOURCE = (
    "class InsideModule(dspy.Module):\n"
    "    def __init__(self):\n"
    "        self.p = dspy.Predict('input -> output')\n"
    "    def forward(self, input):\n"
    "        return dspy.Prediction(output=self.p(input=input).output)\n"
)


@pytest.mark.deno
@pytest.mark.parametrize("multitask", [True, False])
@pytest.mark.parametrize("wrap", ["program", "best_of_n"])
def test_calls_inside_an_editable_flex_train_its_lm(multitask, wrap):
    class Program(dspy.Module):
        def __init__(self):
            self.solve = dspy.Flex("input -> output")
            self.solve._bind_code(FLEX_SOURCE)
            self.check = Predict("input -> output")

        def forward(self, input):
            return self.check(input=self.solve(input="inside").output)

    student = Program()
    if wrap == "best_of_n":
        student = dspy.BestOfN(student, N=2, reward_fn=lambda args, pred: 1.0, threshold=1.0)
    lm = DummyLM([{"output": "blue"}] * 4)
    student.set_lm(lm)
    optimizer = BootstrapFinetune(adapter=TraceIdentityAdapter(), multitask=multitask, exclude_demos=True)
    keys = [(lm, None)] if multitask else [(lm, 0), (lm, 1)]
    trained = DummyLM([])
    with patch.object(optimizer, "finetune_lms", return_value=dict.fromkeys(keys, trained)) as train:
        optimizer.compile(student, trainset=trainset)
    data = train.call_args.args[0]
    rows = {key: sorted(row["inputs"]["input"] for row in data[key]["train_data"]) for key in keys}
    expected = {(lm, None): ["blue", "inside"]} if multitask else {(lm, 0): ["blue"], (lm, 1): ["inside"]}
    assert rows == expected
    assert {id(p.lm) for _, p in student.named_parameters()} == {id(trained)}
    assert not any(hasattr(p, "_finetune_flex_tag") for _, p in student.named_parameters())


@pytest.mark.deno
def test_calls_inside_a_standalone_flex_train_its_lm():
    student = dspy.Flex("input -> output")
    student._bind_code(FLEX_SOURCE)
    student.lm = lm = DummyLM([{"output": "blue"}])
    optimizer = BootstrapFinetune(adapter=TraceIdentityAdapter(), exclude_demos=True)
    with patch.object(optimizer, "finetune_lms", return_value={(lm, None): DummyLM([])}) as train:
        optimizer.compile(student, trainset=trainset)
    rows = train.call_args.args[0][(lm, None)]["train_data"]
    assert [row["inputs"]["input"] for row in rows] == [trainset[0].input]


def test_unbound_frozen_predictor_cannot_use_the_trained_lm():
    student = dspy.Module()
    student.edit = Predict("input -> output")
    student.fixed = Predict("input -> output")
    student.fixed.freeze()
    student.edit.lm = lm = DummyLM([])
    optimizer = BootstrapFinetune(adapter=TraceIdentityAdapter())
    with dspy.context(lm=lm), pytest.raises(ValueError, match="shared"):
        optimizer.compile(student, trainset=trainset)


def test_error_handling_missing_lm():
    """Test error handling when predictor doesn't have an LM assigned."""

    lm = DummyLM([{"output": "test"}])
    dspy.configure(lm=lm)

    student = SimpleModule("input -> output")
    # Intentionally NOT setting LM for the student module

    bootstrap = BootstrapFinetune(metric=simple_metric)

    # This should raise ValueError about missing LM and hint to use set_lm
    try:
        bootstrap.compile(student, trainset=trainset)
        assert False, "Should have raised ValueError for missing LM"
    except ValueError as e:
        assert "does not have an LM assigned" in str(e)
        assert "set_lm" in str(e)


def test_prepare_finetune_data_filters_to_requested_predictor():
    bootstrap = BootstrapFinetune(adapter=TraceIdentityAdapter(), exclude_demos=True)

    traces = make_two_predictor_trace()
    data, _ = bootstrap._prepare_finetune_data(
        trace_data=traces,
        lm=DummyLM([]),
        owner_ids={id(traces[0]["trace"][1][0])},
    )

    assert data == [{"inputs": {"input": "predictor-1"}, "outputs": {"output": "one"}}]


def test_prepare_finetune_data_includes_all_predictors_without_filter():
    bootstrap = BootstrapFinetune(adapter=TraceIdentityAdapter(), exclude_demos=True)

    data, _ = bootstrap._prepare_finetune_data(
        trace_data=make_two_predictor_trace(),
        lm=DummyLM([]),
    )

    assert sorted(data, key=lambda item: item["inputs"]["input"]) == [
        {"inputs": {"input": "predictor-0"}, "outputs": {"output": "zero"}},
        {"inputs": {"input": "predictor-1"}, "outputs": {"output": "one"}},
    ]
