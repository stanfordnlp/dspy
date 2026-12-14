from unittest.mock import patch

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

    data, _ = bootstrap._prepare_finetune_data(
        trace_data=make_two_predictor_trace(),
        lm=DummyLM([]),
        pred_ind=1,
    )

    assert data == [{"inputs": {"input": "predictor-1"}, "outputs": {"output": "one"}}]


def test_prepare_finetune_data_includes_all_predictors_without_filter():
    bootstrap = BootstrapFinetune(adapter=TraceIdentityAdapter(), exclude_demos=True)

    data, _ = bootstrap._prepare_finetune_data(
        trace_data=make_two_predictor_trace(),
        lm=DummyLM([]),
        pred_ind=None,
    )

    assert sorted(data, key=lambda item: item["inputs"]["input"]) == [
        {"inputs": {"input": "predictor-0"}, "outputs": {"output": "zero"}},
        {"inputs": {"input": "predictor-1"}, "outputs": {"output": "one"}},
    ]


def test_prepare_finetune_data_skipped_predictor_and_called_twice():
    pred0 = dspy.Predict("input -> output")
    pred1 = dspy.Predict("input -> output")
    trace_data = [
        {
            "trace": [
                (pred1, {"input": "p1-first"}, {"output": "a"}),
                (pred1, {"input": "p1-second"}, {"output": "b"}),
            ]
        }
    ]
    bootstrap = BootstrapFinetune(adapter=TraceIdentityAdapter(), exclude_demos=True)

    data_p0, _ = bootstrap._prepare_finetune_data(
        trace_data=trace_data, lm=DummyLM([]), pred_ind=0, target_preds=[pred0]
    )
    data_p1, _ = bootstrap._prepare_finetune_data(
        trace_data=trace_data, lm=DummyLM([]), pred_ind=1, target_preds=[pred1]
    )

    assert data_p0 == []
    assert data_p1 == [
        {"inputs": {"input": "p1-first"}, "outputs": {"output": "a"}},
        {"inputs": {"input": "p1-second"}, "outputs": {"output": "b"}},
    ]


def test_prepare_finetune_data_same_signature_matches_identity_only():
    pred_a = dspy.Predict("input -> output")
    pred_b = dspy.Predict("input -> output")
    trace_data = [{"trace": [(pred_a, {"input": "from-a"}, {"output": "out-a"})]}]
    bootstrap = BootstrapFinetune(adapter=TraceIdentityAdapter(), exclude_demos=True)

    data_b, _ = bootstrap._prepare_finetune_data(
        trace_data=trace_data, lm=DummyLM([]), pred_ind=1, target_preds=[pred_b]
    )
    assert data_b == []


def test_bootstrap_finetune_compile_with_teacher_none():
    lm = DummyLM([{"output": "ok"}])
    student = SimpleModule("input -> output")
    student.set_lm(lm)
    trainset = [dspy.Example(input="hi", output="ok").with_inputs("input")]

    bootstrap = BootstrapFinetune(metric=simple_metric, multitask=False, num_threads=1)
    with patch.object(bootstrap, "finetune_lms", return_value={(lm, 0): lm}) as mock_finetune:
        compiled = bootstrap.compile(student, trainset=trainset, teacher=None)
    assert compiled is not None
    assert len(mock_finetune.call_args.args[0][(lm, 0)]["train_data"]) == 1


def test_bootstrap_finetune_compile_with_best_of_n_wrapper():
    class TwoPredictorModule(dspy.Module):
        def __init__(self):
            super().__init__()
            self.p0 = Predict("input -> output")
            self.p1 = Predict("input -> output")

        def forward(self, input):
            if input == "skip_p0":
                return self.p1(input=input)
            return self.p0(input=input)

    lm = DummyLM([{"output": "ok"}])
    student = dspy.BestOfN(
        module=TwoPredictorModule(),
        N=1,
        reward_fn=lambda args, pred: 1.0,
        threshold=1.0,
    )
    student.set_lm(lm)
    trainset = [dspy.Example(input="skip_p0", output="ok").with_inputs("input")]

    bootstrap = BootstrapFinetune(
        metric=simple_metric,
        adapter=TraceIdentityAdapter(),
        multitask=False,
        num_threads=2,
    )
    with patch.object(bootstrap, "finetune_lms", return_value={(lm, 0): lm, (lm, 1): lm}) as mock_finetune:
        compiled = bootstrap.compile(student, trainset=trainset, teacher=None)

    assert compiled is not None
    finetune_dict = mock_finetune.call_args.args[0]
    assert finetune_dict[(lm, 0)]["train_data"] == []
    assert len(finetune_dict[(lm, 1)]["train_data"]) == 1

