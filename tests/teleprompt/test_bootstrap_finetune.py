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


class RoutedProgram(dspy.Module):
    def __init__(self):
        super().__init__()
        self.preprocess = Predict("text -> result")
        self.answer = Predict("text -> result")

    def forward(self, text):
        if text == "full":
            self.preprocess(text="first-preprocess")
            self.preprocess(text="second-preprocess")
        self.answer(text=f"{text}-answer")


def make_routed_program_trace():
    # The `full` route calls preprocess twice before answer; the `short` route
    # calls only answer. A call's position in the trace therefore doesn't match
    # the predictor's index in the program.
    program = RoutedProgram()
    return program, [
        {
            "trace": [
                (program.preprocess, {"text": "first-preprocess"}, {"result": "preprocess result"}),
                (program.preprocess, {"text": "second-preprocess"}, {"result": "preprocess result"}),
                (program.answer, {"text": "full-answer"}, {"result": "answer result"}),
            ]
        },
        {
            "trace": [
                (program.answer, {"text": "short-answer"}, {"result": "answer result"}),
            ]
        },
    ]


def test_prepare_finetune_data_routes_by_predictor_identity_not_call_position():
    bootstrap = BootstrapFinetune(adapter=TraceIdentityAdapter(), exclude_demos=True)
    program, raw_trace_data = make_routed_program_trace()

    # Each trace is tagged with the index of the teacher that produced it.
    trace_data = [(0, item) for item in raw_trace_data]

    preprocess_data, _ = bootstrap._prepare_finetune_data(
        trace_data=trace_data, lm=DummyLM([]), pred_ind=0, teachers=[program]
    )
    answer_data, _ = bootstrap._prepare_finetune_data(
        trace_data=trace_data, lm=DummyLM([]), pred_ind=1, teachers=[program]
    )

    assert [d["inputs"]["text"] for d in preprocess_data] == ["first-preprocess", "second-preprocess"]
    assert [d["inputs"]["text"] for d in answer_data] == ["full-answer", "short-answer"]


def test_prepare_finetune_data_matches_each_trace_against_its_own_teacher():
    bootstrap = BootstrapFinetune(adapter=TraceIdentityAdapter(), exclude_demos=True)
    teacher_a, traces_a = make_routed_program_trace()
    teacher_b, traces_b = make_routed_program_trace()

    trace_data = [(0, item) for item in traces_a] + [(1, item) for item in traces_b]

    # The second teacher's predictors are distinct objects; the lookup must use
    # each trace's own teacher, not just the first one.
    answer_data, _ = bootstrap._prepare_finetune_data(
        trace_data=trace_data, lm=DummyLM([]), pred_ind=1, teachers=[teacher_a, teacher_b]
    )

    assert sorted(d["inputs"]["text"] for d in answer_data) == sorted(
        ["full-answer", "short-answer", "full-answer", "short-answer"]
    )


def test_prepare_finetune_data_skips_lookup_without_filter():
    bootstrap = BootstrapFinetune(adapter=TraceIdentityAdapter(), exclude_demos=True)
    program, raw_trace_data = make_routed_program_trace()
    trace_data = [(0, item) for item in raw_trace_data]

    # With no predictor filter, calls from predictors that aren't in the program
    # (copied predictors inside wrapper modules) must still be included.
    foreign = Predict("text -> result")
    trace_data.append((
        0,
        {"trace": [(foreign, {"text": "copied"}, {"result": "copied result"})]},
    ))

    data, _ = bootstrap._prepare_finetune_data(
        trace_data=trace_data, lm=DummyLM([]), pred_ind=None, teachers=[program]
    )

    assert sorted(d["inputs"]["text"] for d in data) == sorted(
        [
            "first-preprocess",
            "second-preprocess",
            "full-answer",
            "short-answer",
            "copied",
        ]
    )


def test_prepare_finetune_data_skips_wrapper_copied_predictors_when_filtered():
    bootstrap = BootstrapFinetune(adapter=TraceIdentityAdapter(), exclude_demos=True)
    program, raw_trace_data = make_routed_program_trace()

    # A wrapper module (BestOfN, Refine, ...) runs copied predictors that only exist
    # inside the trace. Under a predictor filter the identity lookup must skip them
    # instead of raising ValueError, and keep the calls that do belong to the target.
    foreign = Predict("text -> result")
    trace_data = [(0, item) for item in raw_trace_data]
    trace_data.append((0, {"trace": [(foreign, {"text": "copied"}, {"result": "copied result"})]}))

    answer_data, _ = bootstrap._prepare_finetune_data(
        trace_data=trace_data, lm=DummyLM([]), pred_ind=1, teachers=[program]
    )

    assert [d["inputs"]["text"] for d in answer_data] == ["full-answer", "short-answer"]
