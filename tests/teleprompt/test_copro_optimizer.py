import dspy
from dspy import Example
from dspy.teleprompt.signature_opt import COPRO
from dspy.utils.dummies import DummyLM


# Define a simple metric function for testing
def simple_metric(example, prediction):
    # Simplified metric for testing: true if prediction matches expected output
    return example.output == prediction.output


# Example training and validation sets
trainset = [
    Example(input="Question: What is the color of the sky?", output="blue").with_inputs("input"),
    Example(input="Question: What does the fox say?", output="Ring-ding-ding-ding-dingeringeding!").with_inputs(
        "input"
    ),
]


def test_signature_optimizer_initialization():
    optimizer = COPRO(metric=simple_metric, breadth=2, depth=1, init_temperature=1.4)
    assert optimizer.metric == simple_metric, "Metric not correctly initialized"
    assert optimizer.breadth == 2, "Breadth not correctly initialized"
    assert optimizer.depth == 1, "Depth not correctly initialized"
    assert optimizer.init_temperature == 1.4, "Initial temperature not correctly initialized"


class SimpleModule(dspy.Module):
    def __init__(self, signature):
        super().__init__()
        # COPRO doesn't work with dspy.Predict
        self.predictor = dspy.ChainOfThought(signature)

    def forward(self, **kwargs):
        return self.predictor(**kwargs)


def test_signature_optimizer_optimization_process():
    optimizer = COPRO(metric=simple_metric, breadth=2, depth=1, init_temperature=1.4)
    dspy.configure(
        lm=DummyLM(
            [
                {
                    "proposed_instruction": "Optimized instruction 1",
                    "proposed_prefix_for_output_field": "Optimized instruction 2",
                },
            ]
        )
    )

    student = SimpleModule("input -> output")

    # Assuming the compile method of COPRO requires a student module, a development set, and evaluation kwargs
    optimized_student = optimizer.compile(
        student, trainset=trainset, eval_kwargs={"num_threads": 1, "display_progress": False}
    )

    # Check that the optimized student has been modified from the original
    # This check can be more specific based on how the optimization modifies the student
    assert optimized_student is not student, "Optimization did not modify the student"

    # Further tests can be added to verify the specifics of the optimization process,
    # such as checking the instructions of the optimized student's predictors.


def test_compile_without_eval_kwargs():
    # `eval_kwargs` is documented as optional, so compile() must run when it is omitted.
    # Regression test for #9080 (previously raised TypeError: missing keyword-only argument).
    optimizer = COPRO(metric=simple_metric, breadth=2, depth=1, init_temperature=1.4)
    dspy.configure(
        lm=DummyLM(
            [
                {
                    "proposed_instruction": "Optimized instruction 1",
                    "proposed_prefix_for_output_field": "Optimized instruction 2",
                },
            ]
        )
    )

    student = SimpleModule("input -> output")

    optimized_student = optimizer.compile(student, trainset=trainset)

    assert optimized_student is not student, "Optimization did not modify the student"


def test_signature_optimizer_statistics_tracking():
    optimizer = COPRO(metric=simple_metric, breadth=2, depth=1, init_temperature=1.4)
    optimizer.track_stats = True  # Enable statistics tracking

    dspy.configure(
        lm=DummyLM(
            [
                {
                    "proposed_instruction": "Optimized instruction 1",
                    "proposed_prefix_for_output_field": "Optimized instruction 2",
                },
            ]
        )
    )
    student = SimpleModule("input -> output")
    optimized_student = optimizer.compile(
        student, trainset=trainset, eval_kwargs={"num_threads": 1, "display_progress": False}
    )

    # Verify that statistics have been tracked and attached to the optimized student
    assert hasattr(optimized_student, "total_calls"), "Total calls statistic not tracked"
    assert hasattr(optimized_student, "results_best"), "Best results statistics not tracked"


# Assuming the setup_signature_optimizer fixture and simple_metric function are defined as before


def test_optimization_and_output_verification():
    lm = DummyLM(
        [
            {"proposed_instruction": "Optimized Prompt", "proposed_prefix_for_output_field": "Optimized Prefix"},
            {"plan": "france", "output": "Paris"},
            {"plan": "france", "output": "Paris"},
            {"plan": "france", "output": "Paris"},
            {"plan": "france", "output": "Paris"},
            {"plan": "france", "output": "Paris"},
            {"plan": "france", "output": "Paris"},
            {"plan": "france", "output": "Paris"},
        ]
    )
    dspy.configure(lm=lm)
    optimizer = COPRO(metric=simple_metric, breadth=2, depth=1, init_temperature=1.4)

    student = SimpleModule("input -> output")

    # Compile the student with the optimizer
    optimized_student = optimizer.compile(
        student, trainset=trainset, eval_kwargs={"num_threads": 1, "display_progress": False}
    )

    # Simulate calling the optimized student with a new input
    test_input = "What is the capital of France?"
    prediction = optimized_student(input=test_input)

    print(lm.get_convo(-1))

    assert prediction.output == "Paris"


def test_statistics_tracking_during_optimization():
    dspy.configure(
        lm=DummyLM(
            [
                {"proposed_instruction": "Optimized Prompt", "proposed_prefix_for_output_field": "Optimized Prefix"},
            ]
        )
    )

    optimizer = COPRO(metric=simple_metric, breadth=2, depth=1, init_temperature=1.4)
    optimizer.track_stats = True  # Enable statistics tracking

    student = SimpleModule("input -> output")
    optimized_student = optimizer.compile(
        student, trainset=trainset, eval_kwargs={"num_threads": 1, "display_progress": False}
    )

    # Verify that statistics have been tracked
    assert hasattr(optimized_student, "total_calls"), "Optimizer did not track total metric calls"
    assert optimized_student.total_calls > 0, "Optimizer reported no metric calls"

    # Check if the results_best and results_latest contain valid statistics
    assert "results_best" in optimized_student.__dict__, "Optimizer did not track the best results"
    assert "results_latest" in optimized_student.__dict__, "Optimizer did not track the latest results"
    assert len(optimized_student.results_best) > 0, "Optimizer did not properly populate the best results statistics"
    assert (
        len(optimized_student.results_latest) > 0
    ), "Optimizer did not properly populate the latest results statistics"

    # Additional detailed checks can be added here to verify the contents of the tracked statistics


def test_drop_duplicates_compares_field_metadata():
    optimizer = COPRO(metric=simple_metric, breadth=2, depth=1)

    p1 = dspy.Predict("input -> output")
    p1.signature = p1.signature.with_instructions("Solve cleanly").with_updated_fields("output", prefix="Answer:")

    p2 = dspy.Predict("input -> output")
    p2.signature = p2.signature.with_instructions("Solve cleanly").with_updated_fields("output", prefix="Answer:")

    p3 = dspy.Predict("input -> output")
    p3.signature = p3.signature.with_instructions("Solve cleanly").with_updated_fields("output", prefix="Output:")

    candidates = [
        {"program": p1, "score": 1.0},
        {"program": p2, "score": 1.0},
        {"program": p3, "score": 1.0},
    ]

    assert optimizer._check_candidates_equal(candidates[0], candidates[1])
    assert not optimizer._check_candidates_equal(candidates[0], candidates[2])

    deduped = optimizer._drop_duplicates(candidates)
    assert len(deduped) == 2
    assert [c["program"] for c in deduped] == [p1, p3]


def test_compile_deduplicates_multi_predictor_candidates():
    class TwoStepModule(dspy.Module):
        def __init__(self):
            super().__init__()
            self.step1 = dspy.Predict("input -> intermediate")
            self.step2 = dspy.Predict("intermediate -> output")

        def forward(self, input):
            mid = self.step1(input=input).intermediate
            return self.step2(intermediate=mid)

    def step_lm_responses():
        responses = [
            {"proposed_instruction": "Step 1 optimized", "proposed_prefix_for_output_field": "Mid:"},
            {"proposed_instruction": "Step 2 optimized", "proposed_prefix_for_output_field": "Out:"},
        ]
        # 4 candidate evaluations x 1 trainset example x 2 predictor calls each
        for _ in range(4):
            responses.append({"intermediate": "sky"})
            responses.append({"output": "blue"})
        return responses

    dspy.configure(lm=DummyLM(step_lm_responses()))
    optimizer = COPRO(metric=simple_metric, breadth=2, depth=1)
    optimized = optimizer.compile(
        TwoStepModule(),
        trainset=trainset[:1],
        eval_kwargs={"num_threads": 1, "display_progress": False},
    )

    signatures = [
        tuple(
            (p.signature.instructions, list(p.signature.fields.values())[-1].json_schema_extra["prefix"])
            for p in candidate["program"].predictors()
        )
        for candidate in optimized.candidate_programs
    ]
    assert len(signatures) == len(set(signatures))
    assert len(optimized.candidate_programs) == 3


def test_check_candidates_equal_all_fields_and_empty_signature():
    optimizer = COPRO(metric=simple_metric, breadth=2, depth=1)

    # Differences on non-final fields must be detected
    p1 = dspy.Predict("input -> output")
    p1.signature = p1.signature.with_instructions("Solve cleanly").with_updated_fields("input", prefix="Question:")

    p2 = dspy.Predict("input -> output")
    p2.signature = p2.signature.with_instructions("Solve cleanly").with_updated_fields("input", prefix="Query:")

    assert not optimizer._check_candidates_equal({"program": p1}, {"program": p2})

    # Signatures with zero fields must not raise ValueError
    class EmptySig(dspy.Signature):
        """No fields."""

    e1 = dspy.Predict(EmptySig)
    e2 = dspy.Predict(EmptySig)
    assert optimizer._check_candidates_equal({"program": e1}, {"program": e2})
    assert not optimizer._check_candidates_equal({"program": e1}, {"program": p1})
