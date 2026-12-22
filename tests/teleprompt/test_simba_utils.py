import dspy
from dspy.teleprompt.simba_utils import append_a_demo


class DummyPredictor:
    def __init__(self):
        self.demos = []


def test_append_a_demo_truncates_demo_without_mutating_trace_inputs():
    predictor = DummyPredictor()
    original_question = "Q" * 20
    inputs = {"question": original_question}
    outputs = dspy.Prediction(answer="A")
    bucket = [{"score": 1.0, "trace": [(predictor, inputs, outputs)]}]

    appended = append_a_demo(demo_input_field_maxlen=5)(
        bucket,
        system=None,
        predictor2name={id(predictor): "predictor"},
        name2predictor={"predictor": predictor},
        batch_10p_score=0.0,
    )

    assert appended is True
    assert inputs["question"] == original_question
    assert len(predictor.demos) == 1
    assert predictor.demos[0].question == "QQQQQ\n\t\t... <TRUNCATED FOR BREVITY>"
    assert predictor.demos[0].answer == "A"
