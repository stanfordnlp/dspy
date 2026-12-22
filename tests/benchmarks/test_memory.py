"""Memory DSPy keeps after calls return."""

import base64

import pytest

import dspy
from dspy.teleprompt.gepa.instruction_proposal import MultiModalInstructionProposer
from tests.benchmarks.utils import PlaceholderAdapter, cycling_lm


class Describe(dspy.Signature):
    image: dspy.Image = dspy.InputField()
    caption: str = dspy.OutputField()


def image(seed):
    return dspy.Image(f"data:image/png;base64,{base64.b64encode(bytes([seed]) * 1_000_000).decode()}")


@pytest.mark.memory
@pytest.mark.xfail(strict=True, reason="Image.format's lru_cache pins the last 32 images (#10273)")
def test_retained_after_40_image_calls(retained_memory):
    # Each call gets its own 1 MB image, which the caller drops. The trace and history keep calls on purpose,
    # up to max_trace_size and max_history_size entries, so they're off: whatever is left, DSPy holds by itself.
    predict = dspy.Predict(Describe)

    def calls():
        for seed in range(40):
            predict(image=image(seed))

    with dspy.context(lm=cycling_lm([{"caption": "A cat."}]), trace=None, disable_history=True):
        predict(image=image(255))  # loads what the first call imports and caches
        retained = retained_memory(calls)
    assert retained < 1_000_000


@pytest.mark.memory
@pytest.mark.xfail(strict=True, reason="each history entry keeps its own copy of the images (#8848)")
def test_retained_after_gepa_on_4_images(retained_memory):
    # GEPA with images (#8848): history keeps every request, and each request carries its images.
    trainset = [dspy.Example(image=image(seed), color="red").with_inputs("image") for seed in range(4)]
    lm = cycling_lm([{"caption": "A cat."}])

    def metric(example, prediction, trace=None, pred_name=None, pred_trace=None):
        return dspy.Prediction(score=0.0, feedback="Wrong color.")

    def compile_program():
        optimizer = dspy.GEPA(
            metric=metric,
            max_metric_calls=40,
            reflection_lm=lm,
            instruction_proposer=MultiModalInstructionProposer(),
            reflection_minibatch_size=2,
            num_threads=1,
            seed=0,
        )
        optimizer.compile(dspy.Predict(Describe), trainset=trainset, valset=trainset)

    with dspy.context(lm=lm, adapter=PlaceholderAdapter()):
        retained = retained_memory(compile_program)
    # History keeps every call, so a copy per call would be 80 MB; the 4 images take about 5.3 MB once each.
    assert len(lm.history) > 40
    assert retained < 10_000_000
