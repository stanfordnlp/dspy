from unittest.mock import MagicMock, patch

import pytest

import dspy
from dspy.teleprompt.mipro_optimizer_v2 import MIPROv2
from dspy.utils.dummies import DummyLM


def test_search_skips_frozen_middle_predictor():
    pytest.importorskip("optuna")

    class Program(dspy.Module):
        def __init__(self):
            self.steps = [dspy.Predict("q -> a") for _ in range(3)]
            self.steps[1].freeze()

        def forward(self, q):
            return dspy.Prediction(text=[p.signature.instructions for p in self.steps])

    student = Program()
    expected = ["first", student.steps[1].signature.instructions, "last"]
    data = [dspy.Example(q="test").with_inputs("q")]
    lm = DummyLM([])
    optimizer = MIPROv2(
        metric=lambda ex, pred: pred.text == expected,
        auto=None,
        num_candidates=2,
        prompt_model=lm,
        task_model=lm,
        max_bootstrapped_demos=0,
        max_labeled_demos=0,
    )
    with (
        patch("dspy.teleprompt.mipro_optimizer_v2.GroundedProposer") as proposer,
        patch("optuna.trial.Trial.suggest_categorical", return_value=1),
    ):
        proposer.return_value.propose_instructions_for_program.return_value = {0: ["", "first"], 1: ["", "last"]}
        result = optimizer.compile(student, trainset=data, valset=data, minibatch=False, num_trials=2)
    assert result(q="test").text == expected


def test_compile_respects_seed_zero():
    """compile(seed=0) must keep seed 0 instead of falling back to the constructor default.

    Regression test for https://github.com/stanfordnlp/dspy/issues/10321
    """
    lm = MagicMock()
    optimizer = MIPROv2(metric=lambda *args, **kwargs: True, auto="light", prompt_model=lm, task_model=lm)

    with (
        patch.object(optimizer, "_set_random_seeds") as mock_set_seeds,
        patch.object(optimizer, "_set_and_validate_datasets", side_effect=RuntimeError("stop after seed")),
    ):
        with pytest.raises(RuntimeError, match="stop after seed"):
            optimizer.compile(MagicMock(), trainset=[], seed=0)

    mock_set_seeds.assert_called_once_with(0)
