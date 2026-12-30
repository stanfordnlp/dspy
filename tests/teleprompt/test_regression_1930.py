from unittest.mock import MagicMock

import dspy
from dspy.propose.grounded_proposer import GroundedProposer
from dspy.teleprompt.mipro_optimizer_v2 import MIPROv2


def test_mipro_string_prompt_model_is_wrapped_as_lm():
    """A string prompt_model given to MIPROv2 must become a dspy.LM usable by the proposer.

    Regression test for https://github.com/stanfordnlp/dspy/issues/1930
    """
    optimizer = MIPROv2(
        metric=lambda *args, **kwargs: True,
        prompt_model="openai/gpt-4o",
        task_model=MagicMock(),
    )

    proposer = GroundedProposer(
        prompt_model=optimizer.prompt_model,
        program=MagicMock(),
        trainset=[],
        program_aware=False,
        use_dataset_summary=False,
        use_task_demos=False,
        use_instruct_history=False,
        use_tip=False,
        set_tip_randomly=False,
        set_history_randomly=False,
    )

    assert isinstance(proposer.prompt_model, dspy.LM)
    assert "temperature" in proposer.prompt_model.kwargs
