import pytest

import dspy
from dspy.teleprompt.grpo import GRPO
from dspy.utils.dummies import DummyLM


def test_grpo_dataset_shuffler():
    dataset = [1, 2, 3]
    grpo = GRPO(
        num_dspy_examples_per_grpo_step=3,
        exclude_demos=True,
    )

    trainset_instances = []
    for i in range(4):
        trainset_instances.append(grpo.select_training_sample_and_update_shuffled_trainset(dataset, i))
        assert len(trainset_instances[-1]) == 3
        assert set(trainset_instances[-1]) == set(dataset)


def test_grpo_dataset_shuffler_with_num_ex_per_step_less_dataset():
    dataset = [1, 2, 3]
    grpo = GRPO(
        num_dspy_examples_per_grpo_step=2,
        exclude_demos=True,
    )

    trainset_instances = []
    for i in range(15):
        trainset_instances.append(grpo.select_training_sample_and_update_shuffled_trainset(dataset, i))
        assert len(trainset_instances[-1]) == 2

    from collections import Counter

    counter = Counter()
    for instance in trainset_instances:
        counter.update(instance)

    assert len(counter) == 3
    for i in counter:
        assert counter[i] == 10


def test_grpo_validation_percentage_is_independent_of_train_reporting(caplog):
    import logging

    logger = logging.getLogger(__name__)
    caplog.set_level(logging.INFO, logger=__name__)
    valset = [dspy.Example(q="val", score=0.5).with_inputs("q")]
    trainset = [dspy.Example(q="train", score=0.75).with_inputs("q")]
    for report_train_scores in (False, True):
        caplog.clear()
        grpo = GRPO(
            metric=lambda example, prediction: example.score,
            exclude_demos=True,
            report_train_scores=report_train_scores,
            num_threads=1,
        )
        grpo.report_validation_metrics(lambda q: dspy.Prediction(a=q), trainset, valset, logger)
        assert "Student program validation set score before training loop: 50.0" in caplog.messages
        if report_train_scores:
            assert "Student program training set score before training loop: 75.0" in caplog.messages


def test_grpo_dataset_shuffler_with_num_ex_per_step_greater_dataset():
    dataset = [1, 2, 3]
    grpo = GRPO(
        num_dspy_examples_per_grpo_step=5,
        exclude_demos=True,
    )

    trainset_instances = []
    for i in range(6):
        trainset_instances.append(grpo.select_training_sample_and_update_shuffled_trainset(dataset, i))
        assert len(trainset_instances[-1]) == 5

    from collections import Counter

    counter = Counter()
    for instance in trainset_instances:
        counter.update(instance)

    assert len(counter) == 3
    for i in counter:
        assert counter[i] == 10


@pytest.mark.parametrize(
    "adapter,rollouts", [(dspy.JSONAdapter(), 1), (dspy.ChatAdapter(use_json_adapter_fallback=False), 2)]
)
def test_grpo_training_data_uses_call_signature_and_format_reward(monkeypatch, adapter, rollouts):
    class TrainingJob:
        def get_status(self):
            return {"pending_batch_ids": [0]}

        def step(self, train_data, train_data_format):
            self.train_data = train_data

        def terminate(self):
            pass

    job = TrainingJob()
    monkeypatch.setattr(DummyLM, "reinforce", lambda self, train_kwargs: job, raising=False)
    lm = DummyLM([{"answer": "not a number"}, {"answer": 4}], adapter=adapter)
    student = dspy.Predict("text -> result")
    student.set_lm(lm)
    grpo = GRPO(
        metric=lambda example, prediction, trace=None: 1.0,
        adapter=adapter,
        exclude_demos=True,
        num_train_steps=1,
        num_rollouts_per_grpo_step=rollouts,
        num_threads=1,
    )

    example = dspy.Example(question="What is 2+2?", signature=dspy.Signature("question -> answer: int"))
    with dspy.context(adapter=adapter):
        grpo.compile(student, trainset=[example.with_inputs("question", "signature")])

    group = sorted(job.train_data[0]["group"], key=lambda item: item["reward"])
    assert "What is 2+2?" in group[0]["messages"][-1]["content"]
    if rollouts == 1:
        assert group[0]["reward"] == 0.0
    else:
        failed, successful = group
        assert (failed["reward"], successful["reward"]) == (-1.0, 1.0)
        assert successful["messages"] == failed["messages"]
        assert "[[ ## answer ## ]]" in successful["completion"]["content"]


if __name__ == "__main__":
    test_grpo_dataset_shuffler()
    test_grpo_dataset_shuffler_with_num_ex_per_step_less_dataset()
    test_grpo_dataset_shuffler_with_num_ex_per_step_greater_dataset()
    print("All tests passed!")
