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


def test_grpo_preserves_zero_format_reward_in_training_data(monkeypatch):
    class TrainingJob:
        def get_status(self):
            return {"pending_batch_ids": [0]}

        def step(self, train_data, train_data_format):
            self.train_data = train_data

        def terminate(self):
            pass

    job = TrainingJob()
    monkeypatch.setattr(DummyLM, "reinforce", lambda self, train_kwargs: job, raising=False)
    adapter = dspy.JSONAdapter()
    lm = DummyLM([{"answer": "not a number"}], adapter=adapter)
    student = dspy.Predict("question -> answer: int")
    student.set_lm(lm)
    grpo = GRPO(
        metric=lambda example, prediction, trace=None: 1.0,
        adapter=adapter,
        exclude_demos=True,
        num_train_steps=1,
        num_rollouts_per_grpo_step=1,
        num_threads=1,
    )

    with dspy.context(adapter=adapter):
        grpo.compile(student, trainset=[dspy.Example(question="What is 2+2?").with_inputs("question")])

    assert [item["reward"] for batch in job.train_data for item in batch["group"]] == [0.0]


if __name__ == "__main__":
    test_grpo_dataset_shuffler()
    test_grpo_dataset_shuffler_with_num_ex_per_step_less_dataset()
    test_grpo_dataset_shuffler_with_num_ex_per_step_greater_dataset()
    print("All tests passed!")
