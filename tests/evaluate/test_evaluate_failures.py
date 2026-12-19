from unittest import mock

import pytest

import dspy
from dspy.evaluate.evaluate import Evaluate


class EchoProgram(dspy.Module):
    """Returns the question as the answer, and raises on questions marked as broken."""

    def forward(self, question):
        if question.startswith("program-broken"):
            raise RuntimeError("program failed")
        return dspy.Prediction(answer=question)


def judge_metric(example, prediction, trace=None):
    # Stands in for an LM-as-judge metric whose call fails on some examples.
    if example.question.startswith("judge-broken"):
        raise RuntimeError("judge call failed")
    return 1.0


def make_devset(questions):
    return [dspy.Example(question=q, answer=q).with_inputs("question") for q in questions]


@pytest.mark.parametrize("num_threads", [1, 4])
def test_metric_errors_are_counted_and_scored_as_failure_score_by_default(num_threads):
    devset = make_devset(["ok-1", "ok-2", "judge-broken-1", "judge-broken-2"])
    ev = Evaluate(devset=devset, metric=judge_metric, num_threads=num_threads, max_errors=10)

    result = ev(EchoProgram())

    # Default behaviour is unchanged: a failed judge call counts as failure_score (0.0).
    assert result.score == 50.0
    assert result.failures == {"program": 0, "metric": 2, "unfinished": 0}


@pytest.mark.parametrize("num_threads", [1, 4])
def test_failure_score_none_leaves_failed_examples_out_of_the_average(num_threads):
    devset = make_devset(["ok-1", "ok-2", "judge-broken-1", "program-broken-1"])
    ev = Evaluate(devset=devset, metric=judge_metric, num_threads=num_threads, max_errors=10, failure_score=None)

    result = ev(EchoProgram())

    assert result.score == 100.0
    assert result.failures == {"program": 1, "metric": 1, "unfinished": 0}
    scores = {example.question: score for example, _, score in result.results}
    assert scores == {"ok-1": 1.0, "ok-2": 1.0, "judge-broken-1": None, "program-broken-1": None}


def test_failure_score_none_with_every_example_failed_gives_nan():
    devset = make_devset(["judge-broken-1", "judge-broken-2"])
    ev = Evaluate(devset=devset, metric=judge_metric, num_threads=1, max_errors=10, failure_score=None)

    result = ev(EchoProgram())

    assert result.score != result.score  # NaN
    assert result.failures == {"program": 0, "metric": 2, "unfinished": 0}


def test_no_failures_reports_zero_counts():
    devset = make_devset(["ok-1", "ok-2"])
    result = Evaluate(devset=devset, metric=judge_metric, num_threads=1)(EchoProgram())

    assert result.score == 100.0
    assert result.failures == {"program": 0, "metric": 0, "unfinished": 0}


def test_recovered_straggler_is_not_counted_as_a_failure():
    # A resubmitted straggler can raise on its first attempt and then succeed. The executor keeps
    # the first exception, but the example was scored, so it must not count as a failure.
    devset = make_devset(["ok-1", "ok-2"])
    real_execute = dspy.evaluate.evaluate.ParallelExecutor.execute

    def execute_with_recovered_failure(self, function, data):
        results = real_execute(self, function, data)
        self.exceptions_map[0] = RuntimeError("first attempt failed, resubmission succeeded")
        return results

    with mock.patch.object(dspy.evaluate.evaluate.ParallelExecutor, "execute", execute_with_recovered_failure):
        result = Evaluate(devset=devset, metric=judge_metric, num_threads=1)(EchoProgram())

    assert result.score == 100.0
    assert result.failures == {"program": 0, "metric": 0, "unfinished": 0}
