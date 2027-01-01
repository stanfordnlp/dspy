"""Optimizer compile loops with a fake LM: bootstrapping, proposing, evaluating, and bookkeeping.

These are the slowest benchmarks, so the train and validation sets stay small. Seeds are fixed and
everything runs on one thread, so each run does the same work.
"""

import pytest

import dspy
from dspy.teleprompt import (
    COPRO,
    GEPA,
    SIMBA,
    BootstrapFewShot,
    BootstrapFewShotWithOptuna,
    BootstrapFewShotWithRandomSearch,
    InferRules,
    KNNFewShot,
    MIPROv2,
)
from dspy.teleprompt.gepa import InstructionProposer
from dspy.utils.dummies import DummyVectorizer
from tests.benchmarks.utils import PlaceholderAdapter, cycling_lm


def make_set(n: int) -> list[dspy.Example]:
    return [dspy.Example(question=f"Question {i}?", answer="Paris").with_inputs("question") for i in range(n)]


def exact_match(example, prediction, trace=None, *args):
    return float(example.answer == prediction.answer)


def test_bootstrap_fewshot(benchmark):
    trainset = make_set(8)
    lm = cycling_lm([{"answer": "Paris"}])

    def compile_program():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            optimizer = BootstrapFewShot(metric=exact_match, max_bootstrapped_demos=4, max_labeled_demos=4)
            return optimizer.compile(dspy.Predict("question -> answer"), trainset=trainset)

    assert len(benchmark(compile_program).demos) == 4


def test_named_predictors_with_full_history(benchmark):
    # BootstrapFewShot looks up the teacher's predictors for every trainset example, after each module's
    # history has grown to `max_history_size` entries.
    program = dspy.ChainOfThought("question -> answer")
    for module in [program, program.predict]:
        module.history[:] = [{"prompt": f"Question {i}?"} for i in range(dspy.settings.max_history_size)]

    assert [name for name, _ in benchmark(program.named_predictors)] == ["predict"]


def test_bootstrap_random_search(benchmark):
    trainset, valset = make_set(8), make_set(8)
    lm = cycling_lm([{"answer": "Paris"}])

    def compile_program():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            optimizer = BootstrapFewShotWithRandomSearch(
                metric=exact_match, max_bootstrapped_demos=2, max_labeled_demos=2, num_candidate_programs=2, num_threads=1
            )
            return optimizer.compile(dspy.Predict("question -> answer"), trainset=trainset, valset=valset)

    assert len(benchmark(compile_program).candidate_programs) == 5  # zero-shot, labeled, unshuffled, and 2 random


def test_knn_fewshot_compile_and_call(benchmark):
    # KNNFewShot picks each call's demos by embedding similarity, then bootstraps from them.
    trainset = make_set(50)
    lm = cycling_lm([{"answer": "Paris"}])
    embedder = dspy.Embedder(DummyVectorizer(256), caching=False)

    def compile_and_call():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            program = KNNFewShot(k=3, trainset=trainset, vectorizer=embedder).compile(dspy.Predict("question -> answer"))
            return program(question="Question 7?")

    assert benchmark(compile_and_call).answer == "Paris"


@pytest.mark.extra  # needs optuna
def test_bootstrap_optuna(benchmark):
    trainset, valset = make_set(8), make_set(8)
    lm = cycling_lm([{"answer": "Paris"}])

    def compile_program():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            optimizer = BootstrapFewShotWithOptuna(
                metric=exact_match, max_bootstrapped_demos=2, max_labeled_demos=2, num_candidate_programs=3, num_threads=1
            )
            return optimizer.compile(dspy.Predict("question -> answer"), trainset=trainset, valset=valset, max_demos=2)

    assert len(benchmark(compile_program).demos) == 1


def test_infer_rules(benchmark):
    # Bootstraps demos, asks the LM for natural-language rules from them, and evaluates each candidate.
    trainset, valset = make_set(8), make_set(8)
    lm = cycling_lm([{"answer": "Paris"}])

    def compile_program():
        with dspy.context(lm=lm, adapter=PlaceholderAdapter()):
            optimizer = InferRules(metric=exact_match, num_candidates=2, num_rules=3, num_threads=1)
            return optimizer.compile(dspy.Predict("question -> answer"), trainset=trainset, valset=valset)

    assert "Paris" in benchmark(compile_program).signature.instructions


@pytest.mark.extra  # needs optuna
def test_miprov2(benchmark):
    trainset, valset = make_set(8), make_set(8)
    lm = cycling_lm([{"answer": "Paris"}])

    def compile_program():
        with dspy.context(lm=lm, adapter=PlaceholderAdapter()):
            optimizer = MIPROv2(metric=exact_match, auto=None, num_candidates=3, num_threads=1, seed=0)
            return optimizer.compile(
                dspy.ChainOfThought("question -> answer"),
                trainset=trainset,
                valset=valset,
                num_trials=3,
                max_bootstrapped_demos=2,
                max_labeled_demos=2,
                minibatch=False,
            )

    assert benchmark(compile_program).score == 100.0


def test_copro(benchmark):
    trainset = make_set(8)
    lm = cycling_lm([{"answer": "Paris"}])

    def compile_program():
        with dspy.context(lm=lm, adapter=PlaceholderAdapter()):
            optimizer = COPRO(metric=exact_match, breadth=3, depth=2)
            return optimizer.compile(
                dspy.Predict("question -> answer"),
                trainset=trainset,
                eval_kwargs={"num_threads": 1, "display_progress": False},
            )

    assert benchmark(compile_program).predictors()


def test_simba(benchmark):
    trainset = make_set(8)
    lm = cycling_lm([{"answer": "Paris"}])

    def compile_program():
        with dspy.context(lm=lm, adapter=PlaceholderAdapter()):
            optimizer = SIMBA(metric=exact_match, bsize=4, num_candidates=2, max_steps=2, num_threads=1)
            return optimizer.compile(dspy.Predict("question -> answer"), trainset=trainset, seed=0)

    assert benchmark(compile_program).predictors()


class ImprovableAdapter(PlaceholderAdapter):
    """Answers correctly only once the optimizer has rewritten the instruction to the placeholder text."""

    def parse(self, signature, completion):
        values = super().parse(signature, completion)
        if "answer" in values and signature.instructions != values["answer"]:
            values["answer"] = "I don't know"
        return values


def test_gepa(benchmark):
    trainset, valset = make_set(6), make_set(6)
    lm = cycling_lm([{"answer": "Paris"}])

    def metric(example, prediction, trace=None, pred_name=None, pred_trace=None):
        return dspy.Prediction(score=exact_match(example, prediction), feedback="Answer with the city only.")

    def compile_program():
        with dspy.context(lm=lm, adapter=ImprovableAdapter()):
            optimizer = GEPA(
                metric=metric,
                max_metric_calls=40,
                reflection_lm=lm,
                instruction_proposer=InstructionProposer(adapter=PlaceholderAdapter()),
                num_threads=1,
                seed=0,
            )
            return optimizer.compile(dspy.Predict("question -> answer"), trainset=trainset, valset=valset)

    # The proposer's placeholder instruction is the one that makes the program answer correctly.
    assert benchmark(compile_program).predictors()[0].signature.instructions == "Paris"
