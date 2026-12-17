import pytest

import dspy
from dspy.teleprompt.teleprompt import Teleprompter


class DummyTeleprompter(Teleprompter):
    def __init__(self, param1: int, param2: str):
        super().__init__()
        self.param1 = param1
        self.param2 = param2

    def compile(self, student, *, trainset, teacher=None, valset=None, **kwargs):
        return student


def test_get_params():
    teleprompter = DummyTeleprompter(param1=1, param2="test")
    params = teleprompter.get_params()
    assert params == {"param1": 1, "param2": "test"}


def test_compile_checks_only_the_student():
    optimizer = DummyTeleprompter(1, "test")
    fixed = dspy.Predict("q -> a")
    fixed.freeze()
    with pytest.raises(ValueError, match="frozen student"):
        optimizer.compile(student=fixed, trainset=[])
    program = dspy.Module()
    assert optimizer.compile(program, teacher=fixed, trainset=[]) is program
    program.fixed = fixed
    with pytest.raises(ValueError, match="frozen submodules"):
        optimizer.compile(program, trainset=[])


def test_compile_override_does_not_inherit_freezing_support():
    class Supported(DummyTeleprompter):
        _supports_freezing = True

    class Override(Supported):
        def compile(self, student, *, trainset):
            for predictor in student.predictors():
                predictor.demos = trainset
            return student

    class DeclaredOverride(Override):
        _supports_freezing = True

        def compile(self, student, *, trainset):
            for predictor in student.trainable_predictors():
                predictor.demos = trainset
            return student

    program = dspy.Module()
    program.fixed = dspy.Predict("q -> a")
    program.free = dspy.Predict("q -> a")
    program.fixed.freeze()
    with pytest.raises(ValueError, match="Override does not support frozen submodules"):
        Override(1, "test").compile(program, trainset=["demo"])
    assert program.fixed.demos == []

    DeclaredOverride(1, "test").compile(program, trainset=["demo"])
    assert program.fixed.demos == []
    assert program.free.demos == ["demo"]
