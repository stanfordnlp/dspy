import random

from dspy.teleprompt.bootstrap_finetune import copy_program_with_lms
from dspy.teleprompt.teleprompt import Teleprompter


def without_demos(student):
    program = copy_program_with_lms(student)
    for _, predictor in program._trainable_predictors():
        predictor.demos = []
    return program


class LabeledFewShot(Teleprompter):
    _supports_freezing = True

    def __init__(self, k=16):
        self.k = k

    def compile(self, student, *, trainset, sample=True):
        self.student = without_demos(student)
        self.trainset = trainset

        if len(self.trainset) == 0:
            return self.student

        rng = random.Random(0)

        for _, predictor in self.student._trainable_predictors():
            if sample:
                predictor.demos = rng.sample(self.trainset, min(self.k, len(self.trainset)))
            else:
                predictor.demos = self.trainset[: min(self.k, len(self.trainset))]

        return self.student


# NOTE: I believe templatev2 keeps rdemos as long as they have the last field.
# This may change later, especially with the introduction of required vs optional fields.
# NOTE: Since we're relying on downstream code to handle the demos, this sampling may be sub-sampled.
