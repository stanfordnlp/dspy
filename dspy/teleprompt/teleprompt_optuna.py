import warnings

from dspy.evaluate.evaluate import Evaluate
from dspy.teleprompt.teleprompt import Teleprompter

from .bootstrap import BootstrapFewShot
from .teleprompt import without_demos


def _import_optuna():
    try:
        import optuna
    except ModuleNotFoundError as exc:
        if exc.name == "optuna":
            raise ImportError(
                "BootstrapFewShotWithOptuna requires optional dependency 'optuna'. "
                "Install it with `pip install dspy[optuna]`."
            ) from exc
        raise
    return optuna


class BootstrapFewShotWithOptuna(Teleprompter):
    _supports_freezing = True

    def __init__(
        self,
        metric,
        teacher_settings=None,
        max_bootstrapped_demos=4,
        max_labeled_demos=16,
        max_rounds=1,
        num_candidate_programs=16,
        num_threads=None,
    ):
        warnings.warn(
            "BootstrapFewShotWithOptuna is deprecated in DSPy 3.6 and will be removed in DSPy 4.0. "
            "Use BootstrapFewShotWithRandomSearch for demo search, or MIPROv2 for Optuna-backed "
            "instruction and demo-set tuning; neither reproduces choosing one demo per predictor "
            "from a single bootstrapped program.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.metric = metric
        self.teacher_settings = teacher_settings or {}
        self.max_rounds = max_rounds
        self.num_threads = num_threads
        self.min_num_samples = 1
        self.max_num_samples = max_bootstrapped_demos
        self.num_candidate_sets = num_candidate_programs
        # self.max_num_traces = 1 + int(max_bootstrapped_demos / 2.0 * self.num_candidate_sets)

        # Semi-hacky way to get the parent class's _bootstrap function to stop early.
        # self.max_bootstrapped_demos = self.max_num_traces
        self.max_labeled_demos = max_labeled_demos

        print("Going to sample between", self.min_num_samples, "and", self.max_num_samples, "traces per predictor.")
        # print("Going to sample", self.max_num_traces, "traces in total.")
        print("Will attempt to train", self.num_candidate_sets, "candidate sets.")

    def objective(self, trial):
        program2 = without_demos(self.student)
        compiled = dict(self.compiled_teleprompter.named_trainable_predictors())
        for name, program2_predictor in program2.named_trainable_predictors():
            all_demos = compiled[name].demos
            demo_index = trial.suggest_int(f"demo_index_for_{name}", 0, len(all_demos) - 1)
            selected_demo = dict(all_demos[demo_index])
            program2_predictor.demos = [selected_demo]
        evaluate = Evaluate(
            devset=self.valset,
            metric=self.metric,
            num_threads=self.num_threads,
            display_table=False,
            display_progress=True,
        )
        result = evaluate(program2)
        trial.set_user_attr("program", program2)
        return result.score

    def compile(self, student, *, teacher=None, max_demos=None, trainset, valset=None):
        optuna = _import_optuna()
        self.trainset = trainset
        self.valset = valset or trainset
        self.student = without_demos(student)
        self.teacher = teacher.deepcopy() if teacher is not None else without_demos(student)
        max_demos = self.max_num_samples if max_demos is None else max_demos
        teleprompter_optimize = BootstrapFewShot(
            metric=self.metric,
            max_bootstrapped_demos=max_demos,
            max_labeled_demos=self.max_labeled_demos,
            teacher_settings=self.teacher_settings,
            max_rounds=self.max_rounds,
        )
        self.compiled_teleprompter = teleprompter_optimize.compile(
            self.student, teacher=self.teacher, trainset=self.trainset,
        )
        study = optuna.create_study(direction="maximize")
        study.optimize(self.objective, n_trials=self.num_candidate_sets)
        best_program = study.trials[study.best_trial.number].user_attrs["program"]
        print("Best score:", study.best_value)
        print("Best program:", best_program)
        return best_program
