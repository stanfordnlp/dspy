import logging
from collections import defaultdict
from typing import Any, Callable

import dspy
from dspy.adapters.base import Adapter
from dspy.adapters.utils import _get_adapter
from dspy.clients.lm import LM
from dspy.clients.utils_finetune import infer_data_format
from dspy.predict.predict import Predict
from dspy.primitives.example import Example
from dspy.primitives.module import Module
from dspy.teleprompt.bootstrap_trace import bootstrap_trace_data
from dspy.teleprompt.teleprompt import Teleprompter, copy_program_with_lms  # noqa: F401 (public import path)
from dspy.utils.callback import BaseCallback

logger = logging.getLogger(__name__)


# Tags each teacher Flex during training. Copies made by BestOfN or Refine keep the tag.
_FLEX_TAG = "_finetune_flex_tag"


class _FlexCalls(BaseCallback):
    """Maps trace entries added while a tagged Flex runs to that Flex's tag.

    A Flex's code runs in a sandbox, and each call it makes reaches the host trace as a new Predict.
    """

    def __init__(self):
        self.started = {}
        self.tags = {}

    def on_module_start(self, call_id, instance, inputs):
        trace = dspy.settings.trace
        tag = getattr(instance, _FLEX_TAG, None)
        if tag is not None and trace is not None:
            self.started[call_id] = (tag, trace, {id(entry) for entry in trace})

    def on_module_end(self, call_id, outputs, exception=None):
        if call_id not in self.started:
            return
        tag, trace, before = self.started.pop(call_id)
        for entry in trace:
            if id(entry) not in before:
                self.record(entry, tag)

    def record(self, entry, tag):
        if entry[0] is not None:
            self.tags.setdefault(id(entry[0]), tag)


class FinetuneTeleprompter(Teleprompter):
    def _training_targets(self, student):
        targets = dict(student.named_trainable_predictors())
        if self._optimizes_flex:
            from dspy.predict.flex import Flex

            # An editable Flex with its own LM trains that LM on the calls its code makes.
            targets |= {name: p for name, p in student._trainable_parameters() if isinstance(p, Flex) and p.lm}
        return targets

    def _training_owners(self, student, teachers):
        targets = self._training_targets(student)
        lms = {id(p.lm) for p in targets.values() if p.lm is not None}
        owners = {}
        for program in [student, *teachers]:
            editable = {id(p) for _, p in program._trainable_parameters()}
            for _, p in program.named_sub_modules(type_=Module):
                # An unbound frozen predictor calls the configured LM, which may be the one being trained.
                if id(p) not in editable and hasattr(p, "lm") and id(p.lm or dspy.settings.lm) in lms:
                    raise ValueError("Cannot train an LM shared with a frozen module.")
            for name, p in program.named_parameters():
                if name in targets:
                    owners[id(p)] = targets[name]
        return owners

    def __init__(
        self,
        train_kwargs: dict[str, Any] | dict[LM, dict[str, Any]] | None = None,
    ):
        self.train_kwargs: dict[LM, Any] = self.convert_to_lm_dict(train_kwargs or {})

    @staticmethod
    def convert_to_lm_dict(arg) -> dict[LM, Any]:
        non_empty_dict = arg and isinstance(arg, dict)
        if non_empty_dict and all(isinstance(k, LM) for k in arg.keys()):
            return arg
        # Default to using the same value for all LMs
        return defaultdict(lambda: arg)


class BootstrapFinetune(FinetuneTeleprompter):
    _supports_freezing = True
    _optimizes_flex = True

    def __init__(
        self,
        metric: Callable | None = None,
        multitask: bool = True,
        train_kwargs: dict[str, Any] | dict[LM, dict[str, Any]] | None = None,
        adapter: Adapter | dict[LM, Adapter] | None = None,
        exclude_demos: bool = False,
        num_threads: int | None = None,
    ):
        # TODO(feature): Inputs train_kwargs (a dict with string keys) and
        # adapter (Adapter) can depend on the LM they are used with. We are
        # takingthese as parameters for the time being. However, they can be
        # attached to LMs themselves -- an LM could know which adapter it should
        # be used with along with the train_kwargs. This will lead the only
        # required argument for LM.finetune() to be the train dataset.

        super().__init__(train_kwargs=train_kwargs)
        self.metric = metric
        self.multitask = multitask
        self.adapter: dict[LM, Adapter] = self.convert_to_lm_dict(adapter)
        self.exclude_demos = exclude_demos
        self.num_threads = num_threads

    def compile(
        self, student: Module, trainset: list[Example], teacher: Module | list[Module] | None = None
    ) -> Module:
        # TODO: Print statements can be converted to logger.info if we ensure
        # that the default DSPy logger logs info level messages in notebook
        # environments.
        logger.info("Preparing the student and teacher programs...")
        all_predictors_have_lms(student)

        logger.info("Bootstrapping data...")
        trace_data = []

        teachers = teacher if isinstance(teacher, list) else [teacher]
        teachers = [prepare_teacher(student, t) for t in teachers]
        owners = self._training_owners(student, teachers)
        targets = list(self._training_targets(student).values())
        num_threads = self.num_threads or dspy.settings.num_threads
        if not targets:
            raise ValueError("No trainable Predict, or Flex with an assigned LM, to fine-tune.")
        # Owned parameters other than predictors are the teachers' Flex modules.
        flexes = list({id(p): p for t in teachers for _, p in t.named_parameters() if id(p) in owners}.values())
        flexes = [p for p in flexes if not isinstance(p, Predict)]
        flex_calls = _FlexCalls()
        try:
            for tag, flex in enumerate(flexes):
                setattr(flex, _FLEX_TAG, tag)
            with dspy.context(callbacks=[*dspy.settings.callbacks, flex_calls]):
                for t in teachers:
                    data = bootstrap_trace_data(
                        program=t, dataset=trainset, metric=self.metric, num_threads=num_threads
                    )
                    # A teacher that is itself a Flex starts before its per-example trace exists.
                    if getattr(t, _FLEX_TAG, None) is not None:
                        for item in data:
                            for entry in item["trace"]:
                                flex_calls.record(entry, getattr(t, _FLEX_TAG))
                    trace_data += data
        finally:
            for flex in flexes:
                delattr(flex, _FLEX_TAG)
        owners |= {key: owners[id(flexes[tag])] for key, tag in flex_calls.tags.items()}

        logger.info("Preparing the train data...")
        key_to_data = {}
        for pred_ind, pred in enumerate(targets):
            data_pred_ind = None if self.multitask else pred_ind
            if pred.lm is None:
                raise ValueError(
                    f"Predictor {pred_ind} does not have an LM assigned. "
                    f"Please ensure the module's predictors have their LM set before fine-tuning. "
                    f"You can set it using: your_module.set_lm(your_lm)"
                )
            training_key = (pred.lm, data_pred_ind)

            if training_key not in key_to_data:
                train_data, data_format = self._prepare_finetune_data(
                    trace_data=trace_data,
                    lm=pred.lm,
                    owner_ids={
                        key for key, target in owners.items() if target.lm is pred.lm and (self.multitask or target is pred)
                    },
                )
                logger.info(f"Using {len(train_data)} data points for fine-tuning the model: {pred.lm.model}")
                finetune_kwargs = {
                    "lm": pred.lm,
                    "train_data": train_data,
                    "train_data_format": data_format,
                    "train_kwargs": self.train_kwargs[pred.lm],
                }
                key_to_data[training_key] = finetune_kwargs

        logger.info("Starting LM fine-tuning...")
        # TODO(feature): We could run batches of fine-tuning jobs in sequence
        # to avoid exceeding the number of threads.
        if len(key_to_data) > num_threads:
            raise ValueError(
                "BootstrapFinetune requires `num_threads` to be bigger than or equal to the number of fine-tuning "
                f"jobs. There are {len(key_to_data)} fine-tuning jobs to start, but the number of threads is: "
                f"{num_threads}! If the `multitask` flag is set to False, the number of fine-tuning jobs will "
                "be equal to the number of predictors in the student program. If the `multitask` flag is set to True, "
                "the number of fine-tuning jobs will be equal to: 1 if there is only a context LM, or the number of "
                "unique LMs attached to the predictors in the student program. In any case, the number of fine-tuning "
                "jobs will be less than or equal to the number of predictors."
            )
        logger.info(f"{len(key_to_data)} fine-tuning job(s) to start")
        key_to_lm = self.finetune_lms(key_to_data)

        logger.info("Updating the student program with the fine-tuned LMs...")
        for pred_ind, pred in enumerate(targets):
            data_pred_ind = None if self.multitask else pred_ind
            training_key = (pred.lm, data_pred_ind)
            finetuned_lm = key_to_lm[training_key]
            if isinstance(finetuned_lm, Exception):
                raise RuntimeError(f"Finetuned LM for predictor {pred_ind} failed.") from finetuned_lm
            pred.lm = finetuned_lm
            # TODO: What should the correct behavior be here? Should
            # BootstrapFinetune modify the prompt demos according to the
            # train data?
            if isinstance(pred, Predict):
                pred.demos = [] if self.exclude_demos else pred.demos

        logger.info("BootstrapFinetune has finished compiling the student program")
        student._mark_compiled()
        return student

    @staticmethod
    def finetune_lms(finetune_dict) -> dict[Any, LM]:
        num_jobs = len(finetune_dict)
        logger.info(f"Starting {num_jobs} fine-tuning job(s)...")
        # TODO(nit) Pass an identifier to the job so that we can tell the logs
        # coming from different fine-tune threads.

        key_to_job = {}
        for key, finetune_kwargs in finetune_dict.items():
            lm: LM = finetune_kwargs.pop("lm")
            # TODO: The following line is a hack. We should re-think how to free
            # up resources for fine-tuning. This might mean introducing a new
            # provider method (e.g. prepare_for_finetune) that can be called
            # before fine-tuning is started.
            logger.info(
                "Calling lm.kill() on the LM to be fine-tuned to free up resources. This won't have any effect if the "
                "LM is not running."
            )
            lm.kill()
            key_to_job[key] = lm.finetune(**finetune_kwargs)

        key_to_lm = {}
        for ind, (key, job) in enumerate(key_to_job.items()):
            result = job.result()
            if isinstance(result, Exception):
                raise result
            key_to_lm[key] = result
            job.thread.join()
            logger.info(f"Job {ind + 1}/{num_jobs} is done")

        return key_to_lm

    def _prepare_finetune_data(self, trace_data: list[dict[str, Any]], lm: LM, owner_ids: set[int] | None = None):
        # TODO(nit) Log dataset details/size; make logs nicer
        if self.metric:
            logger.info(f"Collected data for {len(trace_data)} examples")
            trace_data = [d for d in trace_data if d["score"]]
            logger.info(f"After filtering with the metric, {len(trace_data)} examples remain")

        data = []
        adapter = self.adapter[lm] if self.adapter[lm] is not None else _get_adapter()
        data_format = infer_data_format(adapter)
        for item in trace_data:
            for trace_pred_ind, (predictor, _, _) in enumerate(item["trace"]):
                if owner_ids is None or id(predictor) in owner_ids:
                    call_data = build_call_data_from_trace(
                        trace=item["trace"],
                        pred_ind=trace_pred_ind,
                        adapter=adapter,
                        exclude_demos=self.exclude_demos,
                    )
                    data.append(call_data)

        import random

        random.Random(0).shuffle(data)

        return data, data_format


# Note: Shared below are useful functions for preparing student/teacher programs
# Similar methods are implemented separately and used by other DSPy
# teleprompters. These can be moved to shared locations.
def build_call_data_from_trace(
    trace: list[dict],
    pred_ind: int,
    adapter: Adapter,
    exclude_demos: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    # Find data that's relevant to the predictor
    pred, inputs, outputs = trace[pred_ind]  # assuming that the order is kept

    demos = [] if exclude_demos else pred.demos
    call_data = adapter.format_finetune_data(
        signature=pred.signature,
        demos=demos,
        inputs=inputs,
        outputs=outputs,
    )
    return call_data


# # TODO(PR) check with team
# def bootstrap_trace_data_one_example(
#     example: Example,
#     program: Program,
#     metric: Optional[Callable] = None
# ) -> dict[str, Any]:
#     # Return a dict with the following keys:
#     #     example, prediction, trace, and score (if metric != None)
#     with dspy.context(trace=[]):
#         prediction = program(**example.inputs())
#         trace = dspy.settings.trace
#         score = metric(example, prediction, trace) if metric else None

#     data_dict = dict(
#         example=example,
#         prediction=prediction,
#         trace=trace,
#     )
#     if metric:
#         data_dict["score"] = score

#     return data_dict


# Note: Shared below are useful functions for preparing student/teacher programs
# Similar methods are implemented separately and used by other DSPy
# teleprompters. These can be moved to shared locations.
def all_predictors_have_lms(program: Module) -> bool:
    """Return True if all predictors in the program have an LM set."""
    return all(pred.lm for pred in program.predictors())


def assert_all_predictors_have_lms(program: Module, role: str = "program") -> None:
    """Raise ValueError if any predictor in the program has no LM set.

    This is the asserting counterpart of ``all_predictors_have_lms``, for callers
    that require every predictor to carry an LM before compiling. Calling the
    predicate on its own validates nothing, since its result is easy to drop.

    Args:
        program: Program whose predictors should all have an LM set.
        role: How to refer to the program in the error message, e.g. ``"student"``.

    Raises:
        ValueError: If at least one predictor has no LM set.
    """
    named = list(program.named_predictors())
    missing = [name for name, pred in named if not pred.lm]
    if missing:
        raise ValueError(
            f"The {role} program must have a language model set on every predictor, "
            f"but these have none: {missing}. "
            f"Assign an LM to them; `{role}.set_lm(lm)` sets every predictor and "
            f"overwrites LMs that are already set."
        )


def prepare_teacher(student: Module, teacher: Module | None = None) -> Module:
    if teacher is None:
        return student

    # Ensuring that the student and teacher are structurally equivalent
    assert_structural_equivalency(student, teacher)

    # Ensuring that the student and teacher programs do not share predictors
    assert_no_shared_predictor(student, teacher)

    return teacher


def assert_structural_equivalency(program1: object, program2: object):
    assert isinstance(program1, Module)
    assert isinstance(program2, Module)

    num1 = len(program1.predictors())
    num2 = len(program2.predictors())
    err = f"Structurally equivalent programs must have the same number of predictors. The number of predictors for the two modules do not match: {num1} != {num2}"
    assert num1 == num2, err

    pzip = zip(program1.named_predictors(), program2.named_predictors(), strict=False)
    for ind, ((name1, pred1), (name2, pred2)) in enumerate(pzip):
        err = f"Program predictor names must match at  corresponding indices for structural equivalency. The predictor names for the programs do not match at index {ind}: '{name1}' != '{name2}'"
        assert name1 == name2, err
        assert isinstance(pred1, Predict)
        assert isinstance(pred2, Predict)


def assert_no_shared_predictor(program1: Module, program2: Module):
    id_to_name1 = {id(p): n for n, p in program1.named_predictors()}
    id_to_name2 = {id(p): n for n, p in program2.named_predictors()}
    shared_ids = set(id_to_name1.keys()) & set(id_to_name2.keys())

    pred_names = ", ".join(id_to_name1[id] for id in shared_ids)
    err = f"The programs share the following predictor(s) with each other: {pred_names}"
    assert not shared_ids, err


def get_unique_lms(program: Module) -> list[LM]:
    lms = [pred.lm for pred in program.predictors()]
    return list(set(lms))


def launch_lms(program: Module):
    lms = get_unique_lms(program)
    for lm in lms:
        lm.launch()


def kill_lms(program: Module):
    lms = get_unique_lms(program)
    for lm in lms:
        lm.kill()
