import inspect
import logging
import math
import random
from dataclasses import dataclass
from typing import Any, Literal, Optional, Protocol, Union

from gepa import GEPAResult
from gepa.core.adapter import ProposalFn
from gepa.proposer.reflective_mutation.base import ReflectionComponentSelector

from dspy.clients.lm import LM
from dspy.primitives import Example, Module, Prediction
from dspy.teleprompt.gepa.gepa_utils import (
    CodeProposalFn,
    DspyAdapter,
    DSPyTrace,
    PredictorFeedbackFn,
    ScoreWithFeedback,
)
from dspy.teleprompt.teleprompt import Teleprompter

logger = logging.getLogger(__name__)

AUTO_RUN_SETTINGS = {
    "light": {"n": 6},
    "medium": {"n": 12},
    "heavy": {"n": 18},
}

DEFAULT_REFLECTION_MINIBATCH_SIZE = 3
LEGACY_AUTO_BUDGET_MINIBATCH_SIZE = 35

# GEPA evaluates a merge candidate on up to five validation examples before
# deciding whether to run its full validation evaluation.
MERGE_MINIBATCH_SIZE = 5


class GEPAFeedbackMetric(Protocol):
    def __call__(
        self,
        gold: Example,
        pred: Prediction,
        trace: Optional["DSPyTrace"],
        pred_name: str | None,
        pred_trace: Optional["DSPyTrace"],
        program_trace: Optional["DSPyTrace"] = None,
    ) -> Union[float, "ScoreWithFeedback"]:
        """
        This function is called with the following arguments:
        - gold: The gold example.
        - pred: The predicted output.
        - trace: Optional. The trace of the program's execution.
        - pred_name: Optional. The name of the target predictor currently being optimized by GEPA, for which
            the feedback is being requested.
        - pred_trace: Optional. The trace of the target predictor's execution GEPA is seeking feedback for.
        - program_trace: Optional. The full execution trace of the program, supplied at scoring time when a
            `dspy.Flex` submodule is being optimized. Declare this parameter to score against how an answer was
            produced (e.g. `len(program_trace)` as an LM-call count), rather than only whether it was correct.
            Unlike `trace`, it is populated during candidate *scoring*.

        Note the `pred_name` and `pred_trace` arguments. During optimization, GEPA will call the metric to obtain
        feedback for individual predictors being optimized. GEPA provides the name of the predictor in `pred_name`
        and the sub-trace (of the trace) corresponding to the predictor in `pred_trace`.
        If available at the predictor level, the metric should return dspy.Prediction(score: float, feedback: str)
        corresponding to the predictor.
        If not available at the predictor level, the metric can also return a text feedback at the program level
        (using just the gold, pred and trace).
        If no feedback is returned, GEPA will use a simple text feedback consisting of just the score:
        f"This trajectory got a score of {score}."
        """
        ...


@dataclass(frozen=True)
class DspyGEPAResult:
    """
    Additional data related to the GEPA run.

    Fields:
    - candidates: list of proposed candidates (compiled DSPy modules)
    - parents: lineage info; for each candidate i, parents[i] is a list of parent indices or None
    - val_aggregate_scores: per-candidate aggregate score on the validation set (higher is better)
    - val_subscores: per-candidate scores keyed by validation instance id
    - per_val_instance_best_candidates: for each val instance id, a set of candidate indices achieving the best score
    - discovery_eval_counts: Budget (number of metric calls / rollouts) consumed up to the discovery of each candidate
    - val_aggregate_subscores: per-candidate objective scores aggregated over the validation set
    - per_objective_best_candidates: candidate indices achieving the best score for each objective
    - objective_pareto_front: highest score achieved for each objective

    - total_metric_calls: total number of metric calls made across the run
    - num_full_val_evals: number of full validation evaluations performed
    - log_dir: where artifacts were written (if any)
    - seed: RNG seed for reproducibility (if known)

    - best_idx: candidate index with the highest val_aggregate_scores
    - best_candidate: the compiled DSPy module for best_idx
    """

    # Data about the proposed candidates
    candidates: list[Module]
    parents: list[list[int | None]]
    val_aggregate_scores: list[float]
    val_subscores: list[dict[Any, float]]
    per_val_instance_best_candidates: dict[Any, set[int]]
    discovery_eval_counts: list[int]

    # Optional data
    best_outputs_valset: dict[Any, list[tuple[int, Prediction]]] | None = None

    # Optimization metadata
    total_metric_calls: int | None = None
    num_full_val_evals: int | None = None
    log_dir: str | None = None
    seed: int | None = None

    # Multi-objective data
    val_aggregate_subscores: list[dict[str, float]] | None = None
    per_objective_best_candidates: dict[str, set[int]] | None = None
    objective_pareto_front: dict[str, float] | None = None

    @property
    def best_idx(self) -> int:
        scores = self.val_aggregate_scores
        return max(range(len(scores)), key=lambda i: scores[i])

    @property
    def best_candidate(self) -> Module:
        return self.candidates[self.best_idx]

    @property
    def highest_score_achieved_per_val_task(self) -> dict[Any, float]:
        return {
            val_id: self.val_subscores[list(self.per_val_instance_best_candidates[val_id])[0]][val_id]
            for val_id in self.per_val_instance_best_candidates
        }

    @staticmethod
    def _candidate_components(cand: Module) -> dict[str, str]:
        """The candidate's optimized components. It can be either instruction text per predictor, or
        the full `module_src` of each `dspy.Flex` submodule under its parameter path."""
        from dspy.teleprompt.gepa.gepa_flex_utils import enumerate_flex_submodules

        components = {name: pred.signature.instructions for name, pred in cand.named_predictors()}
        for path, flex in enumerate_flex_submodules(cand).items():
            components[path] = flex.module_src
        return components

    def to_dict(self) -> dict[str, Any]:
        cands = [self._candidate_components(cand) for cand in self.candidates]

        return dict(
            candidates=cands,
            parents=self.parents,
            val_aggregate_scores=self.val_aggregate_scores,
            best_outputs_valset=self.best_outputs_valset,
            val_subscores=self.val_subscores,
            per_val_instance_best_candidates={
                val_id: list(s) for val_id, s in self.per_val_instance_best_candidates.items()
            },
            val_aggregate_subscores=self.val_aggregate_subscores,
            per_objective_best_candidates=(
                {objective: list(s) for objective, s in self.per_objective_best_candidates.items()}
                if self.per_objective_best_candidates is not None
                else None
            ),
            objective_pareto_front=self.objective_pareto_front,
            discovery_eval_counts=self.discovery_eval_counts,
            total_metric_calls=self.total_metric_calls,
            num_full_val_evals=self.num_full_val_evals,
            log_dir=self.log_dir,
            seed=self.seed,
            best_idx=self.best_idx,
        )

    @staticmethod
    def from_gepa_result(gepa_result: "GEPAResult", adapter: "DspyAdapter") -> "DspyGEPAResult":
        return DspyGEPAResult(
            candidates=[adapter.build_program(c) for c in gepa_result.candidates],
            parents=gepa_result.parents,
            val_aggregate_scores=gepa_result.val_aggregate_scores,
            best_outputs_valset=gepa_result.best_outputs_valset,
            val_subscores=gepa_result.val_subscores,
            per_val_instance_best_candidates=gepa_result.per_val_instance_best_candidates,
            discovery_eval_counts=gepa_result.discovery_eval_counts,
            val_aggregate_subscores=gepa_result.val_aggregate_subscores,
            per_objective_best_candidates=gepa_result.per_objective_best_candidates,
            objective_pareto_front=gepa_result.objective_pareto_front,
            total_metric_calls=gepa_result.total_metric_calls,
            num_full_val_evals=gepa_result.num_full_val_evals,
            log_dir=gepa_result.run_dir,
            seed=gepa_result.seed,
        )


class GEPA(Teleprompter):
    """
    GEPA is an evolutionary optimizer, which uses reflection to evolve text components
    of complex systems. GEPA is proposed in the paper [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457).
    The GEPA optimization engine is provided by the `gepa` package, available from [https://github.com/gepa-ai/gepa](https://github.com/gepa-ai/gepa).

    GEPA captures full traces of the DSPy module's execution, identifies the parts of the trace
    corresponding to a specific predictor, and reflects on the behaviour of the predictor to
    propose a new instruction for the predictor. GEPA allows users to provide textual feedback
    to the optimizer, which is used to guide the evolution of the predictor. The textual feedback
    can be provided at the granularity of individual predictors, or at the level of the entire system's
    execution.

    To provide feedback to the GEPA optimizer, implement a metric as follows:
    ```
    def metric(
        gold: Example,
        pred: Prediction,
        trace: Optional[DSPyTrace] = None,
        pred_name: Optional[str] = None,
        pred_trace: Optional[DSPyTrace] = None,
        program_trace: Optional[DSPyTrace] = None,
    ) -> float | ScoreWithFeedback:
        \"""
        This function is called with the following arguments:
        - gold: The gold example.
        - pred: The predicted output.
        - trace: Optional. The trace of the program's execution.
        - pred_name: Optional. The name of the target predictor currently being optimized by GEPA, for which
            the feedback is being requested.
        - pred_trace: Optional. The trace of the target predictor's execution GEPA is seeking feedback for.
        - program_trace: Optional. The program's execution trace, supplied at scoring time when a `dspy.Flex`
            submodule is being optimized. Declare it to score against how the answer was produced (e.g. an
            LM-call penalty). Defaults to None.

        Note the `pred_name` and `pred_trace` arguments. During optimization, GEPA will call the metric to obtain
        feedback for individual predictors being optimized. GEPA provides the name of the predictor in `pred_name`
        and the sub-trace (of the trace) corresponding to the predictor in `pred_trace`.
        If available at the predictor level, the metric should return dspy.Prediction(score=..., feedback=...) corresponding
        to the predictor.
        If not available at the predictor level, the metric can also return a text feedback at the program level
        (using just the gold, pred and trace).
        If no feedback is returned, GEPA will use a simple text feedback consisting of just the score:
        f"This trajectory got a score of {score}."
        \"""
        ...
    ```

    GEPA can also be used as a batch inference-time search strategy, by passing `valset=trainset, track_stats=True, track_best_outputs=True`, and using the
    `detailed_results` attribute of the optimized program (returned by `compile`) to get the Pareto frontier of the batch. `optimized_program.detailed_results.best_outputs_valset` will contain the best outputs for each task in the batch.

    Examples:
    ```
    gepa = GEPA(metric=metric, reflection_lm=reflection_lm, auto="light", track_stats=True)
    batch_of_tasks = [dspy.Example(...) for task in tasks]
    new_prog = gepa.compile(student, trainset=trainset, valset=batch_of_tasks)
    candidate_scores = new_prog.detailed_results.val_aggregate_scores
    # candidate_scores contains one aggregate validation score per candidate, not per task.
    ```

    Args:
        metric: The metric function to use for feedback and evaluation.
        auto: The auto budget to use for the run. Options: "light", "medium", "heavy".
        max_full_evals: The maximum number of full evaluations to perform.
        max_metric_calls: The maximum number of metric calls to perform.
        reflection_minibatch_size: The number of examples to use for reflection in a single GEPA step. Default is 3.
        candidate_selection_strategy: The strategy to use for candidate selection. Default is "pareto",
            which stochastically selects candidates from the Pareto frontier of all validation scores.
            Options: "pareto", "current_best".
        reflection_lm: The language model to use for reflection. Required parameter. GEPA benefits from
            a strong reflection model. Consider using `dspy.LM(model='gpt-5', temperature=1.0, max_tokens=32000)`
            for optimal performance.
        skip_perfect_score: Whether to skip examples with perfect scores during reflection. Default is True.
        instruction_proposer: The proposer that writes new instructions, implementing GEPA's ProposalFn
            protocol. **Default: None** - builds `InstructionProposer()` from `dspy.teleprompt.gepa`, the
            built-in proposer. It asks the reflection LM for a new instruction through `dspy.Predict` with
            a `JSONAdapter`, using GEPA's standard reflection prompt, and sends `dspy.Image` and other
            `dspy.Type` inputs to the reflection LM as structured content.

            To configure the built-in proposer, pass an `InstructionProposer(...)` instance. Its options:
            - `skills`: reference material (skill files, directories with `SKILL.md`, or inline text)
              shown to the reflection LM
            - `additional_instructions`: guidance applied to every proposal
            - `base_instructions`: replaces the reflection prompt
            - `max_chars`: character limit validated with Pydantic after one compression attempt;
              an oversized result raises instead of being returned or truncated
            - `truncate_history_outputs`: shorten long tool results in `dspy.History` inputs and long outputs in
              `REPLHistory` inputs before rendering
            - `adapter`: the adapter for the proposer's own LM calls (default `JSONAdapter()`)

            See documentation on instruction proposers
            [here](https://dspy.ai/api/optimizers/GEPA/GEPA_Advanced/#custom-instruction-proposers).

            Implement a custom ProposalFn only for needs the built-in options do not cover, such as
            coupled updates of several components or runtime access to external knowledge.

            Note: When both instruction_proposer and reflection_lm are set, the instruction_proposer is called
            in the reflection_lm context. However, reflection_lm is optional when using a custom instruction_proposer.
            Custom instruction proposers can invoke their own LLMs if needed.
        code_proposer: Optional custom proposer for `dspy.Flex` code components, implementing the
            `CodeProposalFn` protocol from `dspy.teleprompt.gepa.gepa_utils`.
            **Default: None** - Uses the built-in code proposer, which rewrites each Flex
            submodule's full `module_src` from the failing examples and feedback.

            A custom code proposer is called once per reflection round with the code components to
            update, the current candidate, the reflective dataset, and per-component task
            descriptions (the rendered Flex signature) and context blurbs (available tools and
            style notes). It must return a complete replacement `dspy.Module` subclass source per
            component. It is invoked inside the reflection_lm context, so predictors it creates
            use the reflection LM unless it selects a different one with `dspy.context(lm=...)`.
            Unlike instruction_proposer, it does not satisfy the requirement for a reflection
            provider: GEPA still requires reflection_lm or instruction_proposer to be set.

            Only Flex components are routed to it; regular predictors keep going to
            instruction_proposer (or the default instruction proposer). This parameter has no
            effect on programs without `dspy.Flex` submodules.
        component_selector: Custom component selector implementing the [ReflectionComponentSelector](https://github.com/gepa-ai/gepa/blob/main/src/gepa/proposer/reflective_mutation/base.py) protocol,
            or a string specifying a built-in selector strategy. Controls which components (predictors) are selected
            for optimization at each iteration. Defaults to 'round_robin' strategy which cycles through components
            one at a time. Available string options: 'round_robin' (cycles through components sequentially),
            'all' (selects all components for simultaneous optimization). Custom selectors can implement strategies
            using LLM-driven selection logic based on optimization state and trajectories.
            See [gepa component selectors](https://github.com/gepa-ai/gepa/blob/main/src/gepa/strategies/component_selector.py)
            for available built-in selectors and the ReflectionComponentSelector protocol for implementing custom selectors.
        add_format_failure_as_feedback: Whether to add format failures as feedback. Default is False.
        use_merge: Whether to use merge-based optimization. Default is True.
        max_merge_invocations: The maximum number of merge invocations to perform. Default is 5.
        num_threads: The total number of threads available for candidate and example evaluation. Multi-proposal
            candidate evaluations share this budget. Optional.
        timeout: Seconds after which a slow example may be started a second time while the first copy is still
            running. Both copies can make LM calls. Set it to `0` to start each example only once, or raise it
            for slow programs. Default is 120.
        failure_score: The score to assign to failed examples. Default is 0.0.
        perfect_score: The maximum score achievable by the metric. Default is 1.0. Used by GEPA
            to determine if all examples in a minibatch are perfect.
        log_dir: The directory to save the logs. GEPA saves elaborate logs, along with all candidate
            programs, in this directory. Running GEPA with the same `log_dir` will resume the run
            from the last checkpoint.
        track_stats: Whether to return detailed results and all proposed programs in the `detailed_results`
            attribute of the optimized program. Default is False.
        use_wandb: Whether to use wandb for logging. Default is False.
        wandb_api_key: The API key to use for wandb. If not provided, wandb will use the API key
            from the environment variable `WANDB_API_KEY`.
        wandb_init_kwargs: Additional keyword arguments to pass to `wandb.init`.
        track_best_outputs: Whether to track the best outputs on the validation set. track_stats must
            be True if track_best_outputs is True. The optimized program's `detailed_results.best_outputs_valset`
            will contain the best outputs for each task in the validation set.
        warn_on_score_mismatch: GEPA (currently) expects the metric to return the same module-level score when
            called with and without the pred_name. This flag (defaults to True) determines whether a warning is
            raised if a mismatch in module-level and predictor-level score is detected.
        seed: The random seed to use for reproducibility. Default is 0.
        gepa_kwargs: (Optional) Additional keyword arguments to pass directly to [gepa.optimize](https://github.com/gepa-ai/gepa/blob/main/src/gepa/api.py).
            Useful for accessing advanced GEPA features not directly exposed through DSPy's GEPA interface.

            Available parameters:
            - batch_sampler: Strategy for selecting training examples. Can be a [BatchSampler](https://github.com/gepa-ai/gepa/blob/main/src/gepa/strategies/batch_sampler.py) instance or a string
              ('epoch_shuffled'). Defaults to 'epoch_shuffled'. Only valid when reflection_minibatch_size is None.
              In auto mode, DSPy uses the sampler's `minibatch_size` attribute for budget estimation when
              available. Otherwise, it uses the legacy estimate of 35 and logs a warning.
            - merge_val_overlap_floor: Minimum number of shared validation ids required between parents before
              attempting a merge subsample. Only relevant when using `val_evaluation_policy` other than 'full_eval'.
              Default is 5.
            - stop_callbacks: Optional stopper(s) that return True when optimization should stop. Can be a single
              [StopperProtocol](https://github.com/gepa-ai/gepa/blob/main/src/gepa/utils/stop_condition.py) or a list of StopperProtocol instances.
              Examples: [FileStopper](https://github.com/gepa-ai/gepa/blob/main/src/gepa/utils/stop_condition.py),
              [TimeoutStopCondition](https://github.com/gepa-ai/gepa/blob/main/src/gepa/utils/stop_condition.py),
              [SignalStopper](https://github.com/gepa-ai/gepa/blob/main/src/gepa/utils/stop_condition.py),
              [NoImprovementStopper](https://github.com/gepa-ai/gepa/blob/main/src/gepa/utils/stop_condition.py),
              or custom stopping logic. Note: This overrides the default
              max_metric_calls stopping condition.
            - use_cloudpickle: Use cloudpickle instead of pickle for serialization. Can be helpful when the
              serialized state contains dynamically generated DSPy signatures. Default is False.
            - val_evaluation_policy: Strategy controlling which validation ids to score each iteration. Can be
              'full_eval' (evaluate every id each time) or an [EvaluationPolicy](https://github.com/gepa-ai/gepa/blob/main/src/gepa/strategies/eval_policy.py) instance. Default is 'full_eval'.
            - use_mlflow: If True, enables MLflow integration to log optimization progress.
              MLflow can be used alongside Weights & Biases (WandB).
            - mlflow_tracking_uri: The tracking URI to use for MLflow (when use_mlflow=True).
            - mlflow_experiment_name: The experiment name to use for MLflow (when use_mlflow=True).
            - sampling_strategy, selection_strategy, acceptance_criterion: GEPA 0.1.4 proposal controls.
              DSPy evaluates proposal candidates concurrently within the `num_threads` budget.
            - wandb_attach_existing, mlflow_attach_existing, tracking_key_prefix: GEPA 0.1.4 tracking controls.

            `max_reflection_cost` is not supported yet because DSPy LMs do not expose the cumulative cost
            interface GEPA requires. Passing it raises an error instead of silently ignoring the budget.

            Note: Parameters already handled by DSPy's GEPA class will be overridden by the direct parameters
            and should not be passed through gepa_kwargs.

    Note:
        Budget Configuration: Exactly one of `auto`, `max_full_evals`, or `max_metric_calls` must be provided.
        The `auto` parameter provides preset configurations: "light" for quick experimentation, "medium" for
        balanced optimization, and "heavy" for thorough optimization.

        Reflection Configuration: Provide `reflection_lm` or a custom `instruction_proposer`.
        When provided, `reflection_lm` should be a strong language model.
        GEPA performs best with models like `dspy.LM(model='gpt-5', temperature=1.0, max_tokens=32000)`.
        The reflection process analyzes failed examples to generate feedback for program improvement.

        Merge Configuration: GEPA can merge successful program variants using `use_merge=True`.
        The `max_merge_invocations` parameter controls how many merge attempts are made during optimization.

        Evaluation Configuration: `num_threads` controls total evaluation concurrency and is shared across
        candidates in multi-proposal batches. The `failure_score` and `perfect_score` parameters help GEPA
        understand your metric's range and optimize accordingly.

        Logging Configuration: Set `log_dir` to save detailed logs and enable checkpoint resuming.
        Use `track_stats=True` to access detailed optimization results via the `detailed_results` attribute.
        Enable `use_wandb=True` for experiment tracking and visualization.

        Reproducibility: Set `seed` to ensure consistent results across runs with the same configuration.
    """

    def __init__(
        self,
        metric: GEPAFeedbackMetric,
        *,
        # Budget configuration
        auto: Literal["light", "medium", "heavy"] | None = None,
        max_full_evals: int | None = None,
        max_metric_calls: int | None = None,
        # Reflection configuration
        reflection_minibatch_size: int = DEFAULT_REFLECTION_MINIBATCH_SIZE,
        candidate_selection_strategy: Literal["pareto", "current_best"] = "pareto",
        reflection_lm: LM | None = None,
        skip_perfect_score: bool = True,
        add_format_failure_as_feedback: bool = False,
        instruction_proposer: "ProposalFn | None" = None,
        code_proposer: "CodeProposalFn | None" = None,
        component_selector: "ReflectionComponentSelector | str" = "round_robin",
        # Merge-based configuration
        use_merge: bool = True,
        max_merge_invocations: int | None = 5,
        # Evaluation configuration
        num_threads: int | None = None,
        timeout: float = 120,
        failure_score: float = 0.0,
        perfect_score: float = 1.0,
        # Logging
        log_dir: str | None = None,
        track_stats: bool = False,
        use_wandb: bool = False,
        wandb_api_key: str | None = None,
        wandb_init_kwargs: dict[str, Any] | None = None,
        track_best_outputs: bool = False,
        warn_on_score_mismatch: bool = True,
        use_mlflow: bool = False,
        # Reproducibility
        seed: int | None = 0,
        # GEPA passthrough kwargs
        gepa_kwargs: dict | None = None,
    ):
        try:
            inspect.signature(metric).bind(None, None, None, None, None)
        except TypeError as e:
            raise TypeError(
                "GEPA metric must accept five arguments: (gold, pred, trace, pred_name, pred_trace). "
                "See https://dspy.ai/api/optimizers/GEPA for details."
            ) from e

        self.metric_fn = metric

        # Budget configuration
        assert (max_metric_calls is not None) + (max_full_evals is not None) + (auto is not None) == 1, (
            "Exactly one of max_metric_calls, max_full_evals, auto must be set. "
            f"You set max_metric_calls={max_metric_calls}, "
            f"max_full_evals={max_full_evals}, "
            f"auto={auto}."
        )
        self.auto = auto
        self.max_full_evals = max_full_evals
        self.max_metric_calls = max_metric_calls

        # Reflection configuration
        self.reflection_minibatch_size = reflection_minibatch_size
        self.candidate_selection_strategy = candidate_selection_strategy

        assert reflection_lm is not None or instruction_proposer is not None, (
            "GEPA requires a reflection language model, or custom instruction proposer to be provided. "
            "Typically, you can use `dspy.LM(model='gpt-5', temperature=1.0, max_tokens=32000)` to get a good reflection model. "
            "Reflection LM is used by GEPA to reflect on the behavior of the program and propose new instructions, and will benefit from a strong model. "
        )

        self.reflection_lm = reflection_lm
        self.skip_perfect_score = skip_perfect_score
        self.add_format_failure_as_feedback = add_format_failure_as_feedback

        # Merge-based configuration
        self.use_merge = use_merge
        self.max_merge_invocations = max_merge_invocations

        # Evaluation Configuration
        self.num_threads = num_threads
        self.timeout = timeout
        self.failure_score = failure_score
        self.perfect_score = perfect_score

        # Logging configuration
        self.log_dir = log_dir
        self.track_stats = track_stats
        self.use_wandb = use_wandb
        self.wandb_api_key = wandb_api_key
        self.wandb_init_kwargs = wandb_init_kwargs
        self.warn_on_score_mismatch = warn_on_score_mismatch
        self.use_mlflow = use_mlflow

        if track_best_outputs:
            assert track_stats, "track_stats must be True if track_best_outputs is True."
        self.track_best_outputs = track_best_outputs

        # Reproducibility
        self.seed = seed

        self.custom_instruction_proposer = instruction_proposer
        self.custom_code_proposer = code_proposer
        self.component_selector = component_selector
        self.gepa_kwargs = gepa_kwargs or {}

        if self.gepa_kwargs.get("max_reflection_cost") is not None:
            raise ValueError("max_reflection_cost is not supported by dspy.GEPA yet.")

        if "reflection_prompt_template" in self.gepa_kwargs:
            raise ValueError(
                "reflection_prompt_template cannot be passed via gepa_kwargs when using dspy.GEPA. "
                "DspyAdapter implements its own propose_new_texts, so reflection_prompt_template is unused. "
                "To customize the reflection prompt, pass "
                "instruction_proposer=InstructionProposer(base_instructions=...) instead."
            )

    def _resolve_auto_budget_minibatch_size(self) -> int:
        """Resolve the minibatch-size estimate used by the automatic budget."""
        if self.reflection_minibatch_size is not None:
            return self.reflection_minibatch_size

        batch_sampler = self.gepa_kwargs.get("batch_sampler", "epoch_shuffled")
        if isinstance(batch_sampler, str) and batch_sampler == "epoch_shuffled":
            return DEFAULT_REFLECTION_MINIBATCH_SIZE

        sampler_minibatch_size = getattr(batch_sampler, "minibatch_size", None)
        if (
            isinstance(sampler_minibatch_size, int)
            and not isinstance(sampler_minibatch_size, bool)
            and sampler_minibatch_size > 0
        ):
            return sampler_minibatch_size

        logger.warning(
            "Could not infer the minibatch size from the custom GEPA batch sampler. "
            f"Using the legacy auto-budget estimate of {LEGACY_AUTO_BUDGET_MINIBATCH_SIZE}. "
            "Set max_metric_calls explicitly for precise budget control."
        )
        return LEGACY_AUTO_BUDGET_MINIBATCH_SIZE

    def auto_budget(
        self,
        num_preds: int,
        num_candidates: int,
        valset_size: int,
        minibatch_size: int | None = None,
        full_eval_steps: int = 5,
    ) -> int:
        """Estimate a metric-call budget for the current GEPA optimization loop.

        Each reflective proposal evaluates both its parent and child on the
        reflection minibatch. Candidates that pass the minibatch acceptance
        check are then evaluated on the full validation set. The auto modes use
        ``num_candidates`` as the number of such full evaluations to reserve and
        retain the existing component-aware heuristic for the number of proposal
        trials. Enabled merge invocations reserve their five-example screening
        evaluation and a full validation evaluation as well.

        The result is an allocation rather than an exact prediction: rejected
        proposals do not consume a full validation evaluation, while custom GEPA
        sampling or evaluation policies passed through ``gepa_kwargs`` can have
        different costs.

        ``minibatch_size`` retains the name used by the original public API. If
        omitted, the effective reflection minibatch size is resolved from this
        optimizer's configuration. ``full_eval_steps`` is retained and validated
        for backward compatibility, but no longer affects the budget because GEPA
        does not perform periodic full evaluations.
        """
        reflection_minibatch_size = (
            minibatch_size if minibatch_size is not None else self._resolve_auto_budget_minibatch_size()
        )
        max_merge_invocations = self.max_merge_invocations if self.use_merge else 0

        if num_preds < 1:
            raise ValueError("num_preds must be >= 1.")
        if num_candidates < 1:
            raise ValueError("num_candidates must be >= 1.")
        if valset_size < 0:
            raise ValueError("valset_size must be >= 0.")
        if reflection_minibatch_size < 1:
            raise ValueError("minibatch_size must be >= 1.")
        if full_eval_steps < 1:
            raise ValueError("full_eval_steps must be >= 1.")
        if max_merge_invocations is None:
            raise ValueError(
                "auto budget requires a concrete max_merge_invocations when merge is enabled. "
                "Set max_merge_invocations, disable merge, or set max_metric_calls instead."
            )
        if max_merge_invocations < 0:
            raise ValueError("max_merge_invocations must be >= 0.")

        num_trials = int(max(2 * (num_preds * 2) * math.log2(num_candidates), 1.5 * num_candidates))

        # The seed candidate is evaluated once on the full validation set.
        total = valset_size

        # A reflective proposal evaluates the parent and child on the same minibatch.
        total += num_trials * 2 * reflection_minibatch_size

        # Reserve full validation evaluations for the target number of accepted candidates.
        total += num_candidates * valset_size

        # Each accepted merge uses a five-example screening evaluation followed by full validation.
        total += max_merge_invocations * (MERGE_MINIBATCH_SIZE + valset_size)
        return total

    def compile(
        self,
        student: Module,
        *,
        trainset: list[Example],
        teacher: Module | None = None,
        valset: list[Example] | None = None,
    ) -> Module:
        """
        GEPA uses the trainset to perform reflective updates to the prompt, but uses the valset for tracking Pareto scores.
        If no valset is provided, GEPA will use the trainset for both.

        Parameters:
        - student: The student module to optimize.
        - trainset: The training set to use for reflective updates.
        - valset: The validation set to use for tracking Pareto scores. If not provided, GEPA will use the trainset for both.
        """
        from gepa import GEPAResult, optimize

        from dspy.teleprompt.gepa.gepa_flex_utils import enumerate_flex_submodules
        from dspy.teleprompt.gepa.gepa_utils import DspyAdapter, LoggerAdapter

        assert trainset is not None and len(trainset) > 0, "Trainset must be provided and non-empty"
        assert teacher is None, "Teacher is not supported in DspyGEPA yet."

        # dspy.Flex submodules get their code optimized, not just their instructions.
        flex_submodules = enumerate_flex_submodules(student)
        instruction_predictors = list(student.named_predictors())

        num_components = len(instruction_predictors) + len(flex_submodules)
        if self.auto is not None:
            if self.use_merge and self.max_merge_invocations is None:
                raise ValueError(
                    "auto budget requires a concrete max_merge_invocations when merge is enabled. "
                    "Set max_merge_invocations, disable merge, or set max_metric_calls instead."
                )
            self.max_metric_calls = self.auto_budget(
                num_preds=max(num_components, 1),
                num_candidates=AUTO_RUN_SETTINGS[self.auto]["n"],
                valset_size=len(valset) if valset is not None else len(trainset),
            )
        elif self.max_full_evals is not None:
            self.max_metric_calls = self.max_full_evals * (len(trainset) + (len(valset) if valset is not None else 0))
        else:
            assert self.max_metric_calls is not None, "Either auto, max_full_evals, or max_metric_calls must be set."

        logger.info(
            f"Running GEPA for approx {self.max_metric_calls} metric calls of the program. This amounts to {self.max_metric_calls / len(trainset) if valset is None else self.max_metric_calls / (len(trainset) + len(valset)):.2f} full evals on the {'train' if valset is None else 'train+val'} set."
        )

        if valset is None:
            logger.warning(
                "No valset provided; Using trainset as valset. This is useful as an inference-time scaling strategy where you want GEPA to find the best solutions for the provided tasks in the trainset, as it makes GEPA overfit prompts to the provided trainset. In order to ensure generalization and perform well on unseen tasks, please provide separate trainset and valset. Provide the smallest valset that is just large enough to match the downstream task distribution, while keeping trainset as large as possible."
            )
        valset = valset or trainset
        if self.reflection_minibatch_size is None or len(valset) > self.reflection_minibatch_size:
            logger.info(
                f"Using {len(valset)} examples for tracking Pareto scores. Each accepted candidate is evaluated on the full valset, so you can consider using a smaller representative sample to allow GEPA to explore more diverse solutions within the same budget."
            )
        else:
            logger.info(f"Using {len(valset)} examples for tracking Pareto scores.")

        rng = random.Random(self.seed)

        def feedback_fn_creator(pred_name: str, predictor) -> "PredictorFeedbackFn":
            def feedback_fn(
                predictor_output: dict[str, Any],
                predictor_inputs: dict[str, Any],
                module_inputs: Example,
                module_outputs: Prediction,
                captured_trace: "DSPyTrace",
            ) -> "ScoreWithFeedback":
                trace_for_pred = [(predictor, predictor_inputs, predictor_output)]
                o = self.metric_fn(
                    module_inputs,
                    module_outputs,
                    captured_trace,
                    pred_name,
                    trace_for_pred,
                )
                if hasattr(o, "feedback"):
                    if o["feedback"] is None:
                        o["feedback"] = f"This trajectory got a score of {o['score']}."
                    return o
                else:
                    return dict(score=o, feedback=f"This trajectory got a score of {o}.")

            return feedback_fn

        feedback_map = {k: feedback_fn_creator(k, v) for k, v in instruction_predictors}

        # Build the DSPy adapter that encapsulates evaluation, trace capture, feedback extraction, and instruction proposal
        adapter = DspyAdapter(
            student_module=student,
            metric_fn=self.metric_fn,
            feedback_map=feedback_map,
            failure_score=self.failure_score,
            num_threads=self.num_threads,
            add_format_failure_as_feedback=self.add_format_failure_as_feedback,
            rng=rng,
            reflection_lm=self.reflection_lm,
            custom_instruction_proposer=self.custom_instruction_proposer,
            custom_code_proposer=self.custom_code_proposer,
            warn_on_score_mismatch=self.warn_on_score_mismatch,
            reflection_minibatch_size=self.reflection_minibatch_size,
            timeout=self.timeout,
        )

        # Seed candidate: instruction text per non-flex predictor, plus the current module_src of
        # each dspy.Flex submodule as its code component.
        seed_candidate = {name: pred.signature.instructions for name, pred in instruction_predictors}
        for path, flex in flex_submodules.items():
            seed_candidate[path] = flex.module_src

        gepa_result: GEPAResult = optimize(
            seed_candidate=seed_candidate,
            trainset=trainset,
            valset=valset,
            adapter=adapter,
            # Reflection-based configuration
            reflection_lm=(lambda x: adapter.stripped_lm_call(x)[0]) if self.reflection_lm is not None else None,
            candidate_selection_strategy=self.candidate_selection_strategy,
            skip_perfect_score=self.skip_perfect_score,
            reflection_minibatch_size=self.reflection_minibatch_size,
            module_selector=self.component_selector,
            perfect_score=self.perfect_score,
            # Merge-based configuration
            use_merge=self.use_merge,
            max_merge_invocations=self.max_merge_invocations,
            # Budget
            max_metric_calls=self.max_metric_calls,
            # Logging
            logger=LoggerAdapter(logger),
            run_dir=self.log_dir,
            use_wandb=self.use_wandb,
            wandb_api_key=self.wandb_api_key,
            wandb_init_kwargs=self.wandb_init_kwargs,
            use_mlflow=self.use_mlflow,
            track_best_outputs=self.track_best_outputs,
            display_progress_bar=True,
            raise_on_exception=True,
            # Reproducibility
            seed=self.seed,
            **self.gepa_kwargs,
        )

        new_prog = adapter.build_program(gepa_result.best_candidate)

        if self.track_stats:
            dspy_gepa_result = DspyGEPAResult.from_gepa_result(gepa_result, adapter)
            new_prog.detailed_results = dspy_gepa_result

        return new_prog
