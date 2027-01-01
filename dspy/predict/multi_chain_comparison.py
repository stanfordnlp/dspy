from dspy.adapters.types.reasoning import Reasoning
from dspy.predict.predict import Predict
from dspy.primitives.module import Module
from dspy.signatures import InputField, OutputField
from dspy.signatures.signature import ensure_signature


class MultiChainComparison(Module):
    def __init__(self, signature, M=3, temperature=None, **config):  # noqa: N803
        super().__init__()

        self.M = M
        signature = ensure_signature(signature)

        *_, self.last_key = signature.output_fields.keys()

        # Saved signatures and MIPRO examples still use these legacy prefixes.
        for idx in range(M):
            attempt = InputField(desc="${reasoning attempt}")
            attempt.json_schema_extra["prefix"] = f"Student Attempt #{idx + 1}:"
            signature = signature.append(f"reasoning_attempt_{idx + 1}", attempt)

        # Like ChainOfThought: native reasoning, or a short plan. Some models refuse to write out their reasoning.
        rationale = OutputField(desc="A short plan for the corrected answer.")
        rationale.json_schema_extra["prefix"] = "Accurate Reasoning: Thank you everyone. Let's now holistically"
        rationale.json_schema_extra["__dspy_reasoning_fallback"] = "plan"
        signature = signature.prepend("rationale", rationale, type_=Reasoning)

        if temperature is not None:
            config["temperature"] = temperature
        self.predict = Predict(signature, **config)

    def forward(self, completions, **kwargs):
        attempts = []

        for c in completions:
            rationale = str(c.get("rationale", c.get("reasoning")) or "").strip().split("\n")[0].strip()
            answer = str(c[self.last_key]).strip().split("\n")[0].strip()
            attempts.append(
                f"«I'm trying to {rationale} I'm not sure but my prediction is {answer}»"
                if rationale
                else f"«My prediction is {answer}»",
            )

        assert len(attempts) == self.M, (
            f"The number of attempts ({len(attempts)}) doesn't match the expected number M ({self.M}). Please set the correct value for M when initializing MultiChainComparison."
        )

        kwargs = {
            **{f"reasoning_attempt_{idx + 1}": attempt for idx, attempt in enumerate(attempts)},
            **kwargs,
        }
        return self.predict(**kwargs)
