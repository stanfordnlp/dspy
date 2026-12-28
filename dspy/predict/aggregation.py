from dspy.evaluate import normalize_text
from dspy.primitives.prediction import Completions, Prediction


def default_normalize(s):
    # Text normalization only applies to strings; vote on other values (ints, bools, enums) as-is.
    if not isinstance(s, str):
        return s
    return normalize_text(s) or None


def majority(prediction_or_completions, normalize=default_normalize, field=None):
    """
    Returns the most common completion for the target field (or the last field) in the signature.
    When normalize returns None, that completion is ignored.
    In case of a tie, earlier completion are prioritized.
    """

    assert any(isinstance(prediction_or_completions, t) for t in [Prediction, Completions, list])
    type(prediction_or_completions)

    # Get the completions
    if isinstance(prediction_or_completions, Prediction):
        completions = prediction_or_completions.completions
    else:
        completions = prediction_or_completions

    if not completions:
        raise ValueError("Cannot compute majority over empty completions.")

    try:
        signature = completions.signature
    except Exception:
        signature = None

    if not field:
        if signature:
            field = list(signature.output_fields.keys())[-1]
        else:
            field = list(completions[0].keys())[-1]

    # Normalize
    normalize = normalize if normalize else lambda x: x
    normalized_values = [normalize(completion[field]) for completion in completions]
    normalized_values_ = [x for x in normalized_values if x is not None]

    # Count, supporting unhashable structured values such as lists or dicts.
    counts: list[tuple[Any, int]] = []
    hashable_counts: dict[Any, int] = {}
    for value in normalized_values_ or normalized_values:
        try:
            hashable_counts[value] = hashable_counts.get(value, 0) + 1
        except TypeError:
            for idx, (existing, cnt) in enumerate(counts):
                if existing == value:
                    counts[idx] = (existing, cnt + 1)
                    break
            else:
                counts.append((value, 1))

    all_counts = list(hashable_counts.items()) + counts
    majority_value, _ = max(all_counts, key=lambda item: item[1])

    # Return the first completion with the majority value in the field
    for completion in completions:
        if normalize(completion[field]) == majority_value:
            break

    # if input_type == Prediction:
    return Prediction.from_completions([completion], signature=signature)
