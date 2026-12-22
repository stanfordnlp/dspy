from dspy.dsp.utils.dpr import DPR_tokenize, locate_answers


def test_locate_answers_uses_original_character_offsets():
    text = "Café Paris cafe\u0301"
    answers = [DPR_tokenize("café"), DPR_tokenize("Paris")]

    assert locate_answers(answers, text) == [(0, 4), (11, 16), (5, 10)]


def test_locate_answers_respects_original_symbol_boundaries():
    text = "a ≠ b"

    assert locate_answers([DPR_tokenize("≠")], text) == [(2, 3)]
    assert locate_answers([DPR_tokenize("=")], text) == []
