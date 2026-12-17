import inspect
import json
import tempfile
import threading
from functools import wraps
from pathlib import Path

import pytest

import dspy
from dspy.primitives.example import Example
from dspy.primitives.module import Module, set_attribute_by_name
from dspy.utils import DummyLM


class HopModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict1 = dspy.Predict("question -> query")
        self.predict2 = dspy.Predict("query -> answer")

    def forward(self, question):
        query = self.predict1(question=question).query
        return self.predict2(query=query)


def test_module_initialization():
    module = Module()
    assert module._compiled is False, "Module _compiled attribute should be False upon initialization"


def test_function_module_uses_optimized_predictors_and_round_trips(tmp_path):
    predictor = dspy.Predict("question -> answer")

    @dspy.module
    def qa(question, *, ask=predictor, suffix="?"):
        return ask(question=question + suffix)

    trainset = [dspy.Example(question="Capital?", answer="Paris").with_inputs("question")]
    compiled = dspy.LabeledFewShot(k=1).compile(qa, trainset=trainset)
    assert list(inspect.signature(compiled).parameters) == ["question", "suffix"]
    compiled.save(tmp_path / "qa.json")
    restored = qa.deepcopy()
    restored.load(tmp_path / "qa.json")
    # Saving the compiled copy must not serialize the original function's predictor.
    predictor.lock = threading.Lock()
    compiled.save(tmp_path / "program", save_program=True)
    loaded = dspy.load(tmp_path / "program", allow_pickle=True)
    assert not qa.predictors()[0].demos
    with dspy.context(lm=DummyLM([], follow_examples=True)):
        assert compiled("Capital").answer == "Paris"
        assert restored(question="Capital").answer == "Paris"
        assert loaded("Capital").answer == "Paris"


def test_function_module_composition():
    from dspy.propose.utils import get_dspy_source_code

    query = dspy.Predict("question -> query")
    reader = dspy.ChainOfThought("query -> answer")

    @dspy.module
    def make_query(question, *, ask=query):
        return ask(question=question.strip())

    @dspy.module
    def hop(question, *, search=make_query, read=reader):
        return read(query=search(question=question).query)

    source = get_dspy_source_code(hop)
    assert "return read(query=search(" in source
    assert "return ask(question=question.strip())" in source
    with dspy.context(lm=DummyLM([{"query": "France"}, {"plan": "map", "answer": "Paris"}]), trace=[]):
        assert hop(question="Capital?").answer == "Paris"
        assert [step[0] for step in dspy.settings.trace] == hop.predictors()
    with pytest.raises(TypeError, match="search"):
        hop(question="Capital?", search=None)


def test_function_module_copy_isolates_steps_with_uncopyable_state():
    step = HopModule()
    step.lock = threading.Lock()
    step.predict1.demos = [{"question": "Why?", "query": "reason"}]

    @dspy.module
    def program(question, *, score=step):
        return score(question=question)

    copied = program.reset_copy()
    copied.score = 1.0
    assert not copied.predictors()[0].demos
    assert step.predict1.demos


def test_function_module_without_source_file():
    def answer(question):
        return question

    answer.__code__ = answer.__code__.replace(co_filename="missing_program.py")
    program = dspy.module(answer)
    refined = dspy.Refine(program, N=2, reward_fn=lambda args, pred: 1, threshold=1)
    assert "def answer(question)" in refined.module_code


def test_function_module_rejects_invalid_parameters():
    predictor = dspy.Predict("x -> y")
    with pytest.raises(TypeError, match="ask"):
        dspy.module(lambda x, ask=predictor: ask(x=x))
    with pytest.raises(TypeError, match="instance"):
        dspy.module(lambda instance: instance)
    with pytest.raises(TypeError, match="directly"):
        dspy.module(wraps(lambda x: x)(lambda *args: args))


def test_named_predictors():
    module = HopModule()
    named_preds = module.named_predictors()
    assert len(named_preds) == 2, "Should identify correct number of Predict instances"
    names, _preds = zip(*named_preds, strict=False)
    assert "predict1" in names and "predict2" in names, "Named predictors should include 'predict1' and 'predict2'"


def test_predictors():
    module = HopModule()
    preds = module.predictors()
    assert len(preds) == 2, "Should return correct number of Predict instances"
    assert all(isinstance(p, dspy.Predict) for p in preds), "All returned items should be instances of PredictMock"


def test_forward():
    program = HopModule()
    dspy.configure(
        lm=DummyLM(
            {
                "What is 1+1?": {"query": "let me check"},
                "let me check": {"answer": "2"},
            }
        )
    )
    result = program(question="What is 1+1?").answer
    assert result == "2"


def test_nested_named_predictors():
    class Hop2Module(dspy.Module):
        def __init__(self):
            super().__init__()
            self.hop = HopModule()

    module = Hop2Module()
    named_preds = module.named_predictors()
    assert len(named_preds) == 2
    names, _preds = zip(*named_preds, strict=False)
    assert "hop.predict1" in names
    assert "hop.predict2" in names


def test_empty_module():
    module = Module()
    assert list(module.named_sub_modules()) == [("self", module)]


def test_single_level():
    module = Module()
    module.sub = Module()
    expected = [("self", module), ("self.sub", module.sub)]
    assert list(module.named_sub_modules()) == expected


def test_multiple_levels():
    module = Module()
    module.sub = Module()
    module.sub.subsub = Module()
    expected = [("self", module), ("self.sub", module.sub), ("self.sub.subsub", module.sub.subsub)]
    assert list(module.named_sub_modules()) == expected


def test_multiple_sub_modules():
    module = Module()
    module.sub1 = Module()
    module.sub2 = Module()
    expected = [("self", module), ("self.sub1", module.sub1), ("self.sub2", module.sub2)]
    assert sorted(module.named_sub_modules()) == sorted(expected)


def test_non_base_module_attributes():
    module = Module()
    module.sub = Module()
    module.not_a_sub = "Not a self"
    expected = [("self", module), ("self.sub", module.sub)]
    assert list(module.named_sub_modules()) == expected


def test_complex_module_traversal():
    root = Module()
    root.sub_module = Module()
    root.sub_module.nested_list = [Module(), {"key": Module()}]
    root.sub_module.nested_tuple = (Module(), [Module(), Module()])
    expected_names = {
        "self",
        "self.sub_module",
        "self.sub_module.nested_list[0]",
        "self.sub_module.nested_list[1][key]",
        "self.sub_module.nested_tuple[0]",
        "self.sub_module.nested_tuple[1][0]",
        "self.sub_module.nested_tuple[1][1]",
    }
    found_names = {name for name, _ in root.named_sub_modules()}

    assert found_names == expected_names, (
        f"Missing or extra modules found. Missing: {expected_names - found_names}, Extra: {found_names - expected_names}"
    )


def test_complex_module_traversal_with_same_module():
    root = Module()
    root.sub_module = Module()
    root.sub_module.nested_list = [Module(), {"key": Module()}]
    same_module = Module()
    root.sub_module.nested_tuple = (Module(), [same_module, same_module])
    expected_names = {
        "self",
        "self.sub_module",
        "self.sub_module.nested_list[0]",
        "self.sub_module.nested_list[1][key]",  # NOTE: named_sub_modules allows recursive structures
        "self.sub_module.nested_tuple[0]",
        "self.sub_module.nested_tuple[1][0]",  # NEW: named_sub_modules allows recursive structures, but named_parameters does not
    }
    found_names = {name for name, _ in root.named_sub_modules()}

    assert found_names == expected_names, (
        f"Missing or extra modules found. Missing: {expected_names - found_names}, Extra: {found_names - expected_names}"
    )


def test_complex_module_set_attribute_by_name():
    root = Module()
    root.sub_module = Module()
    root.sub_module.nested_list = [Module(), {"key": Module()}]
    same_module = Module()
    root.sub_module.nested_tuple = (Module(), [same_module, same_module])

    set_attribute_by_name(root, "test_attrib", True)
    assert root.test_attrib is True
    set_attribute_by_name(root, "sub_module.test_attrib", True)
    assert root.sub_module.test_attrib is True
    set_attribute_by_name(root, "sub_module.nested_list[0].test_attrib", True)
    assert root.sub_module.nested_list[0].test_attrib is True
    set_attribute_by_name(root, "sub_module.nested_list[1]['key'].test_attrib", True)
    assert root.sub_module.nested_list[1]["key"].test_attrib is True
    set_attribute_by_name(root, "sub_module.nested_tuple[0].test_attrib", True)
    assert root.sub_module.nested_tuple[0].test_attrib is True
    set_attribute_by_name(root, "sub_module.nested_tuple[1][0].test_attrib", True)
    assert root.sub_module.nested_tuple[1][0].test_attrib is True
    assert root.sub_module.nested_tuple[1][1].test_attrib is True


class DuplicateModule(Module):
    def __init__(self):
        super().__init__()
        self.p0 = dspy.Predict("question -> answer")
        self.p1 = self.p0


def test_named_parameters_duplicate_references():
    module = DuplicateModule()
    # Only testing for whether exceptions are thrown or not
    # As Module.named_parameters() is recursive, this is mainly for catching infinite recursion
    module.named_parameters()


def test_save_and_load_react_state(tmp_path):
    source = dspy.ReAct("question -> answer: int", tools=[], max_iters=1)
    instructions = "Solve the arithmetic question and submit the integer answer."
    source.react.signature = source.react.signature.with_instructions(instructions)
    source.react.demos = [Example(
        question="What is 2 + 3?",
        next_thought="Add the two integers.",
        tool_calls=dspy.ToolCalls.from_dict_list([{"name": "submit", "args": {"answer": 5}}]),
    )]
    path = tmp_path / "react.json"
    source.save(path)

    loaded = dspy.ReAct("question -> answer: int", tools=[], max_iters=1)
    loaded.load(path)
    assert loaded.react.signature.instructions == instructions
    assert len(loaded.react.demos) == 1
    assert loaded.react.demos[0]["tool_calls"]["tool_calls"][0]["args"] == {"answer": 5}

    lm = DummyLM([{
        "next_thought": "Multiply the two integers.",
        "tool_calls": dspy.ToolCalls.from_dict_list([{"name": "submit", "args": {"answer": 42}}]),
    }])
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        result = loaded(question="What is 6 times 7?")

    assert result.answer == 42
    assert result.termination_reason == "submit"
    assert isinstance(result.history, dspy.History)
    assert len(result.history.messages) == 1
    assert result.history.messages[0]["question"] == "What is 6 times 7?"
    assert result.history.messages[0]["tool_calls"].tool_calls[0].name == "submit"
    prompt = str(lm.history[0]["messages"])
    assert instructions in prompt
    assert "What is 2 + 3?" in prompt


def test_load_state_is_transactional():
    """
    Regression test for https://github.com/stanfordnlp/dspy/issues/9589

    load_state must be all-or-nothing. If it fails mid-load (missing key
    or malformed value), the module must be completely unchanged.
    """

    class Sig(dspy.Signature):
        question: str = dspy.InputField()
        answer: str = dspy.OutputField()

    class Prog(dspy.Module):
        def __init__(self):
            super().__init__()
            self.a = dspy.ChainOfThought(Sig)
            self.b = dspy.ChainOfThought(Sig)

    source = Prog()
    sentinel = Example(question="q1", answer="a1").with_inputs("question")
    source.a.predict.demos = [sentinel]
    source.b.predict.demos = [sentinel]

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.json"
        source.save(str(path), save_program=False)

        raw = json.loads(path.read_text())
        corrupted = {k: v for k, v in raw.items() if "b." not in k}
        path.write_text(json.dumps(corrupted))

        template = Prog()
        assert template.a.predict.demos == []

        with pytest.raises(KeyError):
            template.load(str(path))

        assert template.a.predict.demos == [], (
            "load_state partially mutated module before failing"
        )
