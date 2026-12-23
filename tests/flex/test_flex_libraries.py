"""dspy.Flex code written with the user's own libraries (``libraries=``): where the code runs, what the optimizer is
told, values of the libraries' classes, which libraries a saved program was written against, and the environment
recorded with the code."""

import gc
import importlib
import logging
import os
import pickle
import shutil
import subprocess
import sys
import textwrap
import time
import weakref

import cloudpickle
import pytest

import dspy
from dspy.predict.flex import flex as flex_module
from dspy.primitives import libraries
from dspy.primitives.code_interpreter import CodeInterpreterError
from dspy.teleprompt.gepa.gepa_flex_utils import flex_task_context, pin_flex_environments
from dspy.teleprompt.gepa.gepa_utils import DspyAdapter
from dspy.utils.dummies import DummyLM
from tests.primitives.library_fixtures import install, wheel

# Run by CI's Deno job (pytest -m deno --deno), which has Deno. Without --deno they are skipped.
deno_required = pytest.mark.deno
INTERPRETERS = [
    pytest.param(dspy.LocalInterpreter, id="local"),
    pytest.param(dspy.PythonInterpreter, marks=deno_required, id="deno"),
]

SIGNATURE = "lines: list[tuple[str, int, int]], country: str -> total_cents: int"
TOTAL = textwrap.dedent(
    """
    from flexshop import Cart


    class TotalModule(dspy.Module):
        def forward(self, **inputs):
            cart = Cart(inputs["country"])
            for sku, qty, cents in inputs["lines"]:
                cart.add(sku, qty, cents)
            return dspy.Prediction(total_cents=cart.gross_cents())
    """
)
LINES = [("pen", 2, 500)]


@pytest.fixture(autouse=True)
def nothing_compared():
    flex_module._checked.clear()  # each test compares its recorded environments anew


@pytest.fixture
def warnings_seen(caplog, monkeypatch):
    monkeypatch.setattr(logging.getLogger("dspy"), "propagate", True)  # so that caplog sees dspy's warnings
    caplog.set_level(logging.WARNING)
    return caplog


def _total(shop, source=TOTAL, **kwargs):
    kwargs.setdefault("interpreter_factory", dspy.LocalInterpreter)
    kwargs.setdefault("libraries", [shop])
    flex = dspy.Flex(SIGNATURE, **kwargs)
    if source is not None:
        flex._bind_code(source)
    return flex


# -- where the code runs, and values of the libraries' classes ---------------------------------------------------------


@pytest.mark.parametrize("factory", INTERPRETERS)
def test_code_imports_your_own_abstractions_at_the_top_of_the_module(shop, factory):
    flex = _total(shop, interpreter_factory=factory)
    assert flex(lines=LINES, country="DE").total_cents == 1190


@pytest.mark.parametrize("factory", INTERPRETERS)
def test_a_value_of_a_library_class_is_an_object_of_it_in_the_interpreter(shop, factory):
    from flexshop.receipts import Receipt

    class Checkout(dspy.Signature):
        cart: shop.Cart = dspy.InputField()
        country: shop.Country = dspy.InputField()
        receipt: Receipt = dspy.OutputField()
        kinds: list[str] = dspy.OutputField()

    source = textwrap.dedent(
        """
        from flexshop.receipts import Receipt


        class CheckoutModule(dspy.Module):
            def forward(self, **inputs):
                cart, country = inputs["cart"], inputs["country"]
                cart.add("ink", 1, 1000)  # its methods are there
                kinds = [type(cart).__name__, type(cart.lines[0]).__name__, type(country).__name__, country.value]
                return dspy.Prediction(receipt=Receipt(total_cents=cart.gross_cents(), note="paid"), kinds=kinds)
        """
    )
    flex = dspy.Flex(Checkout, libraries=[shop, Receipt], interpreter_factory=factory)
    flex._bind_code(source)

    out = flex(cart=shop.Cart("DE").add("pen", 2, 500), country=shop.Country.DE)

    assert out.kinds == ["Cart", "Line", "Country", "DE"]
    # What comes back is read as the signature's type, here: the host builds no class on the sandbox's word.
    assert out.receipt == Receipt(total_cents=2380, note="paid") and type(out.receipt) is Receipt


@pytest.mark.parametrize("factory", INTERPRETERS)
def test_a_predictor_in_the_code_reads_and_writes_a_library_class_as_the_host_has_it(shop, factory):
    class Order(dspy.Signature):
        """Read the order."""

        order: str = dspy.InputField()
        cart: shop.Cart = dspy.OutputField()

    flex = dspy.Flex(Order, libraries=[shop], interpreter_factory=factory)  # the baseline: one Predict over Order
    lm = DummyLM([{"cart": '{"country": "FR", "lines": [{"sku": "pen", "qty": 1, "unit_cents": 100}]}'}])
    with dspy.context(lm=lm):
        out = flex(order="one pen to France")

    assert out.cart == shop.Cart("FR", [shop.Line("pen", 1, 100)])
    assert "unit_cents" in str(lm.history[-1]["messages"])  # the adapter described the type, from the host's class


def test_a_type_the_libraries_do_not_reach_stays_plain_data(shop):
    from flexshop.receipts import Receipt  # in the project, but not among the libraries below

    source = textwrap.dedent(
        """
        class Probe(dspy.Module):
            def forward(self, **inputs):
                return dspy.Prediction(kind=type(inputs["receipt"]).__name__, total=inputs["receipt"]["total_cents"])
        """
    )

    class Probe(dspy.Signature):
        receipt: Receipt = dspy.InputField()
        kind: str = dspy.OutputField()
        total: int = dspy.OutputField()

    flex = dspy.Flex(Probe, libraries=["json"], interpreter_factory=dspy.LocalInterpreter)
    flex._bind_code(source)
    out = flex(receipt=Receipt(total_cents=5))
    assert (out.kind, out.total) == ("dict", 5)
    assert "values of Receipt are plain data" in flex._flex_ctx.render_context_blurb(sandboxed=True, libraries=["json"])
    theirs = dspy.Flex(Probe, libraries=[Receipt])
    assert "plain data" not in theirs._flex_ctx.render_context_blurb(sandboxed=True, libraries=theirs.libraries.specs)


@pytest.mark.parametrize("factory", INTERPRETERS)
def test_a_type_from_a_module_its_library_does_not_import_is_an_object_too(shop, factory):
    from flexshop.receipts import Receipt  # flexshop does not import it

    class Probe(dspy.Signature):
        receipt: Receipt = dspy.InputField()
        kind: str = dspy.OutputField()

    flex = dspy.Flex(Probe, libraries=[shop], interpreter_factory=factory)
    flex._bind_code(
        "class ProbeModule(dspy.Module):\n"
        "    def forward(self, **inputs):\n"
        "        return dspy.Prediction(kind=type(inputs['receipt']).__name__)"
    )
    assert flex(receipt=Receipt(total_cents=5)).kind == "Receipt"
    assert "flexshop.receipts" in flex._library_reference() and "flexshop/receipts/__init__.py" in flex.pin()["sources"]["flexshop"]
    assert flex.dump_state()["libraries"] == ["flexshop"]  # what you declared


# -- which libraries a saved program was written against ----------------------------------------------------------------


def test_a_saved_program_is_loaded_only_by_a_flex_with_the_same_libraries(shop, tmp_path):
    flex = _total(shop, libraries=[shop, "json"])
    flex.save(tmp_path / "total.json")
    assert _total(shop, source=None).dump_state().get("libraries") == ["flexshop"]
    assert "libraries" not in dspy.Flex(SIGNATURE).dump_state()  # nothing declared, nothing written

    same = _total(shop, source=None, libraries=["json", shop])  # the same, in another order
    same.load(tmp_path / "total.json")
    assert same.module_src == TOTAL

    other = _total(shop, source=None)
    baseline = other.module_src
    with pytest.raises(ValueError, match=r"saved with the libraries \['flexshop', 'json'\], and this Flex declares"):
        other.load(tmp_path / "total.json")
    assert other.module_src == baseline  # nothing loaded

    bare = dspy.Flex(SIGNATURE, interpreter_factory=dspy.LocalInterpreter)
    with pytest.raises(ValueError, match="declares none"):
        bare.load(tmp_path / "total.json")
    with pytest.raises(ValueError, match="saved with the libraries none"):
        other.load_state(dspy.Flex(SIGNATURE).dump_state())  # a program written without them


@pytest.mark.parametrize("factory", INTERPRETERS)
def test_libraries_tools_and_named_lms_work_together_and_are_saved_together(shop, tmp_path, factory):
    asked = []

    def code_of(name: str) -> str:
        """The code of a country."""
        asked.append(name)
        return {"Germany": "DE"}[name]

    source = TOTAL.replace('inputs["country"]', 'code_of(name=inputs["country"])').replace(
        "return", 'assert "yes" in critic(prompt=str(cart.gross_cents()))\n        return'
    )
    flex = _total(shop, source, tools=[code_of], lms={"critic": dspy.LM("openai/critic")})
    flex.save(tmp_path / "total.json")

    critic = DummyLM([{"answer": "yes"}])
    same = _total(shop, None, tools=[code_of], lms={"critic": critic}, interpreter_factory=factory)
    same.load(tmp_path / "total.json")
    assert same(lines=LINES, country="Germany").total_cents == 1190
    assert asked == ["Germany"]
    assert len(critic.history) == 1

    # Whichever of them is missing, nothing is loaded.
    for given, error in (({"libraries": []}, "libraries"), ({"tools": []}, "Missing Flex tools")):
        other = _total(shop, None, **{"tools": [code_of], **given})
        before = other.dump_state()
        with pytest.raises(ValueError, match=error):
            other.load(tmp_path / "total.json")
        assert other.dump_state() == before


# -- the environment recorded with the code ----------------------------------------------------------------------------


def test_nothing_is_recorded_until_the_code_is_pinned_and_a_record_is_for_one_source(shop):
    flex = _total(shop)
    assert flex.environment is None and "environment" not in flex.dump_state()

    record = flex.pin()

    assert record == flex.environment == flex.dump_state()["environment"]
    assert flex.dump_state()["libraries"] == ["flexshop"]  # what the code was written against, saved with it
    assert record["python"] == f"{sys.version_info.major}.{sys.version_info.minor}" and record["requires"] == []
    assert sorted(record["sources"]["flexshop"]) == ["flexshop/__init__.py", "flexshop/cart.py", "flexshop/vat.py"]
    record["sources"].clear()
    assert flex.environment["sources"]  # a copy
    flex._bind_code(TOTAL)
    assert flex.environment is not None  # the same code
    flex._bind_code(flex._baseline_src())
    assert flex.environment is None  # recorded for other code
    assert flex.dump_state()["libraries"] == ["flexshop"]  # the task is the same

    plain = dspy.Flex(SIGNATURE)  # no libraries, no tools: nothing to record
    assert plain.pin() is None and plain.check_environment() == []
    assert not {"libraries", "environment"} & set(plain.dump_state())


@pytest.mark.parametrize(
    "save, factory",
    [
        ("json", dspy.LocalInterpreter),
        ("pickle", dspy.LocalInterpreter),
        pytest.param("json", dspy.PythonInterpreter, marks=deno_required, id="json-deno"),
    ],
)
def test_a_saved_program_warns_once_when_your_code_changed_under_it(shop, tmp_path, warnings_seen, save, factory):
    flex = _total(shop, interpreter_factory=factory)
    flex.pin()
    if save == "json":
        flex.save(tmp_path / "total.json")
        loaded = _total(shop, source=None, interpreter_factory=factory)
        loaded.load(tmp_path / "total.json")
    else:
        loaded = pickle.loads(cloudpickle.dumps(flex))
    assert loaded.module_src == TOTAL and loaded.environment == flex.environment

    assert loaded(lines=LINES, country="DE").total_cents == 1190
    assert loaded.check_environment() == [] and not warnings_seen.records  # the same environment

    vat = tmp_path / "flexshop" / "vat.py"
    vat.write_text(vat.read_text().replace("0.19", "0.21"))  # what it does, not how it is called
    os.utime(vat, (time.time() + 60,) * 2)  # Python takes a file of the same size and second for unchanged
    flex_module._checked.clear()  # as in another process

    assert loaded(lines=LINES, country="DE").total_cents == 1210
    assert "validated against another environment (flexshop/vat.py changed)" in warnings_seen.text
    assert loaded.check_environment() == ["flexshop/vat.py changed"]
    warnings_seen.clear()
    loaded(lines=LINES, country="DE")
    loaded.deepcopy()(lines=LINES, country="DE")
    assert not warnings_seen.records  # once

    loaded.pin()  # the evaluation still passes: this is now what it was validated against
    flex_module._checked.clear()
    loaded(lines=LINES, country="DE")
    assert loaded.check_environment() == [] and not warnings_seen.records


def test_the_record_covers_the_tools(shop, warnings_seen):
    def lookup(order_id: int) -> dict:
        """Look up an order."""
        return {}

    def other_lookup(order_id: int) -> dict:
        """Look up an order, with its items."""
        return {}

    state = _total(shop, tools=[lookup]).dump_state()
    assert "environment" not in state
    flex = _total(shop, tools=[lookup])
    state = {**flex.dump_state(), "environment": flex.pin()}
    assert set(state["environment"]["tools"]) == {"lookup"}

    changed = _total(shop, tools=[dspy.Tool(other_lookup, name="lookup")])
    changed.load_state(state)
    assert changed.check_environment() == ["tool lookup changed"]

    with pytest.raises(ValueError, match="Missing Flex tools"):  # a tool that is gone is refused, not reported
        _total(shop, source=None).load_state(state)

    only_tools = dspy.Flex(SIGNATURE, tools=[lookup], interpreter_factory=dspy.LocalInterpreter)
    assert only_tools.pin() == {"tools": state["environment"]["tools"]}  # no interpreter is asked without libraries


def test_a_comparison_made_for_one_program_does_not_stand_for_another(shop, warnings_seen):
    def lookup(order_id: int) -> dict:
        """Look up an order."""
        return {}

    def other_lookup(order_id: int) -> dict:
        """Look up an order, with its items."""
        return {}

    flex = _total(shop, tools=[lookup])
    state = {**flex.dump_state(), "environment": flex.pin()}
    flex(lines=LINES, country="DE")
    assert not warnings_seen.records  # compared, in this process: nothing differs

    # The same code and record in a program whose tool changed: its own first call says so.
    changed = _total(shop, tools=[dspy.Tool(other_lookup, name="lookup")])
    changed.load_state(state)
    changed(lines=LINES, country="DE")
    assert "validated against another environment (tool lookup changed)" in warnings_seen.text

    # And in one that runs it elsewhere: compared there too, where nothing differs.
    warnings_seen.clear()
    elsewhere = _total(shop, tools=[lookup], interpreter_factory=lambda: dspy.LocalInterpreter())
    elsewhere.load_state(state)
    assert elsewhere._comparison() != flex._comparison()
    elsewhere(lines=LINES, country="DE")
    assert not warnings_seen.records


def test_a_comparison_does_not_keep_the_interpreter_factory(shop):
    class Factory:
        def __call__(self):
            return dspy.LocalInterpreter()

    factory = Factory()
    flex = _total(shop, interpreter_factory=factory)
    flex.pin()
    flex(lines=LINES, country="DE")
    kept = weakref.ref(factory)
    del flex, factory
    gc.collect()
    assert kept() is None  # an InterpreterPool is closed when nothing uses it


def test_a_forward_is_not_failed_by_an_environment_that_cannot_be_compared(shop, warnings_seen):
    flex = _total(shop)
    flex.load_state({**flex.dump_state(), "environment": {"python": "3.13", "sources": "not a record"}})
    assert flex(lines=LINES, country="DE").total_cents == 1190
    assert not warnings_seen.records


def test_a_module_pickled_before_environments_were_recorded_still_loads(shop):
    flex = _total(shop)
    state = flex.__getstate__()
    del state["_environment"]
    del state["_libraries"]
    restored = dspy.Flex.__new__(dspy.Flex)
    restored.__setstate__(state)
    assert restored.environment is None and restored.libraries == dspy.Libraries()


def test_a_library_the_interpreter_cannot_import_fails_when_it_is_asked(shop):
    flex = dspy.Flex(SIGNATURE, libraries=["flexshop_not_installed_anywhere"], interpreter_factory=dspy.LocalInterpreter)
    with pytest.raises(CodeInterpreterError, match="flexshop_not_installed_anywhere cannot be imported"):
        flex.pin()
    with pytest.raises(CodeInterpreterError, match="flexshop_not_installed_anywhere"):
        flex_task_context(flex)  # before an optimizer spends anything


@deno_required
def test_a_rebuilt_wheel_is_reported_as_a_change(tmp_path, warnings_seen):
    built = wheel(tmp_path)
    flex = dspy.Flex(SIGNATURE, libraries=[built])
    record = flex.pin()
    assert record["python"] and record["wheels"] == {built.name: libraries.wheel_digest(built)}
    wheel(tmp_path, source="VALUE = 22\n")  # rebuilt under the same name and version
    assert flex.check_environment() == [f"{built.name} changed"]
    built.unlink()  # no interpreter can start with the libraries now: said so, without one
    assert flex.check_environment() == [f"{built.name} is gone"]


# -- the optimizer --------------------------------------------------------------------------------------------------------


def test_the_optimizer_is_told_about_the_libraries_as_the_interpreter_has_them(shop):
    flex = _total(shop, source=None)
    assert "dspy.Predict" in flex.module_src  # the usual baseline

    listed = flex._flex_ctx.render_context_blurb(sandboxed=True, libraries=flex.libraries.specs)
    assert "  - import flexshop" in listed and "DSPy's modules for what needs a language model" in listed
    _, blurbs = flex_task_context(flex)  # read in the interpreter the code runs in
    assert libraries.reference(["flexshop"]) in blurbs["self"] and "at the top of the module" in blurbs["self"]
    _, blurbs = flex_task_context(dspy.Flex(SIGNATURE))  # no libraries: nothing is asked of an interpreter
    assert "Libraries the module may import" not in blurbs["self"]


def test_the_code_proposer_reads_the_library_reference(shop):
    reflection = DummyLM([{"revised_source": TOTAL}])
    student = _total(shop, source=None)
    adapter = DspyAdapter(student_module=student, metric_fn=lambda *a, **k: 0.0, feedback_map={}, reflection_lm=reflection)
    reflective = {"self": [{"Inputs": {"lines": "..."}, "Generated Outputs": "total_cents: 0", "Feedback": "x"}]}

    out = adapter.propose_new_texts({"self": student.module_src}, reflective, ["self"])

    assert out["self"].strip() == TOTAL.strip()
    prompt = "\n".join(message["content"] for message in reflection.history[-1]["messages"])
    assert "def flexshop.vat_rate(country: str) -> float" in prompt  # the reference
    assert "Common patterns" in prompt  # and DSPy's own catalog


def test_gepa_writes_the_module_from_the_baseline_and_records_what_it_ran_against(shop):
    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        got = getattr(pred, "total_cents", None)
        return dspy.Prediction(score=float(got == gold.total_cents), feedback=f"expected {gold.total_cents}, got {got}")

    examples = [
        dspy.Example(lines=[("pen", n, 100)], country="DE", total_cents=n * 119).with_inputs("lines", "country")
        for n in range(1, 4)
    ]
    student = _total(shop, source=None)
    reflection = DummyLM([{"revised_source": TOTAL}] * 10)

    with dspy.context(lm=DummyLM([{"total_cents": "0"}] * 20)):  # the baseline's predictor answers
        optimized = dspy.GEPA(metric=metric, reflection_lm=reflection, max_metric_calls=12).compile(
            student, trainset=examples, valset=examples
        )

    assert "got 0" in str(reflection.history[0]["messages"])  # the baseline's failure, as feedback
    assert optimized(lines=[("ink", 1, 1000)], country="FR").total_cents == 1200
    assert optimized.module_src.strip() == TOTAL.strip()
    assert "flexshop/vat.py" in optimized.environment["sources"]["flexshop"]  # recorded with the code it returned
    assert optimized.dump_state()["libraries"] == ["flexshop"]
    assert student.environment is None  # not on the program it was given


def test_libraries_that_change_during_an_optimization_are_reported(shop, tmp_path, warnings_seen):
    flex = _total(shop)
    started = {"self": flex._resolve_environment()}
    vat = tmp_path / "flexshop" / "vat.py"
    vat.write_text(vat.read_text().replace("0.19", "0.21"))

    pin_flex_environments(flex, started)

    assert "changed while it was being optimized (flexshop/vat.py changed)" in warnings_seen.text
    assert flex.check_environment() == []  # what it runs against now is what is recorded

    warnings_seen.clear()
    broken = dspy.Flex(SIGNATURE, libraries=["flexshop_not_installed_anywhere"], interpreter_factory=dspy.LocalInterpreter)
    pin_flex_environments(broken, {})  # the optimized program is not lost over it
    assert "Could not record the environment" in warnings_seen.text



def test_a_tool_whose_default_is_an_object_looks_the_same_in_every_process():
    def tool_with(default):
        def lookup(sku: str, session=default) -> str:
            """Look up a SKU."""

        return lookup

    first, second = object(), object()  # as two processes have them: alike but for their addresses
    recorded = dspy.Flex("order -> total", tools=[tool_with(first)]).pin()
    assert recorded == dspy.Flex("order -> total", tools=[tool_with(second)]).pin()


def test_a_tool_whose_default_is_a_set_looks_the_same_in_every_process():
    program = (
        "import json, dspy\n"
        "def lookup(sku: str, skip: set[str] = {'alpha', 'beta', 'gamma', 'delta'}) -> str:\n"
        "    'Look up a SKU.'\n"
        "print(json.dumps(dspy.Flex('order -> total', tools=[lookup]).pin()))\n"
    )
    records = {
        subprocess.run([sys.executable, "-c", program], env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True).stdout
        for seed in ("1", "2", "3")
    }
    assert len(records) == 1


@deno_required
def test_a_newer_wheel_loads_with_a_warning(tmp_path, warnings_seen):
    flex = dspy.Flex(SIGNATURE, libraries=[wheel(tmp_path)])
    flex.pin()
    flex.save(tmp_path / "total.json")

    loaded = dspy.Flex(SIGNATURE, libraries=[wheel(tmp_path, version="1.1")])
    loaded.load(tmp_path / "total.json")
    assert loaded.check_environment() == [
        "flexwheel is 1.1, was 1.0",
        "flexwheel-1.1-py3-none-any.whl, was flexwheel-1.0-py3-none-any.whl",
    ]


@deno_required
def test_a_wheel_on_its_own_is_a_library_like_any_other(tmp_path, monkeypatch):
    source = """
from dataclasses import dataclass


@dataclass
class Cart:
    cents: int

    def double(self) -> int:
        return self.cents * 2
"""
    monkeypatch.syspath_prepend(str(tmp_path))
    install(tmp_path, "flexcart", files={"flexcart/__init__.py": source})
    install(tmp_path, "flexneeds", version="1.0")
    importlib.invalidate_caches()
    cart = importlib.import_module("flexcart").Cart(4)
    signature = dspy.Signature({"cart": (type(cart), dspy.InputField()), "total": (int, dspy.OutputField())}, "Double it.")
    flex = dspy.Flex(signature, libraries=[wheel(tmp_path, "flexcart", source=source, requires=["flexneeds"])])
    flex._bind_code(
        "class M(dspy.Module):\n    def forward(self, **inputs):\n"
        "        return dspy.Prediction(total=inputs['cart'].double())\n"
    )

    assert flex(cart=cart).total == 8  # the code gets the class
    assert "class flexcart.Cart(cents: int)" in flex._library_reference()  # an optimizer reads about it
    assert flex.pin()["requires"] == ["flexcart==1.0", "flexneeds==1.0"]
    shutil.rmtree(tmp_path / "flexneeds-1.0.dist-info")
    install(tmp_path, "flexneeds", version="2.0")
    importlib.invalidate_caches()
    assert flex.check_environment() == ["flexneeds is 2.0, was 1.0"]  # though the wheel is the same file
    sys.modules.pop("flexcart")
