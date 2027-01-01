"""Which libraries a module's code imports is part of its task: saved with its state, and checked when it is loaded,
for any module that declares them (``dspy.Libraries``), however deep, but for a leaf module like ``dspy.Flex``, which
saves its own."""

import importlib
import json
import logging
import shutil

import pytest

import dspy
from dspy.primitives import libraries
from tests.primitives.library_fixtures import install, wheel


class Quote(dspy.Module):
    """A module of the user's own whose code imports a library."""

    def __init__(self, libraries=("json",)):
        super().__init__()
        self.libraries = dspy.Libraries(list(libraries))
        self.answer = dspy.Predict("order -> total")

    def forward(self, order):
        return self.answer(order=order)


class Pipeline(dspy.Module):
    def __init__(self, quote_libraries=("json",), rlm_libraries=()):
        super().__init__()
        self.quote = Quote(quote_libraries)
        self.rlm = dspy.RLM("order -> total", libraries=list(rlm_libraries))
        self.steps = [Quote(quote_libraries)]


def test_a_module_saves_the_libraries_it_declares_and_one_without_saves_nothing_new():
    assert Quote().named_libraries() == [("libraries", dspy.Libraries(["json"]))]
    assert Quote().dump_state()["__libraries__"] == {"libraries": ["json"]}
    assert set(Quote(libraries=()).dump_state()) == {"answer"}  # nothing declared, nothing written
    assert set(dspy.RLM("order -> total").dump_state()) == {"generate_action", "extract"}  # as before
    assert set(dspy.Predict("order -> total").dump_state()) == {"traces", "train", "demos", "signature", "lm"}

    state = Pipeline(rlm_libraries=["json"]).dump_state()
    assert state["__libraries__"] == {name: ["json"] for name in ("quote.libraries", "steps[0].libraries", "rlm.libraries")}


def test_a_flex_saves_its_own_libraries_once():
    class WithFlex(dspy.Module):
        def __init__(self):
            super().__init__()
            self.flex = dspy.Flex("order -> total", libraries=["json"])

    program = WithFlex()
    assert program.named_libraries() == program.flex.named_libraries() == []  # a leaf module: not looked inside
    assert program.dump_state()["flex"]["libraries"] == ["json"]


def test_a_state_loads_only_into_modules_that_declare_the_same_libraries(tmp_path):
    saved = Pipeline(rlm_libraries=["json"])
    saved.quote.answer.demos = [dspy.Example(order="pen", total="1")]
    saved.save(tmp_path / "pipeline.json")

    same = Pipeline(rlm_libraries=["json"])
    same.load(tmp_path / "pipeline.json")
    assert same.quote.answer.demos[0]["order"] == "pen"

    other = Pipeline(rlm_libraries=["json", "re"])
    with pytest.raises(ValueError, match=r"rlm\.libraries: this program was saved with the libraries \['json'\]"):
        other.load(tmp_path / "pipeline.json")
    assert other.quote.answer.demos == []  # nothing loaded

    none = Pipeline(rlm_libraries=())
    with pytest.raises(ValueError, match="and the module declares none"):
        none.load(tmp_path / "pipeline.json")


def test_a_state_saved_before_a_module_declared_libraries_is_refused_by_one_that_does():
    older = Quote(libraries=()).dump_state()  # as a program saved before it imported a library
    Quote(libraries=()).load_state(older)
    with pytest.raises(ValueError, match="saved with the libraries none"):
        Quote().load_state(older)


def test_a_saved_program_brings_its_libraries_back():
    import cloudpickle

    restored = cloudpickle.loads(cloudpickle.dumps(Pipeline(rlm_libraries=["json"])))
    assert restored.rlm.libraries == dspy.Libraries(["json"])
    assert restored.quote.libraries == dspy.Libraries(["json"])


TOTAL = """
from flexshop import Cart


class TotalModule(dspy.Module):
    def forward(self, **inputs):
        cart = Cart(inputs["country"])
        for sku, qty, cents in inputs["lines"]:
            cart.add(sku, qty, cents)
        return dspy.Prediction(total_cents=cart.gross_cents())
"""


class Checkout(dspy.Module):
    """A program whose Flex and RLM both import the user's library, each with its interpreter factory."""

    def __init__(self, shop):
        super().__init__()
        self.total = dspy.Flex(
            "lines: list[tuple[str, int, int]], country: str -> total_cents: int",
            libraries=[shop],
            interpreter_factory=dspy.LocalInterpreter,
        )
        self.rate = dspy.RLM("country -> rate: float", max_iters=1, libraries=[shop], interpreter_factory=dspy.LocalInterpreter)


class _Submits:
    """A scripted action predictor whose single REPL step runs ``code``."""

    def __init__(self, code):
        self.code = code

    def __call__(self, **kwargs):
        return dspy.Prediction(reasoning="Done", code=self.code)


def test_a_program_saved_whole_comes_back_with_its_libraries_and_interpreters(shop, tmp_path):
    program = Checkout(shop)
    program.total._bind_code(TOTAL)
    program.save(tmp_path / "checkout", save_program=True)

    loaded = dspy.load(tmp_path / "checkout", allow_pickle=True)
    assert loaded.total.libraries == loaded.rate.libraries == dspy.Libraries(["flexshop"])
    assert loaded.total._interpreter_factory is dspy.LocalInterpreter and loaded.rate._interpreter_factory is dspy.LocalInterpreter
    # flexshop is on this process's path only: the isolated local worker imports it because it is given the library.
    assert loaded.total(lines=[("pen", 2, 500)], country="DE").total_cents == 1190
    loaded.rate.generate_action = _Submits("from flexshop import vat_rate\nSUBMIT(vat_rate(country))")
    assert loaded.rate(country="FR").rate == 0.2


class Rate(dspy.Module):
    """A module of the user's own that runs code importing its library, as the Libraries page shows."""

    def __init__(self, shop):
        super().__init__()
        self.libraries = dspy.Libraries([shop])

    def forward(self, country):
        interpreter = dspy.resolve_interpreter_factory()()
        interpreter.provide(self.libraries)
        try:
            return dspy.Prediction(rate=interpreter.execute("from flexshop import vat_rate\nvat_rate(country)", {"country": country}))
        finally:
            interpreter.shutdown()


def test_a_module_of_your_own_gives_its_interpreter_its_libraries_and_saves_them(shop, tmp_path):
    with dspy.context(interpreter_factory=dspy.LocalInterpreter):
        assert Rate(shop)(country="FR").rate == 0.2
        # flexshop is on this process's path only: without the libraries, the isolated worker cannot import it.
        with dspy.LocalInterpreter() as bare, pytest.raises(Exception, match="flexshop"):
            bare.execute("import flexshop")

        Rate(shop).save(tmp_path / "rate.json")
        loaded = Rate(shop)
        loaded.load(tmp_path / "rate.json")
        assert loaded(country="DE").rate == 0.19

    class Bare(dspy.Module):
        pass

    with pytest.raises(ValueError, match=r"libraries: this program was saved with the libraries \['flexshop'\]"):
        Bare().load(tmp_path / "rate.json")


def test_a_list_a_module_saves_of_its_own_is_not_taken_for_libraries():
    class Notes(dspy.Module):
        def __init__(self):
            super().__init__()
            self.tags = ["draft"]
            self.answer = dspy.Predict("order -> total")

        def dump_state(self, json_mode=True):
            saved = {"tags": list(self.tags), "changelog": ["v1"], "history": [{"order": "pen"}]}
            return {**super().dump_state(json_mode), **saved}

    Notes().load_state(Notes().dump_state())


def test_a_frozen_sub_module_keeps_its_libraries_as_it_keeps_its_parameters():
    class Outer(dspy.Module):
        def __init__(self, libraries):
            super().__init__()
            self.quote = Quote(libraries)

    saved = Outer(["json"])
    saved.quote.answer.demos = [dspy.Example(order="pen", total="1")]
    state = saved.dump_state()

    with pytest.raises(ValueError, match=r"quote\.libraries: this program was saved with the libraries"):
        Outer(()).load_state(state)
    frozen = Outer(())
    frozen.quote._compiled = True
    frozen.load_state(state)
    assert frozen.quote.answer.demos == []  # left as it was, like its libraries


@pytest.fixture
def warnings_seen(caplog, monkeypatch):
    monkeypatch.setattr(logging.getLogger("dspy"), "propagate", True)  # so that caplog sees dspy's warnings
    caplog.set_level(logging.WARNING)
    return caplog


def test_loading_warns_when_a_modules_libraries_changed_since_it_was_saved(shop, tmp_path, warnings_seen):
    Rate(shop).save(tmp_path / "rate.json")
    Rate(shop).save(tmp_path / "whole", save_program=True)
    record = json.loads((tmp_path / "rate.json").read_text())["metadata"]["libraries"]["libraries"]
    assert record["sources"]["flexshop"]["flexshop/vat.py"] and record["wheels"] == {}

    Rate(shop).load(tmp_path / "rate.json")
    assert "other versions of its libraries" not in warnings_seen.text  # nothing changed

    vat = tmp_path / "flexshop" / "vat.py"
    vat.write_text(vat.read_text().replace("0.19", "0.21"))
    Rate(shop).load(tmp_path / "rate.json")
    dspy.load(tmp_path / "whole", allow_pickle=True)
    changed = "libraries: this program was saved with other versions of its libraries (flexshop/vat.py changed)"
    assert warnings_seen.text.count(changed) == 2


class Nested(dspy.Module):
    """A program with a pre-compiled sub-module, which a state leaves out and a program saved whole holds."""

    def __init__(self, shop, compiled=True):
        super().__init__()
        self.rate = Rate(shop)
        self.rate._compiled = compiled


def test_loading_a_whole_program_warns_of_a_pre_compiled_sub_modules_libraries(shop, tmp_path, warnings_seen):
    Nested(shop).save(tmp_path / "whole", save_program=True)
    Nested(shop).save(tmp_path / "frozen.json")
    assert "libraries" not in json.loads((tmp_path / "frozen.json").read_text())["metadata"]
    Nested(shop, compiled=False).save(tmp_path / "state.json")
    vat = tmp_path / "flexshop" / "vat.py"
    vat.write_text(vat.read_text().replace("0.19", "0.21"))

    Nested(shop).load(tmp_path / "state.json")  # leaves the sub-module as it is
    assert "other versions of its libraries" not in warnings_seen.text
    dspy.load(tmp_path / "whole", allow_pickle=True)
    assert "rate.libraries: this program was saved with other versions of its libraries (flexshop/vat.py changed)" in (
        warnings_seen.text
    )


def test_a_module_without_libraries_saves_no_library_record(tmp_path):
    class WithFlex(dspy.Module):
        def __init__(self):
            super().__init__()
            self.flex = dspy.Flex("order -> total", libraries=["json"])  # a Flex records its own environment

    for program in (dspy.Predict("order -> total"), dspy.ChainOfThought("order -> total"), WithFlex()):
        program.save(tmp_path / "program.json")
        assert "libraries" not in json.loads((tmp_path / "program.json").read_text())["metadata"]


def test_loading_warns_when_a_modules_wheel_was_rebuilt_or_is_gone(tmp_path, warnings_seen):
    class Shop(dspy.Module):
        def __init__(self, built):
            super().__init__()
            self.libraries = dspy.Libraries([built])

    built = wheel(tmp_path)
    Shop(built).save(tmp_path / "shop.json")
    assert json.loads((tmp_path / "shop.json").read_text())["metadata"]["libraries"]["libraries"]["wheels"] == {
        built.name: libraries.wheel_digest(built)
    }

    loading = Shop(built)
    wheel(tmp_path, source="VALUE = 2\n")  # rebuilt under the same name
    loading.load(tmp_path / "shop.json")
    assert f"libraries: this program was saved with other versions of its libraries ({built.name} changed)" in (
        warnings_seen.text
    )

    loading = Shop(built)
    built.unlink()
    loading.load(tmp_path / "shop.json")
    assert f"({built.name} is gone)" in warnings_seen.text


def test_loading_warns_when_a_package_a_wheel_requires_changed(tmp_path, monkeypatch, warnings_seen):
    class Shop(dspy.Module):
        def __init__(self, built):
            super().__init__()
            self.libraries = dspy.Libraries([built])

    monkeypatch.syspath_prepend(str(tmp_path))
    install(tmp_path, "flexneeds", version="1.0")
    importlib.invalidate_caches()
    built = wheel(tmp_path, requires=["flexneeds"])  # which is not installed here
    Shop(built).save(tmp_path / "shop.json")

    shutil.rmtree(tmp_path / "flexneeds-1.0.dist-info")
    install(tmp_path, "flexneeds", version="2.0")
    importlib.invalidate_caches()
    Shop(built).load(tmp_path / "shop.json")
    assert "other versions of its libraries (flexneeds is 2.0, was 1.0)" in warnings_seen.text
