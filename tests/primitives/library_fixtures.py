"""A project of the user's own and a wheel, for the tests of libraries: ``flexshop``, a package on the path that no
model has seen, and ``wheel``, which writes a wheel of a one-module package as a build backend does."""

import importlib
import sys
import textwrap
import zipfile

import pytest

from dspy.primitives import sandbox_bundle

# A project of the user's own, which no model has seen: a package on the path, not installed.
SHOP = {
    "flexshop/__init__.py": '''
        """flexshop: the shop's own pricing abstractions. Prices are integer cents."""

        from flexshop.cart import Cart, Line
        from flexshop.vat import Country, vat_rate

        __all__ = ["Cart", "Line", "Country", "vat_rate"]
    ''',
    "flexshop/cart.py": '''
        from dataclasses import dataclass, field

        from .vat import vat_rate


        @dataclass
        class Line:
            """One cart line: a SKU, a quantity and a unit price in cents."""

            sku: str
            qty: int
            unit_cents: int


        class Basket:
            """What any basket of lines can tell."""

            def is_empty(self) -> bool:
                """Whether it has no line."""
                return not self.lines

            def gross_cents(self) -> int:
                raise NotImplementedError


        @dataclass
        class Cart(Basket):
            """A cart for one country (ISO code), which decides the VAT rate."""

            country: str
            lines: list[Line] = field(default_factory=list)

            def add(self, sku: str, qty: int, unit_cents: int) -> "Cart":
                """Add a line and return the cart, so calls chain."""
                self.lines.append(Line(sku, qty, unit_cents))
                return self

            def gross_cents(self) -> int:
                """Net plus VAT for the cart's country, rounded half up."""
                net = sum(line.qty * line.unit_cents for line in self.lines)
                return int(net * (1 + vat_rate(self.country)) + 0.5)

            def _audit(self) -> str:
                return repr(self.lines)
    ''',
    "flexshop/vat.py": '''
        import enum

        _RATES = {"DE": 0.19, "FR": 0.20}


        class Country(enum.Enum):
            DE = "DE"
            FR = "FR"


        def vat_rate(country: str) -> float:
            """The standard VAT rate of a country, by ISO code.

            Unknown countries raise KeyError.
            """
            return _RATES[country]
    ''',
    # Nothing above imports these.
    "flexshop/reports.py": """
        import flexshop_not_installed_anywhere


        def monthly_report():
            return "report"
    """,
    "flexshop/receipts/__init__.py": '''
        import pydantic


        class Receipt(pydantic.BaseModel):
            """What a customer gets."""

            total_cents: int
            note: str = ""


        def optional():
            try:
                import flexshop_not_installed_anywhere  # an optional import, which nothing provides
            except ImportError:
                return None
            return flexshop_not_installed_anywhere
    ''',
}


def write(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip())


@pytest.fixture
def shop(tmp_path, monkeypatch):
    write(tmp_path, SHOP)
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    yield importlib.import_module("flexshop")
    for name in [name for name in sys.modules if name.split(".")[0] == "flexshop"]:
        del sys.modules[name]
    sandbox_bundle._library_plans.clear()


def wheel(folder, name="flexwheel", version="1.0", platform="any", source="VALUE = 1\n", requires=()):
    """A wheel of a one-module package, as a build backend writes it."""
    path = folder / f"{name}-{version}-py3-none-{platform}.whl"
    info = f"{name}-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{name}/__init__.py", source)
        archive.writestr(f"{info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
                         + "".join(f"Requires-Dist: {requirement}\n" for requirement in requires))
        archive.writestr(f"{info}/WHEEL", f"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-{platform}\n")
        archive.writestr(f"{info}/RECORD", f"{name}/__init__.py,,\n{info}/METADATA,,\n{info}/WHEEL,,\n{info}/RECORD,,\n")
    return path


def install(folder, name, version="1.0", requires=(), files=None):
    """A pure-Python package in ``folder`` as pip installs it: its ``files`` and the metadata that lists them."""
    files = files or {f"{name}/__init__.py": "VALUE = 1\n"}
    info = f"{name}-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    metadata += "".join(f"Requires-Dist: {requirement}\n" for requirement in requires)
    record = "".join(f"{file},,\n" for file in [*files, f"{info}/METADATA", f"{info}/RECORD"])
    write(folder, {**files, f"{info}/METADATA": metadata, f"{info}/RECORD": record})
