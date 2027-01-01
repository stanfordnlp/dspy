# dspy.Libraries

`Libraries` lists what generated code may import, besides dspy and the standard library.

```python
import dspy
import shopkit  # a package of your project

shop = dspy.Libraries([shopkit, shopkit.cart.Cart, "shopkit.pricing"])
```

Each entry can be:

- a module, such as `shopkit`
- a class or function, such as `shopkit.cart.Cart`, to show an optimizer only part of a large package
- a name, such as `"shopkit.pricing"` or `"shopkit.cart:Cart"`
- the path of a `.whl` file

If a package's `__init__.py` is empty, list the modules you need, such as `"shopkit.pricing"`. Do the same for modules
that are imported by a computed name.

Code that needs your network, credentials or state should be a tool instead.

## What the interpreter gets

A `dspy.PythonInterpreter` sandbox gets your modules and everything they import:

- **Your code** is copied as source. Data files are not copied.
- **Pure-Python packages** are copied from your environment where possible.
- **Compiled packages** come from Pyodide. If Pyodide doesn't have one, build a wheel with `pyodide build` and add the
  `.whl` file to the list. What the wheel requires is added too.

If a library always imports a package that the sandbox can't have, starting the sandbox raises an error. If the import
is inside a function or a `try`, it may be optional, so you only get a warning.

A `dspy.LocalInterpreter` imports the libraries from your environment. It doesn't install wheels, so install those
packages yourself.

## Using libraries in your own module

`dspy.Flex` and `dspy.RLM` take `libraries=`. In your own module, set them as an attribute. Then give them to each
interpreter before it starts:

```python
class Quote(dspy.Module):
    def __init__(self):
        super().__init__()
        self.libraries = dspy.Libraries([shopkit])

    def forward(self, order):
        interpreter = dspy.resolve_interpreter_factory()()
        interpreter.provide(self.libraries)
        ...
```

## Saving and loading

A saved module lists its libraries.

- Loading it into a module with different libraries raises an error.
- Saving also records their versions and a hash of your own files. Loading warns if they changed. A `dspy.Flex` warns on
  its first call instead.

<!-- START_API_REF -->
::: dspy.Libraries
    handler: python
    options:
        members:
            - modules
            - declaration
        show_source: true
        show_root_heading: true
        heading_level: 2
        docstring_style: google
        show_root_full_path: true
        show_object_full_path: false
        separate_signature: false
        inherited_members: true
<!-- END_API_REF -->
