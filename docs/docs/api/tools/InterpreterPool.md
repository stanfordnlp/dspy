# dspy.InterpreterPool

`InterpreterPool` is an `interpreter_factory` that keeps interpreters started ahead of need. Each call still returns
a fresh interpreter that has run no code, but usually one that has already started, so a `dspy.Flex` forward or a
`dspy.RLM` call doesn't wait for a sandbox to boot. With the default `PythonInterpreter`, a pooled interpreter has also
loaded dspy, which is the first thing a `Flex` forward imports.

```python
import dspy

pool = dspy.InterpreterPool(size=2)
program = dspy.Flex("question -> answer", interpreter_factory=pool)
```

The pool starts `size` interpreters in the background and starts a replacement whenever it hands one out. When none
is ready, a call makes a new interpreter on the spot, as the plain factory would.

Pick `size` by how calls arrive. One interpreter is enough when each call spends longer in LM calls than a sandbox
takes to start (well under a second). Calls that run back to back with little LM time, or in parallel threads such
as `dspy.Evaluate(num_threads=...)`, need one for each call in flight.

!!! warning "Idle interpreters hold memory"
    Every pooled interpreter is a running sandbox process. A `PythonInterpreter` with dspy loaded holds about 400 MB,
    so size the pool to your machine. Idle interpreters are shut down by `close()`, when the pool is used as a
    context manager, when the pool is garbage-collected, and at exit.

`factory` must return interchangeable interpreters, because the pool calls it before the interpreter is needed. A
factory whose interpreters depend on when it is called, for example on the current input, should not be pooled.

## Reusing interpreters

Starting a sandbox takes over a second of CPU-bound work, so calls that run back to back or in many threads spend
most of their time starting sandboxes, even with a pool. With `reuse=True`, a `PythonInterpreter` that a call shuts
down is reset and returned to the pool instead, and the next call gets it without a start:

```python
pool = dspy.InterpreterPool(reuse=True)
dspy.configure(interpreter_factory=pool)  # every RLM and Flex call reuses the pool's interpreters
```

The reset undoes what a call usually leaves behind: global names, module and class attributes, builtins, `sys.argv`,
`sys.path`, environment variables, the working directory, dspy settings, logger levels, files under `/tmp`, and tools
(see the API reference below for the full list). It does not undo everything a fresh sandbox would, such as changes
inside module-level lists and dicts or to modules a previous call imported first, so use it for calls that may
share a sandbox, not to separate code you don't trust. The pool keeps every interpreter it gets back, as many as
were in use at once, until it is closed.

<!-- START_API_REF -->
::: dspy.InterpreterPool
    handler: python
    options:
        members:
            - __call__
            - close
        show_source: true
        show_root_heading: true
        heading_level: 2
        docstring_style: google
        show_root_full_path: true
        show_object_full_path: false
        separate_signature: false
        inherited_members: true
<!-- END_API_REF -->
