# Benchmarks

These benchmarks measure the overhead DSPy adds around LM calls: building programs, formatting and parsing prompts, cache keys, saving and loading, streaming, tools, callbacks, retrieval, batching, `Evaluate`, the optimizers, `RLM`, `Flex`, and the code interpreters and `InterpreterPool`. A fake LM stands in for the model, so nothing touches the network. Optimizers call internal signatures a scripted fake can't anticipate, so their benchmarks use `utils.PlaceholderAdapter`, which formats each prompt for real and answers every output field with a placeholder of its type.

Every pull request runs them in the **Benchmarks** workflow, which compares the pull request with its base branch. Instruction counts and wall-clock times are measured in parallel jobs, with the base and the pull request on the same runner within each job, so results arrive in under four minutes. The result appears in three places:

- a comment on the pull request, updated on every push, listing what changed;
- the **Benchmarks** check, which fails when a benchmark uses more than 10% more instructions than the base. When the extra work is intended, such as a feature that does more per call, add the `benchmark-regression-ok` label and re-run the failed job. Don't shrink or delete a benchmark to make the check pass;
- the workflow run's summary page, with the full table.

Each push to `main` also saves its results as a `benchmark-results` workflow artifact, for comparing any two commits later.

## Three kinds of measurement

Most benchmarks count CPU instructions under Valgrind instead of timing them. Counts repeat within 1% from run to run, even on a busy shared runner, so a 10% threshold catches real regressions without flaky failures.

Instruction counting only sees the benchmark's own process. `test_processes.py` covers work that runs in another process: importing DSPy in a fresh interpreter, the `LocalInterpreter` and Deno `PythonInterpreter` sandboxes, and `Flex`, which runs its program in one. These are marked `walltime` and measured in wall-clock time: the workflow runs the base and the pull request twice each, alternating, and keeps each benchmark's fastest median. Wall-clock changes are reported but don't fail the check. A benchmark whose rounds need untimed preparation, such as waiting for `InterpreterPool` to refill, uses `benchmark.pedantic(..., setup=...)`.

`test_memory.py` measures memory DSPy keeps after calls return, such as formatted images it should have let go. These are marked `memory` and pass a function to the `retained_memory` fixture, which runs it under `tracemalloc` and returns the bytes still allocated once garbage is collected. The walltime job measures them once per build, in a few seconds. Memory changes over 10% and 1 MB are reported but don't fail the check; each benchmark asserts its own bound, so the regular test suite catches a leak.

## Writing a benchmark

A benchmark is an ordinary pytest test that passes the code to measure to the `benchmark` fixture from [pytest-codspeed](https://github.com/CodSpeedHQ/pytest-codspeed):

```python
def test_parse_string_signature(benchmark):
    signature = benchmark(dspy.Signature, "question: str -> answer: str")
    assert list(signature.output_fields) == ["answer"]
```

Only the call passed to `benchmark` is measured, so build inputs and fakes outside it. The measured call can run more than once, so it must not depend on state a previous run used up. `utils.cycling_lm` replays a `DummyLM` script in a loop for this reason. Assert on the result: the regular test suite runs every benchmark once as a correctness check. Mark a benchmark `walltime` when its work happens in another process. A memory benchmark doesn't use `benchmark`:

```python
@pytest.mark.memory
def test_retained_after_calls(retained_memory):
    retained = retained_memory(lambda: [program(question=f"Q{i}") for i in range(40)])
    assert retained < 100_000
```

## Running locally

Run them as tests:

```sh
uv run pytest tests/benchmarks            # add --deno for the PythonInterpreter benchmarks, --extra for MIPROv2 (needs optuna)
```

Measure and compare two environments the way CI does. This needs Valgrind (`apt install valgrind`) and an environment per build with DSPy, its `dev`, `deno`, and `optuna` extras, and pytest-codspeed:

```sh
python .github/workflow_scripts/benchmarks.py run --python BASE_ENV/bin/python --tests tests --mode instructions --shards 2 --out base.json
python .github/workflow_scripts/benchmarks.py run --python HEAD_ENV/bin/python --tests tests --mode instructions --shards 2 --out head.json
python .github/workflow_scripts/benchmarks.py run --python HEAD_ENV/bin/python --tests tests --mode memory --out head-memory.json  # likewise for the base
python .github/workflow_scripts/benchmarks.py compare --base base*.json --head head*.json --markdown report.md
```

## Why not CodSpeed

These are standard pytest-codspeed benchmarks, and [CodSpeed](https://codspeed.io) would run them as they are. CodSpeed needs its GitHub App installed on the `stanfordnlp` organization, so the workflow runs them under stock Valgrind itself. pytest-codspeed switches Valgrind's counting on only inside each benchmark and writes one count per benchmark, which `.github/workflow_scripts/benchmarks.py` reads.
