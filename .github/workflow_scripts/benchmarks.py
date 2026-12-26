"""Measure DSPy's benchmarks (tests/benchmarks) for one installed build, and compare two builds.

    benchmarks.py run --python PYTHON --tests TESTS_DIR --mode instructions|walltime|memory --out RESULTS.json [--shards N] [--allow-failures]
    benchmarks.py compare --base RESULTS.json... --head RESULTS.json... --markdown OUT.md [--csv OUT.csv]

`run` copies TESTS_DIR out of the checkout, so the copy imports the DSPy installed in PYTHON's
environment rather than the source tree next to it. `compare` exits with status 1 when a benchmark's
instruction count grew by more than --threshold percent. Wall-clock and memory changes are reported, not enforced.
See tests/benchmarks/README.md.
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MARKER = "<!-- dspy-benchmarks -->"
OVERRIDE_LABEL = "benchmark-regression-ok"  # also named in .github/workflows/benchmarks.yml


def pytest_command(python: str, suite: Path, targets: list[str], args: list[str], prefix=()) -> list[str]:
    # suite is <copy>/tests/benchmarks. Rooting pytest at <copy> loads tests/conftest.py, which defines
    # --deno and the settings fixtures; without --rootdir, pytest picks a root from the working directory.
    root = suite.parents[1]
    cmd = [*prefix, python, "-P", "-m", "pytest", *targets, f"--rootdir={root}", "--continue-on-collection-errors"]
    return cmd + ["-p", "no:cacheprovider", "-q", *args]


def check_exit(cmd: list[str], returncode: int, allow_failures: bool) -> None:
    if returncode != 0 and not (allow_failures and returncode == 1):
        sys.exit(f"Benchmarks failed (exit status {returncode}): {' '.join(cmd)}")


def measure_instructions(python: str, suite: Path, work: Path, allow_failures: bool, shards: int) -> dict[str, int]:
    # pytest-codspeed switches Valgrind's counting on only inside each benchmark and writes one
    # callgrind dump per benchmark, labeled with the test's URI.
    select = ["--extra", "-m", "not walltime and not memory"]
    # A benchmark's count depends slightly on what ran before it in the same process, so the shards are
    # fixed: every Nth collected benchmark, never a dynamic split such as pytest-xdist's.
    collected = subprocess.run(
        pytest_command(python, suite, [str(suite)], ["--collect-only", *select]), capture_output=True, text=True
    )
    ids = [str(suite.parents[1] / line) for line in collected.stdout.splitlines() if "::" in line]
    if not ids:
        sys.exit(f"No benchmarks collected:\n{collected.stdout}{collected.stderr}")
    env = {**os.environ, "CODSPEED_ENV": "1", "PYTHONHASHSEED": "0"}
    valgrind = ("valgrind", "--tool=callgrind", "--instr-atstart=no", f"--callgrind-out-file={work}/callgrind.%p")
    commands = [pytest_command(python, suite, ids[i::shards], ["--codspeed", *select], valgrind) for i in range(shards)]
    processes = [subprocess.Popen(cmd, env=env) for cmd in commands]
    for cmd, process in zip(commands, processes, strict=True):
        check_exit(cmd, process.wait(), allow_failures)
    results = {}
    for dump in work.glob("callgrind.*.*"):
        text = dump.read_text(errors="replace")
        label = re.search(r"^desc: Trigger: Client Request: (\S+::\S+)$", text, re.MULTILINE)
        totals = re.search(r"^totals: (\d+)", text, re.MULTILINE)
        if label and totals:
            results[label.group(1).rsplit("benchmarks/", 1)[-1]] = int(totals.group(1))
    if not results:
        sys.exit("Valgrind recorded no benchmarks.")
    return results


def measure_walltime(python: str, suite: Path, work: Path, allow_failures: bool) -> dict[str, float]:
    args = [
        "--codspeed", "--codspeed-mode=walltime", "--codspeed-warmup-time=0.5", "--codspeed-max-time=1",
        "-m", "walltime", "--deno",
    ]
    cmd = pytest_command(python, suite, [str(suite)], args)
    check_exit(cmd, subprocess.run(cmd, env={**os.environ, "CODSPEED_PROFILE_FOLDER": str(work)}).returncode, allow_failures)
    results = {}
    for path in (work / "results").glob("*.json"):
        for bench in json.loads(path.read_text())["benchmarks"]:
            results[bench["uri"].rsplit("benchmarks/", 1)[-1]] = bench["stats"]["median_ns"]
    return results


def measure_memory(python: str, suite: Path, work: Path, allow_failures: bool) -> dict[str, int]:
    # The retained_memory fixture in tests/benchmarks/conftest.py writes each benchmark's bytes to this file.
    out = work / "memory.json"
    cmd = pytest_command(python, suite, [str(suite)], ["-m", "memory"])
    env = {**os.environ, "DSPY_BENCHMARK_MEMORY_OUT": str(out), "PYTHONHASHSEED": "0"}
    check_exit(cmd, subprocess.run(cmd, env=env).returncode, allow_failures)
    return json.loads(out.read_text())


def run(args: argparse.Namespace) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        suite = Path(tmp) / "suite" / "tests"
        shutil.copytree(args.tests, suite, ignore=shutil.ignore_patterns("__pycache__"))
        work = Path(tmp) / "work"
        work.mkdir()
        if args.mode == "instructions":
            values = measure_instructions(args.python, suite / "benchmarks", work, args.allow_failures, args.shards)
        elif args.mode == "walltime":
            values = measure_walltime(args.python, suite / "benchmarks", work, args.allow_failures)
        else:
            values = measure_memory(args.python, suite / "benchmarks", work, args.allow_failures)
        results = {args.mode: values}
    Path(args.out).write_text(json.dumps(results, indent=2, sort_keys=True))


def load(paths: list[str]) -> dict[str, dict[str, float]]:
    # Several walltime runs of one build are combined by keeping each benchmark's fastest median,
    # which discards runs slowed by a busy runner. Instruction counts and memory don't vary between runs.
    merged: dict[str, dict[str, float]] = {"instructions": {}, "walltime": {}, "memory": {}}
    for path in paths:
        for mode, values in json.loads(Path(path).read_text()).items():
            for name, value in values.items():
                merged[mode][name] = min(value, merged[mode].get(name, value))
    return merged


def fmt(mode: str, value: float | None) -> str:
    if value is None:
        return "-"
    if mode == "instructions":
        return f"{value / 1e6:,.2f}M" if value >= 1e6 else f"{value / 1e3:,.1f}K"
    if mode == "memory":
        return f"{value / 1e6:,.1f} MB" if value >= 1e6 else f"{value / 1e3:,.1f} KB"
    return f"{value / 1e6:,.1f} ms" if value >= 1e6 else f"{value / 1e3:,.1f} µs"


def compare(args: argparse.Namespace) -> None:
    base, head = load(args.base), load(args.head)
    thresholds = {"instructions": args.threshold, "walltime": args.walltime_threshold, "memory": args.threshold}
    rows = []  # (flag, mode, name, base, head, change)
    for mode in ("instructions", "walltime", "memory"):
        for name in sorted(base[mode].keys() | head[mode].keys()):
            old, new = base[mode].get(name), head[mode].get(name)
            change = (new - old) / old * 100 if old and new is not None else None
            flag = change is not None and abs(change) > thresholds[mode]
            if mode == "memory":
                flag = flag and abs(new - old) > 1e6  # a few KB vary from run to run
            rows.append((flag, mode, name, old, new, change))

    regressions = [r for r in rows if r[0] and r[1] == "instructions" and r[5] > 0]
    flagged = [r for r in rows if r[0]]

    def table(selected):
        # GitHub's comment column is about 800px wide, so the change comes right after a short name
        # (test_adapters.py::test_format[...] -> adapters::format[...]) and the unit shows the measure.
        lines = ["| Benchmark | Change | Base → this change |", "|---|---:|---|"]
        for flag, mode, name, old, new, change in selected:
            delta = "new" if old is None else "removed" if new is None else f"{change:+.1f}%"
            short = re.sub(r"(^|::)test_", r"\1", name.replace(".py::", "::"))
            lines.append(f"| `{short}` | {'**' + delta + '**' if flag else delta} | {fmt(mode, old)} → {fmt(mode, new)} |")
        return "\n".join(lines)

    if regressions:
        headline = (
            f"**{len(regressions)} benchmark(s) use more than {args.threshold:g}% more instructions than the base.** "
            f"If the extra work is intended, add the `{OVERRIDE_LABEL}` label and re-run the failed job; "
            "don't change the benchmarks to make the check pass."
        )
    elif flagged:
        headline = f"No instruction count grew by more than {args.threshold:g}%; {len(flagged)} benchmark(s) changed noticeably."
    else:
        headline = (
            f"No benchmark changed by more than {args.threshold:g}% in instructions or memory, "
            f"or {args.walltime_threshold:g}% in wall-clock time."
        )
    parts = [MARKER, "### Benchmarks", headline]
    if args.base_label:
        parts.append(f"Compared with {args.base_label}.")
    if flagged:
        parts.append(table(flagged))
    parts += [
        f"<details><summary>All {len(rows)} benchmarks</summary>\n\n{table(rows)}\n\n</details>",
        "Counts in K and M are instructions; times in µs and ms are wall clock; sizes in KB and MB are memory "
        "a benchmark left allocated. "
        "Instruction counts come from Valgrind and repeat within 1%, and an increase above "
        f"{args.threshold:g}% fails this check. Wall-clock times are the fastest median of two runs on a shared "
        f"runner and, like memory, are only reported. See `tests/benchmarks/README.md`.",
    ]
    Path(args.markdown).write_text("\n\n".join(parts) + "\n")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["benchmark", "measure", "value"])
            units = {"instructions": "instructions", "walltime": "walltime_ns", "memory": "retained_bytes"}
            for mode, unit in units.items():
                for name, value in sorted(head[mode].items()):
                    writer.writerow([name, unit, value])

    if regressions:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("run")
    p.add_argument("--python", required=True)
    p.add_argument("--tests", required=True, type=Path)
    p.add_argument("--mode", required=True, choices=["instructions", "walltime", "memory"])
    p.add_argument("--out", required=True, help="where to write the results")
    p.add_argument("--shards", type=int, default=1, help="Valgrind processes to split the instruction benchmarks across")
    p.add_argument(
        "--allow-failures",
        action="store_true",
        help="keep the results of passing benchmarks when others fail, as when the base build lacks an API a new benchmark uses",
    )
    p.set_defaults(func=run)
    p = sub.add_parser("compare")
    p.add_argument("--base", nargs="+", required=True)
    p.add_argument("--head", nargs="+", required=True)
    p.add_argument("--markdown", required=True)
    p.add_argument("--csv")
    p.add_argument("--base-label", default="")
    p.add_argument("--threshold", type=float, default=10.0)
    p.add_argument("--walltime-threshold", type=float, default=20.0)
    p.set_defaults(func=compare)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
