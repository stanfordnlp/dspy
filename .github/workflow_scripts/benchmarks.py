"""Measure DSPy's benchmarks (tests/benchmarks) for one installed build, and compare two builds.

    benchmarks.py run --python PYTHON --tests TESTS_DIR --mode check|instructions|walltime [--out RESULTS.json] [--allow-failures]
    benchmarks.py compare --base RESULTS.json... --head RESULTS.json... --markdown OUT.md [--csv OUT.csv]

`run` copies TESTS_DIR out of the checkout, so the copy imports the DSPy installed in PYTHON's
environment rather than the source tree next to it. `compare` exits with status 1 when a benchmark's
instruction count grew by more than --threshold percent. Wall-clock changes are reported, not enforced.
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


def run_pytest(python: str, suite: Path, args: list[str], env: dict[str, str], allow_failures: bool, prefix=()) -> None:
    # suite is <copy>/tests/benchmarks. Rooting pytest at <copy> loads tests/conftest.py, which defines
    # --deno and the settings fixtures; without --rootdir, pytest picks a root from the working directory.
    root = suite.parents[1]
    cmd = [*prefix, python, "-P", "-m", "pytest", str(suite), f"--rootdir={root}", "--continue-on-collection-errors"]
    cmd += ["-p", "no:cacheprovider", "-q", *args]
    result = subprocess.run(cmd, env={**os.environ, **env})
    if result.returncode != 0 and not (allow_failures and result.returncode == 1):
        sys.exit(f"Benchmarks failed (exit status {result.returncode}): {' '.join(cmd)}")


def measure_instructions(python: str, suite: Path, work: Path, allow_failures: bool) -> dict[str, int]:
    # pytest-codspeed switches Valgrind's counting on only inside each benchmark and writes one
    # callgrind dump per benchmark, labeled with the test's URI.
    valgrind = ("valgrind", "--tool=callgrind", "--instr-atstart=no", f"--callgrind-out-file={work}/callgrind.%p")
    env = {"CODSPEED_ENV": "1", "PYTHONHASHSEED": "0"}
    run_pytest(python, suite, ["--codspeed", "--extra", "-m", "not walltime"], env, allow_failures, prefix=valgrind)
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
    args = ["--codspeed", "--codspeed-mode=walltime", "--codspeed-max-time=5", "-m", "walltime", "--deno"]
    run_pytest(python, suite, args, {"CODSPEED_PROFILE_FOLDER": str(work)}, allow_failures)
    results = {}
    for path in (work / "results").glob("*.json"):
        for bench in json.loads(path.read_text())["benchmarks"]:
            results[bench["uri"].rsplit("benchmarks/", 1)[-1]] = bench["stats"]["median_ns"]
    return results


def check(python: str, suite: Path, work: Path, allow_failures: bool) -> None:
    # Runs every benchmark once as a plain test, which also builds the Deno sandbox cache.
    run_pytest(python, suite, ["--deno", "--extra"], {}, allow_failures)


def run(args: argparse.Namespace) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        suite = Path(tmp) / "suite" / "tests"
        shutil.copytree(args.tests, suite, ignore=shutil.ignore_patterns("__pycache__"))
        work = Path(tmp) / "work"
        work.mkdir()
        if args.mode == "check":
            check(args.python, suite / "benchmarks", work, args.allow_failures)
            return
        measure = measure_instructions if args.mode == "instructions" else measure_walltime
        results = {args.mode: measure(args.python, suite / "benchmarks", work, args.allow_failures)}
    Path(args.out).write_text(json.dumps(results, indent=2, sort_keys=True))


def load(paths: list[str]) -> dict[str, dict[str, float]]:
    # Several walltime runs of one build are combined by keeping each benchmark's fastest median,
    # which discards runs slowed by a busy runner. Instruction counts don't vary between runs.
    merged: dict[str, dict[str, float]] = {"instructions": {}, "walltime": {}}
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
    return f"{value / 1e6:,.1f} ms" if value >= 1e6 else f"{value / 1e3:,.1f} µs"


def compare(args: argparse.Namespace) -> None:
    base, head = load(args.base), load(args.head)
    thresholds = {"instructions": args.threshold, "walltime": args.walltime_threshold}
    rows = []  # (flag, mode, name, base, head, change)
    for mode in ("instructions", "walltime"):
        for name in sorted(base[mode].keys() | head[mode].keys()):
            old, new = base[mode].get(name), head[mode].get(name)
            change = (new - old) / old * 100 if old and new is not None else None
            flag = change is not None and abs(change) > thresholds[mode]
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
        headline = f"**{len(regressions)} benchmark(s) use more than {args.threshold:g}% more instructions than the base.**"
    elif flagged:
        headline = f"No instruction count grew by more than {args.threshold:g}%; {len(flagged)} benchmark(s) changed noticeably."
    else:
        headline = (
            f"No benchmark changed by more than {args.threshold:g}% in instructions "
            f"or {args.walltime_threshold:g}% in wall-clock time."
        )
    parts = [MARKER, "### Benchmarks", headline]
    if args.base_label:
        parts.append(f"Compared with {args.base_label}.")
    if flagged:
        parts.append(table(flagged))
    parts += [
        f"<details><summary>All {len(rows)} benchmarks</summary>\n\n{table(rows)}\n\n</details>",
        "Counts in K and M are instructions; times in µs and ms are wall clock. "
        "Instruction counts come from Valgrind and repeat within 1%, and an increase above "
        f"{args.threshold:g}% fails this check. Wall-clock times are the fastest median of two runs on a shared "
        f"runner and are only reported. See `tests/benchmarks/README.md`.",
    ]
    Path(args.markdown).write_text("\n\n".join(parts) + "\n")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["benchmark", "measure", "value"])
            for mode in ("instructions", "walltime"):
                for name, value in sorted(head[mode].items()):
                    writer.writerow([name, "instructions" if mode == "instructions" else "walltime_ns", value])

    if regressions:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("run")
    p.add_argument("--python", required=True)
    p.add_argument("--tests", required=True, type=Path)
    p.add_argument("--mode", required=True, choices=["check", "instructions", "walltime"])
    p.add_argument("--out", help="where to write the results; required except in check mode")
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
