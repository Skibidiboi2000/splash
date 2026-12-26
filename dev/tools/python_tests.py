#!/usr/bin/env python3
"""Run the Python tests a module to a process, several processes at a time."""

import argparse
import itertools
import os
import re
import subprocess
import sys
import time
import unittest
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from fnmatch import fnmatch
from pathlib import Path

# The processes the longest modules take, each with every so many-th of their tests.
PARTS = {
    "test_build_identity": 4,
    "test_gguf_metadata": 3,
    "test_installed_components": 5,
    "test_makefile": 2,
    "test_serving_benchmark": 4,
    "test_upstream": 5,
}
# unittest's own test for a file discovery imports.
MODULE_FILE = re.compile(r"[_a-z]\w*\.py$", re.IGNORECASE)
RAN = re.compile(r"^Ran (\d+) tests? in ", re.MULTILINE)
OUTCOME = re.compile(r"^(?:OK|FAILED)(?: \((.*)\))?$", re.MULTILINE)


def modules(start: Path, pattern: str) -> list[Path]:
    """The files unittest's discovery would import as test modules."""
    found = []
    for directory, subdirectories, files in os.walk(start):
        here = Path(directory)
        subdirectories[:] = sorted(
            each for each in subdirectories if (here / each / "__init__.py").is_file()
        )
        found += [
            here / name
            for name in sorted(files)
            if MODULE_FILE.match(name) and fnmatch(name, pattern)
        ]
    return found


def module_name(path: Path) -> str:
    return ".".join(path.with_suffix("").parts)


def counts(output: str) -> dict[str, int]:
    """A module's tests, failures, errors and skips, from unittest's summary."""
    result = {"tests": sum(int(each) for each in RAN.findall(output))}
    for details in OUTCOME.findall(output):
        for item in filter(None, details.split(", ")):
            kind, _, number = item.partition("=")
            if number.isdigit():
                result[kind] = result.get(kind, 0) + int(number)
    return result


def tests(suite: unittest.TestSuite) -> Iterator[unittest.TestCase]:
    for each in suite:
        yield from tests(each) if isinstance(each, unittest.TestSuite) else [each]


def run_part(name: str, part: int, parts: int) -> int:
    sys.path[0] = os.getcwd()  # As python -m unittest has it.
    every = tests(unittest.defaultTestLoader.loadTestsFromName(name))
    suite = unittest.TestSuite(itertools.islice(every, part, None, parts))
    return not unittest.TextTestRunner().run(suite).wasSuccessful()


def run(name: str, part: int, parts: int) -> tuple[str, int, str, float]:
    started = time.monotonic()
    command = ["-m", "unittest", name]
    if parts > 1:
        command = [__file__, "--part", name, str(part), str(parts)]
        name += f" part {part + 1} of {parts}"
    result = subprocess.run(
        [sys.executable, *command],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return name, result.returncode, result.stdout, time.monotonic() - started


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--start", type=Path, default=Path("dev/tests"))
    parser.add_argument("--pattern", default="test_*.py")
    if sys.argv[1:2] == ["--part"]:
        return run_part(sys.argv[2], *map(int, sys.argv[3:]))
    arguments = parser.parse_args(argv)
    if arguments.jobs < 1:
        parser.error("--jobs takes a count of 1 or more")
    paths = modules(arguments.start, arguments.pattern)
    if not paths:
        print(f"no test modules match {arguments.pattern} in {arguments.start}")
        return 1
    # Those in parts and the largest first, so that none of the longest starts last.
    paths.sort(key=lambda path: (path.stem in PARTS, path.stat().st_size), reverse=True)
    runs = [
        (module_name(path), part, parts)
        for path in paths
        for parts in [PARTS.get(path.stem, 1)]
        for part in range(parts)
    ]
    started = time.monotonic()
    totals: dict[str, int] = {}
    failed = []
    with ThreadPoolExecutor(arguments.jobs) as pool:
        for future in as_completed([pool.submit(run, *each) for each in runs]):
            name, returncode, output, seconds = future.result()
            found = counts(output)
            for kind, number in found.items():
                totals[kind] = totals.get(kind, 0) + number
            if returncode:
                failed.append(name)
                print(f"FAIL {name} ({seconds:.1f} s):\n{output}", flush=True)
            else:
                print(
                    f"ok   {name}: {found['tests']} tests in {seconds:.1f} s",
                    flush=True,
                )
    details = ", ".join(
        f"{kind}={number}" for kind, number in sorted(totals.items()) if kind != "tests"
    )
    print(
        f"Ran {totals.get('tests', 0)} tests in {len(paths)} modules, {arguments.jobs} at a time, "
        f"in {time.monotonic() - started:.1f} s" + (f" ({details})" if details else "")
    )
    if failed:
        print("failed: " + " ".join(sorted(failed)))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
