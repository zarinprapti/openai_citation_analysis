#!/usr/bin/env python3
"""Run the test suite from anywhere.

`python -m unittest discover -s tests` only works when the current directory is
the one containing `tests/`. Run it from the parent folder (very easy after
unzipping) and you get:

    ImportError: Start directory is not importable: 'tests'

which looks like a broken package and isn't. This script resolves paths
relative to its OWN location, so it works no matter where you call it from:

    py run_tests.py                         (from inside the project)
    py C:\\path\\to\\sca_project\\run_tests.py  (from anywhere)
"""

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TESTS = ROOT / "tests"


def main():
    if not TESTS.is_dir():
        print(f"error: no tests directory next to this script ({TESTS})", file=sys.stderr)
        print("The project folder looks incomplete. Re-unzip the package.", file=sys.stderr)
        return 2

    # Make both the package and the tests importable regardless of cwd.
    for path in (ROOT, TESTS):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    # Several tests open config files by relative path ("config/study_pilot.json"),
    # which resolve against the working directory. Move there so the suite behaves
    # identically no matter where the script was invoked from.
    os.chdir(ROOT)

    print(f"project : {ROOT}")
    print(f"python  : {sys.version.split()[0]} on {sys.platform}")
    print()

    suite = unittest.defaultTestLoader.discover(str(TESTS), pattern="test*.py",
                                                top_level_dir=str(TESTS))
    result = unittest.TextTestRunner(verbosity=1).run(suite)

    print()
    if result.wasSuccessful():
        print(f"OK — {result.testsRun} tests passed"
              + (f", {len(result.skipped)} skipped" if result.skipped else ""))
        print("The package is working. Next: py run.py plan --config config/study_pilot.json "
              "--batch data/pilot")
        return 0

    print(f"FAILED — {len(result.failures)} failures, {len(result.errors)} errors "
          f"out of {result.testsRun} tests")
    print("Do not collect data until this passes. Send the output above for diagnosis.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
