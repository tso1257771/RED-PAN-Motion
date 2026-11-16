"""Make ``rpm_bench`` and the entry-point modules importable when pytest runs from any directory
(for example ``PYTHONPATH=. python -m pytest benchmarks/tests`` from the repository root)."""

import os
import sys
from pathlib import Path

# the shared tests score only the models of this repository; tests of an extra-model module set
# RPM_BENCH_EXTRA_MODELS themselves (rpm_bench/extra.py)
os.environ["RPM_BENCH_EXTRA_MODELS"] = ""

BENCH = Path(__file__).resolve().parents[1]
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))
