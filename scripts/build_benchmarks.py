"""Generate the benchmark set into circuits/ and write circuits/manifest.csv.

Run:  .venv\\Scripts\\python.exe scripts\\build_benchmarks.py
Re-running overwrites the files; they are deterministic, so git should show
no diff unless a builder or a library version changed.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qcbench.benchmarks import build_all  # noqa: E402

t0 = time.perf_counter()
specs = build_all()
print(f"\n{len(specs)} circuits written in {time.perf_counter() - t0:.1f}s")
