"""Verify the saved benchmark set.

For every circuit in circuits/manifest.csv:
  1. it loads from QASM,
  2. it uses only the common gate set,
  3. the saved circuit is equivalent to a freshly regenerated raw
     (algorithm-level) circuit, so the basis conversion lost nothing.

Run after any library upgrade or change to benchmarks.py:
    .venv\\Scripts\\python.exe scripts\\check_benchmarks.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qcbench.benchmarks import _catalogue, load_all  # noqa: E402
from qcbench.config import COMMON_BASIS  # noqa: E402
from qcbench.correctness import equivalent  # noqa: E402

raw = {name: qc for name, _, _, qc in _catalogue()}
failures = 0
t0 = time.perf_counter()
for spec, qc in load_all():
    t1 = time.perf_counter()
    extra = set(qc.count_ops()) - set(COMMON_BASIS)
    ok_basis = not extra
    ok_equiv = equivalent(raw[spec.name], qc)
    status = "ok" if (ok_basis and ok_equiv) else "FAIL"
    failures += status == "FAIL"
    print(f"[{status:4s}] {spec.name:18s} basis={'ok' if ok_basis else extra} "
          f"equiv={ok_equiv} ({time.perf_counter() - t1:.1f}s)")
print(f"\n{failures} failures, {time.perf_counter() - t0:.1f}s total")
sys.exit(1 if failures else 0)
