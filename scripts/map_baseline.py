"""Map every benchmark circuit (P0, no optimisation) onto the fake backend.

Checks correctness of each mapped circuit, records measures before and after
mapping plus estimated fidelity, and compares our layout+routing-only pass
manager against Qiskit's stock level-1 transpile on the same circuits.

Writes results/p0_mapping.csv.
Run:  .venv\\Scripts\\python.exe scripts\\map_baseline.py
"""

import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qcbench.benchmarks import load_all  # noqa: E402
from qcbench.config import RESULTS_DIR  # noqa: E402
from qcbench.correctness import equivalent  # noqa: E402
from qcbench.mapping import get_backend, map_to_backend, preset_level1  # noqa: E402
from qcbench.measures import estimated_fidelity, static_measures  # noqa: E402

backend = get_backend()
rows, failures = [], 0
print(f"{'circuit':18s} {'2q pre':>6s} {'2q map':>6s} {'2q L1':>6s} {'T pre':>5s} {'T map':>5s} "
      f"{'T L1':>5s} {'depth map':>9s} {'estF':>6s} {'ok':>3s} {'t(s)':>5s}")
for spec, qc in load_all():
    t0 = time.perf_counter()
    pre = static_measures(qc)
    mapped = map_to_backend(qc)
    post = static_measures(mapped)
    l1 = static_measures(preset_level1(qc))
    ok = equivalent(qc, mapped)
    failures += not ok
    fid = estimated_fidelity(mapped, backend)
    dt = time.perf_counter() - t0
    rows.append({"name": spec.name, "family": spec.family, "n_qubits": spec.n_qubits,
                 **{f"pre_{k}": v for k, v in pre.items()},
                 **{f"map_{k}": v for k, v in post.items()},
                 **{f"l1_{k}": v for k, v in l1.items()},
                 "map_est_fidelity": fid, "correct": ok})
    print(f"{spec.name:18s} {pre['two_qubit_gates']:6d} {post['two_qubit_gates']:6d} "
          f"{l1['two_qubit_gates']:6d} {pre['t_count']:5d} {post['t_count']:5d} {l1['t_count']:5d} "
          f"{post['depth']:9d} {fid:6.3f} {'ok' if ok else 'BAD':>3s} {dt:5.1f}")

RESULTS_DIR.mkdir(exist_ok=True)
out = RESULTS_DIR / "p0_mapping.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"\n{failures} correctness failures; wrote {out}")
sys.exit(1 if failures else 0)
