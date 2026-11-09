"""Routing-seed spread: how much of a pipeline's mapped result is the
pipeline and how much is Sabre's luck?

For each headline pipeline and circuit, the optimised circuit is mapped
once per seed and mapped 2q count, depth and estimated fidelity are
recorded. Output: results/routing_seeds_<backend>.csv, one row per
(circuit, pipeline, seed), plus a printed mean/std summary per pipeline.

    .venv/Scripts/python.exe scripts/routing_seeds.py [--seeds 5] [--backend FakeGuadalupeV2]
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from qcbench.benchmarks import load_all, to_common_basis  # noqa: E402
from qcbench.config import FAKE_BACKEND_NAME, RESULTS_DIR  # noqa: E402
from qcbench.correctness import equivalent  # noqa: E402
from qcbench.mapping import get_backend, map_to_backend  # noqa: E402
from qcbench.measures import estimated_fidelity, static_measures  # noqa: E402
from qcbench.pipelines import get_pipeline  # noqa: E402
from run_all import circuit_hash, code_hash  # noqa: E402

HEADLINE = ["p0_baseline", "p2_zx_teleport_raw", "p3_pauli", "p4_mixed", "ref_tket"]
FIELDS = ["name", "family", "n_qubits", "pipeline", "backend", "seed", "correct",
          "map_two_qubit_gates", "map_depth", "map_est_fidelity", "circuit_hash", "code_hash"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--backend", default=FAKE_BACKEND_NAME)
    ap.add_argument("--pipelines", default=",".join(HEADLINE))
    args = ap.parse_args()
    out = RESULTS_DIR / f"routing_seeds_{args.backend}.csv"
    backend = get_backend(args.backend)
    pipelines = [get_pipeline(p) for p in args.pipelines.split(",")]
    t_start = time.perf_counter()
    code_fp = code_hash()
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for spec, qc in load_all():
            for p in pipelines:
                opt = to_common_basis(p.run(qc)[0])
                for seed in range(args.seeds):
                    mapped = map_to_backend(opt, args.backend, seed=1000 + seed)
                    m = static_measures(mapped)
                    w.writerow({"name": spec.name, "family": spec.family, "n_qubits": spec.n_qubits,
                                "pipeline": p.name, "backend": args.backend, "seed": 1000 + seed,
                                "correct": equivalent(qc, mapped),
                                "map_two_qubit_gates": m["two_qubit_gates"], "map_depth": m["depth"],
                                "map_est_fidelity": estimated_fidelity(mapped, backend),
                                "circuit_hash": circuit_hash(spec), "code_hash": code_fp})
                f.flush()
            print(f"{spec.name:18s} done ({time.perf_counter() - t_start:.0f}s)", flush=True)
    df = pd.read_csv(out)
    bad = int((~df.correct).sum())
    print("\nincorrect rows:", bad, "(excluded from the spread below)")
    df = df[df.correct]
    g = df.groupby(["name", "pipeline"]).map_two_qubit_gates
    spread = (g.std() / g.mean()).groupby("pipeline").mean()
    print("\nmean relative std of mapped 2q count across seeds, per pipeline:")
    print(spread.round(3).to_string())
    print("\nwrote", out)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
