"""Experiment driver: every circuit x every pipeline, before and after mapping.

For each (circuit, pipeline):
  1. run the pipeline, timing it
  2. normalise the output to the common basis {h, rz, cx} (translation only,
     no optimisation) so gate counts are comparable across toolkits
  3. correctness check against the original
  4. static measures before mapping
  5. map onto the fake backend (shared layout+routing step), timing it
  6. measures + estimated fidelity after mapping, correctness check again

One wide row per (circuit, pipeline) is appended to the CSV as soon as it is
done, so a crash loses nothing. Re-running with --resume skips rows already
present.

Examples:
    .venv\\Scripts\\python.exe scripts\\run_all.py
    .venv\\Scripts\\python.exe scripts\\run_all.py --pipelines p0_baseline,p1_gatelevel --families qft,qaoa
    .venv\\Scripts\\python.exe scripts\\run_all.py --resume
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qcbench.benchmarks import load_all, to_common_basis  # noqa: E402
from qcbench.config import RESULTS_DIR  # noqa: E402
from qcbench.correctness import equivalent  # noqa: E402
from qcbench.mapping import get_backend, map_to_backend  # noqa: E402
from qcbench.measures import estimated_fidelity, static_measures  # noqa: E402
from qcbench.pipelines import available, get_pipeline  # noqa: E402

STATIC = ["total_gates", "two_qubit_gates", "depth", "t_count", "non_clifford_rz"]
FIELDS = (["name", "family", "n_qubits", "pipeline", "status", "error",
           "compile_time_s", "map_time_s", "correct_pre", "correct_map"]
          + [f"pre_{k}" for k in STATIC] + [f"map_{k}" for k in STATIC]
          + ["map_est_fidelity"])


def normalise(qc):
    """Same conversion the benchmark files went through: translation to the
    common basis plus clean-up of translation artefacts, no optimisation."""
    return to_common_basis(qc)


def run_one(spec, qc, pipeline, backend, do_map=True) -> dict:
    row = {"name": spec.name, "family": spec.family, "n_qubits": spec.n_qubits,
           "pipeline": pipeline.name, "status": "ok", "error": ""}
    try:
        out, row["compile_time_s"] = pipeline.run(qc)
        out = normalise(out)
        row["correct_pre"] = equivalent(qc, out)
        row.update({f"pre_{k}": v for k, v in static_measures(out).items()})
        if do_map:
            t0 = time.perf_counter()
            mapped = map_to_backend(out)
            row["map_time_s"] = time.perf_counter() - t0
            row["correct_map"] = equivalent(qc, mapped)
            row.update({f"map_{k}": v for k, v in static_measures(mapped).items()})
            row["map_est_fidelity"] = estimated_fidelity(mapped, backend)
        if not row["correct_pre"] or (do_map and not row["correct_map"]):
            row["status"] = "incorrect"
    except Exception as e:  # noqa: BLE001
        row["status"] = "error"
        row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        traceback.print_exc()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipelines", default=",".join(available()))
    ap.add_argument("--families", default=None)
    ap.add_argument("--circuits", default=None)
    ap.add_argument("--out", default=str(RESULTS_DIR / "results.csv"))
    ap.add_argument("--no-map", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    done = set()
    if args.resume and out.exists():
        with open(out, newline="") as f:
            done = {(r["name"], r["pipeline"]) for r in csv.DictReader(f)}
    write_header = not (args.resume and out.exists())

    pipelines = [get_pipeline(p) for p in args.pipelines.split(",")]
    families = args.families.split(",") if args.families else None
    only = set(args.circuits.split(",")) if args.circuits else None
    backend = get_backend()

    f = open(out, "a" if args.resume else "w", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if write_header:
        w.writeheader()

    t_start = time.perf_counter()
    for spec, qc in load_all(families):
        if only and spec.name not in only:
            continue
        for p in pipelines:
            if (spec.name, p.name) in done:
                continue
            t0 = time.perf_counter()
            row = run_one(spec, qc, p, backend, do_map=not args.no_map)
            w.writerow(row)
            f.flush()
            m = row.get("map_two_qubit_gates", "-")
            print(f"{spec.name:18s} {p.name:20s} {row['status']:9s} "
                  f"pre 2q={row.get('pre_two_qubit_gates', '-'):>5} T={row.get('pre_t_count', '-'):>4} "
                  f"| map 2q={m:>5} estF={row.get('map_est_fidelity', float('nan')):.3f} "
                  f"({time.perf_counter() - t0:.1f}s)")
    f.close()
    print(f"\nwrote {out} in {time.perf_counter() - t_start:.0f}s")


if __name__ == "__main__":
    main()
