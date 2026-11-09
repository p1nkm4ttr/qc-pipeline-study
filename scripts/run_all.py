"""Experiment driver: every circuit x every pipeline, before and after mapping.

For each (circuit, pipeline):
  1. run the pipeline
  2. normalise the output to the common basis {h, rz, cx} (translation only,
     no optimisation) so gate counts are comparable across toolkits;
     compile_time_s covers steps 1 and 2 together so every pipeline is timed
     to the same output format (single-shot wall clock, not a benchmark)
  3. correctness check against the original
  4. static measures before mapping
  5. map onto the fake backend (shared layout+routing step), timing it
  6. measures + estimated fidelity after mapping, correctness check again

One wide row per (circuit, pipeline) is appended to the CSV as soon as it is
done, so a crash loses nothing. Every row records the backend, whether it
was mapped, a run id, the code's git hash, a hash of the benchmark file and
the timer version (compile_time_s definition).

--resume: the previous file is copied to <out>.bak, then rewritten with the
rows that are still valid and new rows appended as they finish. A row is
reused only if its status is ok, its backend and mapped flag match this
run, and its circuit hash matches the benchmark file on disk. Failed or
stale (benchmark changed) rows INSIDE the current --families/--circuits/
--pipelines scope are dropped and retried; such rows outside the scope are
kept untouched and counted in a warning, never deleted. A file whose rows
are for another backend or mapped flag is refused. Each row also stores
code_hash, a fingerprint of qcbench/ and this script, which distinguishes
uncommitted versions that share one git hash; a mismatch warns.
The process exits non-zero if any row in the run is not ok.

Examples:
    .venv\\Scripts\\python.exe scripts\\run_all.py
    .venv\\Scripts\\python.exe scripts\\run_all.py --pipelines p0_baseline,p1_gatelevel --families qft,qaoa
    .venv\\Scripts\\python.exe scripts\\run_all.py --resume
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qcbench.benchmarks import load_all, to_common_basis  # noqa: E402
from qcbench.config import FAKE_BACKEND_NAME, RESULTS_DIR, ROOT  # noqa: E402
from qcbench.correctness import equivalent  # noqa: E402
from qcbench.mapping import get_backend, map_to_backend  # noqa: E402
from qcbench.measures import estimated_fidelity, static_measures  # noqa: E402
from qcbench.pipelines import available, get_pipeline  # noqa: E402

STATIC = ["total_gates", "two_qubit_gates", "depth", "t_count", "non_clifford_rz"]
FIELDS = (["name", "family", "n_qubits", "pipeline", "backend", "mapped", "status", "error",
           "compile_time_s", "map_time_s", "correct_pre", "correct_map"]
          + [f"pre_{k}" for k in STATIC] + [f"map_{k}" for k in STATIC]
          + ["map_est_fidelity", "run_id", "git_hash", "code_hash", "circuit_hash", "timer_version"])

# 1: pipeline only (grid rows up to 7 Nov); 2: pipeline + translation to common basis
TIMER_VERSION = 2


def git_hash() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip() != ""
        return h + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def circuit_hash(spec) -> str:
    return hashlib.sha1((ROOT / spec.path).read_bytes()).hexdigest()[:12]


def code_hash() -> str:
    """Fingerprint of the code that produces a row: every .py under qcbench/
    plus this driver. Changes whenever an uncommitted edit changes behaviour,
    which the git hash alone cannot show."""
    h = hashlib.sha1()
    for f in sorted((ROOT / "qcbench").rglob("*.py")) + [Path(__file__)]:
        h.update(f.relative_to(ROOT).as_posix().encode()); h.update(f.read_bytes())
    return h.hexdigest()[:12]


def load_done(path: Path, backend: str, mapped: bool, in_scope, hashes: dict[str, str], code: str,
              code_fp: str):
    """Split an existing CSV into rows to keep and the (name, pipeline) keys
    that need no rerun. See the module docstring for the rules."""
    if not path.exists():
        return [], set()
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    others = {(r.get("backend", ""), r.get("mapped", "")) for r in rows} - {(backend, str(mapped))}
    if others:
        raise SystemExit(f"{path} holds rows for (backend, mapped) {others}, refusing to resume with "
                         f"({backend}, {mapped}); use --out to pick another file")
    keep, done = [], set()
    n = {"retried": 0, "stale": 0, "kept_failed": 0, "kept_stale": 0, "no_hash": 0}
    for r in rows:
        key = (r["name"], r["pipeline"])
        failed = r.get("status") != "ok"
        h = r.get("circuit_hash", "")
        is_stale = bool(h) and key[0] in hashes and h != hashes[key[0]]
        if failed or is_stale:
            if in_scope(*key):          # rerun it now
                n["retried" if failed else "stale"] += 1
                continue
            n["kept_failed" if failed else "kept_stale"] += 1   # not ours to touch
            keep.append(r)
            continue
        if not h:
            n["no_hash"] += 1
        keep.append(r)
        done.add(key)
    print(f"resume: {len(done)} rows reused; retried {n['retried']} failed and {n['stale']} stale "
          f"(benchmark changed) rows in scope; kept {n['kept_failed']} failed and {n['kept_stale']} stale "
          f"rows OUTSIDE scope; {n['no_hash']} reused rows have no circuit hash")
    if n["kept_failed"] or n["kept_stale"]:
        print(f"WARNING: {n['kept_failed']} failed / {n['kept_stale']} stale rows outside the current scope "
              f"remain in {path}; widen the scope to rerun them")
    old_code = {r.get("code_hash", "") for r in keep} - {code_fp}
    if old_code:
        print(f"WARNING: reused rows were produced by code fingerprint {sorted(old_code)}, current is "
              f"{code_fp} (git {code}); results may not be comparable if qcbench/ changed behaviour")
    return keep, done


def normalise(qc):
    """Same conversion the benchmark files went through: translation to the
    common basis plus clean-up of translation artefacts, no optimisation."""
    return to_common_basis(qc)


def run_one(spec, qc, pipeline, backend, do_map=True, backend_name=None) -> dict:
    row = {"name": spec.name, "family": spec.family, "n_qubits": spec.n_qubits,
           "pipeline": pipeline.name, "backend": backend_name or FAKE_BACKEND_NAME,
           "mapped": do_map, "status": "ok", "error": "",
           "circuit_hash": circuit_hash(spec), "timer_version": TIMER_VERSION}
    try:
        t0 = time.perf_counter()
        out, _ = pipeline.run(qc)
        out = normalise(out)
        row["compile_time_s"] = time.perf_counter() - t0  # pipeline + translation to common basis
        row["correct_pre"] = equivalent(qc, out)
        row.update({f"pre_{k}": v for k, v in static_measures(out).items()})
        if do_map:
            t0 = time.perf_counter()
            mapped = map_to_backend(out, backend_name) if backend_name else map_to_backend(out)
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
    ap.add_argument("--out", default=None, help="default results/results.csv, or results/results_<backend>.csv")
    ap.add_argument("--no-map", action="store_true")
    ap.add_argument("--backend", default=None, help="fake backend class name, default config.FAKE_BACKEND_NAME")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    backend_name = args.backend or FAKE_BACKEND_NAME
    out = Path(args.out) if args.out else RESULTS_DIR / (
        "results.csv" if backend_name == FAKE_BACKEND_NAME else f"results_{backend_name}.csv")
    out.parent.mkdir(exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    code = git_hash()
    code_fp = code_hash()

    pipelines = [get_pipeline(p) for p in args.pipelines.split(",")]
    families = args.families.split(",") if args.families else None
    only = set(args.circuits.split(",")) if args.circuits else None
    backend = get_backend(backend_name)
    specs = [(spec, qc) for spec, qc in load_all(families) if not only or spec.name in only]
    pipe_names = {p.name for p in pipelines}
    scoped = {spec.name for spec, _ in specs}

    def in_scope(name, pipeline):
        return name in scoped and pipeline in pipe_names

    kept, done = ([], set())
    if args.resume and out.exists():
        shutil.copy2(out, out.with_suffix(out.suffix + ".bak"))  # original survives an interrupted rewrite
        kept, done = load_done(out, backend_name, not args.no_map, in_scope,
                               {spec.name: circuit_hash(spec) for spec, _ in specs}, code, code_fp)

    # Rewrite the file from the kept rows so retried rows do not linger.
    f = open(out, "w", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
    w.writeheader()
    for r in kept:
        w.writerow(r)
    f.flush()
    print(f"run {run_id} git {code} code {code_fp} backend {backend_name} -> {out} ({len(kept)} rows kept)")

    failures = 0
    t_start = time.perf_counter()
    for spec, qc in specs:
        for p in pipelines:
            if (spec.name, p.name) in done:
                continue
            t0 = time.perf_counter()
            row = run_one(spec, qc, p, backend, do_map=not args.no_map, backend_name=backend_name)
            row["run_id"], row["git_hash"], row["code_hash"] = run_id, code, code_fp
            failures += row["status"] != "ok"
            w.writerow(row)
            f.flush()
            m = row.get("map_two_qubit_gates", "-")
            print(f"{spec.name:18s} {p.name:20s} {row['status']:9s} "
                  f"pre 2q={row.get('pre_two_qubit_gates', '-'):>5} T={row.get('pre_t_count', '-'):>4} "
                  f"| map 2q={m:>5} estF={row.get('map_est_fidelity', float('nan')):.3f} "
                  f"({time.perf_counter() - t0:.1f}s)")
    f.close()
    print(f"\nwrote {out} in {time.perf_counter() - t_start:.0f}s, {failures} rows not ok")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
