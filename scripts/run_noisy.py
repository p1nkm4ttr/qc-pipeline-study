"""Noisy-simulation grid (RQ4). For every (circuit, pipeline) in scope:
recompile with the pipeline, map onto the backend exactly as run_all.py
does, then score the mapped circuit's noisy output against its ideal output
with qcbench.noisy (exact density matrix on the active qubits, measured on
the logical qubits' final positions only, classical readout flips, Hellinger
fidelity). Each input state in --inputs gets a row.

Scope (professor's scaling note, PLAN.md 7 Nov): every circuit up to
--max-qubits qubits, plus the larger ones whose BASELINE estimated fidelity
in the results grid exceeds --min-base-fidelity (default 0.1): below that the
noisy output is indistinguishable from the depolarised floor whatever the
pipeline, so the comparison carries no information.

Output results/noisy_<backend>.csv (noisy.csv for the default backend). Rows
also carry the recompiled circuit's mapped two-qubit count and estimated
fidelity and whether they match the results grid row (grid_match), so a
drift between the two runs is visible instead of silent.

--resume keeps rows of the same backend whose (name, pipeline, input_state)
is done with status ok and the current circuit hash; failed or stale rows in
scope are rerun, rows outside scope are kept untouched (same rules as
run_all.py). The previous file is copied to <out>.bak first.

    PYTHONUTF8=1 .venv/Scripts/python.exe -I scripts/run_noisy.py --resume

Inputs: without --inputs every circuit gets |0> and |+>, and the Trotter
family also the Neel input (every other logical qubit flipped), the one it
is analysed on since 20 Nov (qcbench.noisy.inputs_for and informative). With
--inputs exactly the listed ones are run, for every circuit in scope.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qcbench.benchmarks import load_all  # noqa: E402
from qcbench.config import FAKE_BACKEND_NAME, RESULTS_DIR, SHOTS  # noqa: E402
from qcbench.correctness import equivalent  # noqa: E402
from qcbench.mapping import get_backend, map_to_backend  # noqa: E402
from qcbench.measures import estimated_fidelity, static_measures  # noqa: E402
from qcbench.noisy import ALL_INPUT_STATES, MAX_DM_QUBITS, inputs_for, noisy_fidelity  # noqa: E402
from qcbench.pipelines import available, get_pipeline  # noqa: E402
from run_all import circuit_hash, code_hash, git_hash, normalise  # noqa: E402

FIELDS = ["name", "family", "n_qubits", "pipeline", "backend", "input_state", "status", "error",
          "n_active", "n_measured", "method", "shots", "noisy_fidelity", "noisy_tvd", "uniform_fidelity",
          "ideal_entropy_bits", "map_two_qubit_gates", "map_total_gates", "map_depth",
          "map_est_fidelity", "grid_match", "correct_map", "compile_time_s", "sim_time_s",
          "run_id", "git_hash", "code_hash", "circuit_hash"]


def grid_path(backend_name: str) -> Path:
    return RESULTS_DIR / ("results.csv" if backend_name == FAKE_BACKEND_NAME else f"results_{backend_name}.csv")


def default_out(backend_name: str) -> Path:
    return RESULTS_DIR / ("noisy.csv" if backend_name == FAKE_BACKEND_NAME else f"noisy_{backend_name}.csv")


def select_circuits(specs, grid: pd.DataFrame | None, max_qubits: int, min_base_fidelity: float):
    """Scope rule. Without a grid only the qubit cap applies."""
    base = {}
    if grid is not None:
        b = grid[(grid.pipeline == "p0_baseline") & (grid.status == "ok")]
        base = dict(zip(b.name, b.map_est_fidelity))
    chosen, skipped = [], []
    for spec, qc in specs:
        if spec.n_qubits <= max_qubits or base.get(spec.name, 0.0) > min_base_fidelity:
            chosen.append((spec, qc))
        else:
            skipped.append((spec.name, base.get(spec.name)))
    return chosen, skipped


def wrong_method(row: dict, want_shots: int | None) -> bool:
    """True if `row` was simulated with different settings than this run asks
    for: a sampled row when the exact method is wanted (unless the row's width
    forced the fallback), an exact row or a different shot count when
    --shots is given. Such rows are redone, not reused, so a resume cannot
    leave a file mixing methods without saying so."""
    method = str(row.get("method", ""))
    if want_shots is not None:
        return method != f"statevector_{want_shots}_shots"
    if method == "density_matrix_exact":
        return False
    n_active = int(float(row.get("n_active") or 0))
    # a sampled row is what a default run would have produced only if the width forced the
    # fallback AND it used the default shot count
    return not (method == f"statevector_{SHOTS}_shots" and n_active > MAX_DM_QUBITS)


def load_done(path: Path, backend: str, in_scope, hashes: dict[str, str], code_fp: str,
              want_shots: int | None = None):
    if not path.exists():
        return [], set()
    rows = list(csv.DictReader(open(path, newline="")))
    others = {r.get("backend", "") for r in rows} - {backend}
    if others:
        raise SystemExit(f"{path} holds rows for backend {others}, refusing to resume with {backend}; "
                         "use --out to pick another file")
    keep, done = [], set()
    n = {"retried": 0, "stale": 0, "method": 0, "kept_failed": 0, "kept_stale": 0, "kept_method": 0}
    for r in rows:
        key = (r["name"], r["pipeline"], r["input_state"])
        failed = r.get("status") != "ok"
        h = r.get("circuit_hash", "")
        stale = bool(h) and key[0] in hashes and h != hashes[key[0]]
        method = not failed and wrong_method(r, want_shots)
        if failed or stale or method:
            why = "retried" if failed else ("stale" if stale else "method")
            if in_scope(*key):
                n[why] += 1
                continue
            n["kept_failed" if failed else ("kept_stale" if stale else "kept_method")] += 1
            keep.append(r)
            continue
        keep.append(r)
        done.add(key)
    print(f"resume: {len(done)} rows reused; redoing {n['retried']} failed, {n['stale']} stale and {n['method']} "
          f"other-method rows in scope; kept {n['kept_failed']} failed, {n['kept_stale']} stale and "
          f"{n['kept_method']} other-method rows OUTSIDE scope")
    if n["kept_method"]:
        print("WARNING: the file now mixes simulation methods; widen the scope or use --out to keep them apart")
    old = {r.get("code_hash", "") for r in keep} - {code_fp}
    if old:
        print(f"WARNING: reused rows were produced by code fingerprint {sorted(old)}, current is {code_fp}")
    return keep, done


def compile_and_map(spec, qc, pipeline, backend_name):
    t0 = time.perf_counter()
    out = normalise(pipeline.optimise(qc))
    mapped = map_to_backend(out, backend_name)
    return mapped, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipelines", default=",".join(available()))
    ap.add_argument("--families", default=None)
    ap.add_argument("--circuits", default=None, help="comma list; overrides the scope rule")
    ap.add_argument("--inputs", default=None,
                    help=f"comma list from {ALL_INPUT_STATES}; default: zero,plus and neel for the Trotter family")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--max-qubits", type=int, default=8)
    ap.add_argument("--min-base-fidelity", type=float, default=0.1)
    ap.add_argument("--shots", type=int, default=None, help="force sampled shots instead of the exact method")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    backend_name = args.backend or FAKE_BACKEND_NAME
    backend = get_backend(backend_name)
    out = Path(args.out) if args.out else default_out(backend_name)
    out.parent.mkdir(exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    code, code_fp = git_hash(), code_hash()
    forced = args.inputs.split(",") if args.inputs else None
    for s in forced or []:
        if s not in ALL_INPUT_STATES:
            raise SystemExit(f"unknown input state {s!r}; choose from {ALL_INPUT_STATES}")

    def inputs_of(family: str) -> list[str]:
        return forced if forced is not None else list(inputs_for(family))

    gp = grid_path(backend_name)
    grid = pd.read_csv(gp) if gp.exists() else None
    if grid is None:
        print(f"WARNING: no results grid at {gp}; scope is the qubit cap only and grid_match is blank")

    pipelines = [get_pipeline(p) for p in args.pipelines.split(",")]
    families = args.families.split(",") if args.families else None
    specs = list(load_all(families))
    if args.circuits:
        only = set(args.circuits.split(","))
        specs = [(s, q) for s, q in specs if s.name in only]
        skipped = []
    else:
        specs, skipped = select_circuits(specs, grid, args.max_qubits, args.min_base_fidelity)
    shown = forced if forced is not None else {f: list(inputs_for(f)) for f in sorted({s.family for s, _ in specs})}
    print(f"scope: {len(specs)} circuits x {len(pipelines)} pipelines x inputs {shown}; "
          f"skipped {[f'{n} (base estF {f:.3f})' if f is not None else n for n, f in skipped]}")

    pipe_names = {p.name for p in pipelines}
    scoped = {s.name: s.family for s, _ in specs}

    def in_scope(name, pipeline, input_state):
        return name in scoped and pipeline in pipe_names and input_state in inputs_of(scoped[name])

    kept, done = [], set()
    if args.resume and out.exists():
        shutil.copy2(out, out.with_suffix(out.suffix + ".bak"))
        kept, done = load_done(out, backend_name, in_scope, {s.name: circuit_hash(s) for s, _ in specs}, code_fp,
                               want_shots=args.shots)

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
            todo = [s for s in inputs_of(spec.family) if (spec.name, p.name, s) not in done]
            if not todo:
                continue
            base = {"name": spec.name, "family": spec.family, "n_qubits": spec.n_qubits, "pipeline": p.name,
                    "backend": backend_name, "run_id": run_id, "git_hash": code, "code_hash": code_fp,
                    "circuit_hash": circuit_hash(spec)}
            try:
                mapped, ct = compile_and_map(spec, qc, p, backend_name)
                sm = static_measures(mapped)
                base.update({"compile_time_s": ct, "correct_map": equivalent(qc, mapped),
                             "map_two_qubit_gates": sm["two_qubit_gates"], "map_total_gates": sm["total_gates"],
                             "map_depth": sm["depth"], "map_est_fidelity": estimated_fidelity(mapped, backend)})
                if grid is not None:
                    g = grid[(grid.name == spec.name) & (grid.pipeline == p.name) & (grid.status == "ok")]
                    base["grid_match"] = bool(len(g)) and int(g.iloc[0].map_two_qubit_gates) == sm["two_qubit_gates"]
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                for s in todo:
                    row = dict(base, input_state=s, status="error", error=f"{type(e).__name__}: {str(e)[:200]}")
                    w.writerow(row)
                    failures += 1
                f.flush()
                continue
            for s in todo:
                row = dict(base, input_state=s, status="ok", error="")
                try:
                    row.update(noisy_fidelity(mapped, backend_name, s, shots=args.shots))
                    if not row["correct_map"]:
                        row["status"] = "incorrect"
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    row.update(status="error", error=f"{type(e).__name__}: {str(e)[:200]}")
                failures += row["status"] != "ok"
                w.writerow(row)
                f.flush()
                print(f"{spec.name:16s} {p.name:20s} {s:5s} {row['status']:9s} "
                      f"act={row.get('n_active', '-'):>2} F={row.get('noisy_fidelity', float('nan')):.4f} "
                      f"floor={row.get('uniform_fidelity', float('nan')):.3f} estF={row['map_est_fidelity']:.3f} "
                      f"grid={'ok' if row.get('grid_match') else 'DIFF'} ({row.get('sim_time_s', 0):.1f}s)")
    f.close()
    print(f"\nwrote {out} in {time.perf_counter() - t_start:.0f}s, {failures} rows not ok")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
