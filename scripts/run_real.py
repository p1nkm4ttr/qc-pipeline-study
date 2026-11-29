"""Bonus: a few circuits on a real IBM chip (plan Phase 3, "3-5 real-chip runs").

Two modes, because the free queue can take hours:

    PYTHONUTF8=1 .venv/Scripts/python.exe -I scripts/run_real.py submit [--device ibm_fez] [--dry-run]
    PYTHONUTF8=1 .venv/Scripts/python.exe -I scripts/run_real.py fetch [--job <id>]

submit  For each (circuit, pipeline): run the pipeline, translate to the common
        basis, prepend the |+> preparation on the logical qubits (the input
        the noisy grid found informative), map with OUR shared level-1 Sabre
        pass manager built from the real device's target, append measurements
        of the logical qubits' final physical positions in logical order (so
        the counts come back over logical bits with no permutation to undo),
        record the static measures and the estimated fidelity from the
        device's calibration, and simulate the very same circuit through
        Aer's noise model of that calibration (4096 shots). Then send all of
        them as ONE SamplerV2 job, 4096 shots each, no error mitigation, and
        write results/real_<job>.csv (one row per PUB, real_fidelity blank)
        plus results/real_<job>.qpy (the exact circuits sent) and an entry in
        results/real_jobs.json. --dry-run does everything but the sending.

fetch   Load the job, compute the Hellinger fidelity of each count
        distribution against the ideal output of the same circuit, fill the
        real_fidelity / real_tvd columns, and print the three-way comparison:
        static estimate, noise-model simulation, hardware.

The account is read from the saved Qiskit Runtime credentials (never from
this repo). Mapping targets a cz-basis Heron chip, so two-qubit counts here
are cz counts, not the cx counts of the fake-chip grid.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import ClassicalRegister, QuantumCircuit, qpy
from qiskit.quantum_info import Statevector

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qcbench.benchmarks import load_circuit, to_common_basis  # noqa: E402
from qcbench.config import RESULTS_DIR, SEED, SHOTS  # noqa: E402
from qcbench.correctness import equivalent  # noqa: E402
from qcbench.mapping import get_backend, map_to_backend  # noqa: E402
from qcbench.measures import estimated_fidelity, static_measures  # noqa: E402
from qcbench.noisy import active_qubits, hellinger_fidelity, total_variation  # noqa: E402
from qcbench.pipelines import get_pipeline  # noqa: E402
from run_all import circuit_hash, code_hash, git_hash  # noqa: E402

CIRCUITS = ["trotter_6", "trotter_8", "grover_4", "cdkm_adder_4", "qft_4"]
PIPELINES = ["p0_baseline", "p2_zx", "p3_pauli", "p4_mixed"]
INPUTS = ("zero", "plus")   # per circuit the one whose ideal output is further from uniform is used
JOBS = RESULTS_DIR / "real_jobs.json"
FIELDS = ["job_id", "device", "name", "family", "n_qubits", "pipeline", "input_state", "rep", "ideal_outcomes",
          "n_active", "n_cz",
          "map_total_gates", "map_two_qubit_gates", "map_depth", "map_est_fidelity", "sim_fidelity", "sim_tvd",
          "uniform_fidelity", "real_fidelity", "real_tvd", "shots", "correct_map", "submitted_utc", "calibration_utc",
          "git_hash", "code_hash", "circuit_hash"]


def preparation(n: int, input_state: str) -> QuantumCircuit:
    """|0...0> (nothing), |+...+> (H everywhere) or the Neel state |...0101>
    (X on the even qubits). The Neel state is not an eigenstate of the XXZ
    chain and half its qubits are excited, so unlike |0...0> its output is
    not the state energy relaxation drives towards."""
    prep = QuantumCircuit(n)
    if input_state == "plus":
        prep.h(range(n))
    elif input_state == "neel":
        prep.x(range(0, n, 2))
    elif input_state != "zero":
        raise ValueError(input_state)
    return prep


def ideal_probabilities(name: str, input_state: str) -> np.ndarray:
    qc = load_circuit(name)
    return Statevector(preparation(qc.num_qubits, input_state).compose(qc)).probabilities()


def choose_input(name: str) -> tuple[str, np.ndarray, float]:
    """The input whose ideal output is furthest from uniform (lowest floor):
    QFT on |0> and the adder on |+> give uniform outputs on which depolarising
    noise is invisible, as the noisy grid showed."""
    best = None
    for s in INPUTS:
        ideal = ideal_probabilities(name, s)
        floor = hellinger_fidelity(ideal, np.full(len(ideal), 1 / len(ideal)))
        if best is None or floor < best[2]:
            best = (s, ideal, floor)
    return best


def with_measurements(mapped: QuantumCircuit) -> QuantumCircuit:
    """Measure the logical qubits' final physical positions into clbit i for
    logical qubit i, so counts are little-endian over the LOGICAL qubits."""
    final = mapped.layout.final_index_layout(filter_ancillas=True)
    out = mapped.copy()
    creg = ClassicalRegister(len(final), "meas")
    out.add_register(creg)
    out.barrier()
    for i, phys in enumerate(final):
        out.measure(phys, creg[i])
    return out


def counts_to_probs(counts: dict, n: int) -> np.ndarray:
    p = np.zeros(2 ** n)
    for bits, c in counts.items():
        p[int(bits.replace(" ", ""), 2)] += c
    return p / p.sum()


def sim_fidelity(sim, circuit: QuantumCircuit, ideal: np.ndarray, n: int, shots: int) -> tuple[float, float]:
    """The same circuit through Aer's noise model built from the device's
    current calibration, sampled like the hardware run will be."""
    counts = sim.run(circuit, shots=shots, seed_simulator=SEED).result().get_counts()
    probs = counts_to_probs(counts, n)
    return hellinger_fidelity(probs, ideal), total_variation(probs, ideal)


def build(device: str, circuits: list[str], pipelines: list[str], shots: int):
    from qiskit_aer import AerSimulator
    backend = get_backend(device)
    cal = None
    try:
        cal = backend.properties().last_update_date.astimezone(timezone.utc).isoformat(timespec="seconds")
    except Exception:  # noqa: BLE001  (properties() may be unavailable for some backends)
        pass
    t0 = time.perf_counter()
    sim = AerSimulator.from_backend(backend)
    print(f"noise model from {device}'s calibration ({cal}) built in {time.perf_counter() - t0:.1f}s", flush=True)
    rows, pubs = [], []
    git, code = git_hash(), code_hash()
    seen: dict[tuple[str, str], int] = {}
    for entry in circuits:
        # "name" picks the input automatically; "name:input" forces it; listing an entry twice
        # sends it twice (rep 0, 1, ...) for run-to-run spread inside one job
        name, _, forced = entry.partition(":")
        original = load_circuit(name)
        n = original.num_qubits
        if forced:
            input_state = forced
            ideal = ideal_probabilities(name, input_state)
            floor = hellinger_fidelity(ideal, np.full(len(ideal), 1 / len(ideal)))
        else:
            input_state, ideal, floor = choose_input(name)
        rep = seen.get((name, input_state), 0)
        seen[(name, input_state)] = rep + 1
        with_prep = preparation(n, input_state).compose(original)
        for p in pipelines:
            t0 = time.perf_counter()
            out = to_common_basis(get_pipeline(p).optimise(original))
            mapped = map_to_backend(preparation(n, input_state).compose(out), device)
            circuit = with_measurements(mapped)
            sm = static_measures(mapped)
            est = estimated_fidelity(mapped, backend)
            sf, st = sim_fidelity(sim, circuit, ideal, n, shots)
            ok = equivalent(with_prep, mapped)
            rows.append({"device": device, "name": name, "family": name.rsplit("_", 1)[0], "n_qubits": n,
                         "pipeline": p, "input_state": input_state, "rep": rep,
                         "ideal_outcomes": int((ideal > 1e-9).sum()), "n_active": len(active_qubits(mapped)),
                         "n_cz": int(mapped.count_ops().get("cz", 0)), "map_total_gates": sm["total_gates"],
                         "map_two_qubit_gates": sm["two_qubit_gates"], "map_depth": sm["depth"],
                         "map_est_fidelity": est, "sim_fidelity": sf, "sim_tvd": st, "uniform_fidelity": floor,
                         "real_fidelity": "", "real_tvd": "", "shots": shots, "correct_map": ok,
                         "calibration_utc": cal, "git_hash": git, "code_hash": code,
                         "circuit_hash": _hash_by_name(name)})
            pubs.append(circuit)
            print(f"{name:14s} |{input_state:4s}> rep {rep} {p:12s} cz {rows[-1]['n_cz']:4d} depth {sm['depth']:4d} "
                  f"active {rows[-1]['n_active']:2d} estF {est:.3f} simF {sf:.3f} floor {floor:.3f} correct {ok} "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)
    return backend, rows, pubs


def _hash_by_name(name: str) -> str:
    from qcbench.benchmarks import load_manifest
    spec = next(s for s in load_manifest() if s.name == name)
    return circuit_hash(spec)


def cmd_submit(args):
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()
    device = args.device or service.least_busy(operational=True, simulator=False).name
    circuits = args.circuits.split(",") if args.circuits else CIRCUITS
    pipelines = args.pipelines.split(",") if args.pipelines else PIPELINES
    print(f"device {device}; {len(circuits)} circuits x {len(pipelines)} pipelines, {args.shots} shots each")
    backend, rows, pubs = build(device, circuits, pipelines, args.shots)
    usage = service.usage()
    print(f"\nplan usage: {usage.get('usage_consumed_seconds')} of {usage.get('usage_limit_seconds')} s used this period, "
          f"{usage.get('usage_remaining_seconds')} s remaining")
    if args.dry_run:
        print(f"dry run: {len(pubs)} PUBs built, nothing sent")
        return
    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = args.shots
    # no mitigation: the question is what the raw chip does to each pipeline's circuit
    sampler.options.dynamical_decoupling.enable = False
    sampler.options.twirling.enable_gates = False
    sampler.options.twirling.enable_measure = False
    job = sampler.run(pubs)
    jid = job.job_id()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for r in rows:
        r.update({"job_id": jid, "submitted_utc": now})
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=FIELDS).to_csv(RESULTS_DIR / f"real_{jid}.csv", index=False)
    with open(RESULTS_DIR / f"real_{jid}.qpy", "wb") as f:
        qpy.dump(pubs, f)
    jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
    jobs.append({"job_id": jid, "device": device, "submitted_utc": now, "n_pubs": len(pubs), "shots": args.shots,
                 "circuits": circuits, "pipelines": pipelines, "status": "submitted"})
    JOBS.write_text(json.dumps(jobs, indent=2))
    print(f"\nsubmitted job {jid} on {device}: {len(pubs)} PUBs; status {job.status()}")
    print(f"wrote {RESULTS_DIR / f'real_{jid}.csv'} and .qpy; fetch later with: run_real.py fetch --job {jid}")


def cmd_fetch(args):
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()
    jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
    jid = args.job or (jobs[-1]["job_id"] if jobs else None)
    if jid is None:
        raise SystemExit("no job id given and results/real_jobs.json is empty")
    job = service.job(jid)
    status = str(job.status())
    print(f"job {jid}: status {status}")
    if "DONE" not in status.upper():
        try:
            print("queue position:", job.queue_position())
        except Exception:  # noqa: BLE001
            pass
        print("not finished; run fetch again later")
        return
    path = RESULTS_DIR / f"real_{jid}.csv"
    df = pd.read_csv(path)
    result = job.result()
    for i, (idx, r) in enumerate(df.iterrows()):
        counts = result[i].data.meas.get_counts()
        n = int(r.n_qubits)
        probs = counts_to_probs(counts, n)
        ideal = ideal_probabilities(r["name"], r["input_state"])
        df.loc[idx, "real_fidelity"] = hellinger_fidelity(probs, ideal)
        df.loc[idx, "real_tvd"] = total_variation(probs, ideal)
        df.loc[idx, "shots"] = int(sum(counts.values()))
    df.to_csv(path, index=False)
    for j in jobs:
        if j["job_id"] == jid:
            j["status"] = "done"
            j["fetched_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            try:
                j["usage_seconds"] = job.usage()
            except Exception:  # noqa: BLE001
                pass
    JOBS.write_text(json.dumps(jobs, indent=2))
    pd.set_option("display.width", 200)
    print(f"\n{df.device.iloc[0]}, {int(df.shots.iloc[0])} shots per circuit\n")
    view = df[["name", "input_state", "pipeline", "n_cz", "map_est_fidelity", "sim_fidelity", "real_fidelity",
               "uniform_fidelity"]]
    print(view.round(3).to_string(index=False))
    print("\nper circuit: does the ordering of pipelines agree? (Spearman of est / sim against real)")
    from scipy.stats import spearmanr
    if "rep" not in df.columns:
        df["rep"] = 0
    for (cname, s, rep), d in df.groupby(["name", "input_state", "rep"], sort=False):
        name = f"{cname} |{s}> #{rep}"
        if d.pipeline.nunique() < 3:
            continue
        r_est = spearmanr(d.map_est_fidelity, d.real_fidelity).correlation
        r_sim = spearmanr(d.sim_fidelity, d.real_fidelity).correlation
        best_real = d.loc[d.real_fidelity.idxmax(), "pipeline"]; best_est = d.loc[d.map_est_fidelity.idxmax(), "pipeline"]
        print(f"  {name:24s} rho(est, real) {r_est:+.2f}  rho(sim, real) {r_sim:+.2f}  best on chip {best_real}, "
              f"best by estimate {best_est}")
    print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--device", default=None, help="default: least busy operational device on the plan")
    s.add_argument("--circuits", default=None,
                   help=f"comma list, default {','.join(CIRCUITS)}; 'name:input' forces zero, plus or neel; "
                        "repeat an entry to send it more than once")
    s.add_argument("--pipelines", default=None, help=f"comma list, default {','.join(PIPELINES)}")
    s.add_argument("--shots", type=int, default=SHOTS)
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(func=cmd_submit)
    f = sub.add_parser("fetch")
    f.add_argument("--job", default=None, help="default: the last job in results/real_jobs.json")
    f.set_defaults(func=cmd_fetch)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
