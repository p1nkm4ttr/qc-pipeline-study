"""How sure are the hardware fidelities? Bootstrap over the measured shots.

    PYTHONUTF8=1 .venv/Scripts/python.exe -I scripts/bootstrap_real.py [--job <id>] [--reps 4000]

The first run pulls the raw counts of the job back from IBM and caches them
in results/real_<job>_counts.json (keys are bitstrings over the logical
qubits, clbit 0 rightmost); later runs need no account.

For every (circuit, pipeline) row the measured shots are resampled with
replacement (a multinomial draw from the observed distribution, same shot
count) and the Hellinger fidelity against the ideal output is recomputed.
That gives, per row,
  se     standard deviation over the replicates: the shot-noise error bar;
  bias   mean of the replicates minus the observed value. The plug-in
         fidelity of a sampled distribution is biased DOWN (empty and
         under-filled bins), more for outputs spread over many bitstrings;
         the bootstrap estimates that bias, and `corrected` = observed - bias;
  lo/hi  2.5% and 97.5% percentiles, shifted by the bias (basic interval).
and, per pair of pipelines on the same circuit,
  the difference in fidelity with its interval and the share of replicates in
  which the order is the same as observed. A pair is called resolved when
  the 95% interval of the difference excludes zero.

Writes results/real_<job>_bootstrap.csv (rows) and
results/real_<job>_pairs.csv (pairs), and prints both.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qcbench.config import RESULTS_DIR, SEED  # noqa: E402
from qcbench.noisy import hellinger_fidelity  # noqa: E402
from run_real import JOBS, counts_to_probs, ideal_probabilities  # noqa: E402


def load_counts(jid: str) -> list[dict]:
    cache = RESULTS_DIR / f"real_{jid}_counts.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from qiskit_ibm_runtime import QiskitRuntimeService
    result = QiskitRuntimeService().job(jid).result()
    counts = [dict(result[i].data.meas.get_counts()) for i in range(len(result))]
    cache.write_text(json.dumps(counts))
    print(f"counts fetched from IBM and cached in {cache.name}")
    return counts


def replicate_fidelities(probs: np.ndarray, ideal: np.ndarray, shots: int, reps: int, rng) -> np.ndarray:
    """Hellinger fidelity of `reps` multinomial resamples of the measured distribution."""
    draws = rng.multinomial(shots, probs, size=reps) / shots
    return (np.sqrt(draws * ideal[None, :]).sum(axis=1)) ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default=None, help="default: the last job in results/real_jobs.json")
    ap.add_argument("--reps", type=int, default=4000)
    args = ap.parse_args()
    jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
    jid = args.job or (jobs[-1]["job_id"] if jobs else None)
    if jid is None:
        raise SystemExit("no job id given and results/real_jobs.json is empty")
    df = pd.read_csv(RESULTS_DIR / f"real_{jid}.csv")
    if "rep" not in df.columns:
        df["rep"] = 0                     # the first job predates repeats
    df["case"] = [f"{n} |{s}> #{int(r)}" for n, s, r in zip(df.name, df.input_state, df.rep)]
    counts = load_counts(jid)
    assert len(counts) == len(df), f"{len(counts)} count sets for {len(df)} rows"
    rng = np.random.default_rng(SEED)
    pd.set_option("display.width", 220)

    reps_by_row, rows = {}, []
    for (idx, r), c in zip(df.iterrows(), counts):
        n, shots = int(r.n_qubits), int(sum(c.values()))
        probs = counts_to_probs(c, n)
        ideal = ideal_probabilities(r["name"], r["input_state"])
        obs = hellinger_fidelity(probs, ideal)
        assert abs(obs - float(r.real_fidelity)) < 1e-9, (r["name"], r["pipeline"], obs, r.real_fidelity)
        f = replicate_fidelities(probs, ideal, shots, args.reps, rng)
        bias = f.mean() - obs
        lo, hi = np.percentile(f, [2.5, 97.5])
        reps_by_row[(r["case"], r["pipeline"])] = (obs, f)
        rows.append({"case": r["case"], "name": r["name"], "pipeline": r["pipeline"], "input_state": r["input_state"],
                     "rep": int(r["rep"]), "shots": shots,
                     "outcomes_seen": int((probs > 0).sum()), "outcomes_ideal": int((ideal > 1e-12).sum()),
                     "real_fidelity": obs, "se": f.std(ddof=1), "bias": bias, "corrected": obs - bias,
                     "lo": 2 * obs - hi, "hi": 2 * obs - lo})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / f"real_{jid}_bootstrap.csv", index=False)
    print(f"job {jid}, {args.reps} bootstrap replicates per row\n")
    print(out.drop(columns=["name", "input_state", "rep"]).round(4).to_string(index=False))
    print(f"\nse: min {out.se.min():.4f}, median {out.se.median():.4f}, max {out.se.max():.4f};  "
          f"bias: min {out.bias.min():+.4f}, median {out.bias.median():+.4f}, max {out.bias.max():+.4f}")

    pairs = []
    for name, d in out.groupby("case", sort=False):
        for a, b in combinations(d.pipeline, 2):
            (oa, fa), (ob, fb) = reps_by_row[(name, a)], reps_by_row[(name, b)]
            diff = oa - ob
            dd = fa - fb                      # rows were sampled independently on the chip
            dbias = dd.mean() - diff
            lo, hi = np.percentile(dd, [2.5, 97.5])
            lo, hi = 2 * diff - hi, 2 * diff - lo
            pairs.append({"name": name, "a": a, "b": b, "diff": diff, "diff_corrected": diff - dbias, "lo": lo, "hi": hi,
                          "same_order_share": float((np.sign(dd - dbias) == np.sign(diff)).mean()),
                          "resolved": bool(lo > 0 or hi < 0)})
    pr = pd.DataFrame(pairs)
    est = df.set_index(["case", "pipeline"]).map_est_fidelity
    pr["est_diff"] = [est[(n, a)] - est[(n, b)] for n, a, b in zip(pr.name, pr.a, pr.b)]
    pr["estimate_agrees"] = np.sign(pr.est_diff) == np.sign(pr["diff"])
    pr.to_csv(RESULTS_DIR / f"real_{jid}_pairs.csv", index=False)
    print("\npairs of pipelines on the same circuit (diff = a - b on the chip)\n")
    print(pr.round(4).to_string(index=False))
    res = pr[pr.resolved]
    print(f"\nresolved pairs (95% interval of the difference excludes 0): {len(res)} of {len(pr)}")
    print(f"estimate orders them like the chip: {int(res.estimate_agrees.sum())} of {len(res)} resolved pairs, "
          f"{int(pr.estimate_agrees.sum())} of {len(pr)} of all pairs")
    print("unresolved:", [(n, a, b, round(d, 3)) for n, a, b, d in zip(pr[~pr.resolved].name, pr[~pr.resolved].a,
                                                                       pr[~pr.resolved].b, pr[~pr.resolved]["diff"])])
    print("resolved but the estimate has the order wrong:",
          [(n, a, b, round(d, 3), round(e, 3)) for n, a, b, d, e in zip(res[~res.estimate_agrees].name,
           res[~res.estimate_agrees].a, res[~res.estimate_agrees].b, res[~res.estimate_agrees]["diff"],
           res[~res.estimate_agrees].est_diff)])


if __name__ == "__main__":
    main()
