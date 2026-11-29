"""RQ4: how well does each static measure predict the noisy-simulation
fidelity? Reads results/noisy_<backend>.csv (scripts/run_noisy.py) joined with
the results grid for the T and generic-rotation counts.

Three views, because they answer different questions:

1. ACROSS circuits (what Hopf et al. report): Spearman rank correlation of
   each measure with the noisy fidelity over all rows. Dominated by circuit
   size: a 12-qubit circuit has more gates and lower fidelity than a 4-qubit
   one whatever the pipeline, so every count correlates.
2. WITHIN size bands: the same, restricted to circuits of similar width, so
   size explains less.
3. WITHIN circuit (the question a compiler user asks): for each circuit,
   rank the pipelines by the measure and by the noisy fidelity; report the
   mean Spearman over circuits, how often the measure's best pipeline is
   also the noisy-best one (ties at the measure's optimum broken against
   the measure, and reported as "undecided"), the noisy fidelity lost by
   following the measure ("regret"), and the fraction of pipeline pairs it
   orders the same way as the noisy fidelity (pairs whose fidelities differ
   by less than --tie are skipped).

Rows whose uniform floor (fidelity a fully depolarised circuit would score)
exceeds --max-floor are "uninformative" and excluded: on that input the
benchmark output is too close to uniform for noise to show (QFT on |0>,
adders on |+>). The Trotter family is analysed on its Neel input, not on
|0>, which is an eigenstate of those circuits (qcbench.noisy.informative
holds both rules). Counts are printed so the exclusions are visible.

Counts and depth are expected to correlate NEGATIVELY with fidelity and the
estimated fidelity positively; the tables print the correlation with the
expected sign applied ("+" = predicts the right way round), so bigger is
better in every column and comparable to Hopf et al.

    PYTHONUTF8=1 .venv/Scripts/python.exe -I scripts/correlate_noisy.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qcbench.benchmarks import load_manifest  # noqa: E402
from qcbench.config import FAKE_BACKEND_NAME, RESULTS_DIR  # noqa: E402
from qcbench.noisy import ANALYSIS_EXCLUDED, informative  # noqa: E402
from run_all import circuit_hash  # noqa: E402


def current_only(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Keep rows made from the current benchmark files: a noisy fidelity must
    not be paired with a gate count from another revision of the circuit."""
    ref = {s.name: circuit_hash(s) for s in load_manifest()}
    unknown = ~df.name.isin(ref)
    if unknown.any():
        print(f"WARNING: {int(unknown.sum())} {label} rows belong to circuits that are not in the current benchmark "
              f"set and are EXCLUDED: {sorted(df[unknown].name.unique())[:6]}")
        df = df[~unknown]
    if "circuit_hash" not in df.columns:
        return df
    stale = df.name.map(ref).notna() & (df.circuit_hash.astype(str) != df.name.map(ref).astype(str))
    if stale.any():
        print(f"WARNING: {int(stale.sum())} {label} rows were made from an older benchmark file and are EXCLUDED: "
              f"{sorted(set(zip(df[stale].name, df[stale].pipeline)))[:6]}")
    return df[~stale]

MEASURES = {  # column -> (label, sign that makes "higher = predicts better")
    "map_total_gates": ("total gates", -1),
    "map_two_qubit_gates": ("two-qubit gates", -1),
    "map_depth": ("depth", -1),
    "map_t_count": ("T count", -1),
    "map_non_clifford_rz": ("generic rotations", -1),
    "map_est_fidelity": ("est. fidelity", +1),
}
HOPF = {"map_total_gates": 0.53, "map_depth": 0.54, "map_est_fidelity": 0.73}  # Hopf et al., as cited in PLAN.md
BANDS = [("4q", 4, 4), ("5-6q", 5, 6), ("7-8q", 7, 8), ("10-12q", 10, 12)]


def load(backend: str, max_floor: float, exact_only: bool = False):
    noisy = RESULTS_DIR / ("noisy.csv" if backend == FAKE_BACKEND_NAME else f"noisy_{backend}.csv")
    grid = RESULTS_DIR / ("results.csv" if backend == FAKE_BACKEND_NAME else f"results_{backend}.csv")
    nz = current_only(pd.read_csv(noisy), "noisy")
    g = current_only(pd.read_csv(grid), "grid")
    g = g[g.status == "ok"][["name", "pipeline", "map_t_count", "map_non_clifford_rz"]]
    bad = nz[nz.status != "ok"]
    if len(bad):
        print(f"WARNING: {len(bad)} rows not ok in {noisy.name} are excluded: "
              f"{bad[['name', 'pipeline', 'input_state', 'status']].values.tolist()[:6]}")
    nz = nz[nz.status == "ok"]
    if exact_only:
        n_s = (nz.method != "density_matrix_exact").sum()
        nz = nz[nz.method == "density_matrix_exact"]
        print(f"--exact-only: {n_s} sampled rows dropped (sampling biases the fidelity of wide outputs downward)")
    if "grid_match" in nz.columns and (~nz.grid_match.astype(str).eq("True")).any():
        d = nz[~nz.grid_match.astype(str).eq("True")]
        print(f"WARNING: {len(d)} rows recompiled to a different circuit than the grid row (grid_match false): "
              f"{sorted(set(zip(d.name, d.pipeline)))[:6]}; their T counts below come from the grid row")
    df = nz.merge(g, on=["name", "pipeline"], how="left")
    orphan = df.map_t_count.isna()
    if orphan.any():
        print(f"WARNING: {int(orphan.sum())} noisy rows have no current grid row for their T count and are EXCLUDED "
              f"(rerun run_all.py for them): {sorted(set(zip(df[orphan].name, df[orphan].pipeline)))[:6]}")
        df = df[~orphan]
    print(f"{noisy.name}: {len(df)} ok rows, {df.name.nunique()} circuits, {df.pipeline.nunique()} pipelines, "
          f"inputs {sorted(df.input_state.unique())}, methods {df.method.value_counts().to_dict()}")
    info = informative(df, max_floor).copy()
    eigen = int(((df.uniform_fidelity <= max_floor) & ~df.index.isin(info.index)).sum())
    print(f"informative rows (uniform floor <= {max_floor}, and not an eigenstate input: "
          f"{ {f: list(s) for f, s in ANALYSIS_EXCLUDED.items()} } left out, {eigen} rows): {len(info)} of {len(df)}")
    print(info.groupby(["family", "input_state"]).size().unstack(fill_value=0).to_string(), "\n")
    return df, info


def signed_rho(x, y, sign):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return sign * spearmanr(x, y).correlation


def across(info: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for col, (label, sign) in MEASURES.items():
        r = {"all inputs": signed_rho(info[col], info.noisy_fidelity, sign)}
        for s, d in info.groupby("input_state"):
            r[f"input {s}"] = signed_rho(d[col], d.noisy_fidelity, sign)
        for band, lo, hi in BANDS:
            d = info[(info.n_qubits >= lo) & (info.n_qubits <= hi)]
            r[band] = signed_rho(d[col], d.noisy_fidelity, sign)
        r["Hopf et al."] = HOPF.get(col, np.nan)
        rows[label] = r
    return pd.DataFrame(rows).T


def within_circuit(info: pd.DataFrame, tie: float, min_pipelines: int = 5) -> pd.DataFrame:
    out = {}
    groups = [(k, d) for k, d in info.groupby(["name", "input_state"]) if d.pipeline.nunique() >= min_pipelines]
    for col, (label, sign) in MEASURES.items():
        rhos, top1, regret, undecided, agree, pairs = [], [], [], [], 0, 0
        for (name, s), d in groups:
            d = d.drop_duplicates("pipeline")
            rho = signed_rho(d[col], d.noisy_fidelity, sign)
            if not np.isnan(rho):
                rhos.append(rho)
            # follow the measure: among the pipelines tied at its optimum take the WORST noisy fidelity
            # (pessimistic tie-break, otherwise a measure that never separates pipelines scores perfectly)
            opt = d[col].min() if sign < 0 else d[col].max()
            chosen = d[d[col] == opt].noisy_fidelity.min()
            best_f = d.noisy_fidelity.max()
            top1.append(chosen >= best_f - tie)
            regret.append(best_f - chosen)
            undecided.append((d[col] == opt).sum() > 1)
            v, f = d[col].to_numpy(float) * sign, d.noisy_fidelity.to_numpy(float)
            for i in range(len(d)):
                for j in range(i + 1, len(d)):
                    if np.isnan(v[i]) or np.isnan(v[j]) or abs(f[i] - f[j]) < tie or v[i] == v[j]:
                        continue    # a missing measure is not a disagreement
                    pairs += 1
                    agree += (v[i] - v[j]) * (f[i] - f[j]) > 0
        out[label] = {"mean rho within circuit": np.mean(rhos) if rhos else np.nan,
                      "rho < 0 in n circuits": int(sum(r < 0 for r in rhos)),
                      "top-1 agreement": np.mean(top1) if top1 else np.nan,
                      "mean regret": np.mean(regret) if regret else np.nan,
                      "max regret": np.max(regret) if regret else np.nan,
                      "undecided (ties at top)": np.mean(undecided) if undecided else np.nan,
                      "pairwise agreement": agree / pairs if pairs else np.nan,
                      "n circuits": len(groups), "n pairs": pairs}
    return pd.DataFrame(out).T


def pipeline_gain(info: pd.DataFrame) -> pd.DataFrame:
    """Noisy fidelity minus the baseline's, same circuit and input; the noisy
    analogue of the est-fidelity headline in summarise.py."""
    base = info[info.pipeline == "p0_baseline"].set_index(["name", "input_state"]).noisy_fidelity
    d = info.copy()
    d["gain"] = d.noisy_fidelity.to_numpy() - base.reindex(list(zip(d.name, d.input_state))).to_numpy()
    d = d[d.pipeline != "p0_baseline"].dropna(subset=["gain"])
    t = d.groupby("pipeline").gain.agg(["mean", "median", "min", "max", "count"])
    t["worse than baseline"] = d.groupby("pipeline").gain.apply(lambda s: int((s < -0.005).sum()))
    return t.sort_values("mean", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=FAKE_BACKEND_NAME)
    ap.add_argument("--max-floor", type=float, default=0.5)
    ap.add_argument("--tie", type=float, default=0.005)
    ap.add_argument("--exact-only", action="store_true", help="drop rows that fell back to sampled shots")
    ap.add_argument("--out", default=None, help="CSV for the across-circuits table")
    args = ap.parse_args()
    pd.set_option("display.width", 160)
    df, info = load(args.backend, args.max_floor, args.exact_only)

    print("1. ACROSS circuits: Spearman rho with noisy fidelity, expected sign applied (higher = better predictor)")
    a = across(info)
    print(a.round(3).to_string(), "\n")
    print("2. WITHIN circuit: pipelines ranked by the measure vs by noisy fidelity "
          f"(ties below {args.tie} skipped)")
    w = within_circuit(info, args.tie)
    print(w.round(3).to_string(), "\n")
    print("3. Noisy fidelity gain over baseline per pipeline (informative rows, all inputs)")
    print(pipeline_gain(info).round(4).to_string(), "\n")
    print("   same, estimated fidelity gain on the same rows, for comparison")
    base = info[info.pipeline == "p0_baseline"].set_index(["name", "input_state"]).map_est_fidelity
    d = info[info.pipeline != "p0_baseline"].copy()
    d["gain"] = d.map_est_fidelity.to_numpy() - base.reindex(list(zip(d.name, d.input_state))).to_numpy()
    print(d.groupby("pipeline").gain.agg(["mean", "median", "min", "max"]).sort_values("mean", ascending=False)
          .round(4).to_string(), "\n")
    print("4. est. fidelity vs noisy fidelity, absolute: mean |estF - noisyF| per input state and size band")
    t = info.assign(gap=(info.map_est_fidelity - info.noisy_fidelity).abs(),
                    band=pd.cut(info.n_qubits, [0, 4, 6, 8, 12], labels=[b for b, _, _ in BANDS]))
    print(t.pivot_table(index="band", columns="input_state", values="gap", aggfunc="mean", observed=True)
          .round(3).to_string(), "\n")
    if args.out:
        a.to_csv(args.out)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
