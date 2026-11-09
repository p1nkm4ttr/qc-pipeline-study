"""Summarise results.csv: per family and pipeline, mean ratio of each measure
to p0_baseline on the same circuit, before and after mapping, plus
correctness counts and mean compile time.

    .venv/Scripts/python.exe scripts/summarise.py [results/results.csv] [--measure two_qubit_gates]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qcbench.config import RESULTS_DIR  # noqa: E402

MEASURES = ["total_gates", "two_qubit_gates", "depth", "t_count", "non_clifford_rz"]


def ratios(df: pd.DataFrame) -> pd.DataFrame:
    base = df[df.pipeline == "p0_baseline"].set_index("name")
    missing = sorted(set(df.name) - set(base.index))
    if len(missing) == len(set(df.name)):
        raise SystemExit("no ok p0_baseline rows at all: ratios need the baseline; run p0_baseline first")
    if missing:
        print(f"WARNING: no ok p0_baseline row for {missing}; those circuits are dropped from the ratios")
    rows = []
    mismatched = []
    for _, r in df.iterrows():
        if r["name"] not in base.index:
            continue
        b = base.loc[r["name"]]
        if "circuit_hash" in df.columns:
            hr, hb = str(r.get("circuit_hash", "") or ""), str(b.get("circuit_hash", "") or "")
            if hr and hb and hr != hb:
                mismatched.append((r["name"], r["pipeline"]))
                continue
        out = {"name": r["name"], "family": r["family"], "n_qubits": r["n_qubits"],
               "pipeline": r["pipeline"], "status": r["status"],
               "compile_time_s": r["compile_time_s"]}
        for stage in ("pre", "map"):
            for m in MEASURES:
                k = f"{stage}_{m}"
                out[k] = r[k] / b[k] if b[k] else float("nan")
            # absolute differences for the count measures whose baseline can be
            # zero (T-count on QAOA/Trotter, generic rotations on Clifford+T)
            out[f"{stage}_t_count_diff"] = r[f"{stage}_t_count"] - b[f"{stage}_t_count"]
            out[f"{stage}_non_clifford_rz_diff"] = r[f"{stage}_non_clifford_rz"] - b[f"{stage}_non_clifford_rz"]
        out["map_est_fidelity"] = r["map_est_fidelity"] - b["map_est_fidelity"]
        rows.append(out)
    if mismatched:
        print(f"WARNING: {len(mismatched)} rows were made from a different benchmark file than their baseline "
              f"and are EXCLUDED from the ratios (stale rows kept by a scoped resume): {mismatched[:6]}"
              f"{' ...' if len(mismatched) > 6 else ''}; rerun those (circuit, pipeline) pairs")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=str(RESULTS_DIR / "results.csv"))
    ap.add_argument("--measure", default=None, help="print one measure per family instead of the full table")
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.precision", 2)

    print("status counts\n", df.groupby(["pipeline", "status"]).size().unstack(fill_value=0), "\n")
    tv = df["timer_version"].fillna(1).astype(int) if "timer_version" in df.columns else pd.Series(1, index=df.index)
    if tv.nunique() > 1:
        print("compile times NOT averaged: rows use different timer definitions "
              f"(timer_version counts {tv.value_counts().to_dict()}); re-time the grid before comparing.\n")
    else:
        print(f"mean compile time (s), timer_version {tv.iloc[0]} "
              f"({'pipeline only' if tv.iloc[0] == 1 else 'pipeline + common-basis translation'})\n",
              df.groupby("pipeline").compile_time_s.mean().round(3), "\n")

    ok = df[df.status == "ok"]
    rt = ratios(ok)
    if args.measure:
        for stage in ("pre", "map"):
            k = f"{stage}_{args.measure}"
            print(f"{k}: mean ratio to baseline")
            print(rt.pivot_table(index="family", columns="pipeline", values=k, aggfunc="mean").round(2), "\n")
        return
    cols = [f"pre_{m}" for m in ("total_gates", "two_qubit_gates", "t_count")] + \
           [f"map_{m}" for m in ("total_gates", "two_qubit_gates", "t_count")] + \
           ["map_t_count_diff", "map_non_clifford_rz_diff", "map_est_fidelity"]
    n_no_t = (df[df.pipeline == "p0_baseline"].pre_t_count == 0).sum()
    print(f"NOTE: t_count ratios exclude the {n_no_t} circuits whose baseline has no T gates; "
          "use *_t_count_diff (absolute) and *_non_clifford_rz_diff for those.\n")
    for fam, g in rt.groupby("family"):
        print(f"== {fam}: mean ratio to baseline (*_diff and est_fidelity: mean difference)")
        print(g.groupby("pipeline")[cols].mean().round(2), "\n")
    print("== all families")
    print(rt.groupby("pipeline")[cols].mean().round(2))


if __name__ == "__main__":
    main()
