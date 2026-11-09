"""RQ1: do the cost measures agree on which pipeline is better?

For every circuit, rank the candidate pipelines by each measure after
mapping, then take the Spearman correlation between every pair of measures
over the pipelines; report the mean over circuits (ties count as ties).
Also the plain Spearman over all (circuit, pipeline) rows, which size
dominates, for comparison. Estimated fidelity enters negated so every
measure is "lower is better" and a positive number means agreement.

Writes results/rq1_measure_rank_<backend>.csv and
figures/measure_rank_<backend>.png.

    PYTHONUTF8=1 .venv/Scripts/python.exe -I scripts/rank_measures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qcbench.config import FAKE_BACKEND_NAME, FIGURES_DIR, RESULTS_DIR  # noqa: E402
from qcbench.recommender import CANDIDATES  # noqa: E402
from plot_results import INK, _stamp  # noqa: E402

MEASURES = {"map_total_gates": "total gates", "map_two_qubit_gates": "two-qubit gates", "map_depth": "depth",
            "map_t_count": "T count", "map_non_clifford_rz": "generic rotations", "neg_est_fidelity": "1 - est. fidelity"}


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return spearmanr(x, y).correlation


def within_circuit(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = list(MEASURES)
    acc = pd.DataFrame(0.0, index=cols, columns=cols)
    cnt = pd.DataFrame(0, index=cols, columns=cols)
    for _, d in df.groupby("name"):
        for a in cols:
            for b in cols:
                r = rho(d[a], d[b])
                if not np.isnan(r):
                    acc.loc[a, b] += r
                    cnt.loc[a, b] += 1
    m = acc / cnt.replace(0, np.nan)
    m.index = m.columns = [MEASURES[c] for c in cols]
    cnt.index = cnt.columns = m.index
    return m, cnt


def across(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(MEASURES)
    m = pd.DataFrame([[rho(df[a], df[b]) for b in cols] for a in cols], index=cols, columns=cols)
    m.index = m.columns = [MEASURES[c] for c in cols]
    return m


def heatmap(m: pd.DataFrame, cnt: pd.DataFrame, out: Path, n_circuits: int):
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    im = ax.imshow(m.to_numpy(float), cmap="RdBu", vmin=-1, vmax=1)
    labels = list(m.index)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = m.iat[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.55 else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("mean Spearman rho over circuits", fontsize=8, color=INK); cb.ax.tick_params(labelsize=8, colors=INK)
    cb.outline.set_visible(False)
    ax.set_title("Do the measures rank the pipelines the same way?", fontsize=11, color=INK, loc="left", pad=12)
    fig.text(0.01, 0.035, f"within circuit, after mapping: {n_circuits} circuits x {len(CANDIDATES)} pipelines; "
             "a cell averages the per-circuit rank correlation", fontsize=7.5, color=INK)
    fig.text(0.01, 0.01, "between two measures over the circuits where both vary (T count is constant on some)",
             fontsize=7.5, color=INK)
    _stamp(fig, out); fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out, dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=FAKE_BACKEND_NAME)
    args = ap.parse_args()
    pd.set_option("display.width", 200)
    path = RESULTS_DIR / ("results.csv" if args.backend == FAKE_BACKEND_NAME else f"results_{args.backend}.csv")
    df = pd.read_csv(path)
    df = df[(df.status == "ok") & df.pipeline.isin(CANDIDATES)].copy()
    df["neg_est_fidelity"] = -df.map_est_fidelity
    print(f"{path.name}: {df.name.nunique()} circuits, pipelines {sorted(df.pipeline.unique())}\n")
    m, cnt = within_circuit(df)
    print("1. WITHIN circuit: mean Spearman between measures over the pipelines (positive = agree on the ordering)")
    print(m.round(2).to_string(), "\n")
    print("   circuits counted per cell (measures constant across pipelines are skipped)")
    print(cnt.to_string(), "\n")
    print("2. ACROSS all (circuit, pipeline) rows: Spearman (size dominates)")
    a = across(df)
    print(a.round(2).to_string(), "\n")
    out = RESULTS_DIR / f"rq1_measure_rank_{args.backend}.csv"
    pd.concat({"within_circuit": m, "across_rows": a}, names=["view"]).to_csv(out)
    heatmap(m, cnt, FIGURES_DIR / f"measure_rank_{args.backend}.png", df.name.nunique())
    print("wrote", out, "and", FIGURES_DIR / f"measure_rank_{args.backend}.png")


if __name__ == "__main__":
    main()
