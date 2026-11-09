"""RQ5: evaluate the recommenders in qcbench.recommender and draw the win
matrix.

Reads results/results_<backend>.csv (and results/noisy_<backend>.csv when it
exists, for the noisy-fidelity target), computes the circuit features from
the common-basis circuits, then for every target measure:

  1. the family table: per family, the pipeline with the lowest mean regret
     (the win matrix's cells), its mean regret and how often it is within
     tolerance of the best;
  2. every recommender under leave-one-family-out, plus the family table
     under leave-one-circuit-out: accuracy, mean and max regret, per family;
  3. the rule each fitted method learns on ALL circuits (what the demo app
     would ship).

Writes results/features.csv, results/rq5_recommender_<backend>.csv,
results/rq5_win_matrix_<backend>.csv, figures/win_matrix_<backend>.png and
figures/recommender_<backend>.png.

    PYTHONUTF8=1 .venv/Scripts/python.exe -I scripts/recommend.py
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qcbench.benchmarks import load_all  # noqa: E402
from qcbench.config import FAKE_BACKEND_NAME, FAMILIES, FIGURES_DIR, RESULTS_DIR  # noqa: E402
from qcbench.features import feature_table  # noqa: E402
from qcbench import recommender as rec  # noqa: E402
from plot_results import COLOURS, INK, LABELS, _stamp, style  # noqa: E402
from run_all import circuit_hash  # noqa: E402

TARGET_LABELS = {"est_fidelity": "est. fidelity", "noisy_fidelity": "noisy fidelity",
                 "two_qubit_gates": "two-qubit gates", "total_gates": "total gates", "depth": "depth",
                 "t_count": "T count"}
BASE_COLOUR = "#9a9890"
SHORT = {**LABELS, "p0_baseline": "P0 baseline"}


def paths(backend: str):
    grid = RESULTS_DIR / ("results.csv" if backend == FAKE_BACKEND_NAME else f"results_{backend}.csv")
    noisy = RESULTS_DIR / ("noisy.csv" if backend == FAKE_BACKEND_NAME else f"noisy_{backend}.csv")
    return grid, noisy


def methods_for(target: rec.Target):
    """Fresh-instance factories for every method, by display name."""
    out = {}
    for m in rec.default_methods():
        if isinstance(m, rec.BestOnTraining):
            out[m.name] = rec.BestOnTraining
        elif isinstance(m, rec.Constant):
            out[m.name] = (lambda p=m.pipeline: rec.Constant(p))
        else:
            out[m.name] = type(m)
    return out


def win_matrix_figure(wm: pd.DataFrame, targets: list[str], out: Path):
    fams = [f for f in FAMILIES if f in set(wm.index.get_level_values(0))]
    fig, ax = plt.subplots(figsize=(1.6 * len(targets) + 2.2, 0.62 * len(fams) + 1.6))
    for j, t in enumerate(targets):
        for i, fam in enumerate(fams):
            if (fam, t) not in wm.index:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="white", edgecolor="white"))
                ax.text(j + 0.5, i + 0.5, "no data", ha="center", va="center", fontsize=8, color=INK)
                continue
            r = wm.loc[(fam, t)]
            p = r["winner"]
            tied = int(r["n tied"]) if "n tied" in r.index else 1
            if p == "tie":
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="#f1f0ea", edgecolor="#c3c2b7", linewidth=0,
                                           hatch="///"))
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="none", edgecolor="white", linewidth=2))
                ax.text(j + 0.5, i + 0.42, "tie", ha="center", va="center", fontsize=8, color=INK, fontweight="bold")
                ax.text(j + 0.5, i + 0.72, f"all {tied} equal", ha="center", va="center", fontsize=7, color=INK)
                continue
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=COLOURS.get(p, BASE_COLOUR), edgecolor="white",
                                       linewidth=2))
            ax.text(j + 0.5, i + 0.42, SHORT.get(p, p), ha="center", va="center", fontsize=8, color="white",
                    fontweight="bold")
            sub = f"best on {int(round(r['share within tol'] * r['n']))}/{int(r['n'])}"
            if tied > 1:
                sub += f", {tied} tied"
            ax.text(j + 0.5, i + 0.72, sub, ha="center", va="center", fontsize=7, color="white")
    ax.set_xlim(0, len(targets)); ax.set_ylim(len(fams), 0)
    ax.set_xticks(np.arange(len(targets)) + 0.5); ax.set_xticklabels([TARGET_LABELS[t] for t in targets], fontsize=9)
    ax.set_yticks(np.arange(len(fams)) + 0.5); ax.set_yticklabels(fams, fontsize=9)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=INK)
    ax.set_title("Which pipeline wins each family, per cost measure (after mapping)", fontsize=11, color=INK,
                 loc="left", pad=28)
    fig.text(0.01, 0.01, "cell = pipeline with the lowest mean regret over the family's circuits; "
             "\"best on k/n\" = circuits where it is within tolerance of the best.\n"
             "\"m tied\" = pipelines whose mean regret is within tolerance of the lowest, winner included.\n"
             "Grey = the unoptimised baseline has the lowest regret. Hatched = every pipeline ties (nothing to gain "
             "on that measure).", fontsize=7.5, color=INK)
    _stamp(fig, out); fig.tight_layout(rect=(0, 0.11, 1, 1)); fig.savefig(out, dpi=160); plt.close(fig)


def recommender_figure(summary: pd.DataFrame, targets: list[str], out: Path):
    methods = list(dict.fromkeys(summary.method))
    fig, axes = plt.subplots(1, len(targets), figsize=(4.2 * len(targets), 0.42 * len(methods) + 1.8), sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(methods))
    for ax, t in zip(axes, targets):
        d = summary[summary.target == t].set_index("method").reindex(methods)
        ax.barh(y, d["mean regret"].to_numpy(float), height=0.6, color="#2a78d6", edgecolor="white")
        for yi, (mr, acc) in enumerate(zip(d["mean regret"], d["accuracy"])):
            if not np.isnan(mr):
                ax.text(mr + d["mean regret"].max() * 0.02, yi, f"{mr:.3f}  (hit {acc:.0%})", va="center",
                        fontsize=7.5, color=INK)
        ax.set_xlim(0, d["mean regret"].max() * 1.6 if d["mean regret"].notna().any() else 1)
        ax.set_title(TARGET_LABELS[t], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("mean regret, leave-one-family-out" if t != "family" else "", fontsize=8, color=INK)
        style(ax); ax.yaxis.grid(False); ax.xaxis.grid(True, color="#e1e0d9", linewidth=0.8)
    axes[0].set_yticks(y); axes[0].set_yticklabels(methods, fontsize=8); axes[0].invert_yaxis()
    fig.suptitle("Does any recommender beat always picking one pipeline?", fontsize=11, color=INK, x=0.01,
                 ha="left")
    fig.text(0.01, 0.01, "regret = target value given up against the best pipeline for that circuit "
             "(fidelities: absolute; counts: fraction of the best). hit = within tolerance of the best.",
             fontsize=7.5, color=INK)
    _stamp(fig, out); fig.tight_layout(rect=(0, 0.05, 1, 0.95)); fig.savefig(out, dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=FAKE_BACKEND_NAME)
    ap.add_argument("--targets", default="est_fidelity,noisy_fidelity,two_qubit_gates")
    ap.add_argument("--matrix-targets", default="est_fidelity,noisy_fidelity,two_qubit_gates,total_gates,depth,t_count")
    ap.add_argument("--max-floor", type=float, default=0.5)
    args = ap.parse_args()
    pd.set_option("display.width", 200, "display.max_columns", 30)

    grid_path, noisy_path = paths(args.backend)
    grid = pd.read_csv(grid_path)
    noisy = pd.read_csv(noisy_path) if noisy_path.exists() else None
    if noisy is None:
        print(f"no noisy grid at {noisy_path}: noisy_fidelity target skipped")
    specs = list(load_all())
    X = feature_table(specs)
    hashes = {s.name: circuit_hash(s) for s, _ in specs}   # the current benchmark files are the reference
    groups = X.family
    RESULTS_DIR.mkdir(exist_ok=True); FIGURES_DIR.mkdir(exist_ok=True)
    X.to_csv(RESULTS_DIR / "features.csv")

    targets = [t for t in args.targets.split(",") if noisy is not None or rec.TARGETS[t].source != "noisy"]
    matrix_targets = [t for t in args.matrix_targets.split(",") if noisy is not None or rec.TARGETS[t].source != "noisy"]

    wm_rows, summary_rows = [], []
    for tn in dict.fromkeys(matrix_targets + targets):
        t = rec.TARGETS[tn]
        dropped: dict[str, str] = {}
        V = rec.value_table(grid, t, noisy, max_floor=args.max_floor, dropped=dropped, hashes=hashes)
        if dropped:
            gone = {n: why for n, why in dropped.items() if n not in V.index}
            trimmed = {n: why for n, why in dropped.items() if n in V.index}
            if gone:
                print(f"\n[{tn}] circuits excluded from the comparison: " +
                      "; ".join(f"{n} ({why})" for n, why in sorted(gone.items())))
            if trimmed:
                print(f"[{tn}] circuits scored on their current rows only: " +
                      "; ".join(f"{n} ({why})" for n, why in sorted(trimmed.items())))
        R = rec.regret_table(V, t)
        fw = rec.family_winners(R, groups, t.tol)
        for fam, r in fw.iterrows():
            wm_rows.append({"family": fam, "target": tn, **r.to_dict()})
        if tn not in targets:
            continue
        print(f"\n==== target {tn}: {len(R)} circuits, candidates {list(R.columns)}, tolerance {t.tol}")
        missing = sorted(set(X.index) - set(R.index))
        if missing:
            print(f"circuits without a label ({'no informative noisy row' if t.source == 'noisy' else 'missing rows'}): {missing}")
        print("family table (win matrix cells)")
        print(fw.to_string(), "\n")
        results = {name: rec.evaluate(f, X, R, groups, t.tol) for name, f in methods_for(t).items()}
        results["family table (leave-one-circuit-out)"] = rec.family_table_eval(R, groups, t.tol)
        s = rec.summarise(results)
        print("leave-one-family-out (family table: leave-one-circuit-out)")
        print(s.round(4).to_string(), "\n")
        print("mean regret per held-out family")
        print(rec.per_family(results).round(3).to_string(), "\n")
        for name, d in s.iterrows():
            summary_rows.append({"target": tn, "method": name, **d.to_dict()})
        print("rules fitted on ALL circuits (what a demo would ship):")
        for cls in (rec.BestOnTraining, rec.SizeRule, rec.Tree):
            m = cls().fit(X.loc[R.index], R)
            print(f"  {m.name}:")
            for line in m.describe().splitlines():
                print("    " + line)
        print()

    wm = pd.DataFrame(wm_rows).set_index(["family", "target"])
    wm.to_csv(RESULTS_DIR / f"rq5_win_matrix_{args.backend}.csv")
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS_DIR / f"rq5_recommender_{args.backend}.csv", index=False)
    win_matrix_figure(wm, matrix_targets, FIGURES_DIR / f"win_matrix_{args.backend}.png")
    recommender_figure(summary, targets, FIGURES_DIR / f"recommender_{args.backend}.png")
    print("wrote", RESULTS_DIR / f"rq5_win_matrix_{args.backend}.csv", RESULTS_DIR / f"rq5_recommender_{args.backend}.csv",
          FIGURES_DIR / f"win_matrix_{args.backend}.png", FIGURES_DIR / f"recommender_{args.backend}.png")


if __name__ == "__main__":
    main()
