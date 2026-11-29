"""RQ4 figures from results/noisy_<backend>.csv (scripts/run_noisy.py):

  figures/noisy_vs_est_<backend>.png      estimated fidelity against noisy Hellinger
                                          fidelity, one point per (circuit, pipeline,
                                          input); filled = |0> input, hollow = |+>,
                                          diamond = Neel (the Trotter family)
  figures/measure_agreement_<backend>.png how often each static measure orders two
                                          pipelines the same way the noise model
                                          does, within a circuit (correlate_noisy)

Only informative rows are drawn (uniform floor <= --max-floor, Trotter on
its Neel input and not on |0>), same rule as correlate_noisy.py. Variants hidden unless --variants, colours as in
plot_results.py.

    PYTHONUTF8=1 .venv/Scripts/python.exe -I scripts/plot_noisy.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qcbench.config import FAKE_BACKEND_NAME, FIGURES_DIR  # noqa: E402
from correlate_noisy import MEASURES, load, within_circuit  # noqa: E402
from plot_results import COLOURS, INK, LABELS, VARIANTS, _stamp, style  # noqa: E402

GRID = "#e1e0d9"


def scatter(info, pipelines, out):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for p in ["p0_baseline"] + pipelines:
        d = info[info.pipeline == p]
        for s, marker, face in (("zero", "o", COLOURS.get(p, INK)), ("plus", "o", "none"),
                                ("neel", "D", COLOURS.get(p, INK))):
            dd = d[d.input_state == s]
            if dd.empty:
                continue
            ax.scatter(dd.map_est_fidelity, dd.noisy_fidelity, s=30 if marker == "o" else 24, marker=marker,
                       facecolor=face, edgecolor=COLOURS.get(p, INK), linewidth=1.0, alpha=0.9,
                       label=LABELS.get(p, "P0 baseline") if s == "zero" else None)
    ax.plot([0, 1], [0, 1], color=INK, linewidth=1, linestyle="--")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("estimated fidelity (product of 1 - gate error, after mapping)", fontsize=9, color=INK)
    ax.set_ylabel("Hellinger fidelity, noise-model simulation vs ideal", fontsize=9, color=INK)
    ax.set_title("Does the static estimate match the noise model?", fontsize=11, color=INK, loc="left")
    style(ax); ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    # input-state key drawn by hand so colour stays the pipeline's
    ax.scatter([], [], s=30, facecolor=INK, edgecolor=INK, label="filled: input |0...0>")
    ax.scatter([], [], s=30, facecolor="none", edgecolor=INK, label="hollow: input |+...+>")
    ax.scatter([], [], s=24, marker="D", facecolor=INK, edgecolor=INK, label="diamond: Néel input |...0101> (Trotter)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    n0 = (info.input_state == "zero").sum(); n1 = (info.input_state == "plus").sum()
    n2 = (info.input_state == "neel").sum()
    ns = int((info.method != "density_matrix_exact").sum()) if "method" in info.columns else 0
    fig.text(0.01, 0.045, f"{n0} points on |0>, {n1} on |+>, {n2} on the Néel state. Omitted: cases whose ideal output "
             f"is near uniform\n(depolarising noise invisible) and Trotter on |0> (an eigenstate of those circuits).\n"
             f"{len(info) - ns} points are exact density-matrix results, {ns} are 4096-shot samples "
             f"(over 12 active qubits)", fontsize=8, color=INK, va="bottom")
    _stamp(fig, out); fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(out, dpi=160); plt.close(fig)


def agreement(info, out, tie):
    w = within_circuit(info, tie)
    labels = [MEASURES[c][0] for c in MEASURES]
    w = w.reindex(labels)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    y = np.arange(len(labels))
    ax.barh(y, w["pairwise agreement"].to_numpy(float), height=0.55, color="#2a78d6",
            edgecolor="white", label="pairwise agreement (pipeline pairs ordered like the noise model)")
    ax.scatter(w["top-1 agreement"].to_numpy(float), y, s=46, color=INK, zorder=3,
               label="top-1: the measure's best pipeline is the noisy-best (ties broken against the measure)")
    for yi, (pa, ta) in enumerate(zip(w["pairwise agreement"], w["top-1 agreement"])):
        if not np.isnan(pa):
            ax.text(pa + 0.01, yi, f"{pa:.2f}", va="center", fontsize=8, color=INK)
    ax.axvline(0.5, color=INK, linewidth=1, linestyle="--")
    ax.text(0.5, 1.0, "coin flip", fontsize=8, color=INK, ha="center", va="bottom",
            transform=ax.get_xaxis_transform())
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9); ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel(f"share of within-circuit comparisons the measure gets right "
                  f"({int(w['n circuits'].iloc[0])} circuit-input cases, {info.pipeline.nunique()} pipelines)",
                  fontsize=9, color=INK)
    ax.set_title("Which measure predicts the noise model's ranking of pipelines?", fontsize=11, color=INK,
                 loc="left", pad=16)
    style(ax); ax.yaxis.grid(False); ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, -0.18))
    _stamp(fig, out); fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out, dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=FAKE_BACKEND_NAME)
    ap.add_argument("--max-floor", type=float, default=0.5)
    ap.add_argument("--tie", type=float, default=0.005)
    ap.add_argument("--variants", action="store_true")
    args = ap.parse_args()
    _, info = load(args.backend, args.max_floor)
    pipelines = [p for p in COLOURS if p in set(info.pipeline) and (args.variants or p not in VARIANTS)]
    FIGURES_DIR.mkdir(exist_ok=True)
    # both figures use the same pipeline set (the eight headline pipelines unless --variants): the
    # variants are near-copies of their parents and would inflate ties in the agreement counts
    sub = info[info.pipeline.isin(pipelines + ["p0_baseline"])]
    scatter(sub, pipelines, FIGURES_DIR / f"noisy_vs_est_{args.backend}.png")
    agreement(sub, FIGURES_DIR / f"measure_agreement_{args.backend}.png", args.tie)
    print("wrote", FIGURES_DIR / f"noisy_vs_est_{args.backend}.png", "and", FIGURES_DIR / f"measure_agreement_{args.backend}.png")


if __name__ == "__main__":
    main()
