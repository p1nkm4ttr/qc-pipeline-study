"""Figures from results.csv.

All filenames end in _<backend>; the backend is also printed on the figure.

  figures/ratio_<measure>_<backend>.png   per family, mean ratio to p0_baseline of one
                                measure, before mapping (left) and after (right);
                                t_count and non_clifford_rz ratios skip circuits
                                whose baseline count is zero (noted on the figure)
  figures/diff_t_count.png      mean absolute change in T-count and in generic
                                rotations after mapping, per family, so circuits
                                with zero baseline T (QAOA, Trotter) are visible
  figures/est_fidelity.png      estimated fidelity after mapping vs circuit
                                size, one panel per family
  figures/tradeoff.png          T-count ratio vs two-qubit ratio after mapping,
                                one point per (circuit, pipeline)

    .venv/Scripts/python.exe scripts/plot_results.py [--pipelines a,b,c] [--variants]

Colours are fixed per pipeline (not cycled) and the palette is colour-blind
safe; variants (fused, raw) are hidden unless --variants is given.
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
from qcbench.config import FAMILIES, FIGURES_DIR, RESULTS_DIR  # noqa: E402
from summarise import ratios  # noqa: E402

COLOURS = {  # fixed slot per pipeline, never reassigned when some are hidden
    "p1_gatelevel": "#2a78d6", "p2_zx": "#eb6834", "p2_zx_teleport_raw": "#1baf7a",
    "p3_pauli": "#eda100", "p4_mixed": "#e87ba4", "ref_qiskit": "#008300",
    "ref_tket": "#7a6ff0",
    # variants: lighter tints of their parent
    "p1_gatelevel_fused": "#9ec5f4", "p2_zx_raw": "#f5b79a", "p2_zx_teleport": "#8fdcc0",
    "p3_pauli_sets": "#f7d58a", "p4_mixed_chain": "#f3bdd1",
}
VARIANTS = {"p1_gatelevel_fused", "p2_zx_raw", "p2_zx_teleport", "p3_pauli_sets", "p4_mixed_chain"}
LABELS = {"p1_gatelevel": "P1 gate-level", "p2_zx": "P2 ZX (full_reduce)",
          "p2_zx_teleport_raw": "P2 ZX (teleport)", "p3_pauli": "P3 Pauli (greedy)",
          "p4_mixed": "P4 ZX + tket", "ref_qiskit": "Qiskit L3", "ref_tket": "tket FullPeephole",
          "p1_gatelevel_fused": "P1 + fusion", "p2_zx_raw": "P2 ZX raw extract",
          "p2_zx_teleport": "P2 ZX teleport + clean-up", "p3_pauli_sets": "P3 Pauli (sets)",
          "p4_mixed_chain": "P4 ZX > Pauli > gate-level"}
GRID = "#e1e0d9"; AXIS = "#c3c2b7"; INK = "#333"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


NAMES = {"total_gates": "total gates", "two_qubit_gates": "two-qubit gates", "depth": "depth",
         "t_count": "T-count", "non_clifford_rz": "generic rotations (non-Clifford, non-T rz)"}


def seed_stats(seeds, measure):
    """Family-level ratio to baseline computed per routing seed, then its
    mean and std across seeds. Each seed's ratio uses that seed's own
    baseline, so bar and whisker come from the same data. None if no seed
    file or the measure was not swept."""
    if seeds is None or measure not in ("two_qubit_gates", "depth"):
        return None
    col = f"map_{measure}"
    base = seeds[seeds.pipeline == "p0_baseline"].set_index(["name", "seed"])[col]
    d = seeds.assign(ratio=seeds[col].to_numpy()
                     / base.reindex(list(zip(seeds.name, seeds.seed))).to_numpy())
    per_seed = d.groupby(["family", "pipeline", "seed"]).ratio.mean()
    g = per_seed.groupby(["family", "pipeline"])
    return pd.DataFrame({"mean": g.mean(), "std": g.std()})


def ratio_bars(rt, pipelines, measure, out, seeds=None):
    fams = [f for f in FAMILIES if f in set(rt.family)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    width = 0.8 / len(pipelines)
    stats = seed_stats(seeds, measure)
    swept = set(stats.index.get_level_values(1)) if stats is not None else set()
    for ax, stage, title in zip(axes, ("pre", "map"), ("before mapping", "after mapping")):
        piv = rt.pivot_table(index="family", columns="pipeline", values=f"{stage}_{measure}", aggfunc="mean").reindex(index=fams, columns=pipelines)
        x = np.arange(len(fams))
        for i, p in enumerate(pipelines):
            vals = piv[p].to_numpy()
            err = None
            if stage == "map" and p in swept:
                # swept pipeline: bar height and whisker both from the seed sweep
                vals = np.array([stats["mean"].get((f, p), np.nan) for f in fams])
                err = [stats["std"].get((f, p), np.nan) for f in fams]
            ax.bar(x + (i - len(pipelines) / 2 + 0.5) * width, vals, width * 0.9,
                   color=COLOURS[p], label=LABELS[p], edgecolor="white", linewidth=0.5,
                   yerr=err, error_kw={"elinewidth": 0.8, "ecolor": INK, "capsize": 1.5},
                   hatch=None)
        ax.axhline(1.0, color=INK, linewidth=1, linestyle="--")
        ax.set_xticks(x); ax.set_xticklabels(fams, rotation=0)
        ax.set_title(f"{NAMES[measure]}, {title}", fontsize=11, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("mean ratio to baseline (lower is better)", fontsize=9, color=INK)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    if stats is not None:
        n_seeds = seeds.seed.nunique()
        names = ", ".join(LABELS.get(p, p) for p in pipelines if p in swept)
        fig.text(0.01, 0.045, f"after mapping, for {names}:\nbar = mean over {n_seeds} routing seeds of the "
                 f"family ratio, whisker = its std across seeds; other bars are the single-seed grid",
                 ha="left", va="bottom", fontsize=8, color=INK)
    excluded = rt[rt.pipeline == pipelines[0]][f"pre_{measure}"].isna().sum()
    if excluded:
        fig.text(0.01, 0.01, f"ratios undefined for {excluded} circuits whose baseline {NAMES[measure]} is zero; "
                 f"omitted here, see diff_t_count_{Path(out).stem.rsplit('_', 1)[-1]}.png", fontsize=8, color=INK)
    _stamp(fig, out); fig.tight_layout(rect=(0, 0.09 if stats is not None else 0.04, 1, 1))
    fig.savefig(out, dpi=160); plt.close(fig)


def _stamp(fig, out):
    """Backend name (from the filename) in the bottom-right corner of every figure."""
    fig.text(0.99, 0.01, f"mapped on {Path(out).stem.rsplit('_', 1)[-1]}", ha="right", va="bottom",
             fontsize=8, color=INK)


def diff_bars(rt, pipelines, out):
    """Absolute change after mapping in T-count and in generic rotations."""
    fams = [f for f in FAMILIES if f in set(rt.family)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.8 / len(pipelines)
    for ax, col, title in zip(axes, ("map_t_count_diff", "map_non_clifford_rz_diff"),
                              ("T-count, mean change vs baseline", "generic rotations, mean change vs baseline")):
        piv = rt.pivot_table(index="family", columns="pipeline", values=col, aggfunc="mean").reindex(index=fams, columns=pipelines)
        x = np.arange(len(fams))
        for i, p in enumerate(pipelines):
            ax.bar(x + (i - len(pipelines) / 2 + 0.5) * width, piv[p].to_numpy(), width * 0.9,
                   color=COLOURS[p], label=LABELS[p], edgecolor="white", linewidth=0.5)
        ax.axhline(0, color=INK, linewidth=1)
        ax.set_xticks(x); ax.set_xticklabels(fams)
        ax.set_title(title, fontsize=11, color=INK, loc="left"); style(ax)
    axes[0].set_ylabel("gates added (+) or removed (-)", fontsize=9, color=INK)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.text(0.01, 0.01, "absolute counts, so circuits with no T gates in the baseline (QAOA, Trotter) are included; "
             "a positive T bar means the pipeline created T rotations", fontsize=8, color=INK)
    fig.text(0.99, 0.04, f"mapped on {Path(out).stem.rsplit('_', 1)[-1]}", ha="right", va="bottom",
             fontsize=8, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out, dpi=160); plt.close(fig)


def _construction(name: str) -> str:
    """Benchmark construction, e.g. cdkm_adder_4 -> cdkm_adder, qft_8 -> qft."""
    return name.rsplit("_", 1)[0]


def fidelity_panels(df, pipelines, out, seeds=None):
    fams = [f for f in FAMILIES if f in set(df.family)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    band = None
    if seeds is not None:
        g = seeds.groupby(["name", "pipeline"]).map_est_fidelity
        band = pd.DataFrame({"lo": g.min(), "hi": g.max(), "mean": g.mean()})
    for ax, fam in zip(axes.flat, fams):
        d = df[df.family == fam]
        # one line per construction so different algorithms are never joined
        # (arithmetic has three adders with overlapping sizes)
        styles = ["-", "--", ":"]
        for p in ["p0_baseline"] + pipelines:
            dp = d[d.pipeline == p]
            for k, (cons, s) in enumerate(dp.groupby(dp.name.map(_construction))):
                s = s.sort_values("n_qubits")
                if band is not None and all((n_, p) in band.index for n_ in s.name):
                    s = s.assign(map_est_fidelity=[band.loc[(n_, p), "mean"] for n_ in s.name])
                ax.plot(s.n_qubits, s.map_est_fidelity, marker="o", markersize=4, linewidth=1.6,
                        linestyle=styles[k % 3], color=COLOURS.get(p, INK),
                        label=LABELS.get(p, "P0 baseline") if k == 0 else None)
                if band is not None and p in band.index.get_level_values(1):
                    keys = [(n, p) for n in s.name if (n, p) in band.index]
                    if keys:
                        b = band.loc[keys]
                        ax.fill_between(s[s.name.isin([k_[0] for k_ in keys])].n_qubits, b.lo.to_numpy(),
                                        b.hi.to_numpy(), color=COLOURS.get(p, INK), alpha=0.15, linewidth=0)
        if d.name.map(_construction).nunique() > 1:
            cons = sorted(d.name.map(_construction).unique())
            ax.text(0.02, 0.02, "  ".join(f"{c} {ls}" for c, ls in zip(cons, ["solid", "dashed", "dotted"])),
                    transform=ax.transAxes, fontsize=7, color=INK)
        ax.set_title(fam, fontsize=11, color=INK, loc="left"); style(ax)
        ax.set_xlabel("qubits", fontsize=9, color=INK)
    axes[0, 0].set_ylabel("estimated fidelity after mapping", fontsize=9, color=INK)
    axes[0, -1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    if band is not None:
        # the baseline line is drawn from the seed means too, so it belongs in this list
        swept = ", ".join(LABELS.get(p, "P0 baseline") for p in ["p0_baseline"] + pipelines
                          if p in set(seeds.pipeline))
        fig.text(0.01, 0.01, f"for {swept}:\nline = mean and shading = min to max over "
                 f"{seeds.seed.nunique()} routing seeds; other lines are the single-seed grid",
                 va="bottom", fontsize=8, color=INK)
    _stamp(fig, out); fig.tight_layout(rect=(0, 0.06 if band is not None else 0.03, 1, 1))
    fig.savefig(out, dpi=160); plt.close(fig)


def tradeoff(rt, pipelines, out):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for p in pipelines:
        d = rt[rt.pipeline == p]
        ax.scatter(d.map_two_qubit_gates, d.map_t_count, s=28, color=COLOURS[p], label=LABELS[p],
                   edgecolor="white", linewidth=0.6, alpha=0.9)
    ax.axhline(1, color=INK, linewidth=1, linestyle="--"); ax.axvline(1, color=INK, linewidth=1, linestyle="--")
    ax.set_xlabel("two-qubit gates after mapping, ratio to baseline", fontsize=9, color=INK)
    ax.set_ylabel("T-count after mapping, ratio to baseline", fontsize=9, color=INK)
    n_excl = rt[rt.pipeline == pipelines[0]].map_t_count.isna().sum()
    ax.set_title("Does saving T cost two-qubit gates? one point per circuit", fontsize=11, color=INK, loc="left")
    ax.text(0.99, 0.01, f"{n_excl} circuits with no baseline T omitted", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color=INK)
    style(ax); ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8)
    _stamp(fig, out); fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out, dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=str(RESULTS_DIR / "results.csv"))
    ap.add_argument("--pipelines", default=None)
    ap.add_argument("--variants", action="store_true")
    ap.add_argument("--seeds", default=None, help="routing_seeds CSV; default results/routing_seeds_<backend>.csv if present")
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    df = df[df.status == "ok"]
    present = [p for p in COLOURS if p in set(df.pipeline)]
    if args.pipelines:
        pipelines = args.pipelines.split(",")
    else:
        pipelines = [p for p in present if args.variants or p not in VARIANTS]
    rt = ratios(df)
    if rt.empty:
        raise SystemExit("nothing to plot: no circuit has an ok p0_baseline row")
    # every figure draws from the rows ratios() accepted (baseline present, circuit hash matching the
    # baseline's), so a stale pipeline row left by a scoped resume cannot reach the fidelity panels either
    accepted = set(zip(rt.name, rt.pipeline))
    dropped = [(n, p) for n, p in zip(df.name, df.pipeline) if (n, p) not in accepted]
    if dropped:
        print(f"{len(dropped)} rows excluded from all figures (no baseline or stale hash): {dropped[:6]}")
    df = df[[(n, p) in accepted for n, p in zip(df.name, df.pipeline)]]
    backends = sorted(df.backend.unique()) if "backend" in df.columns else ["unknown"]
    assert len(backends) == 1, f"one backend per results file, got {backends}"
    be = backends[0]
    seed_path = Path(args.seeds) if args.seeds else RESULTS_DIR / f"routing_seeds_{be}.csv"
    seeds = None
    if seed_path.exists():
        seeds = pd.read_csv(seed_path)
        sb = set(seeds.backend.unique()) if "backend" in seeds.columns else {"unknown"}
        if sb != {be}:
            raise SystemExit(f"{seed_path} holds routing data for backend {sb}, results are for {be}; "
                             "pass the matching --seeds file or none")
        # only the (circuit, pipeline) pairs that ratios() accepted: baseline present and hashes matching
        seeds = seeds[[(n, p) in accepted for n, p in zip(seeds.name, seeds.pipeline)]]
        if "circuit_hash" in seeds.columns and "circuit_hash" in df.columns:
            # the baseline row's hash is the reference, as in ratios(); the first row for a circuit
            # may be a stale pipeline row left behind by a scoped resume
            cur = df[(df.pipeline == "p0_baseline") & (df.circuit_hash.astype(str).str.len() > 0)]
            cur = cur.drop_duplicates("name").set_index("name").circuit_hash
            is_stale = seeds.name.map(cur).notna() & (seeds.name.map(cur) != seeds.circuit_hash)
            if is_stale.any():
                print(f"WARNING: routing seeds for {sorted(seeds[is_stale].name.unique())} were made from older "
                      "benchmark files and are EXCLUDED; rerun scripts/routing_seeds.py")
                seeds = seeds[~is_stale]
        seeds = seeds[seeds.correct]
        # a seed-based bar needs the baseline for the same circuit and seed
        has_base = set(seeds[seeds.pipeline == "p0_baseline"].name)
        seeds = seeds[seeds.name.isin(has_base)]
        if seeds.empty:
            seeds = None
    if seeds is not None:
        if "family" not in seeds.columns:
            seeds = seeds.merge(df[["name", "family"]].drop_duplicates(), on="name", how="left")
        print(f"routing-seed spread from {seed_path.name}: {seeds.seed.nunique()} seeds, "
              f"{seeds.name.nunique()} circuits, pipelines {sorted(seeds.pipeline.unique())}")
    FIGURES_DIR.mkdir(exist_ok=True)
    for m in ("total_gates", "two_qubit_gates", "depth", "t_count", "non_clifford_rz"):
        ratio_bars(rt, pipelines, m, FIGURES_DIR / f"ratio_{m}_{be}.png", seeds)
    diff_bars(rt, pipelines, FIGURES_DIR / f"diff_t_count_{be}.png")
    fidelity_panels(df, pipelines, FIGURES_DIR / f"est_fidelity_{be}.png", seeds)
    tradeoff(rt, pipelines, FIGURES_DIR / f"tradeoff_{be}.png")
    print("wrote", sorted(p.name for p in FIGURES_DIR.glob(f"*_{be}.png")))


if __name__ == "__main__":
    main()
