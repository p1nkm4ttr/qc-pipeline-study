"""Progress demo (Thu 26 Nov): an interactive walk through the benchmark.

    PYTHONUTF8=1 .venv/Scripts/python.exe -m streamlit run demo/app.py

Pages
  Overview   the question, the pipeline diagram, the benchmark set.
  Explore    pick a circuit and pipelines; they run on the spot. Before/after
             drawings, the chip with the layout and routing drawn on it, the
             measures before and after mapping, the correctness verdict, and
             (optional) the noisy simulation with the device noise model.
  Results    the grid figures and summary tables written by the scripts.
  Recommend  RQ5: who wins where, and what we tell a user.

Explore computes everything live with the same functions the driver uses
(pipeline -> common basis -> shared Sabre mapping -> measures -> correctness),
so what the audience sees is what results.csv was made of. Results and
Recommend only read results/ and figures/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from qcbench.benchmarks import load_circuit, load_manifest, to_common_basis  # noqa: E402
from qcbench.config import FAKE_BACKEND_NAME, FAMILIES, FIGURES_DIR, RESULTS_DIR  # noqa: E402
from qcbench.correctness import equivalent  # noqa: E402
from qcbench.mapping import get_backend, map_to_backend  # noqa: E402
from qcbench.measures import estimated_fidelity, static_measures  # noqa: E402
from qcbench.noisy import active_qubits, informative, inputs_for, noisy_fidelity  # noqa: E402
from qcbench.pipelines import get_pipeline  # noqa: E402
from qcbench.recommender import CANDIDATES  # noqa: E402
from plot_results import COLOURS, INK, LABELS, VARIANTS  # noqa: E402

BACKENDS = ["FakeGuadalupeV2", "FakeKolkataV2"]
BASELINE = "p0_baseline"
COLOURS = {**COLOURS, BASELINE: "#9a9890"}
LABELS = {**LABELS, BASELINE: "P0 baseline (no optimisation)"}
MEASURE_LABELS = {"total_gates": "total gates", "two_qubit_gates": "two-qubit gates", "depth": "depth",
                  "t_count": "T count", "non_clifford_rz": "generic rotations", "est_fidelity": "est. fidelity"}
FAMILY_LABELS = {"qft": "QFT", "grover": "Grover", "qaoa": "QAOA", "trotter": "Trotter XXZ",
                 "arithmetic": "adders", "clifford_t": "random Clifford+T"}
# Heavy-hex coordinates (row, col) Qiskit uses for its own gate-map plots.
COORDS = {
    16: [[1, 0], [1, 1], [2, 1], [3, 1], [1, 2], [3, 2], [0, 3], [1, 3], [3, 3], [4, 3], [1, 4], [3, 4],
         [1, 5], [2, 5], [3, 5], [1, 6]],
    27: [[1, 0], [1, 1], [2, 1], [3, 1], [1, 2], [3, 2], [0, 3], [1, 3], [3, 3], [4, 3], [1, 4], [3, 4],
         [1, 5], [2, 5], [3, 5], [1, 6], [3, 6], [0, 7], [1, 7], [3, 7], [4, 7], [1, 8], [3, 8], [1, 9],
         [2, 9], [3, 9], [3, 10]],
}
PAPER = "#fbfbf8"
NOISY_MAX_ACTIVE = 10   # exact density matrix above this takes minutes; the grid used 12 offline

PIPELINE_NOTES = {
    "p1_gatelevel": "Gate level (PennyLane): commute controlled gates, cancel inverses, merge rotations. "
                    "Keeps the h/rz/cx structure.",
    "p2_zx": "ZX calculus (PyZX): full_reduce on the diagram, then extract a circuit, then a gate-level clean-up. "
             "Extraction does not keep structure and tends to add CX.",
    "p2_zx_teleport_raw": "ZX phase teleportation (PyZX): only the phase merges full_reduce finds are applied to the "
                          "original circuit. Structure and CX count untouched.",
    "p3_pauli": "Pauli gadgets (tket GreedyPauliSimp): circuit as Pauli exponentials, phases folded, "
                "resynthesised greedily.",
    "p4_mixed": "Mixed: ZX phase teleportation for the T count, then tket FullPeepholeOptimise "
                "(Clifford simplification + KAK two-qubit resynthesis).",
    "ref_qiskit": "Reference: Qiskit preset optimisation level 3, basis only.",
    "ref_tket": "Reference: tket FullPeepholeOptimise, basis only.",
    BASELINE: "No optimisation: the circuit in the common basis goes straight to mapping.",
}


# ----------------------------------------------------------------------------- data

@st.cache_data(show_spinner=False)
def manifest() -> pd.DataFrame:
    return pd.DataFrame([vars(s) for s in load_manifest()])


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: float) -> pd.DataFrame:
    # mtime is part of the cache key, so a CSV rewritten by a script is picked up without a restart
    return pd.read_csv(path)


def csv(name: str) -> pd.DataFrame | None:
    path = RESULTS_DIR / name
    return _read_csv(str(path), path.stat().st_mtime) if path.exists() else None


def grid(backend: str) -> pd.DataFrame:
    df = csv("results.csv" if backend == FAKE_BACKEND_NAME else f"results_{backend}.csv")
    return df[df.status == "ok"].copy()


def noisy_grid(backend: str) -> pd.DataFrame | None:
    df = csv("noisy.csv" if backend == FAKE_BACKEND_NAME else f"noisy_{backend}.csv")
    return None if df is None else df[df.status == "ok"].copy()


def figure(stem: str, backend: str) -> Path | None:
    p = FIGURES_DIR / f"{stem}_{backend}.png"
    return p if p.exists() else None


# ----------------------------------------------------------------------------- live computation

@st.cache_resource(show_spinner=False)
def run_live(name: str, pipeline: str, backend: str) -> dict:
    """Same steps as scripts/run_all.py, for one (circuit, pipeline, backend)."""
    original = load_circuit(name)
    t0 = time.perf_counter()
    out = to_common_basis(get_pipeline(pipeline).optimise(original))
    compile_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    mapped = map_to_backend(out, backend)
    map_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    correct_pre = equivalent(original, out)
    correct_map = equivalent(original, mapped)
    check_s = time.perf_counter() - t0
    pre = static_measures(out)
    post = static_measures(mapped)
    post["est_fidelity"] = estimated_fidelity(mapped, get_backend(backend))
    return {"original": original, "optimised": out, "mapped": mapped, "pre": pre, "map": post,
            "compile_s": compile_s, "map_s": map_s, "check_s": check_s,
            "correct_pre": correct_pre, "correct_map": correct_map,
            "active": active_qubits(mapped), "n_active": len(active_qubits(mapped))}


@st.cache_resource(show_spinner=False)
def run_noisy(name: str, pipeline: str, backend: str, input_state: str) -> dict:
    return noisy_fidelity(run_live(name, pipeline, backend)["mapped"], backend, input_state)


# ----------------------------------------------------------------------------- drawing

def draw_circuit(qc, style: str, fold: int = 30):
    if style == "text":
        st.code(str(qc.draw("text", fold=120, idle_wires=False)), language=None)
        return
    fig = qc.draw("mpl", fold=fold, idle_wires=False, style={"backgroundcolor": PAPER}, scale=0.7)
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def chip_coordinates(backend) -> dict[int, tuple[float, float]]:
    n = backend.num_qubits
    if n in COORDS:
        return {q: (c[1], -c[0]) for q, c in enumerate(COORDS[n])}
    import networkx as nx
    g = nx.Graph(list({tuple(sorted(e)) for e in backend.coupling_map.get_edges()}))
    return {q: tuple(xy) for q, xy in nx.kamada_kawai_layout(g).items()}


def draw_chip(backend_name: str, mapped, title: str):
    """The device graph with the circuit's footprint drawn on it: logical qubits at
    their final positions (filled, labelled with the logical index), where they
    started (dashed ring), routing ancillas (hollow orange), edges thickened by
    the number of two-qubit gates the mapped circuit puts on them."""
    backend = get_backend(backend_name)
    pos = chip_coordinates(backend)
    edges = {tuple(sorted(e)) for e in backend.coupling_map.get_edges()}
    layout = mapped.layout
    final = layout.final_index_layout(filter_ancillas=True)
    initial = layout.initial_index_layout(filter_ancillas=True)
    active = set(active_qubits(mapped))
    use: dict[tuple[int, int], int] = {}
    for inst in mapped.data:
        if inst.operation.num_qubits == 2:
            pair = tuple(sorted(mapped.find_bit(q).index for q in inst.qubits))
            use[pair] = use.get(pair, 0) + 1
    xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
    fig, ax = plt.subplots(figsize=(6.4, 0.75 * (max(ys) - min(ys)) + 1.6))
    fig.patch.set_facecolor(PAPER); ax.set_facecolor(PAPER)
    vmax = max(use.values(), default=1)
    for a, b in sorted(edges):
        k = use.get((a, b), 0)
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color=INK if k else "#d5d4cc",
                lw=1 + 5 * k / vmax if k else 1, zorder=1, solid_capstyle="round")
        if k:
            ax.text((pos[a][0] + pos[b][0]) / 2, (pos[a][1] + pos[b][1]) / 2, str(k), fontsize=7, color=INK,
                    ha="center", va="center", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", fc=PAPER, ec="none"))
    final_of = {phys: log for log, phys in enumerate(final)}
    for q, (x, y) in pos.items():
        if q in final_of:
            ax.scatter(x, y, s=330, color=INK, zorder=3)
            ax.text(x, y, f"q{final_of[q]}", color="white", fontsize=8, ha="center", va="center", zorder=5)
        elif q in active:
            ax.scatter(x, y, s=330, facecolor=PAPER, edgecolor="#eb6834", lw=2, zorder=3)
            ax.text(x, y, str(q), color="#eb6834", fontsize=7, ha="center", va="center", zorder=5)
        else:
            ax.scatter(x, y, s=330, facecolor="white", edgecolor="#c3c2b7", lw=1, zorder=3)
            ax.text(x, y, str(q), color="#9a9890", fontsize=7, ha="center", va="center", zorder=5)
    for q in initial:
        ax.scatter(*pos[q], s=620, facecolor="none", edgecolor="#2a78d6", lw=1.2, ls=(0, (2, 2)), zorder=2)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6); ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
    ax.set_title(title, fontsize=12, color=INK, loc="left")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    return len(active - set(final))


def bars(values: dict[str, float], title: str, fmt: str, higher_better: bool = False):
    """One horizontal bar per pipeline, fixed colour per pipeline."""
    names = list(values)
    fig, ax = plt.subplots(figsize=(5.2, 0.42 * len(names) + 0.9))
    fig.patch.set_facecolor(PAPER); ax.set_facecolor(PAPER)
    ys = np.arange(len(names))[::-1]
    vals = [values[n] for n in names]
    ax.barh(ys, vals, color=[COLOURS.get(n, "#9a9890") for n in names], height=0.62)
    for y, v in zip(ys, vals):
        ax.text(v, y, " " + format(v, fmt), va="center", fontsize=8, color=INK)
    ax.set_yticks(ys); ax.set_yticklabels([LABELS.get(n, n) for n in names], fontsize=8, color=INK)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#c3c2b7")
    ax.tick_params(axis="x", labelsize=7, colors=INK, length=0); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(vals) * 1.22 if max(vals) > 0 else 1)
    ax.grid(axis="x", color="#e1e0d9", lw=0.6); ax.set_axisbelow(True)
    ax.set_title(title + ("  (higher is better)" if higher_better else "  (lower is better)"),
                 fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def pipeline_diagram():
    fig, ax = plt.subplots(figsize=(10, 3.6))
    fig.patch.set_facecolor(PAPER); ax.set_facecolor(PAPER); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.6)

    def box(x, y, w, h, text, fc="white", ec="#c3c2b7", fs=8.5, tc=INK, bold=False):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.2, zorder=2,
                                   joinstyle="round"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, zorder=3,
                fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1, shrinkA=0, shrinkB=0))

    box(0.1, 1.3, 1.5, 1.0, "30 circuits\n6 families\n4-12 qubits")
    box(1.9, 1.3, 1.3, 1.0, "common basis\n{h, rz, cx}", fc="#f1f0ea")
    arrow(1.6, 1.8, 1.9, 1.8)
    reps = [("p1_gatelevel", "P1 gate level\nPennyLane"), ("p2_zx", "P2 ZX calculus\nPyZX"),
            ("p3_pauli", "P3 Pauli gadgets\ntket"), ("p4_mixed", "P4 mixed\nZX then tket"),
            ("ref_qiskit", "references\nQiskit L3, tket")]
    ys = np.linspace(3.0, 0.6, len(reps)) - 0.22
    for (key, label), y in zip(reps, ys):
        box(3.9, y, 1.9, 0.44, label, fc=COLOURS[key] + "33", ec=COLOURS[key], fs=7.5)
        arrow(3.2, 1.8, 3.9, y + 0.22)
        arrow(5.8, y + 0.22, 6.5, 1.8)
    box(6.5, 1.3, 1.5, 1.0, "common basis\nshared mapping\nSabre, seed 1234", fc="#f1f0ea")
    arrow(8.0, 1.8, 8.3, 1.8)
    box(8.3, 1.3, 1.6, 1.0, "measures\ncorrectness\nnoise model", fc=INK, ec=INK, tc="white")
    ax.text(0.1, 0.25, "Every pipeline is judged after the SAME mapping onto the same chip, so routing cost "
            "counts against the representation that caused it.", fontsize=8, color=INK)
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


# ----------------------------------------------------------------------------- pages

def page_overview():
    st.title("Which way to optimise?")
    st.markdown("**Comparing circuit representations and cost measures in quantum compilation.** "
                "Ahmed Mujtaba and Zainab Zahid, Habib University.")
    st.markdown(
        "A quantum circuit can be optimised as a list of gates, as a ZX diagram, or as a product of Pauli "
        "rotations. Each view makes different simplifications easy, and each cost measure (gate count, "
        "two-qubit count, depth, T count, estimated fidelity) tells a different story about the result. "
        "We ask five questions:")
    st.markdown(
        "1. **Do the measures agree** on which pipeline is better?\n"
        "2. **Which representation wins** on which circuit family?\n"
        "3. **Does mixing** representations beat the best single one?\n"
        "4. **Do the static measures predict** what a noise model says?\n"
        "5. Can we **recommend** a pipeline from the circuit alone?")
    st.subheader("The pipeline")
    pipeline_diagram()
    st.subheader("The benchmark set")
    m = manifest()
    cols = st.columns(len(FAMILIES))
    for col, fam in zip(cols, FAMILIES):
        d = m[m.family == fam]
        col.markdown(f"**{FAMILY_LABELS[fam]}**  \n{len(d)} circuits  \n{d.n_qubits.min()}-{d.n_qubits.max()} qubits")
    with st.expander("All 30 circuits with their static measures in the common basis"):
        man = pd.read_csv(ROOT / "circuits" / "manifest.csv").drop(columns=["path"])
        st.dataframe(man, hide_index=True, width="stretch")
    st.caption("QFT, Grover, QAOA and the adders come from MQT Bench; the Trotter XXZ chains and the random "
               "Clifford+T circuits are built in-house. Chips: FakeGuadalupeV2 (16 qubits, the grid) and "
               "FakeKolkataV2 (27 qubits, the confirmation run).")


def page_explore():
    st.title("Explore a circuit")
    m = manifest()
    c1, c2, c3 = st.columns([1, 1, 1])
    fam = c1.selectbox("Family", FAMILIES, format_func=FAMILY_LABELS.get, index=0)
    names = m[m.family == fam].sort_values("n_qubits").name.tolist()
    name = c2.selectbox("Circuit", names, index=0)
    backend = c3.selectbox("Chip", BACKENDS, index=0)
    show_variants = st.checkbox("Show pipeline variants too", value=False)
    options = [BASELINE] + [p for p in CANDIDATES if p != BASELINE]
    if show_variants:
        options += sorted(VARIANTS)
    chosen = st.multiselect("Pipelines", options, default=[BASELINE, "p2_zx", "p4_mixed"],
                            format_func=lambda p: LABELS.get(p, p))
    if not chosen:
        st.info("Pick at least one pipeline.")
        return
    style = st.radio("Circuit drawing", ["diagram", "text"], horizontal=True,
                     help="The diagram gets tall for circuits with hundreds of gates; text scrolls.")

    results = {}
    with st.status("Running pipelines, mapping, checking correctness", expanded=False) as status:
        for p in chosen:
            t0 = time.perf_counter()
            results[p] = run_live(name, p, backend)
            st.write(f"{LABELS.get(p, p)}: done in {time.perf_counter() - t0:.1f} s "
                     f"(compile {results[p]['compile_s']:.2f} s, map {results[p]['map_s']:.2f} s, "
                     f"check {results[p]['check_s']:.2f} s)")
        status.update(label="All pipelines run", state="complete")

    # correctness verdicts
    st.subheader("Correctness")
    vcols = st.columns(len(chosen))
    for col, p in zip(vcols, chosen):
        r = results[p]
        ok = r["correct_pre"] and r["correct_map"]
        (col.success if ok else col.error)(
            f"**{LABELS.get(p, p)}**\n\n"
            f"after optimisation: {'same unitary' if r['correct_pre'] else 'DIFFERENT'}\n\n"
            f"after mapping: {'same unitary' if r['correct_map'] else 'DIFFERENT'}")
    n = results[chosen[0]]["original"].num_qubits
    st.caption(f"Checked against the original circuit. Before mapping: full unitary comparison up to 10 qubits, "
               f"four random input states above that. After mapping: always four random input states, with the "
               f"layout permutation undone and idle physical qubits ignored. This circuit has {n} qubits.")

    # measures
    st.subheader("Measures")
    rows = []
    for p in chosen:
        r = results[p]
        rows.append({"pipeline": LABELS.get(p, p), "stage": "before mapping", **r["pre"]})
        rows.append({"pipeline": LABELS.get(p, p), "stage": f"after mapping on {backend}", **r["map"]})
    tbl = pd.DataFrame(rows).set_index(["pipeline", "stage"]).rename(columns=MEASURE_LABELS)
    st.dataframe(tbl.style.format({"est. fidelity": "{:.3f}"}, na_rep=""), width="stretch")
    b1, b2 = st.columns(2)
    with b1:
        bars({p: results[p]["map"]["two_qubit_gates"] for p in chosen}, "two-qubit gates after mapping", "d")
        bars({p: results[p]["map"]["t_count"] for p in chosen}, "T count after mapping", "d")
    with b2:
        bars({p: results[p]["map"]["est_fidelity"] for p in chosen}, "estimated fidelity after mapping", ".3f",
             higher_better=True)
        bars({p: results[p]["map"]["depth"] for p in chosen}, "depth after mapping", "d")
    if BASELINE in results and len(chosen) > 1:
        base = results[BASELINE]["map"]
        parts = []
        for p in chosen:
            if p == BASELINE:
                continue
            r = results[p]["map"]
            parts.append(f"{LABELS.get(p, p)}: two-qubit x{r['two_qubit_gates'] / max(base['two_qubit_gates'], 1):.2f}, "
                         f"T {r['t_count'] - base['t_count']:+d}, est. fidelity {r['est_fidelity'] - base['est_fidelity']:+.3f}")
        st.markdown("**Against the baseline after mapping:** " + "; ".join(parts) + ".")

    # drawings
    st.subheader("The circuit")
    tabs = st.tabs(["original (common basis)"] + [LABELS.get(p, p) for p in chosen])
    with tabs[0]:
        draw_circuit(results[chosen[0]]["original"], style)
    for tab, p in zip(tabs[1:], chosen):
        with tab:
            r = results[p]
            st.markdown(f"*{PIPELINE_NOTES.get(p, '')}*")
            st.markdown(f"**After {LABELS.get(p, p)}, before mapping** "
                        f"({r['pre']['total_gates']} gates, {r['pre']['two_qubit_gates']} two-qubit)")
            draw_circuit(r["optimised"], style)
            with st.expander(f"After mapping on {backend} ({r['map']['total_gates']} gates, "
                             f"{r['map']['two_qubit_gates']} two-qubit, native basis rz/sx/x/cx)"):
                draw_circuit(r["mapped"], style, fold=40)

    # chip
    st.subheader("On the chip")
    st.markdown("Every pipeline's output goes through the same mapping: Qiskit's level-1 Sabre layout and "
                "routing with a fixed seed, no optimisation stage. A SWAP costs three CX, so a circuit that "
                "looked cheaper before mapping can lose here.")
    ccols = st.columns(min(len(chosen), 2))
    for i, p in enumerate(chosen):
        r = results[p]
        added = r["map"]["two_qubit_gates"] - r["pre"]["two_qubit_gates"]
        with ccols[i % len(ccols)]:
            n_anc = draw_chip(backend, r["mapped"], LABELS.get(p, p))
            st.markdown(f"{r['n_active']} physical qubits touched, {n_anc} of them only by routing. "
                        f"Routing added **{added} two-qubit gates** (about {added // 3} SWAPs).")
    st.caption("Filled = logical qubit at its final position (label = logical index). Dashed blue ring = where "
               "Sabre placed it initially. Orange = physical qubits routing used only as SWAP stepping stones. "
               "Edge numbers = two-qubit gates on that link; thicker = more.")

    # noisy simulation
    st.subheader("With the device noise model")
    too_big = [p for p in chosen if results[p]["n_active"] > NOISY_MAX_ACTIVE]
    want = st.checkbox("Simulate the mapped circuits with the chip's gate and readout errors "
                       "(exact density matrix, a few seconds each)", value=False)
    if want:
        input_options = list(inputs_for(fam))
        inputs = st.multiselect("Input states", input_options,
                                default=["neel"] if "neel" in input_options else ["plus"],
                                help="|0...0> and |+...+>. On some circuits one input gives a uniform ideal "
                                     "output (QFT on |0>). Depolarising noise is then invisible, since a fully "
                                     "depolarised output would score fidelity 1; only noise that pushes the output "
                                     "away from uniform shows. The floor column says when; rows with a floor above "
                                     "0.5 are left out of the RQ4 analysis for that reason. Trotter circuits also "
                                     "have the Néel input |...0101> and are analysed on it: |0...0> is an "
                                     "eigenstate of those circuits, so on it the fidelity is only the survival of "
                                     "the all-zeros string.")
        rows = []
        for p in chosen:
            if p in too_big:
                st.warning(f"{LABELS.get(p, p)}: {results[p]['n_active']} active qubits, above the live limit "
                           f"of {NOISY_MAX_ACTIVE}; see the Results page for the offline number.")
                continue
            for s in inputs:
                with st.spinner(f"{LABELS.get(p, p)}, input {s}"):
                    d = run_noisy(name, p, backend, s)
                rows.append({"pipeline": LABELS.get(p, p), "input": s, "noisy fidelity": d["noisy_fidelity"],
                             "floor (uniform)": d["uniform_fidelity"], "est. fidelity": results[p]["map"]["est_fidelity"],
                             "active qubits": d["n_active"], "measured": d["n_measured"], "sim s": d["sim_time_s"]})
        if rows:
            st.dataframe(pd.DataFrame(rows).style.format({"noisy fidelity": "{:.3f}", "floor (uniform)": "{:.3f}",
                                                           "est. fidelity": "{:.3f}", "sim s": "{:.1f}"}),
                         hide_index=True, width="stretch")
            st.caption("Noisy fidelity = Hellinger fidelity between the noisy and ideal output distributions, "
                       "measured on the logical qubits' final positions only. Floor = what a fully depolarised "
                       "circuit would score on this input; a floor near 1 means depolarising noise is invisible "
                       "here (only noise that moves the output off uniform shows), so such rows are left out of "
                       "the RQ4 analysis. So are Trotter rows on |0>, an eigenstate of those circuits: the Néel "
                       "input is used for them instead.")


def page_results():
    st.title("Results from the grid")
    backend = st.selectbox("Chip", BACKENDS, index=0)
    df = grid(backend)
    base = df[df.pipeline == BASELINE].set_index("name")
    cands = [p for p in CANDIDATES if p != BASELINE]
    raw = csv("results.csv" if backend == FAKE_BACKEND_NAME else f"results_{backend}.csv")
    status = raw.status.astype(str)
    errored = raw[~status.isin(["ok", "incorrect"])]
    incorrect = raw[status == "incorrect"]
    # a blank flag means the check did not run (for example a --no-map grid), not that it passed
    unchecked = raw[(status == "ok") & (raw.correct_pre.isna() | raw.correct_map.isna())]
    line = f"{df.name.nunique()} circuits x {df.pipeline.nunique()} pipelines, mapped on {backend}: "
    if errored.empty and incorrect.empty and unchecked.empty:
        st.markdown(line + f"all {len(raw)} rows ran and passed the correctness check before and after mapping.")
    else:
        pairs = lambda d: sorted(set(zip(d.name, d.pipeline)))[:8]  # noqa: E731
        st.warning(line + f"{len(df)} of {len(raw)} rows ok. "
                   + (f"{len(errored)} did not finish: {pairs(errored)}. " if len(errored) else "")
                   + (f"{len(incorrect)} failed the correctness check: {pairs(incorrect)}. " if len(incorrect) else "")
                   + (f"{len(unchecked)} were never checked after mapping: {pairs(unchecked)}." if len(unchecked) else ""))

    st.subheader("Headline: pipeline against baseline, after mapping")
    rows = []
    for p in cands:
        d = df[df.pipeline == p].set_index("name")
        common = d.index.intersection(base.index)
        d, b = d.loc[common], base.loc[common]
        rows.append({"pipeline": LABELS[p],
                     "two-qubit gates (median ratio)": (d.map_two_qubit_gates / b.map_two_qubit_gates).median(),
                     "total gates (median ratio)": (d.map_total_gates / b.map_total_gates).median(),
                     "depth (median ratio)": (d.map_depth / b.map_depth).median(),
                     "T count (mean change)": (d.map_t_count - b.map_t_count).mean(),
                     "est. fidelity (mean change)": (d.map_est_fidelity - b.map_est_fidelity).mean(),
                     "circuits where est. fidelity improved": int((d.map_est_fidelity > b.map_est_fidelity + 1e-9).sum()),
                     "n": len(common)})
    head = pd.DataFrame(rows).set_index("pipeline").sort_values("est. fidelity (mean change)", ascending=False)
    st.dataframe(head.style.format({"two-qubit gates (median ratio)": "{:.2f}", "total gates (median ratio)": "{:.2f}",
                                    "depth (median ratio)": "{:.2f}", "T count (mean change)": "{:+.1f}",
                                    "est. fidelity (mean change)": "{:+.3f}"}), width="stretch")

    # the surprising observation, from the CSV
    zx = df[df.pipeline == "p2_zx"].set_index("name")
    common = zx.index.intersection(base.index)
    zx, b = zx.loc[common], base.loc[common]
    t_cut = int((zx.pre_t_count < b.pre_t_count).sum())
    cx_up = int((zx.map_two_qubit_gates > b.map_two_qubit_gates).sum())
    both = int(((zx.pre_t_count < b.pre_t_count) & (zx.map_two_qubit_gates > b.map_two_qubit_gates)).sum())
    st.info(f"**The observation we did not expect.** ZX full_reduce lowers the T count on {t_cut} of "
            f"{len(common)} circuits, yet after mapping it has MORE two-qubit gates than doing nothing on {cx_up} "
            f"of them ({both} circuits show both at once). Extraction from the simplified diagram scrambles the "
            f"structure, and routing then pays for it. Phase teleportation keeps the T-count gain without the loss, "
            f"which is why P4 starts from it.")

    st.subheader("Figures")
    groups = {
        "Two-qubit gates, total gates, depth": ["ratio_two_qubit_gates", "ratio_total_gates", "ratio_depth"],
        "T count and generic rotations": ["ratio_t_count", "diff_t_count", "ratio_non_clifford_rz"],
        "Estimated fidelity and the trade-off": ["est_fidelity", "tradeoff"],
        "Do the measures agree? (RQ1, RQ4)": ["measure_rank", "measure_agreement", "noisy_vs_est"],
    }
    tabs = st.tabs(list(groups))
    for tab, (label, stems) in zip(tabs, groups.items()):
        with tab:
            for stem in stems:
                p = figure(stem, backend)
                if p is None:
                    st.caption(f"{stem}_{backend}.png not generated yet")
                else:
                    st.image(str(p), width="stretch")

    st.subheader("RQ1 in numbers: within-circuit rank agreement between measures")
    rq1 = csv(f"rq1_measure_rank_{backend}.csv")
    if rq1 is not None:
        within = rq1[rq1["view"] == "within_circuit"].drop(columns=["view"]).set_index(rq1.columns[1])
        within.index.name = ""
        st.dataframe(within.style.format("{:.2f}").background_gradient(cmap="RdBu", vmin=-1, vmax=1), width="stretch")
        st.caption("Mean Spearman correlation over circuits between two measures' rankings of the eight pipelines. "
                   "Two-qubit count and estimated fidelity order the pipelines alike; T count and generic "
                   "rotations do too; T count against two-qubit count is slightly negative: cutting T gates "
                   "tends to come with more CX after mapping.")

    nz = noisy_grid(backend)
    if nz is not None:
        st.subheader("RQ4 in numbers: static measures against the noise model")
        rq4 = csv(f"rq4_correlations_{backend}.csv")
        inform = informative(nz[nz.status == "ok"])
        st.markdown(f"{len(nz)} noisy rows, {len(inform)} informative: uniform floor at most 0.5, and the Trotter "
                    "family on its Néel input instead of |0>, which is an eigenstate of those circuits.")
        if rq4 is not None:
            rq4 = rq4.rename(columns={rq4.columns[0]: "measure"}).set_index("measure")
            st.dataframe(rq4.style.format("{:.2f}", na_rep=""), width="stretch")
            st.caption("Spearman correlation between a static measure and the noisy fidelity, over all informative "
                       "rows and within size bands. Last column: the value Hopf et al. report for comparison.")


def page_recommend():
    st.title("Recommend a pipeline")
    backend = st.selectbox("Chip", BACKENDS, index=0)
    st.markdown(
        "**What we tell a user:** use **P4 (ZX phase teleportation, then tket)** as the default. "
        "Judged leave-one-family-out on mean regret and hit rate, no rule we fitted beats always picking P4 "
        "by more than a few thousandths of fidelity on either chip, and which one is ahead flips with the target "
        "and the chip. The negative result is the result.")
    rec_all = csv(f"rq5_recommender_{backend}.csv")
    if rec_all is not None:
        keep = rec_all[rec_all.method.str.contains("always p4|hand rule|size rule", regex=True)]
        if len(keep):
            best = keep.groupby("target")["mean regret"].min()
            scales = {"fidelity targets (absolute regret)": ["est_fidelity", "noisy_fidelity"],
                      "two-qubit gates (fraction over the best)": ["two_qubit_gates"]}
            lines = []
            for label, ts in scales.items():
                parts = []
                for m in ("always p4", "hand rule", "size rule"):
                    row = keep[keep.method.str.startswith(m)].set_index("target")["mean regret"]
                    gap = (row - best).dropna()
                    gap = gap[gap.index.isin(ts)]
                    if len(gap):
                        parts.append((m, gap.max(), gap.idxmax().replace("_", " ")))
                if parts:
                    parts.sort(key=lambda x: x[1])
                    lines.append(f"on the {label}: " + "; ".join(
                        f"**{m}** {g:.4f}" + (f" (on {t})" if len(ts) > 1 else "") for m, g, t in parts))
            if lines:
                st.markdown(f"On {backend}, each method's largest shortfall in mean regret against the best of "
                            "these three, " + "; ".join(lines) + ". The two scales are not comparable with each other.")
            tbl = keep.pivot(index="method", columns="target", values=["mean regret", "accuracy"])
            tbl.columns = [f"{'regret' if a == 'mean regret' else 'hit'}: "
                           + {"est_fidelity": "est. F", "noisy_fidelity": "noisy F",
                              "two_qubit_gates": "2q"}.get(b, b) for a, b in tbl.columns]
            order = {"est. F": 0, "noisy F": 1, "2q": 2}
            tbl = tbl[sorted(tbl.columns, key=lambda c: (order.get(c.split(": ")[1], 9), c.startswith("hit")))]
            st.markdown(f"**The three honest contenders on {backend}, leave-one-family-out** "
                        "(regret = fidelity or fraction given up against the best pipeline, lower is better; "
                        "hit = share of circuits within tolerance of the best, higher is better):")
            st.dataframe(tbl.style.format({c: ("{:.4f}" if c.startswith("regret") else "{:.0%}") for c in tbl.columns}),
                         width="stretch")
            st.caption("The hand rule's 60-gate threshold was read off the Guadalupe grid, so it is not held out; "
                       "the size rule is fitted inside each fold.")
    df = grid(backend)
    tiny = df[(df.pipeline == BASELINE) & (df.pre_total_gates <= 60)].name
    gaps = []
    for name in tiny:
        d = df[df.name == name].set_index("pipeline").map_est_fidelity
        if "p3_pauli" in d and "p4_mixed" in d:
            gaps.append((name, d["p3_pauli"] - d["p4_mixed"]))
    if gaps:
        wins = sum(g > 0 for _, g in gaps)
        worst = min(gaps, key=lambda x: x[1])
        best = max(gaps, key=lambda x: x[1])
        st.markdown(f"**The tiny-circuit rule on {backend}:** greedy Pauli beats P4 on estimated fidelity on "
                    f"{wins} of the {len(gaps)} circuits with at most 60 gates (best {best[1]:+.3f} on {best[0]}, "
                    f"worst {worst[1]:+.3f} on {worst[0]}). Switch chips to see it change.")
    c1, c2 = st.columns(2)
    for col, stem in zip((c1, c2), ("win_matrix", "recommender")):
        p = figure(stem, backend)
        if p is not None:
            col.image(str(p), width="stretch")
    win = csv(f"rq5_win_matrix_{backend}.csv")
    rec = csv(f"rq5_recommender_{backend}.csv")
    if win is not None:
        st.subheader("Who wins where")
        order = ["est_fidelity", "noisy_fidelity", "two_qubit_gates", "total_gates", "depth", "t_count"]
        targets = [t for t in order if t in set(win.target)] + sorted(set(win.target) - set(order))
        target = st.selectbox("Target", targets, index=0,
                              format_func=lambda t: {"est_fidelity": "estimated fidelity",
                                                     "noisy_fidelity": "noisy fidelity (device noise model)",
                                                     "two_qubit_gates": "two-qubit gates", "total_gates": "total gates",
                                                     "depth": "depth", "t_count": "T count"}.get(t, t))
        w = win[win.target == target].copy()
        w["winner"] = w.winner.map(lambda p: LABELS.get(p, p))
        w["family"] = w.family.map(lambda f: FAMILY_LABELS.get(f, f))
        st.dataframe(w.drop(columns=["target"]).style.format({"mean regret": "{:.4f}", "share within tol": "{:.0%}"}),
                     hide_index=True, width="stretch")
        st.caption("Winner = the pipeline with the lowest mean regret on the family (regret = how far behind the "
                   "best pipeline on that circuit). Share within tol = fraction of the family's circuits where the "
                   "winner is within tolerance of the best.")
        if rec is not None and target in set(rec.target):
            st.subheader("Can a rule learn it? Leave one family out")
            r = rec[rec.target == target].drop(columns=["target"]).sort_values("mean regret")
            st.dataframe(r.style.format({"accuracy": "{:.0%}", "mean regret": "{:.4f}", "max regret": "{:.4f}",
                                         "n": "{:.0f}"}), hide_index=True, width="stretch")
            st.caption("Each method is fitted on five families and scored on the sixth, over all six folds, except "
                       "the family table, which is scored leave-one-circuit-out inside the family (it answers "
                       "\"does knowing the family help?\", a different question). Accuracy = share of circuits "
                       "where the chosen pipeline is within tolerance of the best. The hand rule's threshold was "
                       "read off the full grid, so it is not held out.")
        elif rec is not None:
            st.caption("The leave-one-family-out comparison was run for estimated fidelity, noisy fidelity and "
                       "two-qubit gates only.")

    st.subheader("Try the hand rule on a circuit")
    df = grid(backend)
    m = manifest()
    name = st.selectbox("Circuit", m.sort_values(["family", "n_qubits"]).name.tolist())
    pre = df[(df.name == name) & (df.pipeline == BASELINE)]
    if len(pre):
        gates = int(pre.pre_total_gates.iloc[0])
        pick = "p3_pauli" if gates <= 60 else "p4_mixed"
        d = df[(df.name == name) & df.pipeline.isin(CANDIDATES)].set_index("pipeline")
        if pick not in d.index or d.empty or not d.map_est_fidelity.notna().any():
            st.warning(f"{name}: the grid has no mapped, ok row for {LABELS[pick]} to compare (a --no-map grid has "
                       "no estimated fidelity at all).")
            return
        best = d.map_est_fidelity.idxmax()
        st.markdown(f"**{name}** has {gates} gates in the common basis, so the rule says **{LABELS[pick]}**. "
                    f"On the grid its estimated fidelity after mapping is **{d.loc[pick, 'map_est_fidelity']:.3f}**; "
                    f"the best pipeline on this circuit is **{LABELS.get(best, best)}** at "
                    f"**{d.loc[best, 'map_est_fidelity']:.3f}** (regret {d.loc[best, 'map_est_fidelity'] - d.loc[pick, 'map_est_fidelity']:.3f}).")
        bars(d.map_est_fidelity.sort_values(ascending=False).to_dict(), f"{name}: estimated fidelity after mapping",
             ".3f", higher_better=True)


PAGES = {"Overview": page_overview, "Explore": page_explore, "Results": page_results, "Recommend": page_recommend}


def main():
    st.set_page_config(page_title="Which way to optimise?", layout="wide", page_icon=":material/route:")
    st.markdown("<style>.block-container{padding-top:2rem;max-width:1200px}</style>", unsafe_allow_html=True)
    page = st.sidebar.radio("Page", list(PAGES))
    st.sidebar.markdown("---")
    st.sidebar.caption("Explore runs the real pipelines on this machine; the first run of a circuit takes a few "
                       "seconds, repeats are cached. Results and Recommend read the CSVs and figures in results/ "
                       "and figures/.")
    PAGES[page]()


main()
