"""Checks for the recommender path (qcbench/features.py, qcbench/recommender.py):
features mean what their docstring says, regret is computed the right way
round, leave-one-family-out never sees the held-out family, and the rule
fitters find the rule planted in a toy table.

    .venv/Scripts/python.exe -m pytest tests/test_recommender.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from qiskit import QuantumCircuit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qcbench.features import FEATURES, circuit_features, gadget_share  # noqa: E402
from qcbench import recommender as rec  # noqa: E402


def gadget(n_blocks: int = 3) -> QuantumCircuit:
    qc = QuantumCircuit(2)
    for _ in range(n_blocks):
        qc.cx(0, 1); qc.rz(0.3, 1); qc.cx(0, 1)
    return qc


def test_gadget_share_detects_cx_rz_cx():
    assert gadget_share(gadget()) == pytest.approx(1.0)
    qc = QuantumCircuit(2)
    qc.cx(0, 1); qc.rz(0.3, 0); qc.cx(0, 1)      # rz on the control: not a gadget
    assert gadget_share(qc) == 0.0
    qc = QuantumCircuit(3)
    qc.cx(0, 1); qc.rz(0.3, 1); qc.h(0); qc.cx(0, 1)        # H on the control in between: not a gadget
    assert gadget_share(qc) == 0.0
    qc = QuantumCircuit(3)
    qc.cx(0, 1); qc.rz(0.3, 1); qc.cx(0, 2); qc.cx(0, 1)    # CX on the control in between: not a gadget
    assert gadget_share(qc) == 0.0
    qc = QuantumCircuit(3)
    qc.cx(0, 1); qc.rz(0.3, 1); qc.h(2); qc.cx(0, 1)        # a gate on an unrelated wire is fine
    assert gadget_share(qc) == pytest.approx(1.0)
    qc = QuantumCircuit(3)
    qc.cx(0, 1); qc.h(0); qc.rz(0.3, 1); qc.cx(0, 1)        # H on the control BEFORE the rz: not a gadget
    assert gadget_share(qc) == 0.0
    qc = QuantumCircuit(3)
    qc.cx(0, 1); qc.cx(0, 2); qc.rz(0.3, 1); qc.cx(0, 1)    # CX on the control before the rz: not a gadget
    assert gadget_share(qc) == 0.0
    qc = QuantumCircuit(2)
    qc.cx(0, 1); qc.rz(0.3, 1); qc.h(1); qc.cx(0, 1)  # something in between
    assert gadget_share(qc) == 0.0
    assert gadget_share(QuantumCircuit(2)) == 0.0


def test_features_on_a_known_circuit():
    qc = QuantumCircuit(3)
    qc.h(0); qc.cx(0, 1); qc.cx(1, 2); qc.cx(0, 1)
    qc.rz(math.pi / 4, 0); qc.rz(math.pi / 4, 1); qc.rz(0.123, 2)
    f = circuit_features(qc)
    assert list(f) == FEATURES
    assert f["n_qubits"] == 3 and f["total_gates"] == 7 and f["two_qubit_gates"] == 3
    assert f["t_count"] == 2 and f["non_clifford_rz"] == 1
    assert f["n_pairs"] == 2 and f["pair_density"] == pytest.approx(2 / 3)
    assert f["cx_per_pair"] == pytest.approx(1.5)
    assert f["distinct_rz_angles"] == 2 and f["rz_repeat_share"] == pytest.approx(1 / 3)
    assert f["two_qubit_share"] == pytest.approx(3 / 7) and f["t_share"] == pytest.approx(2 / 7)


def toy():
    """Six circuits, two families, three candidates. 'a' wins the small
    circuits (gates <= 50) by 0.1, 'b' wins the large ones by 0.1, 'c' is
    always 0.2 behind. Values are fidelities."""
    X = pd.DataFrame({"family": ["f1", "f1", "f1", "f2", "f2", "f2"],
                      "total_gates": [10, 30, 100, 20, 200, 300]},
                     index=[f"c{i}" for i in range(6)])
    small = X.total_gates <= 50
    V = pd.DataFrame({"a": np.where(small, 0.9, 0.8), "b": np.where(small, 0.8, 0.9),
                      "c": 0.7}, index=X.index)
    return X, V


def test_regret_abs_and_relative():
    X, V = toy()
    t = rec.Target("f", "x", True, False, 0.005)
    R = rec.regret_table(V, t)
    assert (R.min(axis=1) == 0).all() and (R >= 0).all().all()
    assert R.loc["c0", "b"] == pytest.approx(0.1) and R.loc["c0", "c"] == pytest.approx(0.2)
    counts = pd.DataFrame({"a": [10, 0], "b": [12, 3]}, index=["x", "y"])
    t2 = rec.Target("g", "x", False, True, 0.02)
    R2 = rec.regret_table(counts, t2)
    assert R2.loc["x", "b"] == pytest.approx(0.2)        # 2 extra on a best of 10
    assert R2.loc["y", "b"] == pytest.approx(3.0)        # best is 0: divide by max(best, 1)
    assert rec.winners(R, 0.005)["c0"] == ["a"]
    assert rec.winners(R, 0.15)["c0"] == ["a", "b"]


def test_size_rule_finds_the_planted_threshold():
    X, V = toy()
    R = rec.regret_table(V, rec.TARGETS["est_fidelity"])
    m = rec.SizeRule().fit(X, R)
    assert m.small == "a" and m.large == "b" and 30 < m.threshold < 100
    assert m.predict(pd.DataFrame({"total_gates": [5, 500]})) == ["a", "b"]
    assert rec.HandRule(threshold=50, small="a", large="b").predict(X) == ["a", "a", "b", "a", "b", "b"]


def test_evaluate_is_leave_one_family_out():
    X, V = toy()
    R = rec.regret_table(V, rec.TARGETS["est_fidelity"])
    seen = []

    class Spy(rec.Constant):
        def __init__(self):
            super().__init__("a")

        def fit(self, Xtr, Rtr):
            seen.append((set(X.loc[Xtr.index].family), set(Xtr.index)))
            return self

    res = rec.evaluate(Spy, X, R, X.family, tol=0.005)
    assert len(res) == 6 and set(res.family) == {"f1", "f2"}
    assert len(seen) == 2
    for fams, names in seen:
        assert len(fams) == 1                              # trained on exactly one family
        held_out = set(res[~res.family.isin(fams)].index)
        assert held_out.isdisjoint(names)                  # never saw the held-out circuits
    assert res.regret.sum() == pytest.approx(0.3)          # 'a' loses 0.1 on each of the 3 large circuits
    assert res.hit.sum() == 3


def test_family_table_eval_uses_only_the_other_circuits_of_the_family():
    X, V = toy()
    R = rec.regret_table(V, rec.TARGETS["est_fidelity"])
    res = rec.family_table_eval(R, X.family, tol=0.005)
    # f1 = {c0 small, c1 small, c2 large}: c2 is predicted from two small circuits -> 'a', regret 0.1
    assert res.loc["c2", "chosen"] == "a" and res.loc["c2", "regret"] == pytest.approx(0.1)
    # f2 = {c3 small, c4 large, c5 large}: c3 predicted from two large -> 'b'
    assert res.loc["c3", "chosen"] == "b"
    fw = rec.family_winners(R, X.family, tol=0.005)
    assert fw.loc["f2", "winner"] == "b" and fw.loc["f2", "n"] == 3


def test_family_winners_reports_an_all_way_tie_as_a_tie():
    # QAOA has no T gates: every candidate has zero T regret, so nobody "wins"
    X, V = toy()
    R = rec.regret_table(V, rec.TARGETS["est_fidelity"])
    R.loc[X.family == "f1", :] = 0.0
    fw = rec.family_winners(R, X.family, tol=0.005)
    assert fw.loc["f1", "winner"] == "tie" and fw.loc["f1", "n tied"] == R.shape[1]
    assert fw.loc["f2", "winner"] != "tie" and fw.loc["f2", "n tied"] < R.shape[1]


def test_value_table_noisy_averages_informative_inputs_only():
    noisy = pd.DataFrame({
        "name": ["x"] * 4 + ["y"] * 2, "pipeline": ["p0_baseline", "p0_baseline", "p4_mixed", "p4_mixed",
                                                     "p0_baseline", "p4_mixed"],
        "status": ["ok"] * 6, "input_state": ["zero", "plus", "zero", "plus", "zero", "zero"],
        "uniform_fidelity": [0.1, 0.9, 0.1, 0.9, 0.1, 0.1],
        "noisy_fidelity": [0.8, 0.99, 0.6, 0.99, 0.5, 0.7]}).assign(family="f")
    t = rec.TARGETS["noisy_fidelity"]
    V = rec.value_table(pd.DataFrame(), t, noisy, candidates=["p0_baseline", "p4_mixed"])
    assert V.loc["x", "p0_baseline"] == pytest.approx(0.8)   # the plus row sits above the floor and is dropped
    assert V.loc["y", "p4_mixed"] == pytest.approx(0.7)
    with pytest.raises(ValueError):
        rec.value_table(pd.DataFrame(), t, None)


def test_value_table_scores_trotter_on_the_neel_input_not_on_zero():
    """|0> is an eigenstate of the Trotter circuits: its rows pass the floor
    test but are not analysed. A Trotter circuit that has no Neel rows drops
    out with a reason; it is not scored on |0> by default."""
    t = rec.TARGETS["noisy_fidelity"]
    cands = ["p0_baseline", "p3_pauli"]
    rows = [("t1", p, s, 0.01 if s == "zero" else 0.2, f, "density_matrix_exact")
            for p, s, f in (("p0_baseline", "zero", 0.5), ("p3_pauli", "zero", 0.7),
                            ("p0_baseline", "neel", 0.6), ("p3_pauli", "neel", 0.4))]
    rows += [("t2", "p0_baseline", "zero", 0.01, 0.5, "density_matrix_exact"),
             ("t2", "p3_pauli", "zero", 0.01, 0.7, "density_matrix_exact")]
    noisy = _noisy_rows(rows).assign(family="trotter")
    dropped = {}
    V = rec.value_table(pd.DataFrame(), t, noisy, candidates=cands, dropped=dropped)
    assert list(V.index) == ["t1"] and "t2" in dropped
    assert V.loc["t1", "p0_baseline"] == pytest.approx(0.6) and V.loc["t1", "p3_pauli"] == pytest.approx(0.4)
    # the same rows in another family are scored on both inputs: the rule is per family
    V = rec.value_table(pd.DataFrame(), t, noisy.assign(family="qaoa"), candidates=cands)
    assert V.loc["t1", "p3_pauli"] == pytest.approx(0.55) and V.loc["t2", "p3_pauli"] == pytest.approx(0.7)


def _noisy_rows(spec):
    """spec: list of (name, pipeline, input, floor, fidelity, method)."""
    return pd.DataFrame(spec, columns=["name", "pipeline", "input_state", "uniform_fidelity", "noisy_fidelity",
                                       "method"]).assign(status="ok", family="f")


def test_value_table_noisy_needs_the_same_inputs_and_method_for_every_candidate():
    t = rec.TARGETS["noisy_fidelity"]
    cands = ["p0_baseline", "p4_mixed"]
    # x: p4 lost its plus row (partial run) -> scored on zero only, for BOTH pipelines
    # y: baseline exact, p4 sampled on the same input -> dropped, with a reason
    # z: clean
    noisy = _noisy_rows([
        ("x", "p0_baseline", "zero", 0.1, 0.8, "density_matrix_exact"),
        ("x", "p0_baseline", "plus", 0.1, 0.2, "density_matrix_exact"),
        ("x", "p4_mixed", "zero", 0.1, 0.6, "density_matrix_exact"),
        ("y", "p0_baseline", "zero", 0.1, 0.9, "density_matrix_exact"),
        ("y", "p4_mixed", "zero", 0.1, 0.7, "statevector_4096_shots"),
        ("z", "p0_baseline", "zero", 0.1, 0.5, "statevector_4096_shots"),
        ("z", "p4_mixed", "zero", 0.1, 0.7, "statevector_4096_shots"),
    ])
    dropped = {}
    V = rec.value_table(pd.DataFrame(), t, noisy, candidates=cands, dropped=dropped)
    assert list(V.index) == ["x", "z"]
    assert V.loc["x", "p0_baseline"] == pytest.approx(0.8)     # not (0.8 + 0.2) / 2
    assert "y" in dropped and "mixed" in dropped["y"]
    # w: the only input informative for both is none -> dropped with the other reason
    noisy2 = _noisy_rows([("w", "p0_baseline", "zero", 0.1, 0.8, "density_matrix_exact"),
                          ("w", "p4_mixed", "plus", 0.1, 0.6, "density_matrix_exact")])
    dropped = {}
    assert rec.value_table(pd.DataFrame(), t, noisy2, candidates=cands, dropped=dropped).empty
    assert "w" in dropped


def test_value_table_uses_the_current_benchmark_hash_not_the_first_baseline_row():
    """After a one-input rerun of a revised circuit the noisy file holds old
    and new rows for the same circuit, and the FIRST baseline row may be the
    old one. With the current hashes as the reference the new rows win."""
    t = rec.TARGETS["noisy_fidelity"]
    noisy = _noisy_rows([
        ("g", "p0_baseline", "plus", 0.1, 0.9, "density_matrix_exact"),   # old revision, listed first
        ("g", "p4_mixed", "plus", 0.1, 0.5, "density_matrix_exact"),
        ("g", "p0_baseline", "zero", 0.1, 0.8, "density_matrix_exact"),   # new revision
        ("g", "p4_mixed", "zero", 0.1, 0.2, "density_matrix_exact"),
    ]).assign(circuit_hash=["old", "old", "new", "new"])
    dropped = {}
    V = rec.value_table(pd.DataFrame(), t, noisy, candidates=["p0_baseline", "p4_mixed"],
                        hashes={"g": "new"}, dropped=dropped)
    assert V.loc["g", "p4_mixed"] == pytest.approx(0.2) and "older" in dropped["g"]
    # without the reference the first baseline row (old) would have been trusted
    V0 = rec.value_table(pd.DataFrame(), t, noisy, candidates=["p0_baseline", "p4_mixed"])
    assert V0.loc["g", "p4_mixed"] == pytest.approx(0.5)
