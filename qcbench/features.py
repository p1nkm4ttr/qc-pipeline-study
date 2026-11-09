"""Circuit features for the recommender (RQ5), computed on the common-basis
circuit BEFORE any pipeline runs, so a recommendation needs nothing but the
input circuit. Family is deliberately not a feature: the recommender is
tested leave-one-family-out, so it must work from the circuit's shape.

Features (plan Phase 4):
    n_qubits, total_gates, two_qubit_gates, depth, t_count, non_clifford_rz
    two_qubit_share      two-qubit gates / total gates
    t_share              T gates / total gates
    generic_share        generic (non-Clifford, non-T) rz / total gates
    n_pairs              distinct interacting qubit pairs
    pair_density         n_pairs / (n choose 2): 1.0 = all-to-all
    cx_per_pair          two-qubit gates / n_pairs (how often a pair re-interacts)
    distinct_rz_angles   number of distinct rz angles (mod 2 pi, 1e-9)
    rz_repeat_share      1 - distinct_rz_angles / n_rz: how repetitive the rotations are
    gadget_share         share of rz gates sandwiched between two cx on the same
                         pair with the rz on the target: the cx-rz-cx phase-gadget
                         pattern of Trotter and QAOA circuits
    depth_per_gate       depth / total gates (1.0 = a single line of gates)
"""

from __future__ import annotations

import math
from itertools import combinations

from qiskit import QuantumCircuit

from qcbench.measures import static_measures

FEATURES = ["n_qubits", "total_gates", "two_qubit_gates", "depth", "t_count", "non_clifford_rz",
            "two_qubit_share", "t_share", "generic_share", "n_pairs", "pair_density", "cx_per_pair",
            "distinct_rz_angles", "rz_repeat_share", "gadget_share", "depth_per_gate"]


def _angle_key(theta: float) -> int:
    return round((theta % (2 * math.pi)) / 1e-9)


def gadget_share(qc: QuantumCircuit) -> float:
    """Fraction of rz gates that sit between two cx on the same (control,
    target) pair, acting on the target, with nothing else on either wire in
    between. Detected by walking the gates in order and tracking the last
    gate on each wire."""
    last = {}  # wire -> (position in qc.data, instruction)
    hits = n_rz = 0
    data = qc.data
    for i, inst in enumerate(data):
        name = inst.operation.name
        wires = tuple(qc.find_bit(q).index for q in inst.qubits)
        if name == "rz":
            n_rz += 1
            w = wires[0]
            prev = last.get(w)
            if prev is not None and prev[1].operation.name == "cx":
                pw = tuple(qc.find_bit(q).index for q in prev[1].qubits)
                # the cx must also be the last gate on the CONTROL wire: a gate on the control
                # between the cx and this rz breaks the gadget as well
                ctrl_last = last.get(pw[0])
                if pw[1] == w and ctrl_last is not None and ctrl_last[0] == prev[0]:
                    # look ahead: the next gate on EITHER wire of the pair must be the same cx
                    # (a gate on the control in between breaks the gadget just as one on the target would)
                    for j in range(i + 1, len(data)):
                        nxt = data[j]
                        nw = tuple(qc.find_bit(q).index for q in nxt.qubits)
                        if pw[0] in nw or pw[1] in nw:
                            if nxt.operation.name == "cx" and nw == pw:
                                hits += 1
                            break
        for w in wires:
            last[w] = (i, inst)
    return hits / n_rz if n_rz else 0.0


def circuit_features(qc: QuantumCircuit) -> dict[str, float]:
    sm = static_measures(qc)
    n = qc.num_qubits
    pairs = set()
    angles = set()
    n_rz = 0
    for inst in qc.data:
        name = inst.operation.name
        if name == "cx":
            a, b = (qc.find_bit(q).index for q in inst.qubits)
            pairs.add((min(a, b), max(a, b)))
        elif name == "rz":
            n_rz += 1
            angles.add(_angle_key(float(inst.operation.params[0])))
    total = sm["total_gates"] or 1
    n_pairs = len(pairs)
    possible = n * (n - 1) // 2 or 1
    f = {"n_qubits": n, **sm,
         "two_qubit_share": sm["two_qubit_gates"] / total,
         "t_share": sm["t_count"] / total,
         "generic_share": sm["non_clifford_rz"] / total,
         "n_pairs": n_pairs,
         "pair_density": n_pairs / possible,
         "cx_per_pair": sm["two_qubit_gates"] / n_pairs if n_pairs else 0.0,
         "distinct_rz_angles": len(angles),
         "rz_repeat_share": 1 - len(angles) / n_rz if n_rz else 0.0,
         "gadget_share": gadget_share(qc),
         "depth_per_gate": sm["depth"] / total}
    return {k: f[k] for k in FEATURES}


def feature_table(specs_and_circuits):
    """[(CircuitSpec, QuantumCircuit)] -> pandas DataFrame indexed by name."""
    import pandas as pd
    rows = []
    for spec, qc in specs_and_circuits:
        rows.append({"name": spec.name, "family": spec.family, **circuit_features(qc)})
    return pd.DataFrame(rows).set_index("name")
