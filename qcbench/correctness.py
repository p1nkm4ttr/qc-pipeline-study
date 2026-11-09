"""Correctness check (plan section 4.5): is the optimised circuit equivalent
to the original, up to global phase?

Two cases:

* Same width, no layout (output of an optimisation pipeline): compare the
  full unitaries for <= FULL_MATRIX_MAX_QUBITS qubits, else random
  statevectors.

* Transpiled onto a backend (wider circuit with a .layout): the logical
  qubits start on the initial-layout physical wires and, after routing, end
  on the final-layout wires. The mapped circuit is first cut down to the
  physical wires it actually touches (a 12-qubit circuit routed on a 27- or
  127-qubit chip uses maybe 15 of them), then statevectors are simulated on
  that width and both permutations applied by hand. Building the full
  operator of a 16-qubit circuit would need a 65536 x 65536 matrix, so that
  route is never used here.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

FULL_MATRIX_MAX_QUBITS = 10
DEFAULT_RANDOM_STATES = 4
# Qiskit's default atol is 1e-8. Fused rotations on a 1300+ gate circuit
# (grover_6 through P1) accumulate ~1.1e-8 of float error and failed on that
# alone. A real wrong gate deviates by O(1), so 1e-6 loses nothing.
ATOL = 1e-6


def _strip_measurements(circuit: QuantumCircuit) -> QuantumCircuit:
    return circuit.remove_final_measurements(inplace=False)


def _random_state(n: int, rng: np.random.Generator) -> np.ndarray:
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return psi / np.linalg.norm(psi)


def _embed(psi: np.ndarray, positions: list[int], m: int) -> np.ndarray:
    """Place an n-qubit state on physical wires `positions` of an m-qubit
    register; all other wires are |0>. Qiskit little-endian: qubit k is bit k."""
    n = len(positions)
    j = np.arange(2**n)
    idx = np.zeros_like(j)
    for k, p in enumerate(positions):
        idx |= ((j >> k) & 1) << p
    out = np.zeros(2**m, dtype=complex)
    out[idx] = psi
    return out


def _layouts(candidate: QuantumCircuit, n: int) -> tuple[list[int], list[int]]:
    """(initial, final) physical wire for each of the n original virtual qubits."""
    layout = getattr(candidate, "layout", None)
    if layout is None:
        ident = list(range(n))
        return ident, ident
    initial = layout.initial_index_layout(filter_ancillas=True)
    final = layout.final_index_layout(filter_ancillas=True)
    return list(initial[:n]), list(final[:n])


def _reduce_to_active(candidate: QuantumCircuit, initial: list[int], final: list[int]):
    """Drop physical wires no instruction touches and that hold no logical
    qubit. Returns (reduced circuit, initial, final) with wires renumbered."""
    active = {candidate.find_bit(q).index for ins in candidate.data for q in ins.qubits}
    active |= set(initial) | set(final)
    order = sorted(active)
    new = {p: i for i, p in enumerate(order)}
    qc = QuantumCircuit(len(order))
    for ins in candidate.data:
        qc.append(ins.operation, [new[candidate.find_bit(q).index] for q in ins.qubits])
    return qc, [new[p] for p in initial], [new[p] for p in final]


def equivalent(original: QuantumCircuit, candidate: QuantumCircuit,
               n_random_states: int = DEFAULT_RANDOM_STATES, seed: int = 0) -> bool:
    """True if `candidate` implements the same unitary as `original`
    (up to global phase), including when `candidate` was transpiled onto a
    wider backend with routing."""
    original = _strip_measurements(original)
    candidate = _strip_measurements(candidate)
    n, m = original.num_qubits, candidate.num_qubits

    if m == n and getattr(candidate, "layout", None) is None and n <= FULL_MATRIX_MAX_QUBITS:
        return Operator(original).equiv(Operator(candidate), atol=ATOL)

    initial, final = _layouts(candidate, n)
    if m > n:
        candidate, initial, final = _reduce_to_active(candidate, initial, final)
        m = candidate.num_qubits
    rng = np.random.default_rng(seed)
    for _ in range(n_random_states):
        psi = _random_state(n, rng)
        expected = Statevector(psi).evolve(original).data
        got = Statevector(_embed(psi, initial, m)).evolve(candidate)
        if not got.equiv(Statevector(_embed(expected, final, m)), atol=ATOL):
            return False
    return True
