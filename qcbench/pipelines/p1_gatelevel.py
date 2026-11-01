"""P1: gate-level optimisation with PennyLane transforms.

p1_gatelevel          commute_controlled -> cancel_inverses -> merge_rotations,
                      repeated up to 3 passes. Keeps h/rz structure so T-count
                      stays meaningful; merge_rotations reduces T-count
                      legitimately (rz(pi/4) rz(pi/4) -> rz(pi/2) is Clifford).
                      This is the primary gate-level pipeline.

p1_gatelevel_fused    same plus single_qubit_fusion. Kept as a variant because
                      the plan listed it, but it is worse than baseline on
                      every family (first grid, 1 Nov): fusion turns every run
                      of 1q gates, even a single h, into one generic Rot that
                      costs 5 gates in {h, rz, cx} and 5 in the native basis,
                      and erases the Clifford/T structure. It only pays off for
                      runs longer than 5 gates, which our circuits rarely have.
"""

from __future__ import annotations

import pennylane as qml
from pennylane.transforms import (cancel_inverses, commute_controlled,
                                  merge_rotations, single_qubit_fusion)
from qiskit import QuantumCircuit

from qcbench.interop import qiskit_to_tape, tape_to_qiskit
from qcbench.pipelines.base import Pipeline


class GateLevel(Pipeline):
    name = "p1_gatelevel"
    transforms = (commute_controlled, cancel_inverses, merge_rotations)
    num_passes = 3

    def optimise(self, circuit: QuantumCircuit) -> QuantumCircuit:
        tape = qiskit_to_tape(circuit)  # fresh tape: merge_rotations empties its input
        (tapes, _) = qml.compile(tape, pipeline=list(self.transforms),
                                 num_passes=self.num_passes)
        return tape_to_qiskit(tapes[0], circuit.num_qubits)


class GateLevelFused(GateLevel):
    name = "p1_gatelevel_fused"
    transforms = (commute_controlled, cancel_inverses, merge_rotations, single_qubit_fusion)
