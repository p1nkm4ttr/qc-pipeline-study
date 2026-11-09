"""P3: Pauli-rotation (phase-gadget) optimisation with tket.

p3_pauli         GreedyPauliSimp. Converts the circuit to Pauli exponentials,
                 folds phases that commute onto the same gadget (same T-count
                 reduction mechanism as ZX phase teleportation) and
                 resynthesises greedily, choosing at each step the Clifford
                 that cheapens the remaining gadgets. In our probe (7 Nov) it
                 was the only Pauli strategy whose 2q count never went above
                 baseline, and it cut Trotter 2q 60 -> 43 on trotter_6.

p3_pauli_sets    PauliSimp(strat=Sets, cx_config=Snake), the textbook
                 "diagonalise commuting sets" synthesis. Same T-count as the
                 greedy pass but it resynthesises every gadget from scratch,
                 so Clifford+T and Grover circuits come back with 3-4x the
                 CX count. Kept as the variant that shows the synthesis
                 strategy, not the representation, decides the 2q cost.

Both leave a lot of single-qubit gates behind (TK1 chains); the driver's
basis translation keeps them as h/rz runs, which raises total_gates.
Register flattening and implicit-swap handling live in interop.
"""

from __future__ import annotations

from qiskit import QuantumCircuit

from qcbench.interop import qiskit_to_tket, tket_to_qiskit
from qcbench.pipelines.base import Pipeline


class Pauli(Pipeline):
    name = "p3_pauli"

    def passes(self):
        from pytket.passes import GreedyPauliSimp
        return [GreedyPauliSimp()]

    def optimise(self, circuit: QuantumCircuit) -> QuantumCircuit:
        tkc = qiskit_to_tket(circuit)
        for p in self.passes():
            p.apply(tkc)
        return tket_to_qiskit(tkc)


class PauliSets(Pauli):
    name = "p3_pauli_sets"

    def passes(self):
        from pytket.passes import PauliSimp
        return [PauliSimp()]
