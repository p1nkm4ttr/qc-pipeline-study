"""Reference: tket FullPeepholeOptimise, basis-only (no architecture).

FullPeepholeOptimise = Clifford simplification + 2q-block (KAK) resynthesis
+ 1q squashing, with target 2q gate CX. Output is rebased to {h, rz, cx}
by the driver's normalise step, which is translation only.

Trap: tk_to_qiskit drops the implicit wire permutation that tket's
optimiser introduces; interop.tket_to_qiskit sets replace_implicit_swaps.
"""

from __future__ import annotations

from qiskit import QuantumCircuit

from qcbench.interop import qiskit_to_tket, tket_to_qiskit
from qcbench.pipelines.base import Pipeline


class Tket(Pipeline):
    name = "ref_tket"

    def optimise(self, circuit: QuantumCircuit) -> QuantumCircuit:
        from pytket.passes import FullPeepholeOptimise
        tkc = qiskit_to_tket(circuit)
        FullPeepholeOptimise().apply(tkc)
        return tket_to_qiskit(tkc)
