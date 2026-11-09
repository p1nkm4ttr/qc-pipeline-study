"""Reference: Qiskit preset optimisation level 3, basis-only (no coupling map).

Used as an industry baseline, not as one of our representations. Level 3
runs commutation analysis, CX cancellation, 2q-block collapse and
resynthesis (Cartan/KAK) plus 1q resynthesis, so it can change the gate
structure far more than P1 or P2. T-count after level 3 is read from the
rz angles of the resynthesised circuit and may be meaningless for generic
angles; non_clifford_rz is the measure to look at there.
"""

from __future__ import annotations

from qiskit import QuantumCircuit, transpile

from qcbench.config import COMMON_BASIS, SEED
from qcbench.pipelines.base import Pipeline


class QiskitL3(Pipeline):
    name = "ref_qiskit"
    level = 3

    def optimise(self, circuit: QuantumCircuit) -> QuantumCircuit:
        return transpile(circuit, basis_gates=COMMON_BASIS,
                         optimization_level=self.level, seed_transpiler=SEED)
