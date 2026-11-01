"""P0: baseline. Only rewrites into the common gate set; no optimisation."""

from qiskit import QuantumCircuit, transpile

from qcbench.config import COMMON_BASIS, SEED
from qcbench.pipelines.base import Pipeline


class Baseline(Pipeline):
    name = "p0_baseline"

    def optimise(self, circuit: QuantumCircuit) -> QuantumCircuit:
        return transpile(circuit, basis_gates=COMMON_BASIS,
                         optimization_level=0, seed_transpiler=SEED)
