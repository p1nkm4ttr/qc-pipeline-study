"""Pipeline interface.

Every pipeline takes a Qiskit QuantumCircuit in the common gate set and returns
an optimised QuantumCircuit. OpenQASM 2 is the interchange format between
tools, so conversion helpers live here and pipelines stay small.

Usage:
    from qcbench.pipelines import get_pipeline
    out, seconds = get_pipeline("p1_gatelevel").run(circuit)
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

from qiskit import QuantumCircuit, qasm2


class Pipeline(ABC):
    name: str = "abstract"

    @abstractmethod
    def optimise(self, circuit: QuantumCircuit) -> QuantumCircuit:
        """Return an optimised circuit. Must not change the unitary."""

    def run(self, circuit: QuantumCircuit) -> tuple[QuantumCircuit, float]:
        """Optimise and time it. Returns (optimised_circuit, seconds)."""
        t0 = time.perf_counter()
        out = self.optimise(circuit)
        return out, time.perf_counter() - t0


# --- interchange helpers -------------------------------------------------

def to_qasm(circuit: QuantumCircuit) -> str:
    return qasm2.dumps(circuit)


def from_qasm(text: str) -> QuantumCircuit:
    # LEGACY_CUSTOM_INSTRUCTIONS adds swap, rzz, etc. that PyZX and tket emit
    # but the strict OpenQASM 2 qelib1.inc does not define.
    return qasm2.loads(text, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
