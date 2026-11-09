"""P4: mixed-representation pipelines.

p4_mixed         ZX phase teleportation (T-count, structure untouched) then
                 tket FullPeepholeOptimise (Clifford simplification + KAK
                 2q-block resynthesis + 1q squash). ZX supplies what gate-
                 level and KAK cannot (phase folding across the circuit);
                 tket supplies what ZX cannot (resynthesising each 2q block
                 with the minimum CX). Probe 7 Nov: trotter_6 2q 60 -> 30,
                 grover_4 52 -> 46, T-counts equal to ZX alone.

p4_mixed_chain   ZX teleport -> GreedyPauliSimp -> P1 gate-level. All three
                 representations in sequence, the literal "chain" from the
                 proposal. Best on the adders (cdkm_adder_4 2q 17 -> 11) and
                 identical to GreedyPauliSimp alone elsewhere: the Pauli pass
                 already folds every phase ZX would, and gate-level has
                 nothing left to merge afterwards.

Trap: hand-offs go through the common basis (to_common_basis, translation
only) so each tool parses a plain h/rz/cx circuit; tket's TK1 output in
particular must not reach PyZX's QASM parser.
"""

from __future__ import annotations

from qiskit import QuantumCircuit

from qcbench.benchmarks import to_common_basis
from qcbench.interop import qiskit_to_tket, tket_to_qiskit
from qcbench.pipelines.base import Pipeline
from qcbench.pipelines.p1_gatelevel import GateLevel
from qcbench.pipelines.p2_zx import ZXTeleportRaw
from qcbench.pipelines.p3_pauli import Pauli


class Mixed(Pipeline):
    name = "p4_mixed"

    def optimise(self, circuit: QuantumCircuit) -> QuantumCircuit:
        from pytket.passes import FullPeepholeOptimise
        c = to_common_basis(ZXTeleportRaw().optimise(circuit))
        tkc = qiskit_to_tket(c)
        FullPeepholeOptimise().apply(tkc)
        return tket_to_qiskit(tkc)


class MixedChain(Pipeline):
    name = "p4_mixed_chain"

    def optimise(self, circuit: QuantumCircuit) -> QuantumCircuit:
        c = to_common_basis(ZXTeleportRaw().optimise(circuit))
        c = to_common_basis(Pauli().optimise(c))
        return GateLevel().optimise(c)
