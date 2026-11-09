"""P2: ZX-calculus optimisation with PyZX.

p2_zx            full_reduce -> extract_circuit -> basic_optimization.
                 The standard PyZX recipe. full_reduce rewrites the diagram
                 to a graph-like form (Clifford simplification, phase gadget
                 fusion), which is where the T-count reduction happens, and
                 extraction synthesises a circuit back from the diagram.
                 Extraction does not preserve structure and tends to produce
                 more CX than it started with, so a gate-level clean-up
                 (basic_optimization) follows, as PyZX itself recommends.

p2_zx_teleport   teleport_reduce -> Circuit.from_graph -> basic_optimization.
                 Runs the same simplification but only to find out which
                 phases merge, then applies those merges to the ORIGINAL
                 circuit, so structure and CX count are unchanged. Trades
                 some T-count reduction for no extraction blow-up.

p2_zx_raw        full_reduce -> extract_circuit, nothing after. Variant kept
                 to isolate the cost of extraction itself.

p2_zx_teleport_raw  teleport_reduce -> Circuit.from_graph, no clean-up. Pure
                 phase folding: the circuit structure is byte-for-byte the
                 input's, only rz angles change or vanish, so mapping cost is
                 identical to baseline. Added after the first grid showed the
                 clean-up pass reorders QFT into something that routes badly.

Traps
  * PyZX stores phases as Fractions of pi via limit_denominator. Generic
    angles (QAOA, Trotter) round by ~1e-12 rad; fine for our 1e-6 tolerance.
  * extract_circuit consumes the graph it is given; never reuse it.
  * teleport_reduce RETURNS a new graph, it does not modify its input.
  * basic_optimization(do_swaps=True) rewrites CX triples as SWAP, which
    the common-basis translation turns straight back into 3 CX. We keep
    do_swaps=False so gate counts stay honest and layouts stay simple.
  * PyZX emits `swap` and other non-qelib1 gates; from_qasm handles them.
"""

from __future__ import annotations

import pyzx as zx
from qiskit import QuantumCircuit

from qcbench.pipelines.base import Pipeline, from_qasm, to_qasm


def _to_zx(circuit: QuantumCircuit) -> zx.Circuit:
    return zx.Circuit.from_qasm(to_qasm(circuit))


def _from_zx(c: zx.Circuit) -> QuantumCircuit:
    return from_qasm(c.to_basic_gates().to_qasm())


class ZX(Pipeline):
    name = "p2_zx"
    post_optimise = True

    def optimise(self, circuit: QuantumCircuit) -> QuantumCircuit:
        g = _to_zx(circuit).to_graph()
        zx.full_reduce(g)
        c = zx.extract_circuit(g).to_basic_gates()
        if self.post_optimise:
            c = zx.optimize.basic_optimization(c, do_swaps=False)
        return _from_zx(c)


class ZXRaw(ZX):
    name = "p2_zx_raw"
    post_optimise = False


class ZXTeleport(Pipeline):
    name = "p2_zx_teleport"
    post_optimise = True

    def optimise(self, circuit: QuantumCircuit) -> QuantumCircuit:
        g = zx.teleport_reduce(_to_zx(circuit).to_graph())
        c = zx.Circuit.from_graph(g).to_basic_gates()
        if self.post_optimise:
            c = zx.optimize.basic_optimization(c, do_swaps=False)
        return _from_zx(c)


class ZXTeleportRaw(ZXTeleport):
    name = "p2_zx_teleport_raw"
    post_optimise = False
