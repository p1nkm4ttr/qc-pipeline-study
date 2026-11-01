"""Structure-preserving clean-up of basis-translation artefacts.

Translating a circuit into {h, rz, cx} (or the backend's native basis) with
Qiskit's level-0 BasisTranslator expands every gate independently and never
looks at its neighbours. A fused rotation rz-ry-rz becomes ~11 gates of
which 6 are adjacent rz pairs; an h followed by t becomes rz sx rz rz in the
native basis. Left alone, such artefacts inflate the gate count of any
pipeline whose output uses rotations (3x on fused P1) and would make the
pre/post-mapping comparison depend on the toolkit's export format rather
than on the optimisation.

`clean()` removes only what translation itself creates, on every pipeline
output including the P0 baseline, so the measure is still "the circuit, in
the common basis" rather than an optimised version of it:

  * adjacent rz gates on the same wire are merged into one,
  * rz with angle 0 (mod 2pi) is dropped,
  * adjacent h-h pairs on the same wire are cancelled.

No gate is ever moved past another gate and no two-qubit gate is touched.
Merging rz(pi/4) rz(pi/4) into rz(pi/2) is physically exact: two adjacent
T gates ARE one S gate, so T-count after clean-up is the honest number.
"""

from __future__ import annotations

import math

from qiskit import QuantumCircuit
from qiskit.circuit import CircuitInstruction
from qiskit.circuit.library import RZGate

_ZERO_TOL = 1e-12


def _wrap(angle: float) -> float:
    """Map an angle into (-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _push(buf: list[CircuitInstruction], inst: CircuitInstruction) -> None:
    name = inst.operation.name
    if buf:
        last = buf[-1]
        if name == "rz" and last.operation.name == "rz":
            buf.pop()
            a = _wrap(float(last.operation.params[0]) + float(inst.operation.params[0]))
            if abs(a) > _ZERO_TOL:
                _push(buf, CircuitInstruction(RZGate(a), inst.qubits, inst.clbits))
            return
        if name == "h" and last.operation.name == "h":
            buf.pop()
            return
    if name == "rz" and abs(_wrap(float(inst.operation.params[0]))) <= _ZERO_TOL:
        return
    buf.append(inst)


def clean(qc: QuantumCircuit) -> QuantumCircuit:
    out = qc.copy_empty_like()
    if getattr(qc, "layout", None) is not None and getattr(out, "layout", None) is None:
        out._layout = qc._layout  # keep the transpiler layout for the correctness check
    pending: dict[int, list[CircuitInstruction]] = {}

    def flush(q: int) -> None:
        for inst in pending.pop(q, []):
            out.append(inst)

    for inst in qc.data:
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if len(qs) == 1 and inst.operation.name in ("rz", "h") and not inst.clbits:
            _push(pending.setdefault(qs[0], []), inst)
        else:
            for q in qs:
                flush(q)
            out.append(inst)
    for q in list(pending):
        flush(q)
    return out
