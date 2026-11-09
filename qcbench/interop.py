"""Conversions between Qiskit and the other toolkits. Every trap we have hit
lives here so pipelines stay small and cannot forget them.

PennyLane
  * qml.to_openqasm orders qubits by FIRST APPEARANCE unless `wires` is
    given. Always pass wires=list(range(n)) or the output is a permutation
    of the input and fails the correctness check.
  * Fused tapes contain GlobalPhase, exported as `gphase`, which Qiskit's
    QASM 2 parser rejects. Strip it; global phase is irrelevant.
  * merge_rotations (as called by qml.compile) EMPTIES the tape it is given.
    Never reuse a tape; build a fresh one per pipeline call.

tket
  * tk_to_qiskit drops the implicit wire permutation unless
    replace_implicit_swaps=True.
  * Circuits with several quantum registers (MQT's adders: a, b, cin, cout;
    Grover: q, flag) come back from tket with the registers in a different
    order, so even a no-op round-trip fails the correctness check. Flatten
    to one register before converting.
"""

from __future__ import annotations

from qiskit import QuantumCircuit

from qcbench.pipelines.base import from_qasm


# --- PennyLane ---------------------------------------------------------------

def qiskit_to_tape(qc: QuantumCircuit):
    import pennylane as qml
    fn = qml.from_qiskit(qc)
    return qml.tape.make_qscript(fn)(wires=range(qc.num_qubits))


def tape_to_qiskit(tape, n_qubits: int) -> QuantumCircuit:
    import pennylane as qml
    ops = [o for o in tape.operations if o.name != "GlobalPhase"]
    clean = qml.tape.QuantumScript(ops, tape.measurements)
    qasm = qml.to_openqasm(clean, wires=list(range(n_qubits)), measure_all=False)
    return from_qasm(qasm)


# --- tket --------------------------------------------------------------------

def flatten_registers(qc: QuantumCircuit) -> QuantumCircuit:
    """Same circuit on a single register, qubit i = qc.qubits[i]."""
    if len(qc.qregs) <= 1 and not qc.cregs:
        return qc
    flat = QuantumCircuit(qc.num_qubits)
    flat.compose(qc, qubits=list(range(qc.num_qubits)), inplace=True)
    return flat


def qiskit_to_tket(qc: QuantumCircuit):
    from pytket.extensions.qiskit import qiskit_to_tk
    return qiskit_to_tk(flatten_registers(qc))


def tket_to_qiskit(tkc) -> QuantumCircuit:
    from pytket.extensions.qiskit import tk_to_qiskit
    return tk_to_qiskit(tkc, replace_implicit_swaps=True)
