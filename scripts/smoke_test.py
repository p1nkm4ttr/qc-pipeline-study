"""Phase 0 smoke test (PLAN.md): build a 4-qubit QFT with MQT Bench, round-trip
it Qiskit -> QASM -> PennyLane -> PyZX -> Qiskit, and confirm the unitary is
unchanged. Also checks tket import and that the chosen fake backend loads.

Run:  .venv\\Scripts\\python.exe scripts\\smoke_test.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyzx as zx
from qiskit import QuantumCircuit, qasm2, transpile

from qcbench.config import COMMON_BASIS, FAKE_BACKEND_NAME, SEED
from qcbench.correctness import equivalent
from qcbench.pipelines.base import from_qasm

ok = True


def check(label, cond):
    global ok
    ok &= bool(cond)
    print(f"[{'ok' if cond else 'FAIL'}] {label}")


# 1. benchmark circuit from MQT Bench ---------------------------------------
try:
    from mqt.bench import get_benchmark
    try:
        from mqt.bench import BenchmarkLevel
        qc = get_benchmark(benchmark="qft", level=BenchmarkLevel.ALG, circuit_size=4)
    except ImportError:  # older mqt.bench API
        qc = get_benchmark(benchmark_name="qft", level="alg", circuit_size=4)
    check("MQT Bench QFT(4) built", qc.num_qubits == 4)
except Exception as e:  # noqa: BLE001
    print(f"[FAIL] MQT Bench: {e!r}")
    from qiskit.circuit.library import QFT
    qc = QFT(4).decompose()
    ok = False

qc = qc.remove_final_measurements(inplace=False)
base = transpile(qc, basis_gates=COMMON_BASIS, optimization_level=0, seed_transpiler=SEED)
check(f"rewritten to common basis {COMMON_BASIS}",
      set(base.count_ops()) <= set(COMMON_BASIS + ["barrier"]))

# 2. Qiskit -> QASM -> PyZX -> QASM -> Qiskit ------------------------------
qasm = qasm2.dumps(base)
zc = zx.Circuit.from_qasm(qasm)
g = zc.to_graph()
zx.full_reduce(g)
zc2 = zx.extract_circuit(g.copy())
back = from_qasm(zc2.to_qasm())
check("PyZX full_reduce + extract round-trip is equivalent", equivalent(base, back))
print(f"     gates before/after ZX: {sum(base.count_ops().values())} -> {sum(back.count_ops().values())}")

# 3. Qiskit -> PennyLane -> Qiskit -------------------------------------------
try:
    import pennylane as qml
    import numpy as np

    pl_fn = qml.from_qiskit(base)
    dev = qml.device("default.qubit", wires=base.num_qubits)

    @qml.qnode(dev)
    def circ():
        pl_fn(wires=range(base.num_qubits))
        return qml.state()

    psi = circ()
    from qiskit.quantum_info import Statevector
    ref = Statevector(base).data
    # PennyLane uses big-endian wire order; Qiskit little-endian. Compare up to reorder.
    n = base.num_qubits
    psi_le = np.asarray(psi).reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1)
    fid = abs(np.vdot(ref, psi_le)) ** 2
    check(f"PennyLane from_qiskit statevector matches (fidelity={fid:.6f})", fid > 1 - 1e-8)
except Exception as e:  # noqa: BLE001
    print(f"[FAIL] PennyLane: {e!r}")
    ok = False

# 4. tket import and conversion ---------------------------------------------
try:
    from pytket.extensions.qiskit import qiskit_to_tk, tk_to_qiskit
    from pytket.passes import FullPeepholeOptimise
    tkc = qiskit_to_tk(base)
    FullPeepholeOptimise().apply(tkc)
    check("tket FullPeepholeOptimise round-trip is equivalent",
          equivalent(base, tk_to_qiskit(tkc, replace_implicit_swaps=True)))
except Exception as e:  # noqa: BLE001
    print(f"[FAIL] pytket: {e!r}")
    ok = False

# 5. fake backend + mapping + correctness with layout ------------------------
try:
    from qiskit_ibm_runtime import fake_provider
    backend = getattr(fake_provider, FAKE_BACKEND_NAME)()
    mapped = transpile(base, backend=backend, optimization_level=1, seed_transpiler=SEED)
    check(f"{FAKE_BACKEND_NAME} loaded ({backend.num_qubits} qubits), mapped circuit equivalent",
          equivalent(base, mapped))
    print(f"     2q gates before/after mapping: {base.num_nonlocal_gates()} -> {mapped.num_nonlocal_gates()}")
except Exception as e:  # noqa: BLE001
    print(f"[FAIL] fake backend: {e!r}")
    ok = False

print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
