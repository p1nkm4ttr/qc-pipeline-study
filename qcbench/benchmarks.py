"""Benchmark set (plan section 4.1): ~25-30 circuits, 4-12 qubits, six families.

Sources
-------
qft, grover, qaoa, arithmetic   MQT Bench 2.3 (algorithm level), deterministic
trotter                         built here: Heisenberg XXZ chain, Lie-Trotter
clifford_t                      built here: random H/S/T/Tdg/CX, fixed seed

Every circuit is stripped of measurements and barriers and rewritten into the
common gate set (config.COMMON_BASIS) with Qiskit optimization_level=0, so all
pipelines start from the same place. Circuits are saved as OpenQASM 2 under
circuits/<family>/<name>.qasm and listed in circuits/manifest.csv.

Usage
-----
    from qcbench.benchmarks import load_all, load_circuit
    for spec, qc in load_all(): ...
"""

from __future__ import annotations

import csv
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp
from qiskit.synthesis import LieTrotter
from qiskit.transpiler.passes import RemoveBarriers

from qcbench.config import CIRCUITS_DIR, COMMON_BASIS, SEED
from qcbench.pipelines.base import from_qasm

MANIFEST = CIRCUITS_DIR / "manifest.csv"


@dataclass
class CircuitSpec:
    name: str
    family: str
    n_qubits: int
    source: str
    path: str


# --- family builders --------------------------------------------------------

def _mqt(benchmark: str, n: int, **kwargs) -> QuantumCircuit:
    from mqt.bench import BenchmarkLevel, get_benchmark
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return get_benchmark(benchmark=benchmark, level=BenchmarkLevel.ALG,
                             circuit_size=n, **kwargs)


def trotter_xxz(n: int, reps: int = 2, time: float = 1.0) -> QuantumCircuit:
    """Heisenberg XXZ chain: sum_i (XX + YY + 0.5 ZZ)_{i,i+1} + 0.3 sum_i Z_i.
    Lie-Trotter with `reps` steps. All angles are generic (non-Clifford)."""
    terms = []
    for i in range(n - 1):
        for pauli, coeff in (("XX", 1.0), ("YY", 1.0), ("ZZ", 0.5)):
            label = ["I"] * n
            label[i], label[i + 1] = pauli[0], pauli[1]
            terms.append(("".join(reversed(label)), coeff))
    for i in range(n):
        label = ["I"] * n
        label[i] = "Z"
        terms.append(("".join(reversed(label)), 0.3))
    op = SparsePauliOp.from_list(terms)
    gate = PauliEvolutionGate(op, time=time, synthesis=LieTrotter(reps=reps))
    # Synthesize explicitly. If we appended the opaque PauliEvolutionGate,
    # Operator(raw) would compute the EXACT exp(-iHt) via scipy expm, and the
    # correctness check would compare our Trotter circuit against the exact
    # evolution and fail by the (real, not numerical) Trotter error.
    qc = LieTrotter(reps=reps).synthesize(gate)
    qc.name = f"trotter_xxz_{n}"
    return qc


def random_clifford_t(n: int, n_gates: int | None = None, t_fraction: float = 0.3,
                      seed: int = SEED) -> QuantumCircuit:
    """Random circuit over {H, S, T, Tdg, CX}. Roughly `t_fraction` of gates
    are T/Tdg, ~30% CX, rest H/S. Same seed -> same circuit."""
    rng = np.random.default_rng(seed + n)
    n_gates = n_gates or 12 * n
    qc = QuantumCircuit(n, name=f"clifford_t_{n}")
    for _ in range(n_gates):
        r = rng.random()
        if r < 0.3:
            a, b = rng.choice(n, size=2, replace=False)
            qc.cx(int(a), int(b))
        elif r < 0.3 + t_fraction:
            (qc.t if rng.random() < 0.5 else qc.tdg)(int(rng.integers(n)))
        else:
            (qc.h if rng.random() < 0.5 else qc.s)(int(rng.integers(n)))
    return qc


# --- the set ----------------------------------------------------------------

def _catalogue() -> list[tuple[str, str, str, QuantumCircuit]]:
    """(name, family, source, circuit) for the whole benchmark set."""
    items = []
    for n in (4, 6, 8, 10, 12):
        items.append((f"qft_{n}", "qft", "mqt.qft", _mqt("qft", n)))
    for n in (4, 5, 6, 7):
        items.append((f"grover_{n}", "grover", "mqt.grover", _mqt("grover", n)))
    for n in (4, 6, 8, 10, 12):
        items.append((f"qaoa_{n}", "qaoa", "mqt.qaoa", _mqt("qaoa", n)))
    for n in (4, 6, 8, 10, 12):
        items.append((f"trotter_{n}", "trotter", "own.trotter_xxz", trotter_xxz(n)))
    for bench, sizes in (("cdkm_ripple_carry_adder", (4, 8)),
                         ("draper_qft_adder", (4, 8)),
                         ("vbe_ripple_carry_adder", (7, 10))):
        short = bench.split("_")[0]
        for n in sizes:
            items.append((f"{short}_adder_{n}", "arithmetic", f"mqt.{bench}", _mqt(bench, n)))
    for n in (4, 6, 8, 10, 12):
        items.append((f"clifford_t_{n}", "clifford_t", "own.random_clifford_t",
                      random_clifford_t(n)))
    return items


def to_common_basis(qc: QuantumCircuit) -> QuantumCircuit:
    """Translate into the common basis and remove translation artefacts
    (adjacent rz merged, h-h cancelled; see canon.py). No optimisation."""
    from qcbench.canon import clean
    qc = qc.remove_final_measurements(inplace=False)
    qc = RemoveBarriers()(qc)
    return clean(transpile(qc, basis_gates=COMMON_BASIS, optimization_level=0,
                           seed_transpiler=SEED))


def build_all(out_dir: Path = CIRCUITS_DIR, verbose: bool = True) -> list[CircuitSpec]:
    """Generate every circuit, convert to the common basis, write QASM + manifest."""
    from qcbench.measures import static_measures

    specs, rows = [], []
    for name, family, source, raw in _catalogue():
        qc = to_common_basis(raw)
        extra = set(qc.count_ops()) - set(COMMON_BASIS)
        assert not extra, f"{name}: gates outside common basis: {extra}"
        fam_dir = out_dir / family
        fam_dir.mkdir(parents=True, exist_ok=True)
        path = fam_dir / f"{name}.qasm"
        path.write_text(qasm2.dumps(qc))
        spec = CircuitSpec(name, family, qc.num_qubits, source,
                           path.relative_to(out_dir.parent).as_posix())
        m = static_measures(qc)
        rows.append({**asdict(spec), **m})
        specs.append(spec)
        if verbose:
            print(f"{name:18s} {family:11s} nq={qc.num_qubits:2d} "
                  f"gates={m['total_gates']:6d} 2q={m['two_qubit_gates']:5d} "
                  f"depth={m['depth']:5d} T={m['t_count']:4d} nonCliff={m['non_clifford_rz']:4d}")
    with open(out_dir / MANIFEST.name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return specs


# --- loading ----------------------------------------------------------------

def load_manifest() -> list[CircuitSpec]:
    with open(MANIFEST, newline="") as f:
        return [CircuitSpec(r["name"], r["family"], int(r["n_qubits"]), r["source"], r["path"])
                for r in csv.DictReader(f)]


def load_circuit(spec: CircuitSpec | str) -> QuantumCircuit:
    if isinstance(spec, str):
        spec = next(s for s in load_manifest() if s.name == spec)
    qc = from_qasm((CIRCUITS_DIR.parent / spec.path).read_text())
    qc.name = spec.name
    return qc


def load_all(families: list[str] | None = None):
    for spec in load_manifest():
        if families is None or spec.family in families:
            yield spec, load_circuit(spec)
