"""Noisy simulation of MAPPED circuits (RQ4: do the static measures predict
what the noise model says?).

Method
------
A mapped circuit lives on all physical qubits of the backend (16 on
FakeGuadalupeV2) but touches only a few. We cut it down to the touched
("active") physical qubits, build a noise model holding exactly the backend's
gate errors on those qubits (relabelled), and run Aer's density-matrix method.
That gives the EXACT noisy output distribution - no shot sampling - so a
circuit on up to 12 active qubits takes a couple of seconds and the fidelity
carries no sampling bias. Readout error is applied afterwards as a classical
per-qubit flip matrix, symmetric with the backend's single measure error per
qubit, which is what sampling measurements through Aer's Target-derived
ReadoutError would do, in expectation. The calibration snapshot itself has
two flip rates per qubit (Guadalupe qubit 0: 0.58% for 0->1, 2.14% for 1->0);
Aer's model, and so ours, uses their average both ways.

Why not 4096 shots as first planned: sampling a wide distribution with 4k
shots caps the Hellinger fidelity well below 1 even for a perfect circuit
(about 0.98 for an 8-qubit uniform output, 0.88 for 12 qubits), and that bias
depends on the output's entropy, not on the circuit's noise. The exact route
avoids it. The `shots` path is kept as a fallback for circuits whose active
width makes the density matrix too big (> MAX_DM_QUBITS).

Fidelity
--------
Hellinger fidelity between the ideal distribution of the SAME mapped circuit
(statevector of the reduced circuit) and the noisy one, both MEASURED ON THE
LOGICAL QUBITS' FINAL PHYSICAL POSITIONS only. Using the mapped circuit for
both sides sidesteps the layout permutation: both distributions are over the
same physical bits. Physical qubits that routing used only as SWAP
stepping-stones are simulated (their gate errors count) but marginalised out
before the fidelity, as a hardware run would measure only the qubits that
hold the result. Before 9 Nov they were measured too, which (a) added their
readout flips to pipelines whose routing spilled onto spare qubits and (b)
changed the uniform floor between pipelines on the same circuit (1/2^15 vs
1/2^12 on trotter_12), so rows on the same circuit were not comparable. The
affected rows (n_active > n_qubits, 20 of 650 on FakeGuadalupeV2) were rerun.

Input state
-----------
Default |0...0>. QFT on |0> gives a uniform output, which noise cannot move,
so that family reads near-perfect whatever the circuit (see PLAN.md, 8 Nov).
`input_state="plus"` prepends a noise-free H on every logical qubit's initial
physical position (QFT of |+...+> is a single peak). The ideal distribution's
entropy is returned so this is visible per row.
"""

from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_aer.noise.device import basic_device_gate_errors

from qcbench.config import SEED, SHOTS
from qcbench.mapping import get_backend

MAX_DM_QUBITS = 12          # density matrix of 2^(2n) entries: 12 -> 256 MB
INPUT_STATES = ("zero", "plus")
_SKIP = ("barrier", "measure", "delay")


def active_qubits(mapped: QuantumCircuit) -> list[int]:
    """Physical qubits that carry at least one gate."""
    return sorted({mapped.find_bit(q).index for inst in mapped.data
                   if inst.operation.name not in _SKIP for q in inst.qubits})


def logical_positions(mapped: QuantumCircuit) -> list[int]:
    """Initial physical position of each logical qubit (layout from mapping),
    or 0..n-1 for an unmapped circuit."""
    layout = getattr(mapped, "layout", None)
    if layout is None:
        return list(range(mapped.num_qubits))
    return list(layout.initial_index_layout(filter_ancillas=True))


def measured_positions(mapped: QuantumCircuit) -> list[int]:
    """Final physical position of each logical qubit (sorted), or 0..n-1 for
    an unmapped circuit. These are the qubits a hardware run would measure."""
    layout = getattr(mapped, "layout", None)
    if layout is None:
        return list(range(mapped.num_qubits))
    return sorted(layout.final_index_layout(filter_ancillas=True))


def marginal(probs: np.ndarray, qubits: list[int], keep: list[int]) -> np.ndarray:
    """Marginalise a little-endian probability vector over `qubits` (reduced
    labels, increasing physical index) onto the subset `keep`, which stays
    in the same order. Summed-out qubits are the routing ancillas."""
    n = len(qubits)
    drop = tuple(n - 1 - i for i, q in enumerate(qubits) if q not in keep)
    if not drop:
        return probs
    return probs.reshape([2] * n).sum(axis=drop).reshape(-1)


def prepare_input(mapped: QuantumCircuit, input_state: str) -> QuantumCircuit:
    """Return a copy of `mapped` with the input-state preparation prepended on
    the logical qubits' initial physical positions. 'zero' is a no-op; 'plus'
    adds an H per logical qubit. H carries no error in the backend noise model
    (not a native gate), so the preparation is noise-free by construction."""
    if input_state == "zero":
        return mapped
    if input_state != "plus":
        raise ValueError(f"unknown input_state {input_state!r}, expected one of {INPUT_STATES}")
    prep = QuantumCircuit(mapped.num_qubits)
    for p in logical_positions(mapped):
        prep.h(p)
    out = prep.compose(mapped)
    out._layout = mapped._layout  # keep the mapping information for callers
    return out


def reduce_to_active(circuit: QuantumCircuit, include=()) -> tuple[QuantumCircuit, list[int]]:
    """Rebuild `circuit` on its active physical qubits (plus any in `include`,
    e.g. a logical qubit that carries no gate), relabelled 0..k-1 in
    increasing physical index. Measurements and barriers dropped."""
    active = sorted(set(active_qubits(circuit)) | set(include))
    pos = {p: i for i, p in enumerate(active)}
    red = QuantumCircuit(len(active))
    for inst in circuit.data:
        if inst.operation.name in _SKIP:
            continue
        red.append(inst.operation, [pos[circuit.find_bit(q).index] for q in inst.qubits])
    return red, active


@lru_cache(maxsize=None)
def reduced_noise_model(backend_name: str, active: tuple[int, ...]) -> NoiseModel:
    """The backend's gate errors restricted to `active` physical qubits and
    relabelled to 0..k-1. Readout errors are NOT included here; see
    `apply_readout`."""
    backend = get_backend(backend_name)
    pos = {p: i for i, p in enumerate(active)}
    nm = NoiseModel(basis_gates=["cx", "rz", "sx", "x", "id"])
    for name, qubits, error in basic_device_gate_errors(target=backend.target):
        if all(q in pos for q in qubits):
            nm.add_quantum_error(error, name, [pos[q] for q in qubits])
    return nm


def apply_readout(probs: np.ndarray, active: list[int], backend) -> np.ndarray:
    """Classical readout flips, one symmetric 2x2 stochastic matrix per qubit
    with the backend target's single measure error (the mean of the device's
    two flip rates, as Aer's noise model uses it), applied to an exact
    probability vector (little-endian over the reduced qubits, as Qiskit
    returns it)."""
    n = len(active)
    p = probs.reshape([2] * n)
    for i, phys in enumerate(active):
        props = backend.target["measure"].get((phys,)) if "measure" in backend.target else None
        e = getattr(props, "error", None)
        if not e:
            continue
        m = np.array([[1 - e, e], [e, 1 - e]])
        axis = n - 1 - i  # qubit i is the last axis in little-endian order
        p = np.moveaxis(np.tensordot(m, p, axes=([1], [axis])), 0, axis)
    return p.reshape(-1)


def hellinger_fidelity(p: np.ndarray, q: np.ndarray) -> float:
    """(sum_i sqrt(p_i q_i))^2, same convention as qiskit.quantum_info."""
    return float(np.sum(np.sqrt(np.clip(p, 0, None) * np.clip(q, 0, None))) ** 2)


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.sum(np.abs(p - q)))


def entropy_bits(p: np.ndarray) -> float:
    nz = p[p > 1e-15]
    return max(0.0, float(-np.sum(nz * np.log2(nz))))


def noisy_distribution(reduced: QuantumCircuit, noise_model: NoiseModel, shots: int | None = None,
                       seed: int = SEED) -> tuple[np.ndarray, str]:
    """Exact noisy output distribution (density matrix) or, with `shots`, a
    sampled one. Returns (probabilities, method)."""
    circ = reduced.copy()
    if shots is None:
        circ.save_probabilities()
        sim = AerSimulator(noise_model=noise_model, method="density_matrix")
        result = sim.run(circ, seed_simulator=seed).result()
        return np.asarray(result.data()["probabilities"]), "density_matrix_exact"
    circ.measure_all()
    sim = AerSimulator(noise_model=noise_model, method="statevector")
    counts = sim.run(circ, shots=shots, seed_simulator=seed).result().get_counts()
    probs = np.zeros(2 ** reduced.num_qubits)
    for bits, c in counts.items():
        probs[int(bits.replace(" ", ""), 2)] += c / shots
    return probs, f"statevector_{shots}_shots"


def noisy_fidelity(mapped: QuantumCircuit, backend_name: str, input_state: str = "zero",
                   shots: int | None = None, max_dm_qubits: int = MAX_DM_QUBITS) -> dict:
    """Hellinger fidelity of a MAPPED circuit's noisy output against its ideal
    output, plus the quantities needed to interpret it. `shots=None` picks the
    exact method while the active width allows it, else falls back to
    config.SHOTS sampled shots."""
    backend = get_backend(backend_name)
    t0 = time.perf_counter()
    prepped = prepare_input(mapped, input_state)
    measured = measured_positions(mapped)
    reduced, active = reduce_to_active(prepped, include=measured)
    if shots is None and len(active) > max_dm_qubits:
        shots = SHOTS
    nm = reduced_noise_model(backend_name, tuple(active))
    noisy, method = noisy_distribution(reduced, nm, shots)
    # measure only the qubits that hold the result; routing ancillas are summed out
    ideal = marginal(Statevector(reduced).probabilities(), active, measured)
    noisy = apply_readout(marginal(noisy, active, measured), measured, backend)
    return {
        "input_state": input_state,
        "n_active": len(active),
        "n_measured": len(measured),
        "method": method,
        "shots": shots or 0,
        "noisy_fidelity": hellinger_fidelity(noisy, ideal),
        "noisy_tvd": total_variation(noisy, ideal),
        # floor: what a fully depolarised circuit would score; near 1 means this input cannot show noise
        "uniform_fidelity": hellinger_fidelity(ideal, np.full(len(ideal), 1 / len(ideal))),
        "ideal_entropy_bits": entropy_bits(ideal),
        "max_entropy_bits": float(len(measured)),
        "sim_time_s": time.perf_counter() - t0,
    }


def uniform_fidelity(mapped: QuantumCircuit, input_state: str = "zero") -> float:
    """Hellinger fidelity between the ideal output and the uniform distribution
    over the measured qubits: the floor a fully depolarised circuit would score.
    Near 1 means the benchmark cannot show noise on this input (QFT on |0>)."""
    measured = measured_positions(mapped)
    reduced, active = reduce_to_active(prepare_input(mapped, input_state), include=measured)
    ideal = marginal(Statevector(reduced).probabilities(), active, measured)
    return hellinger_fidelity(ideal, np.full(len(ideal), 1 / len(ideal)))

