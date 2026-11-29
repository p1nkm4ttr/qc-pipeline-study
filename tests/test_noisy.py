"""Checks for the noisy-simulation path (qcbench/noisy.py). The reduced
noise model must reproduce the backend's full noise model, readout flips must
land on the right bits, and the input-state preparation must do what the
RQ4 analysis assumes.

    .venv/Scripts/python.exe -m pytest tests/test_noisy.py -q
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import hellinger_fidelity as qk_hellinger
from qiskit_aer import AerSimulator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from qcbench.benchmarks import load_circuit  # noqa: E402
from qcbench.mapping import get_backend, map_to_backend  # noqa: E402
from qcbench.noisy import (apply_readout, hellinger_fidelity, marginal,  # noqa: E402
                           measured_positions, noisy_fidelity, prepare_input, reduce_to_active,
                           uniform_fidelity)

BACKEND = "FakeGuadalupeV2"
BACKEND_EDGES = {tuple(e) for e in get_backend(BACKEND).coupling_map.get_edges()}


def test_hellinger_identity_and_bounds():
    p = np.array([0.5, 0.25, 0.25, 0.0])
    assert hellinger_fidelity(p, p) == pytest.approx(1.0)
    assert hellinger_fidelity(p, np.array([0, 0, 0, 1.0])) == pytest.approx(0.0)
    q = np.full(4, 0.25)
    assert hellinger_fidelity(p, q) == pytest.approx(qk_hellinger(
        {format(i, "02b"): v for i, v in enumerate(p) if v}, {format(i, "02b"): v for i, v in enumerate(q)}))


def test_readout_flip_lands_on_the_right_bit():
    # fake backend: 10% readout error on physical qubit 7, none on qubit 3
    props = {(7,): types.SimpleNamespace(error=0.1), (3,): types.SimpleNamespace(error=0.0)}
    be = types.SimpleNamespace(target={"measure": props})
    probs = np.array([1.0, 0, 0, 0])            # both reduced qubits read 0
    out = apply_readout(probs, [3, 7], be)      # reduced qubit 0 = phys 3, qubit 1 = phys 7
    # little-endian: index 2 = qubit 1 set
    assert out == pytest.approx([0.9, 0.0, 0.1, 0.0])
    out = apply_readout(probs, [7, 3], be)      # now phys 7 is reduced qubit 0 -> index 1
    assert out == pytest.approx([0.9, 0.1, 0.0, 0.0])
    assert apply_readout(probs, [3, 7], types.SimpleNamespace(target={})) == pytest.approx(probs)


def test_reduction_keeps_the_circuit_and_its_qubits():
    mapped = map_to_backend(load_circuit("qft_4"), BACKEND)
    red, active = reduce_to_active(mapped)
    assert red.num_qubits == len(active) == 4
    assert len(red.data) == sum(1 for i in mapped.data if i.operation.name not in ("barrier", "measure"))
    assert red.count_ops() == mapped.count_ops()


def test_reduced_noise_model_matches_full_backend_simulation():
    """The exact reduced run must agree with Aer's own from_backend model on
    the full 16-qubit circuit, sampled with many shots. Only the active
    qubits are measured: measuring idle qubits too would add their readout
    flips, which no pipeline can change (measure_all gave 0.65 vs 0.85 here)."""
    be = get_backend(BACKEND)
    mapped = prepare_input(map_to_backend(load_circuit("cdkm_adder_4"), BACKEND), "zero")
    exact = noisy_fidelity(mapped, BACKEND, "zero")
    measured = measured_positions(mapped)
    red, active = reduce_to_active(mapped, include=measured)
    full = mapped.copy()
    full.add_register(ClassicalRegister(len(measured)))
    for i, phys in enumerate(measured):
        full.measure(phys, i)
    counts = AerSimulator.from_backend(be).run(full, shots=40000, seed_simulator=7).result().get_counts()
    ideal = Statevector(red).probabilities_dict(qargs=[active.index(p) for p in measured])
    sampled = qk_hellinger(counts, ideal)
    assert exact["method"] == "density_matrix_exact"
    assert abs(exact["noisy_fidelity"] - sampled) < 0.02, (exact["noisy_fidelity"], sampled)


def test_plus_input_turns_qft_into_a_peak():
    mapped = map_to_backend(load_circuit("qft_4"), BACKEND)
    zero = noisy_fidelity(mapped, BACKEND, "zero")
    plus = noisy_fidelity(mapped, BACKEND, "plus")
    assert zero["ideal_entropy_bits"] == pytest.approx(4.0, abs=1e-6)
    assert zero["uniform_fidelity"] == pytest.approx(1.0, abs=1e-9)
    assert plus["ideal_entropy_bits"] == pytest.approx(0.0, abs=1e-6)
    assert plus["uniform_fidelity"] == pytest.approx(1 / 16, abs=1e-6)
    assert plus["noisy_fidelity"] < zero["noisy_fidelity"]       # noise is visible on the peak, not on uniform
    assert uniform_fidelity(mapped, "plus") == pytest.approx(plus["uniform_fidelity"])


def test_plus_preparation_uses_the_layout_positions():
    mapped = map_to_backend(load_circuit("qft_4"), BACKEND)
    prepped = prepare_input(mapped, "plus")
    hs = [prepped.find_bit(q).index for inst in prepped.data if inst.operation.name == "h" for q in inst.qubits]
    assert sorted(hs) == sorted(mapped.layout.initial_index_layout(filter_ancillas=True))
    with pytest.raises(ValueError):
        prepare_input(mapped, "random")


def test_neel_preparation_flips_every_other_logical_qubit_without_noise():
    from run_real import ideal_probabilities                      # the hardware run's Neel state, logical order
    mapped = map_to_backend(load_circuit("trotter_4"), BACKEND)
    prepped = prepare_input(mapped, "neel")
    ys = [prepped.find_bit(q).index for inst in prepped.data if inst.operation.name == "y" for q in inst.qubits]
    assert ys == list(mapped.layout.initial_index_layout(filter_ancillas=True))[::2]
    # the preparation alone, under the device noise model, must still give one bitstring with certainty
    only = prepped.copy_empty_like()
    for inst in prepped.data[:len(ys)]:
        only.append(inst)
    only._layout = mapped._layout
    r = noisy_fidelity(only, BACKEND, "zero")
    assert r["ideal_entropy_bits"] == pytest.approx(0.0, abs=1e-9)
    readout = [get_backend(BACKEND).target["measure"][(q,)].error for q in measured_positions(mapped)]
    assert r["noisy_fidelity"] == pytest.approx(np.prod([1 - e for e in readout]), abs=1e-9)
    # same output distribution as the hardware script computes for the logical circuit (bit order aside)
    neel = noisy_fidelity(mapped, BACKEND, "neel")
    want = ideal_probabilities("trotter_4", "neel")
    assert neel["ideal_entropy_bits"] == pytest.approx(float(-np.sum(want[want > 1e-15] * np.log2(want[want > 1e-15]))), abs=1e-6)
    assert neel["ideal_entropy_bits"] > 0.5 > noisy_fidelity(mapped, BACKEND, "zero")["ideal_entropy_bits"]


def test_fallback_to_shots_when_too_wide():
    mapped = map_to_backend(load_circuit("qft_4"), BACKEND)
    r = noisy_fidelity(mapped, BACKEND, "plus", max_dm_qubits=3)
    assert r["method"].startswith("statevector_") and r["shots"] > 0
    exact = noisy_fidelity(mapped, BACKEND, "plus")
    assert abs(r["noisy_fidelity"] - exact["noisy_fidelity"]) < 0.03


def test_marginal_sums_out_the_right_qubits():
    # 3 reduced qubits = physical [2, 5, 9]; state |q2 q1 q0> little-endian
    probs = np.zeros(8); probs[0b101] = 0.7; probs[0b010] = 0.3   # q0=1,q2=1 w.p. 0.7; q1=1 w.p. 0.3
    keep05 = marginal(probs, [2, 5, 9], [2, 5])                   # drop physical 9 (q2)
    assert keep05 == pytest.approx([0.0, 0.7, 0.3, 0.0])          # q0=1 -> idx 1; q1=1 -> idx 2
    keep9 = marginal(probs, [2, 5, 9], [9])
    assert keep9 == pytest.approx([0.3, 0.7])
    assert marginal(probs, [2, 5, 9], [2, 5, 9]) is probs


def test_fidelity_is_over_the_logical_qubits_whatever_routing_touched():
    """Routing through a spare qubit must not change which qubits are measured:
    same floor, same dimension, lower fidelity only through the extra gates."""
    mapped = map_to_backend(load_circuit("clifford_t_6"), BACKEND)
    base = noisy_fidelity(mapped, BACKEND, "zero")
    assert base["n_active"] == base["n_measured"] == 6
    spare = next(q for q in range(16) if q not in measured_positions(mapped) and (1, q) in BACKEND_EDGES)
    detour = QuantumCircuit(16)
    for _ in range(2):                       # swap(1, spare) twice = identity, 6 noisy cx on the spare
        detour.cx(1, spare); detour.cx(spare, 1); detour.cx(1, spare)
    routed = detour.compose(mapped)
    routed._layout = mapped._layout
    r = noisy_fidelity(routed, BACKEND, "zero")
    assert r["n_active"] == 7 and r["n_measured"] == 6 and r["max_entropy_bits"] == 6
    assert r["uniform_fidelity"] == pytest.approx(base["uniform_fidelity"])
    assert r["ideal_entropy_bits"] == pytest.approx(base["ideal_entropy_bits"])
    assert base["noisy_fidelity"] - 0.06 < r["noisy_fidelity"] < base["noisy_fidelity"]
    assert uniform_fidelity(routed, "plus") == pytest.approx(uniform_fidelity(mapped, "plus"))
