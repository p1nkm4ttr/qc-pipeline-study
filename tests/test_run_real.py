"""Checks for scripts/run_real.py that need no account: measurement wiring,
count decoding, input choice. Mapping uses the fake chip here."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from qcbench.benchmarks import load_circuit  # noqa: E402
from qcbench.mapping import map_to_backend  # noqa: E402
from run_real import choose_input, counts_to_probs, ideal_probabilities, preparation, with_measurements  # noqa: E402

BACKEND = "FakeGuadalupeV2"


def test_counts_decode_little_endian_over_logical_bits():
    p = counts_to_probs({"01": 3, "10": 1}, 2)         # qiskit strings: clbit 0 is the rightmost character
    assert p.tolist() == pytest.approx([0, 0.75, 0.5 / 2, 0])


def test_measurements_follow_the_logical_qubits_to_their_final_positions():
    # a circuit whose output is a known computational-basis state: x on q1 only, routed through SWAPs
    qc = QuantumCircuit(3)
    qc.x(1); qc.cx(0, 2); qc.cx(2, 0); qc.cx(0, 2)        # the cx chain is a swap(0,2): forces routing
    mapped = map_to_backend(qc, BACKEND)
    circ = with_measurements(mapped)
    assert circ.num_clbits == 3
    from qiskit_aer import AerSimulator
    counts = AerSimulator().run(circ, shots=200, seed_simulator=1).result().get_counts()
    probs = counts_to_probs(counts, 3)
    ideal = Statevector(qc).probabilities()
    assert probs.tolist() == pytest.approx(ideal.tolist())  # logical order preserved despite the layout


def test_input_choice_prefers_the_non_uniform_output():
    assert choose_input("qft_4")[0] == "plus"           # QFT on |0> is uniform
    assert choose_input("trotter_6")[0] == "zero"       # Trotter on |+> is nearly uniform
    assert choose_input("cdkm_adder_4")[0] == "zero"
    plus = ideal_probabilities("qft_4", "plus")
    expected = Statevector(preparation(4, "plus").compose(load_circuit("qft_4"))).probabilities()
    assert plus.tolist() == pytest.approx(expected.tolist()) and np.isclose(plus.sum(), 1.0)
