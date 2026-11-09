"""Regression tests for the correctness checker and the interop traps it
caught. Each test is a bug we hit once and do not want back.

    .venv/Scripts/python.exe -m pytest tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qcbench.benchmarks import load_circuit, to_common_basis  # noqa: E402
from qcbench.correctness import equivalent  # noqa: E402
from qcbench.interop import qiskit_to_tket, tket_to_qiskit  # noqa: E402
from qcbench.mapping import map_to_backend  # noqa: E402
from qcbench.measures import static_measures  # noqa: E402
from qcbench.pipelines import get_pipeline  # noqa: E402


def _with_extra_t(qc):
    bad = qc.copy()
    bad.t(0)
    return bad


# --- negative controls: a wrong circuit must be rejected --------------------

@pytest.mark.parametrize("name", ["qft_4", "cdkm_adder_4"])
def test_extra_t_rejected_before_mapping(name):
    qc = load_circuit(name)
    assert equivalent(qc, qc)
    assert not equivalent(qc, _with_extra_t(qc))


@pytest.mark.parametrize("name", ["qft_4", "grover_4"])
def test_extra_t_rejected_after_mapping(name):
    qc = load_circuit(name)
    mapped = map_to_backend(qc)
    assert equivalent(qc, mapped)
    assert not equivalent(_with_extra_t(qc), mapped)


def test_random_state_path_rejects_wrong_circuit():
    """qft_12 is above FULL_MATRIX_MAX_QUBITS so the statevector path runs."""
    qc = load_circuit("qft_12")
    assert equivalent(qc, qc)
    assert not equivalent(qc, _with_extra_t(qc))


# --- multi-register circuits through tket (bug of 7 Nov) ---------------------

@pytest.mark.parametrize("name", ["cdkm_adder_4", "grover_4", "vbe_adder_7"])
def test_tket_round_trip_keeps_wire_order(name):
    qc = load_circuit(name)
    assert len(qc.qregs) > 1, "test needs a multi-register circuit"
    assert equivalent(qc, tket_to_qiskit(qiskit_to_tket(qc)))


@pytest.mark.parametrize("name", ["cdkm_adder_4", "grover_4"])
def test_ref_tket_correct_on_multi_register(name):
    qc = load_circuit(name)
    out, _ = get_pipeline("ref_tket").run(qc)
    assert equivalent(qc, to_common_basis(out))


# --- active-wire reduction on wide backends ---------------------------------

@pytest.mark.parametrize("backend", ["FakeKolkataV2", "FakeWashingtonV2"])
def test_wide_backend_check_and_negative_control(backend):
    qc = load_circuit("qft_8")
    mapped = map_to_backend(qc, backend)
    assert mapped.num_qubits > qc.num_qubits
    assert equivalent(qc, mapped)
    assert not equivalent(_with_extra_t(qc), mapped)


# --- pipeline invariants that the log relies on ------------------------------

@pytest.mark.parametrize("name", ["qft_6", "qaoa_6", "trotter_6", "clifford_t_6", "cdkm_adder_4", "grover_4"])
def test_teleport_raw_keeps_two_qubit_structure(name):
    qc = load_circuit(name)
    out, _ = get_pipeline("p2_zx_teleport_raw").run(qc)
    out = to_common_basis(out)
    assert equivalent(qc, out)
    assert static_measures(out)["two_qubit_gates"] == static_measures(qc)["two_qubit_gates"]
    assert static_measures(out)["t_count"] <= static_measures(qc)["t_count"]


@pytest.mark.parametrize("pipeline", ["p1_gatelevel", "p2_zx", "p3_pauli", "p4_mixed", "ref_qiskit"])
def test_every_pipeline_correct_on_small_circuit(pipeline):
    qc = load_circuit("clifford_t_4")
    out, _ = get_pipeline(pipeline).run(qc)
    assert equivalent(qc, to_common_basis(out))
