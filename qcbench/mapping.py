"""Common hardware-mapping step (plan section 4.3).

Every pipeline's output goes through the SAME mapping onto a fake IBM backend:
  1. native gates (basis translation, no resynthesis),
  2. layout (Sabre, as in Qiskit optimisation level 1),
  3. routing (Sabre SWAP insertion).

Why not just transpile(optimization_level=1)?  Level 1 also runs
InverseCancellation in its init stage and a single-qubit resynthesis +
CX-cancellation loop in its optimization stage. That would (a) re-optimise
the circuit and blur differences between pipelines, and (b) merge runs of
single-qubit gates into arbitrary rz/sx/rz triples, making T-count after
mapping meaningless. So we take the level-0 preset (translation only) and
swap in level-1's layout and routing stages.

Usage:
    from qcbench.mapping import map_to_backend
    mapped = map_to_backend(circuit)          # uses config.FAKE_BACKEND_NAME
"""

from __future__ import annotations

from functools import lru_cache

from qiskit import QuantumCircuit
from qiskit.transpiler import PassManager, generate_preset_pass_manager

from qcbench.config import FAKE_BACKEND_NAME, MAPPING_OPT_LEVEL, SEED


@lru_cache(maxsize=None)
def get_backend(name: str = FAKE_BACKEND_NAME):
    """A fake backend by class name (FakeGuadalupeV2, ...) or, for a name
    starting with 'ibm_', the real device from the saved IBM Quantum account
    (its target carries the current calibration, so mapping and estimated
    fidelity work unchanged; the object is cached for the process)."""
    if name.startswith("ibm_"):
        from qiskit_ibm_runtime import QiskitRuntimeService
        return QiskitRuntimeService().backend(name)
    from qiskit_ibm_runtime import fake_provider
    return getattr(fake_provider, name)()


@lru_cache(maxsize=None)
def mapping_pass_manager(backend_name: str = FAKE_BACKEND_NAME, seed: int = SEED,
                         layout_level: int = MAPPING_OPT_LEVEL):
    backend = get_backend(backend_name)
    pm = generate_preset_pass_manager(0, backend, seed_transpiler=seed)
    lvl = generate_preset_pass_manager(layout_level, backend, seed_transpiler=seed)
    pm.layout = lvl.layout
    pm.routing = lvl.routing
    pm.optimization = None
    return pm


def map_to_backend(circuit: QuantumCircuit, backend_name: str = FAKE_BACKEND_NAME,
                   seed: int = SEED) -> QuantumCircuit:
    """Layout + route `circuit` onto the backend without optimising it.
    Translation artefacts in the native basis (adjacent rz from h -> rz sx rz
    followed by an rz) are merged afterwards, same policy as pre-mapping."""
    from qcbench.canon import clean
    return clean(mapping_pass_manager(backend_name, seed).run(circuit))


def preset_level1(circuit: QuantumCircuit, backend_name: str = FAKE_BACKEND_NAME,
                  seed: int = SEED) -> QuantumCircuit:
    """Qiskit's stock optimization_level=1 transpile, for comparison only."""
    pm = generate_preset_pass_manager(1, get_backend(backend_name), seed_transpiler=seed)
    return pm.run(circuit)
