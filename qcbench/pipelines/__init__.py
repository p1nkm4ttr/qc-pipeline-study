"""Registry of optimisation pipelines (plan section 4.2).

Add a pipeline by writing a module with a Pipeline subclass and registering it
in _REGISTRY. Modules are imported lazily so a broken optional dependency
(for example pytket) does not stop the others from running.
"""

from importlib import import_module

_REGISTRY = {
    "p0_baseline": ("qcbench.pipelines.p0_baseline", "Baseline"),
    "p1_gatelevel": ("qcbench.pipelines.p1_gatelevel", "GateLevel"),
    "p1_gatelevel_fused": ("qcbench.pipelines.p1_gatelevel", "GateLevelFused"),
    "p2_zx":            ("qcbench.pipelines.p2_zx", "ZX"),
    "p2_zx_teleport":   ("qcbench.pipelines.p2_zx", "ZXTeleport"),
    "p2_zx_raw":        ("qcbench.pipelines.p2_zx", "ZXRaw"),
    "p2_zx_teleport_raw": ("qcbench.pipelines.p2_zx", "ZXTeleportRaw"),
    "p3_pauli":         ("qcbench.pipelines.p3_pauli", "Pauli"),
    "p3_pauli_sets":    ("qcbench.pipelines.p3_pauli", "PauliSets"),
    "p4_mixed":         ("qcbench.pipelines.p4_mixed", "Mixed"),
    "p4_mixed_chain":   ("qcbench.pipelines.p4_mixed", "MixedChain"),
    "ref_qiskit":       ("qcbench.pipelines.ref_qiskit", "QiskitL3"),
    "ref_tket":         ("qcbench.pipelines.ref_tket", "Tket"),
}


def get_pipeline(name: str):
    module, cls = _REGISTRY[name]
    return getattr(import_module(module), cls)()


def available() -> list[str]:
    return list(_REGISTRY)
