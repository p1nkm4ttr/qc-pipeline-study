"""Measures recorded for every compiled circuit (plan section 4.4).

Static measures (this file, no backend needed):
    total_gates, two_qubit_gates, depth, t_count, non_clifford_rz
Backend-dependent measures (added in Phase 1 step 2):
    est_fidelity        product of (1 - error) over gates, from backend.target
Recorded by the driver, not here:
    compile_time_s

T-count convention (PLAN.md decision 2): in the {h, rz, cx} basis a T gate is
rz(k*pi/4) with k odd. We count those as T. An rz whose angle is not a multiple
of pi/4 at all (QAOA, Trotter) is a "non-Clifford rotation", counted
separately, since its fault-tolerant cost is not one T gate. Report both.
"""

from __future__ import annotations

import math

from qiskit import QuantumCircuit

import warnings

_TOL = 1e-9
_WARNED: set[tuple[str, str]] = set()


def _warn_missing(backend, name: str, qargs) -> None:
    key = (getattr(backend, "name", str(backend)), name)
    if key not in _WARNED:
        _WARNED.add(key)
        warnings.warn(f"{key[0]}: no error rate for {name} on {qargs}; counted as error-free "
                      f"(estimated fidelity may be inflated)", stacklevel=3)


def estimated_fidelity(mapped: QuantumCircuit, backend, include_readout: bool = True) -> float:
    """Product of (1 - error) over every gate in a MAPPED circuit, read from
    backend.target, optionally times (1 - readout error) for each logical
    qubit's final physical position. Ignores idling/decoherence. Only
    meaningful after mapping: unmapped circuits have no physical qubits."""
    target = backend.target
    fid = 1.0
    for inst in mapped.data:
        name = inst.operation.name
        if name in ("barrier", "measure", "delay"):
            continue
        qargs = tuple(mapped.find_bit(q).index for q in inst.qubits)
        props = target[name].get(qargs) if name in target else None
        err = getattr(props, "error", None)
        if err is not None:
            fid *= 1.0 - err
        else:
            _warn_missing(backend, name, qargs)
    if include_readout and "measure" in target:
        layout = getattr(mapped, "layout", None)
        if layout is not None:
            physical = layout.final_index_layout(filter_ancillas=True)
        else:
            physical = range(mapped.num_qubits)
        for p in physical:
            props = target["measure"].get((p,))
            err = getattr(props, "error", None)
            if err is not None:
                fid *= 1.0 - err
            else:
                _warn_missing(backend, "measure", (p,))
    return fid


def rz_class(angle: float) -> str:
    """'clifford' (multiple of pi/2), 't' (odd multiple of pi/4), or 'generic'."""
    k = angle / (math.pi / 4)
    if abs(k - round(k)) > _TOL:
        return "generic"
    return "clifford" if round(k) % 2 == 0 else "t"


def static_measures(qc: QuantumCircuit) -> dict[str, int]:
    t = generic = 0
    for inst in qc.data:
        if inst.operation.name == "rz":
            cls = rz_class(float(inst.operation.params[0]))
            if cls == "t":
                t += 1
            elif cls == "generic":
                generic += 1
    ops = {k: v for k, v in qc.count_ops().items() if k not in ("barrier", "measure")}
    return {
        "total_gates": sum(ops.values()),
        "two_qubit_gates": qc.num_nonlocal_gates(),
        "depth": qc.depth(lambda inst: inst.operation.name not in ("barrier", "measure")),
        "t_count": t,
        "non_clifford_rz": generic,
    }
