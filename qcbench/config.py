"""Project-wide constants. Every pipeline and script imports from here so the
decisions in PLAN.md ("Decisions to make early") live in exactly one place."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CIRCUITS_DIR = ROOT / "circuits"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# Decision 1: common gate set that every circuit is rewritten into before any
# pipeline runs. {h, rz, cx} is read losslessly by Qiskit, PennyLane, PyZX and tket.
COMMON_BASIS = ["h", "rz", "cx"]

# Decision 3: fake IBM backend used for the shared hardware-mapping step.
# Small heavy-hex device keeps transpile + noisy Aer simulation fast.
# Candidates in qiskit_ibm_runtime.fake_provider: FakeGuadalupeV2 (16q),
# FakeTorontoV2 (27q), FakeBrisbane (127q, slow).
FAKE_BACKEND_NAME = "FakeGuadalupeV2"

# Decision 4: Qiskit optimisation level in the mapping step. Must stay 0 or 1
# so Qiskit does not re-optimise and hide differences between pipelines.
MAPPING_OPT_LEVEL = 1

SEED = 1234
SHOTS = 4096

# Benchmark families (plan section 4.1)
FAMILIES = ["qft", "grover", "qaoa", "trotter", "arithmetic", "clifford_t"]

PIPELINES = ["p0_baseline", "p1_gatelevel", "p2_zx", "p3_pauli", "p4_mixed",
             "ref_qiskit", "ref_tket"]

MEASURES = ["total_gates", "two_qubit_gates", "depth", "t_count",
            "est_fidelity", "compile_time_s"]
