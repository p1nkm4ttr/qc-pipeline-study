# Which Way to Optimise?

Comparing circuit representations and cost measures in quantum compilation.

Ahmed Mujtaba and Zainab Zahid, Habib University.
Course: CS/PHYS 314/300 Quantum Computing. Supervisor: Dr. Faisal Alvi.

We compile 30 test circuits with 13 optimisers (gate rules, ZX diagrams, Pauli
rotations, mixes of these, and the Qiskit and tket compilers), fit every result
onto the same chip model in the same way, check that every output still does
what the original did, and compare the results under several cost measures, a
noise simulation and runs on a real IBM chip. The report is
`Which_Way_to_Optimise_Report.pdf`.

## Setup (Windows)

Python 3.12 is required; the quantum libraries do not yet support 3.14.

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Quick checks

```
python scripts\smoke_test.py
python -m pytest -q
```

The smoke test takes a few seconds. The 47 tests take about a minute.

## Demo app

```
python -m streamlit run demo\app.py
```

Opens at http://localhost:8501 with four pages: an overview, a live page that
optimises one circuit with any of the methods, the stored results, and the
recommender. The first load takes about 20 seconds.

## Reproducing the results

Every number in the report comes from the CSV files in `results/`, which are
included. To rebuild them, run from the project folder, in this order:

| Step | Command | Writes |
|---|---|---|
| Test circuits | `python scripts\build_benchmarks.py` | `circuits/` |
| Main grid, 16-qubit chip | `python scripts\run_all.py` | `results/results.csv` |
| Confirmation, 27-qubit chip | `python scripts\run_all.py --backend FakeKolkataV2 --pipelines p0_baseline,p1_gatelevel,p2_zx,p2_zx_teleport_raw,p3_pauli,p4_mixed,ref_qiskit,ref_tket` | `results/results_FakeKolkataV2.csv` |
| Noise simulation | `python scripts\run_noisy.py` | `results/noisy.csv` |
| Agreement between cost measures | `python scripts\rank_measures.py` | `results/rq1_*.csv` |
| Cost measures against the noise simulation | `python scripts\correlate_noisy.py --out results\rq4_correlations_FakeGuadalupeV2.csv` | `results/rq4_*.csv` |
| Choosing a method in advance | `python scripts\recommend.py` | `results/rq5_*.csv` |
| Figures | `python scripts\plot_results.py` and `python scripts\plot_noisy.py` | `figures/` |

The grid and the noise simulation take the longest; both accept `--resume`.
`scripts\summarise.py` prints the result tables.

`scripts\run_real.py` submits circuits to a real IBM chip. It needs an IBM
Quantum account saved on the machine and uses paid quota, so it is not part of
the steps above. The counts from our two runs on `ibm_marrakesh` are in
`results/real_*.csv` and `results/real_*_counts.json`.

## Layout

| Folder | Contents |
|---|---|
| `qcbench/` | The library: test circuits, chip fitting, cost measures, correctness check, noise simulation, recommender |
| `qcbench/pipelines/` | The 13 optimisers, one file per group |
| `scripts/` | The commands that run the experiments and draw the figures |
| `tests/` | Automatic tests |
| `demo/` | The demo app |
| `circuits/` | The 30 test circuits as OpenQASM 2 files, with `manifest.csv` |
| `results/` | Every result as CSV |
| `figures/` | The charts made from `results/` |
