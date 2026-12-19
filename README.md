# Sparse Hermite collocation on metric graphs

Code for *Sixth-order state and flux accuracy with sparse Hermite collocation on metric graphs* by Jiaqi Xu and Tao Liu.

At a junction we store one potential and a separate slope for each incident edge. At an interior mesh point the two neighboring intervals share the full Hermite trace. The difference is easiest to see in [`JetSpace`](em_hkc/graph.py). The [Newton equations](em_hkc/forward.py) couple the edge fluxes at the junction. In the [inverse problem](em_hkc/inverse.py), the two loads share a single conductivity field and four Robin coefficients.

## Installation

Download the [source and input data](https://github.com/JiaqiXu7/em-hkc/releases/latest) or clone this repository. Run the following commands from the directory containing `reproduce.py`. The pinned packages require Python 3.11 or later. We used Python 3.13.9.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check-inputs
```

On Windows, activate the environment with `.venv\Scripts\activate`. The input check should print `90 observation vectors, 350 cases`.

## The seven-edge example

To see what the endpoint equations change, start with the two forward problems in Sections 6.3 and 6.4.

```sh
python reproduce.py convergence
python reproduce.py figures --run-id convergence --figure 4
python reproduce.py tables --run-id convergence --table 3
python reproduce.py tables --run-id convergence --table 4
```

In `figures/convergence/Fig4.pdf`, compare the open and filled squares in panel (c). Both use order four. The filled squares include one extra equation at each end of the seven edges. On the last refinement the flux rate rises from 3.016 to 4.040.

`reports/convergence/Table3.csv` gives relative L² errors. [Table 4](checks/kirchhoff.py) uses the order-five Kirchhoff solution and integrates the squared derivatives with interval arithmetic. The last row of `Table4.csv` gives rates of 6.1047 for the state in broken H² and 6.1046 for the flux in broken H¹.

## All experiments

```sh
python reproduce.py full
python reproduce.py figures
python reproduce.py tables
python reproduce.py interfaces
```

The full run includes the seven-edge example. It writes raw arrays, plots and tables to `results/paper/`, `figures/paper/` and `reports/paper/`. To continue an interrupted run, repeat the first command with `--resume`. Use the same `--run-id` on each command if you choose a different directory name.

| Paper | Calculation | Where to look |
|---|---|---|
| Table 1 | Edge orientations and lengths | [Graph definitions](experiments.yaml) |
| Fig. 3, Table 2 | Local energy, dense comparison and sparse factor size | [Benchmarks](em_hkc/benchmarks.py) · `exp1.csv`, `exp2.csv` |
| Fig. 4, Tables 3–4 | Kirchhoff and Robin problems | [Error integrals](em_hkc/consistency.py) · `exp3a.csv`, `exp3b.csv` |
| Fig. 5, Tables 5–7 | Two-load recovery and paired differences | [Paired estimates](em_hkc/summaries.py) · `paired_accuracy.csv` |
| Fig. 6 | Conductivity and both fluxes along the fourteen edges | [First noise pair at 2%](data/README.md) |
| Fig. 7, Table 8 | Pointwise containment and interval width | [Conditional covariance](em_hkc/inverse.py) · `uq_summary.csv` |

The numbered CSV files use the units in the paper. In Tables 5–7, `change_pct` is a relative change and the paired limits are in percentage points.

Figures 1 and 2 are diagrams. Use `python reproduce.py figures --figure 6` to redraw the two flux profiles or `python reproduce.py tables --table 5` for the interior-sensor comparison. Timings in Figure 4 include model construction and the nonlinear solve, so the horizontal positions in panels (e) and (f) will vary across machines.

For the bounds in Section 6.5, [`interfaces`](checks/interfaces.py) reads the first low-noise fit in A and the positive member of the first pair in B and writes `interfaces_A.json` and `interfaces_B.json`. Check the polynomial identities and endpoint cancellations with `python reproduce.py algebra`.
