# Exact-Markov Hermite collocation on metric graphs

This repository contains the Python code for *High-order exact-Markov Hermite methods on metric graphs: Nonlinear diffusion and joint inversion* by Jiaqi Xu and Tao Liu.

Each edge carries its own derivatives at a junction. Only the state value is shared. The [graph assembly](em_hkc/graph.py) assigns those indices, and the [forward solver](em_hkc/forward.py) imposes flux balance and the endpoint equations. For the inverse problem, [both loads](em_hkc/observation.py) use the same conductivity and Robin parameters.

## Running the examples

Clone this repository or unpack the [source archive](https://github.com/JiaqiXu7/em-hkc/archive/refs/tags/v1.1.0.zip). From the directory containing `reproduce.py`, use Python 3.11 or later. The package versions in [requirements.txt](requirements.txt) were used with Python 3.13.9.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check-inputs
```

On Windows, activate the environment with `.venv\Scripts\activate`. The input check should report `90 observation vectors, 350 cases`. To check the Hermite identities and the indices of the junction equations separately, run `python reproduce.py algebra`.

```sh
python reproduce.py full
python reproduce.py figures
```

The first command runs the numerical checks and all four experiments, including 190 inverse fits. If the calculation stops early, use `python reproduce.py full --resume`. The second command reads the saved arrays and tables, so you can edit a plot without solving the equations again.

## Finding a result

The default run name is `paper`. Use the same `--run-id NAME` with both commands to keep separate runs. Numerical records go to `results/paper/`, summary tables to `reports/paper/`, and plots to `figures/paper/`.

| Paper | Calculation | Files to open |
| --- | --- | --- |
| Fig. 3 | Local energy and weak polynomial modes | `results/paper/exp1.csv` |
| Fig. 4 and Table 2 | Refinement and dense comparison | `results/paper/exp2.csv` |
| Fig. 5 and Table 3 | State and flux errors on the two manufactured problems | `results/paper/exp3a.csv`, `exp3b.csv` |
| Figs. 6 and 7, Tables 4 to 6 | Recovery errors and paired differences | `reports/paper/accuracy_outcome.csv` |
| Fig. 8 | Conductivity and flux for both signs of seed 940001 at 2% noise | [Field reconstruction](em_hkc/figures.py) |
| Fig. 9 and Table 7 | Pointwise interval containment and width | `reports/paper/uq_summary.csv` |

The [experiment settings](experiments.yaml) give the graphs, subdivisions and sensor positions. For example, to compare the two methods at 2% noise in layout B, select `scene=B`, `noise=0.02` and `comparison=EM_vs_P1` in `accuracy_outcome.csv`. The four rows correspond to conductivity, Robin parameters, state and flux. Errors are fractions. Multiply the paired limits by 100 to read them in percentage points.

Layout B has ten independent seeds at each noise level. The two opposite noise signs for one seed share the same draw. [The comparison](em_hkc/summaries.py) therefore averages the two errors within a seed before forming a paired interval. The [data notes](data/README.md) describe the row and sensor order.
