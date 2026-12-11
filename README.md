# EM-HKC: exact-Markov Hermite methods on metric graphs

Reproducible Python code and frozen numerical results accompanying **High-order exact-Markov Hermite methods on metric graphs: Nonlinear diffusion and joint inversion**, by Jiaqi Xu and Tao Liu.

The implementation combines exact local Hermite energy blocks, sparse graph assembly, nonlinear diffusion with Robin coupling, continuous coefficient reconstruction, joint parameter estimation, and conditional Gauss–Newton uncertainty quantification.

## Download

The [v1.0.0 release](https://github.com/JiaqiXu7/em-hkc/releases/tag/v1.0.0) contains two archives:

- **`em-hkc-code-v1.0.0.zip`** — numerical source, fixed inputs, configuration, result tables and records, plotting scripts, verification tools, and documentation.
- **`em-hkc-results-v1.0.0.zip`** — the complete saved state/parameter/sensitivity arrays, iteration histories, and dense-reference attempts used by the paper.

Extract both archives into the same directory. Both use the top-level folder `em-hkc/`, so their contents merge automatically. The repository also provides a copy of the code archive.

## Quick start

Python **3.11 or newer** is required. The frozen experiment used Python 3.13.9 on Apple Silicon; dependency versions are recorded in `requirements-lock.txt`.

```sh
unzip em-hkc-code-v1.0.0.zip
unzip em-hkc-results-v1.0.0.zip
cd em-hkc
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python reproduce.py verify
python reproduce.py figures
```

On Windows, activate the environment with `.venv\Scripts\activate`.

`verify` reconstructs the reported fields, errors, paired comparisons and conditional intervals from saved arrays. It also checks the local input collection and saved numerical certificates. Verification performs **zero nonlinear PDE solves and zero MAP fits**. Outputs are written to `verification/latest/`.

`figures` redraws the seven numerical figures as vector PDFs and PNG previews in `figures/`. Their panel layout and typography match the paper figures. Figure-to-data links are listed in `docs/paper_results.csv`.

## Run the full experiment

```sh
python reproduce.py full --run-id full_reproduction
```

This runs implementation checks and all four experiment groups, then writes a new result directory. Full execution includes 190 nonlinear inverse fits and can take substantial time. Use a new run name for each reproduction. The distributed run is `full_final_20261209_205800`.

The direct numerical entry is also available:

```sh
PYTHONPATH=src python -m em_hkc.run \
  --config configs/experiments_final.yaml --profile full \
  --run-id full_reproduction
```

## Experiments and retained results

| Group | Purpose | Successful records / total |
|---|---|---:|
| 1 | Local native-energy stability over the prescribed length scales | 114 / 114 |
| 2 | Sparse scaling and same-model dense equivalence | 14 / 14 |
| 3 | Manufactured forward problems: Kirchhoff and variable-conductivity Robin cases | 32 / 32 |
| 4A | Joint inversion with mixed vertex/interior sensors | 70 / 70 |
| 4B | Joint inversion with interior sensors and antithetic noise pairs | 120 / 120 |
| **Total** | **190 inverse fits and 90 main-method UQ evaluations** | **350 / 350** |

The state order is `alpha_u = 5`, the log-conductivity order is `alpha_theta = 4`, and both endpoint residual derivatives are closed. The complete stabilization factor chain is used in the objective, nonlinear solve and implicit sensitivities. All methods use the fixed coefficient prior `R0` and the original prescribed observations, grids, seeds and noise levels (0.5%, 2%, 5%).

The numerical comparisons retain every outcome. Layout B has lower order-five mean errors in all 12 main-method/P1 cells; 11 paired intervals lie below zero. Layout A has lower means in 9 of 12 cells, with all three Robin-error means slightly higher. The 5% Robin comparison in B has a paired interval crossing zero. Conditional UQ containment and interval width are reported together, including the conductivity undercoverage at 2% noise. See `docs/results.md` and the CSV tables in `reports/`.

## Directory guide

```text
em-hkc/
  reproduce.py                Reader entry: verify | figures | full
  src/em_hkc/                 Local kernels, graph spaces, PDE/MAP/UQ solvers
  configs/                    Final numerical protocol
  inputs/final/               Fixed observations, prior, reference fields and quadrature
  results/full_final_.../     Frozen records, tables and raw arrays
  reports/full_final_.../     Paired comparisons, UQ summaries and failure records
  scripts/                    Verification and paper-figure generation
  verification/               Algebra checks and saved-array certificates
  docs/                       Result overview, implementation map and figure index
```

## Implementation and provenance

`docs/implementation.md` maps the main numerical components to source files. The release adapts paths and command-line entry points for independent use. Machine-specific command strings were replaced by portable commands, and the corresponding input metadata identity was updated. Numerical arrays, scientific record values, observations, prior matrices, seeds and experimental settings are preserved. The original run identities remain in the saved result records as provenance.

The release was verified after extracting both archives into a separate directory. It includes the initial dense-reference failures and their higher-precision resolution. No full experiment was rerun for packaging.

## Citation

Use `CITATION.cff` for software metadata and cite the associated paper when using the method or numerical results. Questions and reproducibility reports can be submitted through this repository's Issues page.
