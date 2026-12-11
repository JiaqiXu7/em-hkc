# EM-HKC: exact-Markov Hermite methods on metric graphs

Python implementation accompanying **High-order exact-Markov Hermite methods on metric graphs: Nonlinear diffusion and joint inversion**, by Jiaqi Xu and Tao Liu.

## Download and install

Download **em-hkc-code-v1.0.0.zip** from the [release page](https://github.com/JiaqiXu7/em-hkc/releases/tag/v1.0.0), or use the copy in this repository. It contains the numerical code, configuration, required input data, precomputed local kernel coefficients, plotting scripts, and this guide.

Python 3.11 or newer is required; the original numerical environment used Python 3.13.9. The dependency versions are listed in `requirements-lock.txt`.

```sh
unzip em-hkc-code-v1.0.0.zip
cd em-hkc
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python reproduce.py check-inputs
```

On Windows, activate with `.venv\Scripts\activate`.

## Reproduce the experiments

```sh
python reproduce.py full --run-id full_reproduction
python reproduce.py figures --run-id full_reproduction
```

The first command runs numerical validation and the four experiment groups. Outputs are saved under `results/full_reproduction/` and `reports/full_reproduction/`. The second command creates the seven numerical figures under `figures/full_reproduction/`.

Full execution includes 190 nonlinear inverse fits and can take substantial time. Choose a new run name for each independent reproduction. Saved outputs from a completed run can be reused for figure generation.

The direct numerical entry is:

```sh
PYTHONPATH=src python -m em_hkc.run --config configs/experiments_final.yaml --profile full --run-id full_reproduction
```

## What is included

- `src/em_hkc/`: stable local energy construction, complete graph jets, nonlinear state solver, same-model dense reference, P1 baseline, joint inversion, final implicit sensitivities, and conditional Gauss–Newton UQ.
- `src/em_hkc/data/`: precomputed high-precision local kernel coefficients used by the implementation.
- `configs/experiments_final.yaml`: the paper's fixed-prior four-group protocol.
- `inputs/final/`: prescribed observations, common quadrature points, reference fields, graph definitions, parameter layout, and the fixed prior factor required to run the protocol.
- `scripts/`: input checks and numerical figure generation.
- `verification/algebra/`: finite algebra checks used by full-run validation.
- `docs/implementation.md`: numerical component-to-source map.

The main state order is 5, the log-conductivity order is 4, and both endpoint residual derivatives are closed. The full stabilization factor chain is retained. The two observation layouts, all three noise levels (0.5%, 2%, 5%), prescribed seeds, and fixed prior R0 follow the paper configuration. Generated output includes every prescribed error measure and conditional interval summary.

## Input data and reproducibility

The provided inputs are the deterministic input collection for the final study. Keeping these small inputs together with the source lets readers use the same observations, quadrature, reference fields, prior matrix and kernel coefficients. Runtime paths and command-line interfaces have been adapted for a standalone directory. Machine-specific invocation metadata uses portable commands.

The distributed input collection passes `check-inputs`; numerical figure scripts were checked against the local final study. Packaging preserves the mathematical settings and the input array values.

## Citation

Citation metadata is provided in `CITATION.cff`. Please cite the associated paper when using the method or code. Reproducibility questions can be submitted through this repository's Issues page.
