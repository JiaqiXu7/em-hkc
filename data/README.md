# Observation vectors

Each row of `observations_A.npz` or `observations_B.npz` is a complete two-load experiment. The first half of `y` belongs to load 1 and the second half to load 2. Within each half, edge points follow the edge order in [experiments.yaml](../experiments.yaml).

| Layout | Rows | Sensors per load | Order |
| --- | ---: | ---: | --- |
| A | 30 | 52 | Ten vertices, then three positions per edge at 0.23, 0.51 and 0.79 of the edge length |
| B | 60 | 56 | Four positions per edge at 0.13, 0.37, 0.63 and 0.87 of the edge length |

To inspect the pair used in Fig. 8, run this from the repository root.

```python
import numpy as np

with np.load("data/observations_B.npz") as obs:
    pair = (obs["seed"] == 940001) & (obs["noise"] == 0.02)
    for i in np.flatnonzero(pair):
        load_1, load_2 = np.split(obs["y"][i], 2)
        print(obs["sign"][i], load_1.shape, load_2.shape)
```

`noise` is relative to the root mean square of the clean observations. The row satisfies `y = clean + sigma * standard_normal`. In B, `standard_normal` already includes the sign. In A, a seed uses the same standardized vector at each noise level.

The code evaluates state and flux errors at the 7,168 weighted points in `common_evaluation.npz`. The reference fluxes for the two loads are in `flux_reference.npz`. The order-four log-conductivity and four log-Robin coefficients share the triangular prior factor in `prior_factor.npz`. Its 108 evaluation locations and scale are recorded in `frozen_prior.json`.

`kernel.npz` stores the local factors and reconstruction coefficients used by [kernel.py](../em_hkc/kernel.py). The two parts of each coefficient are used together in double-double arithmetic.
