# The two sensor layouts

Each row of `y` contains both loads, with the first load occupying the first half of the row. Within a load, the interior points follow the edge numbering in [Table 1](../experiments.yaml). Positions are fractions of the edge length.

| Layout | Rows | Entries per load | Sensor order |
|---|---:|---:|---|
| A | 30 | 52 | All ten vertices, then 0.23, 0.51 and 0.79 on each edge |
| B | 60 | 56 | 0.13, 0.37, 0.63 and 0.87 on each edge |

## The two columns of Figure 6

From the repository root, select the positive and negative draws for the first pair at 2% noise.

```python
import numpy as np

with np.load("data/observations_B.npz") as obs:
    pair = (obs["seed"] == 940001) & (obs["noise"] == 0.02)
    for i in np.flatnonzero(pair):
        first, second = np.split(obs["y"][i], 2)
        print(obs["sign"][i], first.shape, second.shape)
```

The two rows share the same noiseless observations. For each method we compute the two errors separately and average them within a pair. This gives ten independent values per noise level in Table 5. In Table 6, the ten independent draws in layout A each contribute one error per method.

`sigma` is the relative noise level times the root mean square of the clean observations. In both files, `y = clean + sigma * standard_normal` for a single row. The sign is already included in `standard_normal`.

## Field evaluation

The two methods use the same 7,168 weighted points per load in `common_evaluation.npz`. The reference fluxes are in `flux_reference.npz`. The 108 conductivity queries and four Robin values in Table 8 use the common prior factor in `prior_factor.npz`. The anchor locations and variance scale are in `frozen_prior.json`.

[`kernel.py`](../em_hkc/kernel.py) reads the local energy and reconstruction coefficients from `kernel.npz`. Each coefficient has a high and a low part for double-double arithmetic.
