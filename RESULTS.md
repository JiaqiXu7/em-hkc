# Frozen numerical results

Run: `full_final_20261209_205800`. Errors below are dimensionless relative norms. Paired intervals use ten independent seeds in A and ten independent sign-pair error averages in B. Every prescribed noise level and order control is retained.

## Complete paired comparisons

| scene   |   noise | comparison       | metric   |    main_mean |   reference_mean |   paired_95_lower |   paired_95_upper | outcome     |
|:--------|--------:|:-----------------|:---------|-------------:|-----------------:|------------------:|------------------:|:------------|
| A       |   0.005 | EM_vs_P1         | Ea       | 0.061170983  |     0.069579412  |    -0.013753546   |    -0.0030633125  | mean_better |
| A       |   0.005 | EM_vs_P1         | Egamma   | 0.016244083  |     0.01609202   |    -0.0011862777  |     0.0014904023  | mean_worse  |
| A       |   0.005 | EM_vs_P1         | Eu       | 0.002619478  |     0.003450686  |    -0.00091627305 |    -0.00074614308 | mean_better |
| A       |   0.005 | EM_vs_P1         | Eq       | 0.020984693  |     0.17417155   |    -0.15613947    |    -0.15023424    | mean_better |
| A       |   0.005 | alpha5_vs_alpha4 | Ea       | 0.061170983  |     0.061224612  |    -0.00010367487 |    -3.5828463e-06 | mean_better |
| A       |   0.005 | alpha5_vs_alpha4 | Egamma   | 0.016244083  |     0.01621686   |    -6.4707772e-05 |     0.00011915332 | mean_worse  |
| A       |   0.005 | alpha5_vs_alpha4 | Eu       | 0.002619478  |     0.0026199259 |    -1.4512011e-06 |     5.5538135e-07 | mean_better |
| A       |   0.005 | alpha5_vs_alpha4 | Eq       | 0.020984693  |     0.021009532  |    -5.4459506e-05 |     4.781731e-06  | mean_better |
| A       |   0.02  | EM_vs_P1         | Ea       | 0.18701876   |     0.19046685   |    -0.0054925425  |    -0.0014036507  | mean_better |
| A       |   0.02  | EM_vs_P1         | Egamma   | 0.059475997  |     0.05920713   |    -0.001276159   |     0.001813893   | mean_worse  |
| A       |   0.02  | EM_vs_P1         | Eu       | 0.0090300624 |     0.0092806451 |    -0.00034344117 |    -0.00015772416 | mean_better |
| A       |   0.02  | EM_vs_P1         | Eq       | 0.069233013  |     0.1862677    |    -0.1235929     |    -0.11047647    | mean_better |
| A       |   0.05  | EM_vs_P1         | Ea       | 0.27554165   |     0.27738652   |    -0.0035637669  |    -0.00012597607 | mean_better |
| A       |   0.05  | EM_vs_P1         | Egamma   | 0.13801504   |     0.13722431   |    -0.00045852149 |     0.0020399969  | mean_worse  |
| A       |   0.05  | EM_vs_P1         | Eu       | 0.016675501  |     0.016765945  |    -0.00020645092 |     2.5561387e-05 | mean_better |
| A       |   0.05  | EM_vs_P1         | Eq       | 0.12735764   |     0.2147141    |    -0.094404676   |    -0.080308254   | mean_better |
| B       |   0.005 | EM_vs_P1         | Ea       | 0.05713483   |     0.21784812   |    -0.16411903    |    -0.15730755    | mean_better |
| B       |   0.005 | EM_vs_P1         | Egamma   | 0.018387484  |     0.068753113  |    -0.054570085   |    -0.046161174   | mean_better |
| B       |   0.005 | EM_vs_P1         | Eu       | 0.0024898262 |     0.010495691  |    -0.0081772536  |    -0.0078344753  | mean_better |
| B       |   0.005 | EM_vs_P1         | Eq       | 0.017203408  |     0.32699697   |    -0.31216383    |    -0.30742328    | mean_better |
| B       |   0.02  | EM_vs_P1         | Ea       | 0.17624721   |     0.2581107    |    -0.084931917   |    -0.078795065   | mean_better |
| B       |   0.02  | EM_vs_P1         | Egamma   | 0.051347107  |     0.080459586  |    -0.03578262    |    -0.022442337   | mean_better |
| B       |   0.02  | EM_vs_P1         | Eu       | 0.0087950885 |     0.013704097  |    -0.0052338419  |    -0.004584176   | mean_better |
| B       |   0.02  | EM_vs_P1         | Eq       | 0.061982973  |     0.34312881   |    -0.2864043     |    -0.27588738    | mean_better |
| B       |   0.05  | EM_vs_P1         | Ea       | 0.26285502   |     0.31428124   |    -0.058590134   |    -0.044262312   | mean_better |
| B       |   0.05  | EM_vs_P1         | Egamma   | 0.13454337   |     0.13501367   |    -0.012574717   |     0.01163412    | mean_better |
| B       |   0.05  | EM_vs_P1         | Eu       | 0.016485018  |     0.019216937  |    -0.0031468962  |    -0.0023169408  | mean_better |
| B       |   0.05  | EM_vs_P1         | Eq       | 0.10964504   |     0.3564308    |    -0.25295307    |    -0.24061846    | mean_better |

## Conditional uncertainty

The nominal pointwise level is 95%. Conductivity containment and Robin-parameter containment are reported with the mean physical interval widths.

| scene   |   noise |   fits |   a_containment |   gamma_containment |   a_mean_interval_width |   gamma_mean_interval_width |
|:--------|--------:|-------:|----------------:|--------------------:|------------------------:|----------------------------:|
| A       |   0.005 |     10 |      0.93611111 |              0.9    |              0.27371389 |                 0.075358858 |
| A       |   0.02  |     10 |      0.86574074 |              0.925  |              0.68947354 |                 0.28926288  |
| A       |   0.05  |     10 |      0.90277778 |              0.95   |              1.2259195  |                 0.70065075  |
| B       |   0.005 |     20 |      0.9587963  |              0.975  |              0.27577008 |                 0.11089507  |
| B       |   0.02  |     20 |      0.87731481 |              1      |              0.68013481 |                 0.34892754  |
| B       |   0.05  |     20 |      0.91064815 |              0.9625 |              1.1843275  |                 0.80998391  |

## Computation and attempts

Per-fit timing, iteration counts and final-state checks are stored in the scientific records and raw result arrays. `failure_register.csv` retains the initial dense-reference attempts; the formal records include the resolved high-precision comparisons.
