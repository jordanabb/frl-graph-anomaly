# Features, learner, or graph: `dev` profile

Every cell is fitted on the same injections and scored on the same test injections, using the course report's splits and the design types. Neural cells train for up to 2000 full-graph steps and keep the step with the best validation AUPRC.

| cell | learner | inputs |
|---|---|---|
| xgb_raw | XGBoost | the 18 raw features a graph network's school node sees |
| m3 | XGBoost | hand-built relational features |
| m9 | XGBoost | raw features plus 1- and 2-hop graph aggregates |
| mlp_m3 | MLP, no graph | hand-built relational features |
| gnn_raw | M7 graph network | raw node features |
| gnn_m3 | M7 graph network | raw plus hand-built relational features |
| hgt_raw | M11 graph network | raw node features |

## AUPRC

| type           |   xgb_raw |    m3 |    m9 |   mlp_m3 |   gnn_raw |   gnn_m3 |   hgt_raw |
|:---------------|----------:|------:|------:|---------:|----------:|---------:|----------:|
| cep_ceiling    |     0.974 | 0.909 | 0.923 |    0.738 |     0.607 |    0.667 |     0.506 |
| district_copy  |     0.109 | 0.969 | 0.958 |    0.889 |     0.471 |    0.839 |     0.831 |
| level_break    |     0.153 | 0.142 | 0.097 |    0.039 |     0.046 |    0.055 |     0.056 |
| near_zero_run  |     0.821 | 0.976 | 0.884 |    0.995 |     0.876 |    0.945 |     0.549 |
| one_year_shock |     0.346 | 0.716 | 0.533 |    0.513 |     0.343 |    0.513 |     0.234 |
| macro_design   |     0.481 | 0.742 | 0.679 |    0.635 |     0.469 |    0.604 |     0.435 |

## Recall at a 1% false-flag rate

| type           |   xgb_raw |    m3 |    m9 |   mlp_m3 |   gnn_raw |   gnn_m3 |   hgt_raw |
|:---------------|----------:|------:|------:|---------:|----------:|---------:|----------:|
| cep_ceiling    |     0.989 | 1     | 1     |    0.917 |     0.833 |    0.876 |     0.821 |
| district_copy  |     0.073 | 0.967 | 0.957 |    0.867 |     0.443 |    0.859 |     0.827 |
| level_break    |     0.186 | 0.238 | 0.125 |    0.116 |     0.108 |    0.186 |     0.116 |
| near_zero_run  |     0.785 | 1     | 0.933 |    0.998 |     0.931 |    0.979 |     0.579 |
| one_year_shock |     0.354 | 0.797 | 0.556 |    0.595 |     0.448 |    0.637 |     0.34  |
| macro_design   |     0.477 | 0.8   | 0.714 |    0.699 |     0.553 |    0.707 |     0.537 |

## Step with the best validation AUPRC

| method   |   district_0 |
|:---------|-------------:|
| gnn_m3   |          350 |
| gnn_raw  |         1850 |
| hgt_raw  |          825 |
| mlp_m3   |          225 |
