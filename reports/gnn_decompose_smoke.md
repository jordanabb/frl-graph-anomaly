# Features, learner, or graph: `smoke` profile

Every cell is fitted on the same injections and scored on the same test injections, using the course report's splits and the design types. Neural cells train for up to 50 full-graph steps and keep the step with the best validation AUPRC.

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
| cep_ceiling    |     0.5   | 0.25  | 0.25  |    0.028 |     0.045 |    0.143 |     0.004 |
| district_copy  |     0.009 | 1     | 1     |    1     |     0.007 |    0.833 |     1     |
| level_break    |     0.014 | 0.4   | 0.192 |    0.01  |     0.007 |    0.006 |     0.026 |
| one_year_shock |     0.715 | 0.389 | 0.537 |    0.695 |     0.052 |    0.854 |     0.021 |
| state_zero     |     1     | 0.995 | 0.957 |    1     |     1     |    1     |     0.8   |
| macro_design   |     0.448 | 0.607 | 0.587 |    0.547 |     0.222 |    0.567 |     0.37  |

## Recall at a 1% false-flag rate

| type           |   xgb_raw |   m3 |   m9 |   mlp_m3 |   gnn_raw |   gnn_m3 |   hgt_raw |
|:---------------|----------:|-----:|-----:|---------:|----------:|---------:|----------:|
| cep_ceiling    |      1    | 1    | 1    |     0    |       0   |      0   |     0     |
| district_copy  |      0    | 1    | 1    |     1    |       0   |      1   |     1     |
| level_break    |      0    | 1    | 0.5  |     0    |       0   |      0   |     0     |
| one_year_shock |      0.75 | 0.75 | 0.75 |     0.75 |       0   |      1   |     0     |
| state_zero     |      1    | 1    | 1    |     1    |       1   |      1   |     0.88  |
| macro_design   |      0.55 | 0.95 | 0.85 |     0.55 |       0.2 |      0.6 |     0.376 |

## Step with the best validation AUPRC

| method   |   district_0 |   state_48 |
|:---------|-------------:|-----------:|
| gnn_m3   |           50 |         50 |
| gnn_raw  |           50 |         25 |
| hgt_raw  |           25 |         50 |
| mlp_m3   |           50 |         50 |
