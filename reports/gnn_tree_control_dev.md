# Tree models with fresh injected copies: `dev` profile

Control for the `fresh_errors` fix in `reports/gnn_fixes_dev.md`. Each tree model is trained on one injected copy of the training role, then on the same 8 copies the graph network cycled through. Same split, validation data, and test injections.

## AUPRC

| type           |   xgb_raw |   xgb_raw_fresh |    m3 |   m3_fresh |    m9 |   m9_fresh |
|:---------------|----------:|----------------:|------:|-----------:|------:|-----------:|
| cep_ceiling    |     0.974 |           0.94  | 0.909 |      0.996 | 0.923 |      0.982 |
| district_copy  |     0.109 |           0.113 | 0.969 |      0.975 | 0.958 |      0.979 |
| level_break    |     0.153 |           0.103 | 0.142 |      0.214 | 0.097 |      0.139 |
| near_zero_run  |     0.821 |           0.885 | 0.976 |      1     | 0.884 |      0.997 |
| one_year_shock |     0.346 |           0.25  | 0.716 |      0.82  | 0.533 |      0.688 |
| macro_design   |     0.481 |           0.458 | 0.742 |      0.801 | 0.679 |      0.757 |

## Recall at a 1% false-flag rate

| type           |   xgb_raw |   xgb_raw_fresh |    m3 |   m3_fresh |    m9 |   m9_fresh |
|:---------------|----------:|----------------:|------:|-----------:|------:|-----------:|
| cep_ceiling    |     0.989 |           0.979 | 1     |      1     | 1     |      1     |
| district_copy  |     0.073 |           0.039 | 0.967 |      0.97  | 0.957 |      0.977 |
| level_break    |     0.186 |           0.125 | 0.238 |      0.264 | 0.125 |      0.212 |
| near_zero_run  |     0.785 |           0.86  | 1     |      1     | 0.933 |      1     |
| one_year_shock |     0.354 |           0.236 | 0.797 |      0.807 | 0.556 |      0.731 |
| macro_design   |     0.477 |           0.448 | 0.8   |      0.808 | 0.714 |      0.784 |
