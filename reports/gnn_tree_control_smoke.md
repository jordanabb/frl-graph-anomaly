# Tree models with fresh injected copies: `smoke` profile

Control for the `fresh_errors` fix in `reports/gnn_fixes_smoke.md`. Each tree model is trained on one injected copy of the training role, then on the same 8 copies the graph network cycled through. Same split, validation data, and test injections.

## AUPRC

| type           |   xgb_raw |   xgb_raw_fresh |    m3 |   m3_fresh |    m9 |   m9_fresh |
|:---------------|----------:|----------------:|------:|-----------:|------:|-----------:|
| cep_ceiling    |     0.5   |           1     | 0.25  |      1     | 0.25  |      1     |
| district_copy  |     0.009 |           0.009 | 1     |      1     | 1     |      1     |
| level_break    |     0.014 |           0.038 | 0.4   |      0.417 | 0.192 |      0.133 |
| one_year_shock |     0.715 |           0.854 | 0.389 |      0.888 | 0.537 |      1     |
| macro_design   |     0.31  |           0.475 | 0.51  |      0.826 | 0.495 |      0.783 |

## Recall at a 1% false-flag rate

| type           |   xgb_raw |   xgb_raw_fresh |    m3 |   m3_fresh |    m9 |   m9_fresh |
|:---------------|----------:|----------------:|------:|-----------:|------:|-----------:|
| cep_ceiling    |     1     |             1   | 1     |          1 | 1     |       1    |
| district_copy  |     0     |             0   | 1     |          1 | 1     |       1    |
| level_break    |     0     |             0   | 1     |          1 | 0.5   |       0    |
| one_year_shock |     0.75  |             1   | 0.75  |          1 | 0.75  |       1    |
| macro_design   |     0.438 |             0.5 | 0.938 |          1 | 0.812 |       0.75 |
