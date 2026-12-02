# Fixes for the graph network: `smoke` profile

M7 on raw node features, up to 50 full-graph steps, the course report's district split, design types. Each variant changes one thing from `base`, except `all_fixes`. `select_by_type` picks the checkpoint by the mean of per-type validation AUPRC instead of pooled validation AUPRC, and every later variant keeps that. `fresh_errors` cycles through 8 independently injected copies of the training role. `series_edges` links every pair of a school's years. Compare with `reports/gnn_decompose_dev.md`, where M3 scores 0.742 and the MLP on hand-built features 0.635 on the same split.

## AUPRC

| type           |   base |   select_by_type |   balanced_loss |   fresh_errors |   series_edges |   no_lockstep |   all_fixes |
|:---------------|-------:|-----------------:|----------------:|---------------:|---------------:|--------------:|------------:|
| cep_ceiling    |  0.05  |            0.05  |           0.067 |          0.014 |          0.1   |         0.143 |       0.5   |
| district_copy  |  0.007 |            0.007 |           0.009 |          0.055 |          0.006 |         0.006 |       0.005 |
| level_break    |  0.007 |            0.007 |           0.008 |          0.008 |          0.007 |         0.008 |       0.013 |
| one_year_shock |  0.053 |            0.053 |           0.056 |          0.025 |          0.072 |         0.193 |       0.261 |
| macro_design   |  0.029 |            0.029 |           0.035 |          0.025 |          0.046 |         0.088 |       0.195 |

## Recall at a 1% false-flag rate

| type           |   base |   select_by_type |   balanced_loss |   fresh_errors |   series_edges |   no_lockstep |   all_fixes |
|:---------------|-------:|-----------------:|----------------:|---------------:|---------------:|--------------:|------------:|
| cep_ceiling    |      0 |                0 |               0 |              0 |              0 |         0     |       1     |
| district_copy  |      0 |                0 |               0 |              0 |              0 |         0     |       0     |
| level_break    |      0 |                0 |               0 |              0 |              0 |         0     |       0     |
| one_year_shock |      0 |                0 |               0 |              0 |              0 |         0.25  |       0.5   |
| macro_design   |      0 |                0 |               0 |              0 |              0 |         0.062 |       0.375 |

## Training

| variant        |   best_step |   minutes |
|:---------------|------------:|----------:|
| base           |          50 |       0.1 |
| select_by_type |          50 |       0   |
| balanced_loss  |          50 |       0   |
| fresh_errors   |          50 |       0   |
| series_edges   |          50 |       0.1 |
| no_lockstep    |          50 |       0   |
| all_fixes      |          50 |       0.1 |

## Probe: R² of a linear read-out of hand-built features on test schools

Read-outs are fitted on training schools. `raw features` is the floor: what the node knew before any message passing.

| target                  |   ('all_fixes', 'embedding') |   ('all_fixes', 'raw features') |   ('base', 'embedding') |   ('base', 'raw features') |
|:------------------------|-----------------------------:|--------------------------------:|------------------------:|---------------------------:|
| dev_district_loo        |                        0.497 |                           0.54  |                  -0.04  |                      0.54  |
| dev_neighbors           |                        0.316 |                          -0.382 |                   0.464 |                     -0.382 |
| dev_own_other_median    |                        0.208 |                           0.363 |                   0.236 |                      0.363 |
| dev_own_prev            |                        0.376 |                          -0.15  |                   0.391 |                     -0.15  |
| dev_state_excl_district |                       -0.057 |                          -0.016 |                  -1.003 |                     -0.016 |
| district_sd             |                       -0.108 |                          -0.236 |                   0.047 |                     -0.236 |
| district_tie_share      |                       -0.151 |                          -0.604 |                  -0.257 |                     -0.604 |
| district_zero_share     |                       -0.079 |                          -0.336 |                  -0.033 |                     -0.336 |
| robust_z                |                        0.324 |                           0.382 |                   0.309 |                      0.382 |
| split_shift             |                       -1.299 |                          -0.982 |                  -1.229 |                     -0.982 |
