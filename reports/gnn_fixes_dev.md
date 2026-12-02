# Fixes for the graph network: `dev` profile

M7 on raw node features, up to 800 full-graph steps, the course report's district split, design types. Each variant changes one thing from `base`, except `all_fixes`. `select_by_type` picks the checkpoint by the mean of per-type validation AUPRC instead of pooled validation AUPRC, and every later variant keeps that. `fresh_errors` cycles through 8 independently injected copies of the training role. `series_edges` links every pair of a school's years. Compare with `reports/gnn_decompose_dev.md`, where M3 scores 0.742 and the MLP on hand-built features 0.635 on the same split.

## AUPRC

| type           |   base |   select_by_type |   balanced_loss |   fresh_errors |   series_edges |   no_lockstep |   all_fixes |
|:---------------|-------:|-----------------:|----------------:|---------------:|---------------:|--------------:|------------:|
| cep_ceiling    |  0.567 |            0.689 |           0.758 |          0.954 |          0.772 |         0.83  |       0.898 |
| district_copy  |  0.425 |            0.382 |           0.482 |          0.908 |          0.514 |         0.443 |       0.78  |
| level_break    |  0.039 |            0.031 |           0.052 |          0.103 |          0.049 |         0.045 |       0.12  |
| near_zero_run  |  0.845 |            0.879 |           0.936 |          0.975 |          0.915 |         0.904 |       0.941 |
| one_year_shock |  0.289 |            0.249 |           0.368 |          0.538 |          0.321 |         0.36  |       0.498 |
| macro_design   |  0.433 |            0.446 |           0.519 |          0.696 |          0.514 |         0.516 |       0.647 |

## Recall at a 1% false-flag rate

| type           |   base |   select_by_type |   balanced_loss |   fresh_errors |   series_edges |   no_lockstep |   all_fixes |
|:---------------|-------:|-----------------:|----------------:|---------------:|---------------:|--------------:|------------:|
| cep_ceiling    |  0.853 |            0.82  |           0.899 |          0.989 |          0.899 |         0.889 |       0.989 |
| district_copy  |  0.358 |            0.318 |           0.396 |          0.939 |          0.474 |         0.369 |       0.826 |
| level_break    |  0.122 |            0.067 |           0.131 |          0.221 |          0.099 |         0.096 |       0.238 |
| near_zero_run  |  0.9   |            0.817 |           0.964 |          0.995 |          0.928 |         0.9   |       0.998 |
| one_year_shock |  0.396 |            0.245 |           0.434 |          0.637 |          0.326 |         0.42  |       0.609 |
| macro_design   |  0.526 |            0.454 |           0.565 |          0.756 |          0.545 |         0.535 |       0.732 |

## Training

| variant        |   best_step |   minutes |
|:---------------|------------:|----------:|
| base           |         700 |       4.1 |
| select_by_type |         225 |       3.2 |
| balanced_loss  |         775 |       3.3 |
| fresh_errors   |         475 |       3.4 |
| series_edges   |         225 |       5.7 |
| no_lockstep    |         175 |       5.3 |
| all_fixes      |         550 |       5.2 |

## Probe: R² of a linear read-out of hand-built features on test schools

Read-outs are fitted on training schools. `raw features` is the floor: what the node knew before any message passing.

| target                  |   ('all_fixes', 'embedding') |   ('all_fixes', 'raw features') |   ('base', 'embedding') |   ('base', 'raw features') |
|:------------------------|-----------------------------:|--------------------------------:|------------------------:|---------------------------:|
| dev_district_loo        |                        0.546 |                           0.538 |                   0.321 |                      0.538 |
| dev_neighbors           |                        0.385 |                          -0.008 |                   0.234 |                     -0.008 |
| dev_own_other_median    |                        0.728 |                           0.43  |                   0.566 |                      0.43  |
| dev_own_prev            |                        0.322 |                          -0.035 |                   0.217 |                     -0.035 |
| dev_state_excl_district |                        0.851 |                           0.866 |                   0.73  |                      0.866 |
| district_sd             |                        0.248 |                          -0.236 |                  -0.159 |                     -0.236 |
| district_tie_share      |                        0.347 |                           0.021 |                  -0.074 |                      0.021 |
| district_zero_share     |                        0.292 |                           0.313 |                   0.013 |                      0.313 |
| robust_z                |                        0.504 |                           0.272 |                   0.289 |                      0.272 |
| split_shift             |                       -0.544 |                          -0.626 |                  -0.649 |                     -0.626 |
