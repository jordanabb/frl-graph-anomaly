# Confirmation across splits and seeds: `dev` profile

All three district splits, seeds [0, 1], design types, test injections fixed per split. Every cell trains on 8 fresh injected copies of the training role except `gnn_raw_single`. Graph networks are M7, up to 800 steps, checkpoint picked by per-type validation AUPRC. `gnn_hand_fresh` adds the hand-built relational features to M7's school nodes.

## Macro AUPRC: mean and spread over split-seed pairs

| method         |   mean |   sd_over_split_seed |   min |   max |
|:---------------|-------:|---------------------:|------:|------:|
| xgb_raw_fresh  |  0.474 |                0.06  | 0.373 | 0.547 |
| gnn_raw_single |  0.511 |                0.038 | 0.446 | 0.552 |
| gnn_raw_fresh  |  0.706 |                0.061 | 0.59  | 0.755 |
| gnn_hand_fresh |  0.768 |                0.025 | 0.732 | 0.798 |
| m9_fresh       |  0.767 |                0.018 | 0.741 | 0.796 |
| m3_fresh       |  0.825 |                0.023 | 0.801 | 0.852 |

## Macro AUPRC by split

| rotation   |   xgb_raw_fresh |   gnn_raw_single |   gnn_raw_fresh |   gnn_hand_fresh |   m9_fresh |   m3_fresh |
|:-----------|----------------:|-----------------:|----------------:|-----------------:|-----------:|-----------:|
| district_0 |           0.472 |            0.479 |           0.643 |            0.765 |      0.749 |      0.801 |
| district_1 |           0.491 |            0.548 |           0.743 |            0.789 |      0.786 |      0.851 |
| district_2 |           0.46  |            0.506 |           0.731 |            0.75  |      0.765 |      0.822 |

## AUPRC by type

| type           |   xgb_raw_fresh |   gnn_raw_single |   gnn_raw_fresh |   gnn_hand_fresh |   m9_fresh |   m3_fresh |
|:---------------|----------------:|-----------------:|----------------:|-----------------:|-----------:|-----------:|
| cep_ceiling    |           0.897 |            0.723 |           0.883 |            0.895 |      0.911 |      0.957 |
| district_copy  |           0.101 |            0.415 |           0.837 |            0.919 |      0.973 |      0.971 |
| level_break    |           0.225 |            0.096 |           0.196 |            0.286 |      0.273 |      0.385 |
| near_zero_run  |           0.877 |            0.929 |           0.981 |            0.985 |      0.987 |      0.996 |
| one_year_shock |           0.272 |            0.393 |           0.632 |            0.755 |      0.69  |      0.816 |

## Recall at a 1% false-flag rate by type

| type           |   xgb_raw_fresh |   gnn_raw_single |   gnn_raw_fresh |   gnn_hand_fresh |   m9_fresh |   m3_fresh |
|:---------------|----------------:|-----------------:|----------------:|-----------------:|-----------:|-----------:|
| cep_ceiling    |           0.953 |            0.834 |           0.935 |            0.968 |      0.982 |      0.986 |
| district_copy  |           0.06  |            0.369 |           0.834 |            0.926 |      0.981 |      0.974 |
| level_break    |           0.284 |            0.154 |           0.313 |            0.431 |      0.383 |      0.464 |
| near_zero_run  |           0.861 |            0.927 |           0.988 |            0.988 |      0.992 |      0.999 |
| one_year_shock |           0.284 |            0.429 |           0.669 |            0.767 |      0.77  |      0.839 |
| macro_design   |           0.488 |            0.543 |           0.748 |            0.816 |      0.822 |      0.853 |
