# Confirmation across splits and seeds: `smoke` profile

All three district splits, seeds [0, 1], design types, test injections fixed per split. Every cell trains on 8 fresh injected copies of the training role except `gnn_raw_single`. Graph networks are M7, up to 50 steps, checkpoint picked by per-type validation AUPRC. `gnn_hand_fresh` adds the hand-built relational features to M7's school nodes.

## Macro AUPRC: mean and spread over split-seed pairs

| method         |   mean |   sd_over_split_seed |   min |   max |
|:---------------|-------:|---------------------:|------:|------:|
| xgb_raw_fresh  |  0.317 |                0.224 | 0.158 | 0.475 |
| gnn_raw_single |  0.031 |                0.003 | 0.029 | 0.033 |
| gnn_raw_fresh  |  0.03  |                0.007 | 0.025 | 0.035 |
| gnn_hand_fresh |  0.61  |                0.037 | 0.584 | 0.636 |
| m9_fresh       |  0.709 |                0.105 | 0.634 | 0.783 |
| m3_fresh       |  0.79  |                0.051 | 0.754 | 0.826 |

## Macro AUPRC by split

| rotation   |   xgb_raw_fresh |   gnn_raw_single |   gnn_raw_fresh |   gnn_hand_fresh |   m9_fresh |   m3_fresh |
|:-----------|----------------:|-----------------:|----------------:|-----------------:|-----------:|-----------:|
| district_0 |           0.317 |            0.031 |            0.03 |             0.61 |      0.709 |       0.79 |

## AUPRC by type

| type           |   xgb_raw_fresh |   gnn_raw_single |   gnn_raw_fresh |   gnn_hand_fresh |   m9_fresh |   m3_fresh |
|:---------------|----------------:|-----------------:|----------------:|-----------------:|-----------:|-----------:|
| cep_ceiling    |           0.625 |            0.028 |           0.009 |            0.417 |      1     |      1     |
| district_copy  |           0.008 |            0.039 |           0.082 |            1     |      1     |      1     |
| level_break    |           0.022 |            0.018 |           0.008 |            0.217 |      0.095 |      0.29  |
| one_year_shock |           0.612 |            0.039 |           0.021 |            0.808 |      0.741 |      0.871 |

## Recall at a 1% false-flag rate by type

| type           |   xgb_raw_fresh |   gnn_raw_single |   gnn_raw_fresh |   gnn_hand_fresh |   m9_fresh |   m3_fresh |
|:---------------|----------------:|-----------------:|----------------:|-----------------:|-----------:|-----------:|
| cep_ceiling    |           1     |                0 |               0 |            1     |      1     |      1     |
| district_copy  |           0     |                0 |               0 |            1     |      1     |      1     |
| level_break    |           0     |                0 |               0 |            0.75  |      0     |      0.5   |
| one_year_shock |           0.875 |                0 |               0 |            0.875 |      0.875 |      1     |
| macro_design   |           0.469 |                0 |               0 |            0.906 |      0.719 |      0.875 |
