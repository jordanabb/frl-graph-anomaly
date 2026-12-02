# Detection of every known error type: `smoke` profile

States TX, WV, 1 folds, 1 injection draws. All 14 known types are unlocked for training (decision D9). Only detection counts; naming the type does not. `m13` has a softmax head over `none` and every type, scored as 1 - P(none). `m3t` is binary on the same features, and `m3` is binary on the original features, all trained on the same injections. `m4` is the label-free reference. `rank_mean` and `rank_max` combine percentile ranks of m3t and m4 without fitting, and `stack` is a logistic regression over the logits of m3t, m13, and m4, fitted on validation injections. School, district, and county types hold out districts; state-year types leave a state out. Unit-wide types are injected at rate multiplier 2.

## AUPRC

| type                  |   m13 |    m3 |   m3t |    m4 |   rank_max_m3t_m4 |   rank_mean_m3t_m4 |   stack |
|:----------------------|------:|------:|------:|------:|------------------:|-------------------:|--------:|
| state_zero            | 1     | 1     | 0.993 | 0.999 |             1     |              1     |   1     |
| one_year_shock        | 0.117 | 0.233 | 0.096 | 0.133 |             0.097 |              0.158 |   0.11  |
| level_break           | 0.267 | 1     | 1     | 0.106 |             1     |              0.5   |   0.583 |
| cep_ceiling           | 0.142 | 0.17  | 0.186 | 0.03  |             0.081 |              0.079 |   0.171 |
| scrambled_state_year  | 0.272 | 0.4   | 0.38  | 0.772 |             0.714 |              0.714 |   0.738 |
| coarsening            | 0.154 | 0.196 | 0.224 | 0.116 |             0.178 |              0.194 |   0.18  |
| sector_state_year     | 0.203 | 0.076 | 0.136 | 0.041 |             0.051 |              0.089 |   0.123 |
| regional_shift        | 0.333 | 0.322 | 0.24  | 0.623 |             0.4   |              0.436 |   0.567 |
| carry_forward         | 0.039 | 0.008 | 0.05  | 0.008 |             0.017 |              0.017 |   0.046 |
| reduced_dropped       | 0.559 | 0.54  | 0.309 | 0.012 |             0.274 |              0.054 |   0.124 |
| within_district_swap  | 0.011 | 0.017 | 0.016 | 0.028 |             0.023 |              0.026 |   0.021 |
| scale_error           | 0.725 | 0.719 | 0.373 | 0.151 |             0.361 |              0.4   |   0.434 |
| macro_known           | 0.318 | 0.39  | 0.334 | 0.252 |             0.35  |              0.306 |   0.342 |
| macro_design          | 0.381 | 0.601 | 0.569 | 0.317 |             0.544 |              0.434 |   0.466 |
| macro_formerly_locked | 0.287 | 0.285 | 0.216 | 0.219 |             0.252 |              0.241 |   0.279 |

## Recall at a 1% false-flag rate

| type                  |   m13 |    m3 |   m3t |    m4 |   rank_max_m3t_m4 |   rank_mean_m3t_m4 |   stack |
|:----------------------|------:|------:|------:|------:|------------------:|-------------------:|--------:|
| state_zero            | 1     | 1     | 1     | 1     |             1     |              1     |   1     |
| one_year_shock        | 0     | 0.25  | 0     | 0     |             0     |              0     |   0     |
| level_break           | 0     | 1     | 1     | 0     |             1     |              1     |   1     |
| cep_ceiling           | 0     | 0     | 0     | 0     |             0     |              0     |   0     |
| scrambled_state_year  | 0.172 | 0.345 | 0.207 | 0.586 |             0.586 |              0.69  |   0.552 |
| coarsening            | 0.082 | 0.082 | 0.082 | 0     |             0.082 |              0.082 |   0.082 |
| sector_state_year     | 0.143 | 0     | 0.286 | 0     |             0     |              0     |   0.286 |
| regional_shift        | 0.2   | 0.4   | 0     | 0.6   |             0.6   |              0.6   |   0.6   |
| carry_forward         | 0     | 0     | 0     | 0     |             0     |              0     |   0     |
| reduced_dropped       | 0.5   | 0.5   | 0.5   | 0     |             0.5   |              0     |   0     |
| within_district_swap  | 0     | 0     | 0     | 0     |             0     |              0     |   0     |
| scale_error           | 0.667 | 0.667 | 0.667 | 0.333 |             0.667 |              0.667 |   0.667 |
| macro_known           | 0.23  | 0.354 | 0.312 | 0.21  |             0.37  |              0.336 |   0.349 |
| macro_design          | 0.25  | 0.562 | 0.5   | 0.25  |             0.5   |              0.5   |   0.5   |
| macro_formerly_locked | 0.22  | 0.249 | 0.218 | 0.19  |             0.304 |              0.255 |   0.273 |

## Share of injected events with at least one record flagged at 1%

| type                  |   m13 |    m3 |   m3t |    m4 |   rank_max_m3t_m4 |   rank_mean_m3t_m4 |   stack |
|:----------------------|------:|------:|------:|------:|------------------:|-------------------:|--------:|
| state_zero            | 1     | 1     | 1     | 1     |             1     |              1     |   1     |
| one_year_shock        | 0     | 0.25  | 0     | 0     |             0     |              0     |   0     |
| level_break           | 0     | 1     | 1     | 0     |             1     |              1     |   1     |
| cep_ceiling           | 0     | 0     | 0     | 0     |             0     |              0     |   0     |
| scrambled_state_year  | 1     | 1     | 1     | 1     |             1     |              1     |   1     |
| coarsening            | 1     | 1     | 1     | 0     |             1     |              1     |   1     |
| sector_state_year     | 1     | 0     | 1     | 0     |             0     |              0     |   1     |
| regional_shift        | 1     | 1     | 0     | 1     |             1     |              1     |   1     |
| carry_forward         | 0     | 0     | 0     | 0     |             0     |              0     |   0     |
| reduced_dropped       | 0.5   | 0.5   | 0.5   | 0     |             0.5   |              0     |   0     |
| within_district_swap  | 0     | 0     | 0     | 0     |             0     |              0     |   0     |
| scale_error           | 0.667 | 0.667 | 0.667 | 0.333 |             0.667 |              0.667 |   0.667 |
| macro_known           | 0.514 | 0.535 | 0.514 | 0.278 |             0.514 |              0.472 |   0.556 |
| macro_design          | 0.25  | 0.562 | 0.5   | 0.25  |             0.5   |              0.5   |   0.5   |
| macro_formerly_locked | 0.646 | 0.521 | 0.521 | 0.292 |             0.521 |              0.458 |   0.583 |

## Flag rate on uncorrupted records (threshold flags 1% of clean records)

| group                        |     m13 |     m3t |      m3 |      m4 |   rank_mean_m3t_m4 |   rank_max_m3t_m4 |   stack |
|:-----------------------------|--------:|--------:|--------:|--------:|-------------------:|------------------:|--------:|
| clean records                |   0.011 |   0.011 |   0.011 |   0.011 |              0.011 |             0.011 |   0.011 |
| all reported records         |   0.026 |   0.045 |   0.055 |   0.038 |              0.047 |             0.05  |   0.052 |
| reported, outside clean base |   0.049 |   0.083 |   0.094 |   0.055 |              0.079 |             0.091 |   0.09  |
| ev_id_change                 | nan     | nan     | nan     | nan     |            nan     |           nan     | nan     |
| ev_leaid_change              | nan     | nan     | nan     | nan     |            nan     |           nan     | nan     |
| ev_possible_absorb           |   0     |   0.029 |   0.071 |   0     |              0     |             0.029 |   0     |
| ev_possible_split            |   0     |   0     |   0     |   0     |              0     |             0     |   0     |
| pandemic                     |   0.027 |   0.037 |   0.054 |   0.023 |              0.046 |             0.036 |   0.045 |

## Flag rate on negative controls

| control         |   m13 |    m3 |   m3t |    m4 |   rank_max_m3t_m4 |   rank_mean_m3t_m4 |   stack |
|:----------------|------:|------:|------:|------:|------------------:|-------------------:|--------:|
| cep_under_10    | 0     | 0     | 0     | 0.056 |             0.056 |              0     |   0     |
| ctrl_enrollment | 0.056 | 0.111 | 0.056 | 0     |             0.056 |              0.111 |   0.111 |
| ctrl_race       | 0     | 0     | 0     | 0     |             0     |              0     |   0     |

## Positives, summed over runs

| type                  |   n_pos |
|:----------------------|--------:|
| state_zero            |      50 |
| one_year_shock        |       4 |
| level_break           |       2 |
| cep_ceiling           |      10 |
| scrambled_state_year  |      29 |
| coarsening            |      49 |
| sector_state_year     |       7 |
| regional_shift        |       5 |
| carry_forward         |       2 |
| reduced_dropped       |       2 |
| within_district_swap  |       2 |
| scale_error           |       3 |
| macro_known           |     165 |
| macro_design          |      66 |
| macro_formerly_locked |      99 |
