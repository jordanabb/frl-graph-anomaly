# Detection of every known error type: `dev` profile

States TX, NY, NM, WV, 3 folds, 3 injection draws. All 14 known types are unlocked for training (decision D9). Only detection counts; naming the type does not. `m13` has a softmax head over `none` and every type, scored as 1 - P(none). `m3t` is binary on the same features, and `m3` is binary on the original features, all trained on the same injections. `m4` is the label-free reference. `rank_mean` and `rank_max` combine percentile ranks of m3t and m4 without fitting, and `stack` is a logistic regression over the logits of m3t, m13, and m4, fitted on validation injections. School, district, and county types hold out districts; state-year types leave a state out. Unit-wide types are injected at rate multiplier 2.

## AUPRC

| type                  |   m13 |    m3 |   m3t |    m4 |   rank_max_m3t_m4 |   rank_mean_m3t_m4 |   stack |
|:----------------------|------:|------:|------:|------:|------------------:|-------------------:|--------:|
| state_zero            | 1     | 1     | 1     | 0.917 |             0.984 |              0.997 |   1     |
| near_zero_run         | 0.963 | 0.99  | 0.989 | 0.741 |             0.945 |              0.968 |   0.989 |
| district_copy         | 0.941 | 0.951 | 0.942 | 0.495 |             0.8   |              0.86  |   0.947 |
| one_year_shock        | 0.67  | 0.672 | 0.669 | 0.577 |             0.621 |              0.737 |   0.743 |
| level_break           | 0.12  | 0.139 | 0.124 | 0.055 |             0.073 |              0.108 |   0.134 |
| cep_ceiling           | 0.852 | 0.83  | 0.785 | 0.197 |             0.413 |              0.502 |   0.85  |
| scrambled_state_year  | 0.646 | 0.676 | 0.633 | 0.631 |             0.651 |              0.707 |   0.696 |
| coarsening            | 0.601 | 0.68  | 0.669 | 0.382 |             0.466 |              0.645 |   0.674 |
| sector_state_year     | 0.317 | 0.308 | 0.269 | 0.201 |             0.222 |              0.301 |   0.309 |
| regional_shift        | 0.323 | 0.394 | 0.345 | 0.481 |             0.513 |              0.552 |   0.431 |
| carry_forward         | 0.312 | 0.051 | 0.251 | 0.036 |             0.067 |              0.135 |   0.289 |
| reduced_dropped       | 0.77  | 0.586 | 0.543 | 0.052 |             0.14  |              0.296 |   0.709 |
| within_district_swap  | 0.077 | 0.061 | 0.063 | 0.123 |             0.125 |              0.149 |   0.13  |
| scale_error           | 0.944 | 0.937 | 0.933 | 0.876 |             0.891 |              0.951 |   0.962 |
| macro_known           | 0.61  | 0.591 | 0.587 | 0.412 |             0.494 |              0.565 |   0.633 |
| macro_design          | 0.758 | 0.764 | 0.751 | 0.497 |             0.639 |              0.695 |   0.777 |
| macro_formerly_locked | 0.499 | 0.461 | 0.463 | 0.348 |             0.384 |              0.467 |   0.525 |

## Recall at a 1% false-flag rate

| type                  |   m13 |    m3 |   m3t |    m4 |   rank_max_m3t_m4 |   rank_mean_m3t_m4 |   stack |
|:----------------------|------:|------:|------:|------:|------------------:|-------------------:|--------:|
| state_zero            | 1     | 1     | 1     | 0.779 |             0.961 |              0.989 |   1     |
| near_zero_run         | 0.984 | 0.995 | 0.99  | 0.789 |             0.964 |              0.974 |   0.993 |
| district_copy         | 0.933 | 0.959 | 0.954 | 0.457 |             0.751 |              0.83  |   0.949 |
| one_year_shock        | 0.708 | 0.716 | 0.719 | 0.623 |             0.651 |              0.737 |   0.76  |
| level_break           | 0.229 | 0.281 | 0.303 | 0.14  |             0.153 |              0.252 |   0.253 |
| cep_ceiling           | 0.96  | 0.967 | 0.953 | 0.312 |             0.655 |              0.599 |   0.945 |
| scrambled_state_year  | 0.489 | 0.517 | 0.471 | 0.523 |             0.526 |              0.568 |   0.56  |
| coarsening            | 0.252 | 0.316 | 0.317 | 0.121 |             0.14  |              0.31  |   0.321 |
| sector_state_year     | 0.357 | 0.352 | 0.359 | 0.199 |             0.203 |              0.277 |   0.426 |
| regional_shift        | 0.46  | 0.581 | 0.508 | 0.619 |             0.63  |              0.668 |   0.597 |
| carry_forward         | 0.582 | 0.072 | 0.543 | 0.092 |             0.108 |              0.221 |   0.549 |
| reduced_dropped       | 0.866 | 0.818 | 0.801 | 0.121 |             0.278 |              0.463 |   0.878 |
| within_district_swap  | 0.213 | 0.216 | 0.17  | 0.269 |             0.28  |              0.315 |   0.279 |
| scale_error           | 0.967 | 0.978 | 0.97  | 0.911 |             0.923 |              0.954 |   0.979 |
| macro_known           | 0.643 | 0.626 | 0.647 | 0.425 |             0.516 |              0.583 |   0.678 |
| macro_design          | 0.802 | 0.82  | 0.82  | 0.517 |             0.689 |              0.73  |   0.817 |
| macro_formerly_locked | 0.523 | 0.481 | 0.517 | 0.357 |             0.386 |              0.472 |   0.574 |

## Share of injected events with at least one record flagged at 1%

| type                  |   m13 |    m3 |   m3t |    m4 |   rank_max_m3t_m4 |   rank_mean_m3t_m4 |   stack |
|:----------------------|------:|------:|------:|------:|------------------:|-------------------:|--------:|
| state_zero            | 1     | 1     | 1     | 1     |             1     |              1     |   1     |
| near_zero_run         | 0.984 | 0.984 | 0.984 | 0.86  |             0.984 |              0.984 |   0.984 |
| district_copy         | 0.974 | 0.974 | 0.962 | 0.49  |             0.712 |              0.892 |   0.974 |
| one_year_shock        | 0.708 | 0.716 | 0.719 | 0.623 |             0.651 |              0.737 |   0.76  |
| level_break           | 0.568 | 0.552 | 0.614 | 0.381 |             0.404 |              0.642 |   0.586 |
| cep_ceiling           | 0.95  | 0.95  | 0.968 | 0.594 |             0.843 |              0.879 |   0.95  |
| scrambled_state_year  | 1     | 1     | 1     | 1     |             1     |              1     |   1     |
| coarsening            | 1     | 1     | 1     | 0.889 |             0.889 |              1     |   1     |
| sector_state_year     | 0.889 | 0.889 | 0.889 | 0.556 |             0.556 |              0.556 |   1     |
| regional_shift        | 0.852 | 0.833 | 0.833 | 0.815 |             0.778 |              0.815 |   0.833 |
| carry_forward         | 0.645 | 0.07  | 0.6   | 0.111 |             0.129 |              0.269 |   0.604 |
| reduced_dropped       | 0.866 | 0.818 | 0.801 | 0.121 |             0.278 |              0.463 |   0.878 |
| within_district_swap  | 0.327 | 0.35  | 0.275 | 0.39  |             0.412 |              0.465 |   0.394 |
| scale_error           | 0.967 | 0.978 | 0.97  | 0.911 |             0.923 |              0.954 |   0.979 |
| macro_known           | 0.838 | 0.794 | 0.83  | 0.624 |             0.683 |              0.761 |   0.853 |
| macro_design          | 0.864 | 0.863 | 0.874 | 0.658 |             0.766 |              0.856 |   0.876 |
| macro_formerly_locked | 0.818 | 0.742 | 0.796 | 0.599 |             0.62  |              0.69  |   0.836 |

## Flag rate on uncorrupted records (threshold flags 1% of clean records)

| group                        |   m13 |   m3t |    m3 |    m4 |   rank_mean_m3t_m4 |   rank_max_m3t_m4 |   stack |
|:-----------------------------|------:|------:|------:|------:|-------------------:|------------------:|--------:|
| clean records                | 0.01  | 0.01  | 0.01  | 0.01  |              0.01  |             0.01  |   0.01  |
| all reported records         | 0.114 | 0.136 | 0.153 | 0.046 |              0.087 |             0.068 |   0.13  |
| reported, outside clean base | 0.187 | 0.223 | 0.257 | 0.07  |              0.139 |             0.108 |   0.212 |
| ev_id_change                 | 0.09  | 0.09  | 0.114 | 0.061 |              0.082 |             0.073 |   0.104 |
| ev_leaid_change              | 0.117 | 0.117 | 0.14  | 0.073 |              0.101 |             0.087 |   0.128 |
| ev_possible_absorb           | 0.099 | 0.141 | 0.19  | 0.033 |              0.097 |             0.059 |   0.122 |
| ev_possible_split            | 0.058 | 0.079 | 0.163 | 0.035 |              0.052 |             0.038 |   0.062 |
| pandemic                     | 0.154 | 0.179 | 0.185 | 0.042 |              0.104 |             0.078 |   0.163 |

## Flag rate on negative controls

| control         |   m13 |    m3 |   m3t |    m4 |   rank_max_m3t_m4 |   rank_mean_m3t_m4 |   stack |
|:----------------|------:|------:|------:|------:|------------------:|-------------------:|--------:|
| cep_under_10    | 0.011 | 0.01  | 0.012 | 0.047 |             0.041 |              0.026 |   0.013 |
| ctrl_enrollment | 0.04  | 0.055 | 0.048 | 0.044 |             0.044 |              0.048 |   0.041 |
| ctrl_race       | 0.012 | 0.011 | 0.012 | 0.007 |             0.007 |              0.009 |   0.012 |

## Positives, summed over runs

| type                  |   n_pos |
|:----------------------|--------:|
| state_zero            |    5460 |
| near_zero_run         |     718 |
| district_copy         |    1109 |
| one_year_shock        |     455 |
| level_break           |     193 |
| cep_ceiling           |     168 |
| scrambled_state_year  |    2166 |
| coarsening            |    4719 |
| sector_state_year     |     417 |
| regional_shift        |     221 |
| carry_forward         |     176 |
| reduced_dropped       |     211 |
| within_district_swap  |     102 |
| scale_error           |     319 |
| macro_known           |   16434 |
| macro_design          |    8103 |
| macro_formerly_locked |    8331 |
