# Generic stage on held-back error types: `smoke` profile

States TX, WV, 1 injection draws, label-free methods only. Nothing here is trained or tuned on any injected type, so the locked types are safe to inject (decision D8). Each draw injects the school-level types into one copy of the sample (rate multiplier 5) and the unit-wide types (state-year, sector, county) into another (multiplier 2). Design types go through the same protocol for comparison. `m5_default` uses the parameters in `config/models.yaml`, and `rank_mean` averages the percentile ranks of m2, m4, and m6.

The question is whether the generic stage would surface a type that no reviewer has been told about. Event figures matter most for that: a unit-wide error with a third of its records flagged is visible to a reviewer even when record-level recall is modest.

Locked types with partial coverage from general-purpose features, whose results overstate novelty:

- `scrambled_state_year`: observed in CA 2011 and listed in structural_periods.yaml
- `sector_state_year`: unit statistics exist at the state_charter_sector level
- `regional_shift`: unit statistics exist at the county level
- `reduced_dropped`: free_share and reduced_rate are M3 features

## AUPRC

| type                 |    m1 |    m2 |   m2_esd |   m2_pelt |    m4 |   m4_conformal |   m5_default |    m6 |   rank_mean |
|:---------------------|------:|------:|---------:|----------:|------:|---------------:|-------------:|------:|------------:|
| scrambled_state_year | 0.02  | 0.305 |    0.497 |     0.086 | 0.776 |          0.609 |        0.735 | 0.016 |       0.16  |
| coarsening           | 0.038 | 0.109 |    0.12  |     0.06  | 0.225 |          0.165 |        0.569 | 0.982 |       0.669 |
| sector_state_year    | 0.005 | 0.027 |    0.022 |     0.019 | 0.025 |          0.126 |        0.089 | 0.005 |       0.009 |
| regional_shift       | 0.011 | 0.2   |    0.471 |     0.025 | 0.739 |          0.713 |        0.632 | 0.047 |       0.526 |
| carry_forward        | 0.01  | 0.05  |    0.042 |     0.043 | 0.223 |          0.22  |        0.189 | 0.008 |       0.026 |
| reduced_dropped      | 0.007 | 0.009 |    0.015 |     0.007 | 0.027 |          0.066 |        0.064 | 0.007 |       0.012 |
| within_district_swap | 0.005 | 0.005 |    0.008 |     0.005 | 0.253 |          0.23  |        0.281 | 0.005 |       0.011 |
| scale_error          | 0.394 | 0.601 |    0.905 |     0.373 | 0.856 |          0.941 |        0.89  | 0.011 |       0.086 |
| macro_locked         | 0.061 | 0.163 |    0.26  |     0.077 | 0.391 |          0.384 |        0.431 | 0.135 |       0.187 |
| macro_locked_unit    | 0.019 | 0.16  |    0.278 |     0.048 | 0.441 |          0.403 |        0.506 | 0.262 |       0.341 |
| macro_locked_school  | 0.104 | 0.166 |    0.243 |     0.107 | 0.34  |          0.364 |        0.356 | 0.008 |       0.034 |
| state_zero           | 0.964 | 0.802 |    0.927 |     0.374 | 1     |          0.886 |        0.793 | 1     |       1     |
| near_zero_run        | 0.658 | 0.44  |    0.465 |     0.383 | 0.991 |          0.975 |        0.97  | 0.074 |       0.724 |
| district_copy        | 0.037 | 0.087 |    0.165 |     0.036 | 0.377 |          0.24  |        0.161 | 0.823 |       0.618 |
| one_year_shock       | 0.017 | 0.289 |    0.602 |     0.091 | 0.75  |          0.796 |        0.679 | 0.015 |       0.102 |
| level_break          | 0.009 | 0.031 |    0.058 |     0.037 | 0.14  |          0.198 |        0.134 | 0.008 |       0.014 |
| cep_ceiling          | 0.012 | 0.227 |    0.132 |     0.196 | 0.74  |          0.824 |        0.834 | 0.011 |       0.059 |
| macro_design         | 0.283 | 0.313 |    0.392 |     0.186 | 0.666 |          0.653 |        0.595 | 0.322 |       0.419 |

## Recall at a 1% false-flag rate

| type                 |    m1 |    m2 |   m2_esd |   m2_pelt |    m4 |   m4_conformal |   m5_default |    m6 |   rank_mean |
|:---------------------|------:|------:|---------:|----------:|------:|---------------:|-------------:|------:|------------:|
| scrambled_state_year | 0     | 0.346 |    0.5   |     0.231 | 0.769 |          0.577 |        0.538 | 0     |       0     |
| coarsening           | 0     | 0.077 |    0.115 |     0.096 | 0.173 |          0.135 |        0.212 | 0.981 |       0.538 |
| sector_state_year    | 0     | 0.167 |    0     |     0.167 | 0     |          0.333 |        0.167 | 0     |       0     |
| regional_shift       | 0     | 0.333 |    0.8   |     0     | 0.733 |          0.733 |        0.6   | 0     |       0.667 |
| carry_forward        | 0     | 0.167 |    0.083 |     0.167 | 0.25  |          0.167 |        0.167 | 0     |       0     |
| reduced_dropped      | 0     | 0     |    0     |     0     | 0     |          0.222 |        0.111 | 0     |       0     |
| within_district_swap | 0     | 0     |    0     |     0     | 0.333 |          0.333 |        0.333 | 0     |       0     |
| scale_error          | 0.5   | 0.857 |    1     |     0.5   | 0.857 |          1     |        0.929 | 0     |       0     |
| macro_locked         | 0.062 | 0.243 |    0.312 |     0.145 | 0.39  |          0.438 |        0.382 | 0.123 |       0.151 |
| macro_locked_unit    | 0     | 0.231 |    0.354 |     0.123 | 0.419 |          0.445 |        0.379 | 0.245 |       0.301 |
| macro_locked_school  | 0.125 | 0.256 |    0.271 |     0.167 | 0.36  |          0.431 |        0.385 | 0     |       0     |
| state_zero           | 1     | 0.83  |    0.962 |     0.34  | 1     |          0.849 |        0.66  | 1     |       1     |
| near_zero_run        | 0.742 | 0.742 |    0.484 |     0.645 | 1     |          0.968 |        0.968 | 0     |       0.613 |
| district_copy        | 0     | 0.062 |    0.229 |     0.021 | 0.292 |          0.146 |        0.083 | 0.792 |       0.521 |
| one_year_shock       | 0     | 0.318 |    0.727 |     0.045 | 0.773 |          0.727 |        0.682 | 0     |       0     |
| level_break          | 0     | 0.091 |    0.091 |     0     | 0.182 |          0.182 |        0.182 | 0     |       0     |
| cep_ceiling          | 0     | 0.467 |    0.2   |     0.467 | 0.8   |          0.867 |        0.867 | 0     |       0.067 |
| macro_design         | 0.29  | 0.418 |    0.449 |     0.253 | 0.674 |          0.623 |        0.574 | 0.299 |       0.367 |

## Recall at a 5% false-flag rate

| type                 |    m1 |    m2 |   m2_esd |   m2_pelt |    m4 |   m4_conformal |   m5_default |    m6 |   rank_mean |
|:---------------------|------:|------:|---------:|----------:|------:|---------------:|-------------:|------:|------------:|
| scrambled_state_year | 0     | 0.615 |    0.808 |     0.269 | 0.846 |          0.692 |        1     | 0     |       0.654 |
| coarsening           | 0     | 0.269 |    0.231 |     0.135 | 0.308 |          0.308 |        0.904 | 0.981 |       0.712 |
| sector_state_year    | 0     | 0.167 |    0.167 |     0.167 | 0.333 |          0.667 |        0.167 | 0     |       0     |
| regional_shift       | 0     | 0.8   |    1     |     0.067 | 0.733 |          0.733 |        0.733 | 0.4   |       0.867 |
| carry_forward        | 0     | 0.25  |    0.333 |     0.167 | 0.333 |          0.417 |        0.25  | 0     |       0.167 |
| reduced_dropped      | 0     | 0     |    0.111 |     0     | 0.222 |          0.333 |        0.111 | 0     |       0     |
| within_district_swap | 0     | 0     |    0     |     0     | 0.333 |          0.5   |        0.333 | 0     |       0.167 |
| scale_error          | 0.5   | 1     |    1     |     1     | 0.929 |          1     |        0.929 | 0     |       0.571 |
| macro_locked         | 0.062 | 0.388 |    0.456 |     0.225 | 0.505 |          0.581 |        0.553 | 0.173 |       0.392 |
| macro_locked_unit    | 0     | 0.463 |    0.551 |     0.159 | 0.555 |          0.6   |        0.701 | 0.345 |       0.558 |
| macro_locked_school  | 0.125 | 0.312 |    0.361 |     0.292 | 0.454 |          0.562 |        0.406 | 0     |       0.226 |
| state_zero           | 1     | 0.981 |    0.981 |     0.585 | 1     |          1     |        0.811 | 1     |       1     |
| near_zero_run        | 0.742 | 0.903 |    0.839 |     0.806 | 1     |          1     |        0.968 | 0     |       0.774 |
| district_copy        | 0     | 0.229 |    0.333 |     0.021 | 0.521 |          0.396 |        0.167 | 0.792 |       0.771 |
| one_year_shock       | 0     | 0.909 |    0.909 |     0.455 | 0.818 |          0.864 |        0.727 | 0     |       0.318 |
| level_break          | 0     | 0.091 |    0.182 |     0.455 | 0.273 |          0.455 |        0.182 | 0     |       0     |
| cep_ceiling          | 0     | 0.6   |    0.2   |     0.467 | 0.933 |          1     |        0.933 | 0     |       0.133 |
| macro_design         | 0.29  | 0.619 |    0.574 |     0.465 | 0.758 |          0.786 |        0.631 | 0.299 |       0.499 |

## Recall in the top 1%

| type                 |    m1 |    m2 |   m2_esd |   m2_pelt |    m4 |   m4_conformal |   m5_default |    m6 |   rank_mean |
|:---------------------|------:|------:|---------:|----------:|------:|---------------:|-------------:|------:|------------:|
| scrambled_state_year | 0.077 | 0.269 |    0.346 |     0.115 | 0.462 |          0.462 |        0.462 | 0     |       0.038 |
| coarsening           | 0.077 | 0.038 |    0.077 |     0.038 | 0.115 |          0.096 |        0.135 | 0.269 |       0.25  |
| sector_state_year    | 0.667 | 0.167 |    0     |     0.167 | 0     |          0.333 |        0.167 | 0     |       0     |
| regional_shift       | 0     | 0.2   |    0.467 |     0     | 0.733 |          0.667 |        0.6   | 0     |       0.4   |
| carry_forward        | 0     | 0.083 |    0.083 |     0.167 | 0.25  |          0.167 |        0.167 | 0     |       0     |
| reduced_dropped      | 0     | 0     |    0     |     0     | 0     |          0.111 |        0.111 | 0     |       0     |
| within_district_swap | 0     | 0     |    0     |     0     | 0.333 |          0.333 |        0.333 | 0     |       0     |
| scale_error          | 0.5   | 0.5   |    0.786 |     0.5   | 0.786 |          0.786 |        0.786 | 0     |       0     |
| macro_locked         | 0.165 | 0.157 |    0.22  |     0.123 | 0.335 |          0.369 |        0.345 | 0.034 |       0.086 |
| macro_locked_unit    | 0.205 | 0.169 |    0.222 |     0.08  | 0.328 |          0.389 |        0.341 | 0.067 |       0.172 |
| macro_locked_school  | 0.125 | 0.146 |    0.217 |     0.167 | 0.342 |          0.349 |        0.349 | 0     |       0     |
| state_zero           | 0.245 | 0.226 |    0.264 |     0.151 | 0.264 |          0.264 |        0.264 | 0.264 |       0.264 |
| near_zero_run        | 0.355 | 0.097 |    0.323 |     0.129 | 0.419 |          0.419 |        0.419 | 0     |       0.419 |
| district_copy        | 0     | 0.042 |    0.083 |     0.021 | 0.167 |          0.125 |        0.083 | 0.271 |       0.271 |
| one_year_shock       | 0.045 | 0.136 |    0.364 |     0.045 | 0.5   |          0.591 |        0.545 | 0     |       0     |
| level_break          | 0     | 0.091 |    0.091 |     0     | 0.182 |          0.182 |        0.182 | 0     |       0     |
| cep_ceiling          | 0     | 0.2   |    0.2   |     0.267 | 0.667 |          0.667 |        0.733 | 0     |       0.067 |
| macro_design         | 0.108 | 0.132 |    0.221 |     0.102 | 0.366 |          0.375 |        0.371 | 0.089 |       0.17  |

## Recall in the top 5%

| type                 |    m1 |    m2 |   m2_esd |   m2_pelt |    m4 |   m4_conformal |   m5_default |    m6 |   rank_mean |
|:---------------------|------:|------:|---------:|----------:|------:|---------------:|-------------:|------:|------------:|
| scrambled_state_year | 0.154 | 0.577 |    0.731 |     0.269 | 0.846 |          0.692 |        0.962 | 0     |       0.577 |
| coarsening           | 0.173 | 0.25  |    0.231 |     0.135 | 0.231 |          0.231 |        0.731 | 0.981 |       0.654 |
| sector_state_year    | 1     | 0.167 |    0.167 |     0.167 | 0.333 |          0.667 |        0.167 | 0     |       0     |
| regional_shift       | 0     | 0.8   |    1     |     0.067 | 0.733 |          0.733 |        0.733 | 0.4   |       0.867 |
| carry_forward        | 0     | 0.167 |    0.25  |     0.167 | 0.333 |          0.417 |        0.25  | 0     |       0.167 |
| reduced_dropped      | 0     | 0     |    0     |     0     | 0.222 |          0.333 |        0.111 | 0     |       0     |
| within_district_swap | 0     | 0     |    0     |     0     | 0.333 |          0.5   |        0.333 | 0     |       0.167 |
| scale_error          | 0.5   | 1     |    1     |     0.857 | 0.929 |          1     |        0.929 | 0     |       0.214 |
| macro_locked         | 0.228 | 0.37  |    0.422 |     0.208 | 0.495 |          0.572 |        0.527 | 0.173 |       0.331 |
| macro_locked_unit    | 0.332 | 0.448 |    0.532 |     0.159 | 0.536 |          0.581 |        0.648 | 0.345 |       0.524 |
| macro_locked_school  | 0.125 | 0.292 |    0.312 |     0.256 | 0.454 |          0.562 |        0.406 | 0     |       0.137 |
| state_zero           | 1     | 0.849 |    0.962 |     0.528 | 1     |          0.906 |        0.755 | 1     |       1     |
| near_zero_run        | 0.742 | 0.806 |    0.581 |     0.71  | 1     |          1     |        0.968 | 0     |       0.71  |
| district_copy        | 0     | 0.208 |    0.292 |     0.021 | 0.458 |          0.333 |        0.167 | 0.792 |       0.604 |
| one_year_shock       | 0.091 | 0.818 |    0.818 |     0.409 | 0.818 |          0.864 |        0.727 | 0     |       0.227 |
| level_break          | 0     | 0.091 |    0.182 |     0.182 | 0.273 |          0.455 |        0.182 | 0     |       0     |
| cep_ceiling          | 0     | 0.6   |    0.2   |     0.467 | 0.933 |          1     |        0.933 | 0     |       0.133 |
| macro_design         | 0.305 | 0.562 |    0.506 |     0.386 | 0.747 |          0.76  |        0.622 | 0.299 |       0.446 |

## Share of injected events with at least one record above the 1% false-flag threshold

| type                 |    m1 |    m2 |   m2_esd |   m2_pelt |    m4 |   m4_conformal |   m5_default |    m6 |   rank_mean |
|:---------------------|------:|------:|---------:|----------:|------:|---------------:|-------------:|------:|------------:|
| scrambled_state_year | 0     | 1     |    1     |     1     | 1     |          1     |        1     | 0     |       0     |
| coarsening           | 0     | 1     |    1     |     1     | 1     |          1     |        1     | 1     |       1     |
| sector_state_year    | 0     | 1     |    0     |     1     | 0     |          1     |        1     | 0     |       0     |
| regional_shift       | 0     | 1     |    1     |     0     | 0.5   |          0.5   |        0.5   | 0     |       1     |
| carry_forward        | 0     | 0.125 |    0.125 |     0.125 | 0.25  |          0.125 |        0.125 | 0     |       0     |
| reduced_dropped      | 0     | 0     |    0     |     0     | 0     |          0.222 |        0.111 | 0     |       0     |
| within_district_swap | 0     | 0     |    0     |     0     | 0.333 |          0.333 |        0.333 | 0     |       0     |
| scale_error          | 0.5   | 0.857 |    1     |     0.5   | 0.857 |          1     |        0.929 | 0     |       0     |
| macro_locked         | 0.062 | 0.623 |    0.516 |     0.453 | 0.493 |          0.648 |        0.625 | 0.125 |       0.25  |
| macro_locked_unit    | 0     | 1     |    0.75  |     0.75  | 0.625 |          0.875 |        0.875 | 0.25  |       0.5   |
| macro_locked_school  | 0.125 | 0.246 |    0.281 |     0.156 | 0.36  |          0.42  |        0.375 | 0     |       0     |
| state_zero           | 1     | 1     |    1     |     1     | 1     |          1     |        1     | 1     |       1     |
| near_zero_run        | 1     | 0.667 |    1     |     0.667 | 1     |          1     |        1     | 0     |       0.667 |
| district_copy        | 0     | 0.111 |    0.444 |     0.111 | 0.444 |          0.333 |        0.222 | 0.333 |       0.556 |
| one_year_shock       | 0     | 0.318 |    0.727 |     0.045 | 0.773 |          0.727 |        0.682 | 0     |       0     |
| level_break          | 0     | 0.333 |    0.333 |     0     | 0.667 |          0.667 |        0.667 | 0     |       0     |
| cep_ceiling          | 0     | 0.4   |    0.6   |     0.4   | 1     |          1     |        1     | 0     |       0.2   |
| macro_design         | 0.333 | 0.472 |    0.684 |     0.371 | 0.814 |          0.788 |        0.762 | 0.222 |       0.404 |

## Mean share of an event's records above the 1% false-flag threshold

| type                 |    m1 |    m2 |   m2_esd |   m2_pelt |    m4 |   m4_conformal |   m5_default |    m6 |   rank_mean |
|:---------------------|------:|------:|---------:|----------:|------:|---------------:|-------------:|------:|------------:|
| scrambled_state_year | 0     | 0.346 |    0.5   |     0.231 | 0.769 |          0.577 |        0.538 | 0     |       0     |
| coarsening           | 0     | 0.077 |    0.115 |     0.096 | 0.173 |          0.135 |        0.212 | 0.981 |       0.538 |
| sector_state_year    | 0     | 0.167 |    0     |     0.167 | 0     |          0.333 |        0.167 | 0     |       0     |
| regional_shift       | 0     | 0.386 |    0.705 |     0     | 0.5   |          0.5   |        0.409 | 0     |       0.614 |
| carry_forward        | 0     | 0.125 |    0.062 |     0.125 | 0.188 |          0.125 |        0.125 | 0     |       0     |
| reduced_dropped      | 0     | 0     |    0     |     0     | 0     |          0.222 |        0.111 | 0     |       0     |
| within_district_swap | 0     | 0     |    0     |     0     | 0.333 |          0.333 |        0.333 | 0     |       0     |
| scale_error          | 0.5   | 0.857 |    1     |     0.5   | 0.857 |          1     |        0.929 | 0     |       0     |
| macro_locked         | 0.062 | 0.245 |    0.298 |     0.14  | 0.353 |          0.403 |        0.353 | 0.123 |       0.144 |
| macro_locked_unit    | 0     | 0.244 |    0.33  |     0.123 | 0.361 |          0.386 |        0.331 | 0.245 |       0.288 |
| macro_locked_school  | 0.125 | 0.246 |    0.266 |     0.156 | 0.344 |          0.42  |        0.375 | 0     |       0     |
| state_zero           | 1     | 0.83  |    0.962 |     0.34  | 1     |          0.849 |        0.66  | 1     |       1     |
| near_zero_run        | 0.708 | 0.632 |    0.415 |     0.579 | 1     |          0.982 |        0.982 | 0     |       0.409 |
| district_copy        | 0     | 0.014 |    0.193 |     0.005 | 0.202 |          0.149 |        0.07  | 0.333 |       0.285 |
| one_year_shock       | 0     | 0.318 |    0.727 |     0.045 | 0.773 |          0.727 |        0.682 | 0     |       0     |
| level_break          | 0     | 0.167 |    0.167 |     0     | 0.25  |          0.25  |        0.25  | 0     |       0     |
| cep_ceiling          | 0     | 0.4   |    0.5   |     0.4   | 0.827 |          0.933 |        0.933 | 0     |       0.2   |
| macro_design         | 0.285 | 0.394 |    0.494 |     0.228 | 0.675 |          0.649 |        0.596 | 0.222 |       0.316 |

## Positives, summed over draws

| type                 |   n_pos_total |   events_total |
|:---------------------|--------------:|---------------:|
| scrambled_state_year |            26 |              1 |
| coarsening           |            52 |              1 |
| sector_state_year    |             6 |              1 |
| regional_shift       |            15 |              2 |
| carry_forward        |            12 |              8 |
| reduced_dropped      |             9 |              9 |
| within_district_swap |             6 |              3 |
| scale_error          |            14 |             14 |
| macro_locked         |           140 |             39 |
| macro_locked_unit    |            99 |              5 |
| macro_locked_school  |            41 |             34 |
| state_zero           |            53 |              1 |
| near_zero_run        |            31 |              3 |
| district_copy        |            48 |              9 |
| one_year_shock       |            22 |             22 |
| level_break          |            11 |              3 |
| cep_ceiling          |            15 |              5 |
| macro_design         |           180 |             43 |
