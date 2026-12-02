# Phase 4 review: M4 on real data (`dev` sample)

33,602 reported school-years in 403 districts. No errors injected. A record counts as flagged when `p_error` is at least 0.5. No real labels exist, so these flags are candidates for human review, not confirmed errors.

## How much is flagged

|                    |   records |   flagged share |   mean p_error |
|:-------------------|----------:|----------------:|---------------:|
| all reported       |     33602 |           0.096 |          0.126 |
| clean base         |     16506 |           0.044 |          0.075 |
| outside clean base |     17096 |           0.147 |          0.175 |

Conformal check: 0.024 of clean records have p at most 0.05. A value near 0.05 means the residual scale is honest for those records.

## Known problems from the Phase 1 audit

| state   |   year | type              |    n |   flag_rate |   flag_rate_other_years |   mean_p_state |
|:--------|-------:|:------------------|-----:|------------:|------------------------:|---------------:|
| WV      |   2013 | zero_mass         |  111 |       0.739 |                   0.178 |          1     |
| NM      |   2014 | out_of_step_year  |   88 |       0.545 |                   0.301 |          1     |
| NM      |   2023 | rate_above_one    |   85 |       0.282 |                   0.319 |          0.03  |
| TX      |   2012 | definition_change | 1147 |       0.061 |                   0.081 |          0.119 |

Texas 2008-11 near-zero records:

|                   |   value |
|:------------------|--------:|
| records in sample | 493     |
| share flagged     |   0.327 |

## Flagged share by state-year

|   year |   NM |   NY |   TX |     WV |
|-------:|-----:|-----:|-----:|-------:|
|   2008 | 0.1  | 0.03 | 0.02 |   0    |
|   2009 | 0.09 | 0.05 | 0.05 |   0.06 |
|   2010 | 0.02 | 0.07 | 0.13 |   0.11 |
|   2011 | 0.32 | 0.08 | 0.31 |   0.08 |
|   2012 | 0.1  | 0.1  | 0.06 |   0.27 |
|   2013 | 0.01 | 0.23 | 0.08 |   0.74 |
|   2014 | 0.55 | 0.06 | 0.04 |   0.33 |
|   2015 | 0.08 | 0.11 | 0.04 |   0.06 |
|   2016 | 0.54 | 0.04 | 0.05 |   0.54 |
|   2017 | 0.49 | 0.07 | 0.11 |   0.67 |
|   2018 | 0.53 | 0.11 | 0.08 |   0    |
|   2019 | 0.56 | 0.03 | 0.03 |   0.03 |
|   2020 | 0.4  | 0.03 | 0.14 |   0    |
|   2021 | 0.52 | 0.22 | 0.07 | nan    |
|   2022 | 0.37 | 0.03 | 0.07 | nan    |
|   2023 | 0.28 | 0.05 | 0.01 | nan    |

## Top 25 records

| state   |   year | school_name                                          |   enrollment |   frl_rate |   frl_expected |   z_school |   p_error | cep_status   | series                                                                          |
|:--------|-------:|:-----------------------------------------------------|-------------:|-----------:|---------------:|-----------:|----------:|:-------------|:--------------------------------------------------------------------------------|
| NY      |   2012 | JOHN ADAMS HIGH SCHOOL                               |         3220 |       0.09 |           0.85 |     -27.55 |         1 | unknown      | 0.82 0.85 0.82 0.09 0.88 0.88 0.79 0.82 0.80 0.74 0.79 0.85 0.82 0.78 0.85      |
| NY      |   2015 | EXPLORE EMPOWER CHARTER SCHOOL                       |          509 |       0    |           0.88 |     -25.21 |         1 | unknown      | 0.51 0.75 0.86 0.86 0.89 0.91 0.00 0.85 0.88 0.83 0.81 0.76 0.83 0.85 0.86      |
| NY      |   2012 | MANHATTAN CENTER FOR SCIENCE & MATHEMATICS           |         1606 |       0.21 |           0.82 |     -22.82 |         1 | unknown      | 0.77 0.81 0.81 0.21 0.83 0.80 0.82 0.85 0.85 0.80 0.81 0.82 0.77 0.80 0.82      |
| NY      |   2015 | GIRLS PREPARATORY CHARTER SCHOOL OF NEW YORK         |          602 |       0    |           0.79 |     -21.9  |         1 | unknown      | 0.63 0.73 0.79 0.61 0.65 0.82 0.79 0.00 0.78 0.72 0.71 0.74 0.88 0.91 0.91 0.92 |
| NY      |   2015 | SUCCESS ACADEMY CHARTER SCHOOL-BED STUY 2            |          358 |       0    |           0.76 |     -21.13 |         1 | unknown      | 0.75 0.78 0.76 0.00 0.74 0.73 0.81 0.75 0.82 0.91 0.77 0.76                     |
| NY      |   2015 | ACHIEVEMENT FIRST ASPIRE CHARTER SCHOOL              |          379 |       0    |           0.85 |     -20.83 |         1 | unknown      | 0.93 0.90 0.00 0.82 0.81 0.84 0.83 0.82 0.72                                    |
| NY      |   2015 | AMERICAN DREAM CHARTER SCHOOL                        |          167 |       0    |           0.91 |     -20.25 |         1 | unknown      | 0.88 0.00 0.95 0.68 0.97 0.97 0.95 0.95 0.97 0.96                               |
| NY      |   2012 | JHS 210 ELIZABETH BLACKWELL                          |         2007 |       0.31 |           0.86 |     -20.24 |         1 | unknown      | 0.84 0.86 0.87 0.31 0.87 0.86 0.83 0.76 0.85 0.81 0.81 0.82 0.89 0.86 0.86      |
| NY      |   2012 | BAILEY AVENUE SCHOOL                                 |          252 |       0.99 |           0.4  |      19.8  |         1 | unknown      | 0.41 0.35 0.38 0.37 0.99 0.42 0.38 0.57 0.46 0.43 0.42 0.37 0.35 0.36 0.38 0.44 |
| NY      |   2015 | ACHIEVEMENT FIRST NORTH BROOKLYN PREP CHARTER SCHOOL |          241 |       0    |           0.87 |     -19.74 |         1 | unknown      | 0.85 0.00 0.88 0.96 0.88 0.86 0.83 0.74                                         |
| NY      |   2012 | PS 169 SUNSET PARK                                   |         1576 |       0.12 |           0.8  |     -19.67 |         1 | unknown      | 0.93 0.80 0.80 0.12 0.80 0.72 0.71 0.68 0.91 0.91 0.91 0.93 0.90 0.92 0.96      |
| TX      |   2018 | HOUSTON GATEWAY ACADEMY - CORAL CAMPUS               |          890 |       0.23 |           0.91 |     -19.51 |         1 | not_cep      | 0.86 0.94 0.95 0.92 0.93 0.91 0.86 0.91 0.92 0.23 1.00 0.89 0.89 0.82 0.88      |
| NY      |   2012 | PS 94 THE HENRY LONGFELLOW                           |         1481 |       0.31 |           0.94 |     -19.37 |         1 | unknown      | 0.93 0.93 0.95 0.31 0.97 0.97 0.98 0.98 0.98 0.99 0.99 0.98 0.98 0.98 0.97      |
| WV      |   2013 | SPRING HILL ELEMENTARY SCHOOL                        |          563 |       0    |           0.82 |     -18.78 |         1 | unknown      | 0.81 0.85 0.82 0.88 0.86 0.00 0.82 0.81 0.75 0.88 0.83 0.90 0.78                |
| WV      |   2013 | GUYANDOTTE ELEMENTARY SCHOOL                         |          295 |       0    |           0.78 |     -18.48 |         1 | unknown      | 0.80 0.81 0.80 0.78 0.79 0.00 0.77 0.80 0.72 0.77 0.84 0.81 0.74                |
| NM      |   2014 | PECOS HIGH                                           |          172 |       0.31 |           0.89 |     -18.27 |         1 | cep          | 0.98 0.99 0.96 0.91 0.98 0.94 0.31 0.89 0.84 1.00 0.79 0.80 1.00 1.00 0.96 0.95 |
| NY      |   2012 | PS 108 CAPT VINCENT G FOWLER                         |         1460 |       0.31 |           0.83 |     -18.11 |         1 | unknown      | 0.76 0.83 0.86 0.31 0.81 0.85 0.84 0.84 0.85 0.81 0.81 0.84 0.81 0.90 0.84      |
| TX      |   2010 | C G SIVELLS EL                                       |          503 |       0.5  |           0.86 |     -17.29 |         1 | unknown      | 0.86 0.88 0.50 0.94 0.91 0.89 0.87 0.88 0.91 0.92 0.81 0.89 0.87 0.93 0.90 0.85 |
| NY      |   2015 | NEW WORLD PREPARATORY CHARTER SCHOOL                 |          374 |       0    |           0.91 |     -17.08 |         1 | cep          | 0.78 0.71 0.83 0.89 0.92 0.00 0.94 0.93 0.90 0.90 0.90 0.93 0.94 0.93           |
| TX      |   2018 | HOUSTON GATEWAY ACADEMY INC ELITE COLLEGE PREP       |          807 |       0.19 |           0.91 |     -16.47 |         1 | not_cep      | 0.91 0.92 0.90 0.89 0.90 0.92 0.19 1.00 0.90 0.87 0.86 0.91                     |
| NY      |   2015 | CITIZENS OF THE WORLD CHARTER SCHOOL 2               |          282 |       0    |           0.87 |     -16.34 |         1 | unknown      | 0.91 0.84 0.00 0.90 0.80                                                        |
| NY      |   2015 | VOICE CHARTER SCHOOL OF NEW YORK                     |          628 |       0    |           0.76 |     -16.23 |         1 | unknown      | 0.89 0.58 0.68 0.72 0.77 0.80 0.79 0.00 0.72 0.82 0.75 0.81 0.80 0.80 0.86 0.91 |
| NY      |   2015 | NEW DAWN CHARTER HIGH SCHOOL                         |          292 |       0    |           0.83 |     -16.11 |         1 | unknown      | 0.84 0.83 0.79 0.00 0.85 0.89 0.80 0.99 0.84 0.83 0.93 0.93                     |
| WV      |   2013 | HUNTINGTON MIDDLE SCHOOL                             |          630 |       0    |           0.59 |     -14.89 |         1 | unknown      | 0.60 0.59 0.56 0.66 0.62 0.00 0.56 0.57 0.51 0.65 0.58 0.59 0.59                |
| NY      |   2018 | OSWEGO HIGH SCHOOL                                   |         1142 |       0.01 |           0.4  |     -14.82 |         1 | not_cep      | 0.25 0.27 0.29 0.28 0.31 0.36 0.39 0.39 0.40 0.39 0.01 0.43 0.40 0.45 0.51 0.46 |

## Top 20 district-years

| state   |   leaid | lea_name                            |   year |   schools |   mean_rate |   mean_expected |   p_district |
|:--------|--------:|:------------------------------------|-------:|----------:|------------:|----------------:|-------------:|
| NY      | 3610650 | ELMSFORD UNION FREE SCHOOL DISTRICT |   2018 |         3 |        0    |            0.41 |            1 |
| NY      | 3620880 | NISKAYUNA CENTRAL SCHOOL DISTRICT   |   2014 |         8 |        0    |            0.1  |            1 |
| TX      | 4845120 | WEST OSO ISD                        |   2021 |         4 |        0.99 |            0.93 |            1 |
| TX      | 4814010 | CHRISTOVAL ISD                      |   2010 |         7 |        0.07 |            0.08 |            1 |
| NY      | 3600009 | SARANAC CENTRAL SCHOOL DISTRICT     |   2013 |         4 |        0.22 |            0.37 |            1 |
| TX      | 4811680 | BROWNSVILLE ISD                     |   2011 |        55 |        0    |            0.53 |            1 |
| NM      | 3502190 | RATON PUBLIC SCHOOLS                |   2021 |         3 |        1    |            0.84 |            1 |
| NM      | 3502190 | RATON PUBLIC SCHOOLS                |   2020 |         3 |        1    |            0.91 |            1 |
| NM      | 3502190 | RATON PUBLIC SCHOOLS                |   2019 |         3 |        1    |            0.96 |            1 |
| NM      | 3502190 | RATON PUBLIC SCHOOLS                |   2017 |         3 |        1    |            0.98 |            1 |
| TX      | 4811680 | BROWNSVILLE ISD                     |   2009 |        53 |        0    |            0.04 |            1 |
| NM      | 3502010 | PECOS INDEPENDENT SCHOOLS           |   2020 |         3 |        1    |            0.93 |            1 |
| NM      | 3502010 | PECOS INDEPENDENT SCHOOLS           |   2019 |         3 |        0.79 |            0.89 |            1 |
| NM      | 3502010 | PECOS INDEPENDENT SCHOOLS           |   2017 |         3 |        1    |            0.85 |            1 |
| NM      | 3502010 | PECOS INDEPENDENT SCHOOLS           |   2014 |         3 |        0.46 |            0.85 |            1 |
| WV      | 5400180 | CABELL COUNTY SCHOOLS               |   2013 |        25 |        0.18 |            0.53 |            1 |
| NM      | 3501950 | MOUNTAINAIR                         |   2023 |         3 |        1    |            0.96 |            1 |
| TX      | 4845120 | WEST OSO ISD                        |   2016 |         4 |        0.84 |            0.91 |            1 |
| NM      | 3501950 | MOUNTAINAIR PUBLIC SCHOOLS          |   2022 |         3 |        1    |            0.99 |            1 |
| NM      | 3501950 | MOUNTAINAIR PUBLIC SCHOOLS          |   2021 |         3 |        1    |            0.99 |            1 |

## M5 on the same data

Parameters from the first benchmark rotation: `{'c_district': 0.8, 'c_state': 0.95, 'persist_school': 0.02, 'persist_unit': 0.02, 'beta': 0.3, 'min_log_lr': -2.0}`.

|                         |   records |   M4 flagged |   M5 flagged |
|:------------------------|----------:|-------------:|-------------:|
| all reported            |     33602 |        0.096 |        0.192 |
| clean base              |     16506 |        0.044 |        0.081 |
| outside clean base      |     17096 |        0.147 |        0.299 |
| Texas 2008-11 near-zero |       493 |        0.327 |        0.803 |
| WV 2013                 |       111 |        0.739 |        1     |
| NM 2014                 |        88 |        0.545 |        1     |
| NM 2016-21              |       515 |        0.509 |        0.751 |
