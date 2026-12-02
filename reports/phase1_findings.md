# Phase 1 findings: observed error patterns

Summary of `phase1_audit.md`, which holds the full tables. All counts cover the 10 study states, 2008-2023. Year is the fall of the school year.

## Coverage is much thinner than 10 states by 16 years

- 509,592 of 577,936 open school-years have a usable FRL value.
- 29 of 160 state-years have no FRL at all: DE 2016-23, MA 2015-23, TN 2016-18 and 2020-23, WV 2021-23, GA 2021, IL 2020.
- Partial years: TN 2019 (49%), CA 2011 (63%), NY 2009 (67%), IL 2022-23 (79%).
- Direct certification exists from 2016 in DE, GA, MA, NM, TN, and from 2017 in WV, and from 2018 in CA. It is absent in IL, NY, and TX, apart from IL 2019 (26%).

## Real error patterns

| Pattern | Where | Evidence |
|---|---|---|
| Near-zero runs in high-poverty schools | TX 2008-11, 88 districts, concentrated in the Rio Grande Valley | 1,859 records (5.5% of TX) under 5% in schools usually at 50% or above. 387 are small nonzero counts that a zero rule misses. These schools report near 100% from 2012 |
| Scrambled state-year | CA 2011 | Correlation with both neighbors 0.40, while 2010 and 2012 agree at 0.84. Median school moves 19 points. 37% missing |
| State-year zero mass | WV 2013 | 48% zeros; correlation with prior year 0.03 |
| Out-of-step year | NM 2014 | Correlation with both neighbors 0.72, while neighbors agree at 0.86 |
| Persistent level break | DE 2013 | Median school falls 13 points and stays there |
| Rate above 1 | NM 2023 | 120 of the 132 such records in the data |
| Scattered zeros | IL 2008-10 (8-9%), TX 2008-11 (6-9%), TN 2010 (7%), CA 2010 (5%) | Zero share among reported values |

**Texas 2012 is not a statewide shift.** The state mean rises 10 points, but the median within-school change is under 3 points. The rise comes from the near-zero schools jumping to about 100%. One reading is that these schools reported only a small base count under a meal provision until 2012. That is unconfirmed and should be checked against CCD state notes.

CA 2011, WV 2013, NM 2014, DE 2013, and NM 2023 are in `config/structural_periods.yaml` as observed issues. They stay scored but leave the clean base. TX 2012 stays listed as documented. The Texas near-zero records leave the clean base through the screen on distance from a school's own level.

**Worth reviewing, not yet flagged:** WV 2016-18 (median school alternates -4, +12, -4 points), GA 2023 (+6.5 points), NY 2015 (3.7% near-zero mismatch), TN 2019 (no adjacent year to compare).

## Rules

Three of the plan's M1 rules never fire on this data: negative counts, free plus reduced inconsistent with the total (0 of 487,603), and state-year all zeros. The raw negatives are all missing codes, and the total appears to be derived from its parts. Only `rate_gt_1` has real hard violations (132). M1 will contribute little on its own.

## Clean base

293,899 of 509,592 reported records (57.7%) pass. WV (37.0%) and NM (37.8%) are lowest, and they also have the highest CEP shares. Year-over-year change in the clean base, for setting injection magnitudes: median 2.5 points, 90th percentile 8.5, 99th percentile 16.9.

## Joins and identifiers

- **Crosswalk.** 1,796 ID changes linked, 1,665 of them changing district, and 1,071 in California. The median rate change across a link is 2.9 points, as expected for true continuations. Ambiguous matches stay unlinked.
- **SAIPE.** Direct match for 60-98% of school-years by state. NYC's 32 geographic districts map to the citywide estimate. The remainder use the nearest regular school's district, at a median of 0.7 km.

## Open items that affect later phases

1. **CEP is still unobserved before 2014.** FRAC starts in SY 2014-15, so 201,969 reported records from 2008-13 have no participation evidence, including the pilot years. In 2014-15 FRAC can only confirm participation, because its blanks are not answers. A conservative proxy keeps likely CEP records out of the clean base.
2. **Provision 2 as `lunch_program` code 4 remains inferred.** Code 2 as CEP is confirmed against FRAC.
3. **CEP pilot years conflict across sources** for NY, WV, GA, and MA. All four use the earlier candidate year, which only widens the proxy window.
4. **CCD state notes are not in the data folder**, so documented changes are limited to Texas.
5. **New injection types are set as a trial.** `config/injection.yaml` puts near-zero runs in the design set and keeps scrambled state-years locked. `PLAN.md` Section 4 has not been edited to match.

## FRAC evidence

FRAC CEP lists come from the `frac_matching` project's scored matches. FRAC IDs and names are unreliable, so this work uses them only through that project's matches and applies further limits.

**Trust.** Of 237,499 listed school-years in the panel, 222,932 count as trusted. A match is untrusted when flagged for review, inferred from another year (`panel_fill`, `carry_years`), filed under a likely non-public LEA, or more than a factor of two off CCD enrollment. An untrusted "yes" only keeps a record out of the clean base.

**How the answers are read.**

- A trusted "yes" sets CEP when CCD does not say otherwise.
- An explicit "N" sets not-CEP. A blank does not, which covers every non-participant in 2014-16: the 2016 file misses up to 30% of schools CCD reports as CEP in a state.
- A school absent from FRAC, or a row left unmatched, says nothing. 11.7% of study-state rows are unmatched, and NY and MA are worst at 20-40%.
- When CCD says CEP and FRAC says no, CCD stands. When FRAC says CEP and CCD says no, status stays unknown and the record leaves the clean base. 4,077 reported records conflict.

**What it changed.** `lunch_program` code 2 is confirmed as CEP: 81% of trusted FRAC CEP schools carry it, against 1.1% of FRAC non-participants. CCD's CEP field fails in TN 2020-21 and IL 2021, where it marks 0-4% of FRAC's CEP schools, so those years rely on FRAC. Reported records with unknown status fall from 305,273 to 278,237, and 11,375 records in 2014-15 are newly identified as CEP.

**Limits to keep in mind.** FRAC CEP shares are not state participation rates, because the files vary in what they cover: the 2023 lists are almost entirely CEP schools. Agreement with CCD is lower in NY 2023 (68%) and DE 2023 (82%), and the cause is unresolved. ISP is kept for trusted matches where it lies between 0 and 1, and is not yet used. Among CEP schools it correlates only 0.34 with reported FRL.
