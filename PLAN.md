# FRL Anomaly Detection: Research and Implementation Plan

Draft 4, 2026-11-09. Builds on the project proposal and overrides it where noted. Data has not been inspected yet, so statements about specific fields or years are to be checked in Phase 1. Decisions from review are listed in Section 10.

---

## 1. Goal and output

For every reported FRL value in a school-year, estimate the probability that the value is incorrect. Other fields being wrong does not count. An error may belong to one school or be shared by a district, state, or other group.

The aim is the best detection performance possible, with graph methods as the main area of exploration. No method is favored in advance, and fraud detection is one source of ideas among several. The final model is chosen by the rule in Section 5.

### What counts as "incorrect"

A record is incorrect when the reported value does not reflect the number of students eligible for free or reduced-price lunch under the standard definition. This covers reporting mistakes (zeros, copied values) and valid-looking reports with a changed meaning (definition changes, CEP-inflated values).

- **CEP (D1).** A CEP-inflated value counts as incorrect only when the inflation is at least 10 percentage points of FRL rate. Inflation is measured against the school's uninflated rate when injecting, and against `frl_expected` on real data. Participating in CEP is not itself an error, and smaller inflation is not an error. All results are reported with and without CEP so that easy CEP cases cannot inflate performance.
- **Missing values.** Reported-missing codes are not scored as errors. Zeros are scored.
- **Real change is not error.** Boundary changes, reorganizations, charter growth, and economic shocks are true changes, and false flags on them are measured directly (Section 7).

### Output table (one row per school-year)

| Column | Meaning |
|---|---|
| `p_error` | Calibrated P(FRL value incorrect), from all levels combined |
| `p_error_school`, `p_error_district`, `p_error_state` | P(error originates at that level) |
| `p_error_<group>` | Same, for any added grouping (county, charter sector, etc.) |
| `type_posterior_*` | Likelihood of each known type, plus `unknown` |
| `frl_expected`, `frl_lo`, `frl_hi` | Expected FRL rate and interval, a by-product useful for imputation |
| `score_<method>` | Each method's own score, for comparison and debugging |
| `evidence` | The main drivers of the flag, for human review |

Companion tables give the same probabilities per district-year and state-year.

---

## 2. Six design principles

These are what let the approach work for error types we have not listed.

1. **Model FRL conditional on everything else.** Each general method asks "how surprising is this FRL value, given its context?" It does not ask whether the record as a whole is unusual. Standard reconstruction detectors flag oddities in any column, which is the wrong target here.
2. **Leave the suspect unit out.** A shared error hides itself: if a whole district is wrong, that district's peers look normal. Each school-year therefore gets three expected values, computed without (a) its own value, (b) any same-year value from its district, and (c) any same-year value from its state. Comparing the three indicates the level at which the error occurs.
3. **Compare unit-level statistics that do not depend on error type.** For each group-year, measure shift (mean residual), collapse or inflation of spread, excess ties or point masses, and tail weight. Each is compared with what other units and years make normal. A new error type usually disturbs at least one of these.
4. **Make geography configurable.** Levels are defined in a registry, so adding county, charter sector, grade span within state, or supervisory union requires one configuration line.
5. **Test on error types the methods never saw.** Some injected types stay locked until final evaluation (Section 4).
6. **Use every year that exists, on both sides.** A score draws on earlier and later years, excluding the value being scored. The most recent data year has only earlier years (Section 3).

---

## 3. Data and graph

### Inputs (to be confirmed against your files)

| Source | Use | Known cautions |
|---|---|---|
| CCD school files | FRL counts, enrollment, grade span, locale, charter, Title I, race/ethnicity, IDs | ID changes across years; free and reduced may need to be handled separately |
| CCD lunch-program and direct-certification fields | CEP status and an independent count, where present | Coverage varies by year |
| SAIPE | CEP-independent district poverty benchmark | Modeled and noisy; covers resident children; independent charter districts need a host-district mapping |
| FRAC CEP lists | School-level CEP participation | Coverage and matching quality |
| CCD state notes | State-year reporting changes | Text, needs coding |
| Other administrative sources you hold | Further anchors | Depends on what is available |

### Canonical panel

- One row per school-year, with count and rate versions of FRL, and free and reduced kept separately where reported.
- A persistent school ID that follows NCES ID changes, plus event flags for openings, closures, mergers, and grade-span changes.
- A period table for structural changes: CEP rollout (pilot states from 2011-12, nationwide 2014-15), Provision 2 cycles (which can legitimately repeat base-year values), documented state definition changes such as Texas 2012, and the 2020-22 pandemic meal waivers.

### Handling denominator problems

A wrong enrollment can make a correct FRL count produce a strange rate. Models see count and rate along with enrollment's own stability. Training also injects errors into non-FRL columns with label 0, which teaches supervised models that those are not FRL errors.

### Graph

Heterogeneous, following the proposal.

| Node types | school-year, district-year, state-year, and optional group-year hubs |
|---|---|
| Temporal edges | School to itself in adjacent years, in both directions, as in the proposal |
| Membership edges | School to district, district to state, plus reverse |
| Peer edges (new) | k-nearest schools by non-FRL traits, in other districts, giving a comparison that shared errors cannot contaminate |
| Lockstep edges (new) | Schools in a group whose FRL values tie more closely than chance predicts |

### Time direction (D2)

The method runs retroactively and is not a forecast, so a score for year t uses every other year that exists, before and after t. Data that does not exist yet is never assumed.

- **Most recent year.** It has only earlier years, so it is scored one-sided. During training, later years are randomly hidden for a share of records so that models learn to work without them. Earlier years are hidden the same way, to prepare models for 2008, which has no past.
- **Edge years.** 2008 and the most recent year are scored and reported separately from interior years, because they have one side of evidence.
- **Iterative scoring.** Scoring runs in 2-3 passes. After each pass, a school's other years are downweighted by their own error probability. Without this, a shock contaminates its neighboring years' expected values, and the years inside a persistent error look normal next to each other.
- **Shocks and breaks.** Interior years can separate a one-year shock from a persistent break, because both sides are visible. In the most recent year they look identical and share one type label.
- **Revisions.** When a new data year is added, scores for earlier years can change, most of all for the year just before it. Output files record the last data year used.

---

## 4. Labels and synthetic errors

### Injection framework

Corrupt records that pass the Phase 1 screens, and record `is_error`, `type`, `level`, `unit_id`, original and injected value, magnitude, and fold. Injection happens separately in each fold, so an injected shared error cannot cross a split.

| Set | Types | Use |
|---|---|---|
| **Design** (from proposal, plus near-zero runs as a trial after the Phase 1 audit) | State-year zeros; near-zero runs across a district's high-poverty schools for several years; district-level copying; one-year shocks; persistent level breaks; CEP-style ceilings that raise the rate by at least 10 points (schools already above 90% are not eligible) | Training and development |
| **Locked novel** | Carry-forward of last year's value; reduced-price dropped (free only); value swap between two schools in a district; scale errors (percent stored as count, factor of 10); coarsening or rounding; errors limited to one sector within a state-year; sub-state regional shifts; scrambled state-years | Untouched until final evaluation |
| **Negative controls** | Corruption of enrollment, race, or other non-FRL fields, labeled 0; CEP-style inflation under 10 points, labeled 0 | Train supervised models; test FRL-specificity and the CEP threshold |

Features or rules aimed at a locked type cannot be added before the final evaluation. Afterward, all types are unlocked and the production model is retrained on them.

**Generic-stage test (D8).** The locked set also measures the label-free generic stage, not only the final model. `src/eval/generic_stage.py` injects each locked type into a sample, scores it with the label-free methods only (M1, M2, M4, M6, M5 at its default parameters, and their rank average), and reports recall at a 1% false-flag rate, in the top 1% and 5%, and the share of injected events with at least one flagged record. Design types run through the same protocol for comparison. No supervised model is trained or tuned on these runs, and the locked injectors still refuse every other caller. Four locked types already have partial coverage from features built for general reasons: scrambled state-years (observed in CA 2011 and listed in `structural_periods.yaml`), sector and regional shifts (unit statistics at the `state_charter_sector` and `county` levels), and reduced-price dropped (`free_share` and `reduced_rate` in M3). Their locked results overstate novelty and carry that caveat wherever they are reported.

Magnitudes are matched to the real errors seen in Phase 1 and varied, so that results can show recall against error size. Injection rate is also varied.

### Real labels (deferred, D3)

Model design uses synthetic injection only. The hand-coded errors and the random audit sample are not part of the current work, and Section 6 describes where they would plug in later.

### Contamination

"Clean" records still contain undiscovered errors, so negatives are really unlabeled. Consequences: synthetic precision is understated, training uses robust losses and trimming of extreme residuals, and positive-unlabeled training is a sensitivity check.

This matters more with synthetic-only design, and the sample was chosen for its CEP problems. Real CEP-participating school-years and state-years with documented reporting changes are therefore left out of the negative class and out of the injection base. They are still scored.

---

## 5. Methods

All methods produce a score per school-year. Section 6 converts scores to probabilities.

| ID | Method | Family | Needs labels? | Handles unknown types? |
|---|---|---|---|---|
| M1 | Consistency rules | Deterministic | No | No |
| M2 | Generalized ESD plus change-point detection per series | Time series | No | Partly, within-school only |
| M3 | XGBoost with relational features | Supervised | Injected | Limited to patterns learned |
| M4 | Conditional FRL model with leave-unit-out residuals | Semi-parametric | No | **Yes**; residuals also feed other methods |
| M5 | Hierarchical factor graph | **Graph, probabilistic** | Few parameters | **Yes** |
| M6 | Lockstep detector | **Graph, density-based** | No | Tie-type errors at any level |
| M7 | Heterogeneous GNN (proposal) | **Graph, deep** | Injected | To be tested |
| M8 | Masked-FRL graph autoencoder | **Graph, deep** | No | **Yes, by design** |
| M9 | Boosted trees on multi-hop graph aggregates | **Graph, tree-based** | Injected | To be tested |
| M10 | Spectral band-pass GNN | **Graph, deep** | Injected | To be tested |
| M11 | Heterogeneous graph transformer | **Graph, deep** | Injected | To be tested |
| M12 | Sequence encoder combined with GNN | **Graph, deep** | Injected | To be tested |

**M1, rules.** Rate above 1, negative counts, free plus reduced inconsistent with the total, state-year all zeros. Sets probability near 1 where a violation is logically certain, and defines the clean base for injection.

**M2, series methods.** Generalized ESD on each school's series (the lab's planned method), plus PELT change-point detection for persistent breaks, which ESD handles poorly. Both run on each school's full series. Schools with fewer than 5 years of data get no M2 score. This is the reference for "no cross-unit information."

**M3, XGBoost.** Features: deviation from own trend (excluding the year being scored), within-district spread, state-year zero share, SAIPE gaps, tie rates, the leave-unit-out residuals from M4, and unit-level statistics. GADBench suggests this could beat the GNNs, so it is the key comparison.

**M4, conditional FRL model.** Cross-fitted gradient boosting with a robust loss predicts each school-year's FRL distribution using its earlier and later years, peers, SAIPE, CEP status, and school traits. It is fitted three times, using the masks of Principle 2. Standardized residuals and unit-level statistics go into an empirical-Bayes two-groups model (Efron's local false discovery rate), which estimates P(error | residual) at each level without any injected labels. A split-conformal version gives distribution-free p-values as a check.

**M5, hierarchical factor graph.** Adapted from collective fraud detection, notably FraudEagle and SpEagle, which combine per-node evidence with belief propagation over a network.

- Binary hidden variable: "this unit has an error," for each school-year, district-year, state-year, and optional group-year.
- Evidence per node: M4's level-specific probabilities and M6's lockstep scores.
- Membership factors: a state-year or district-year error raises the probability that its members are wrong (noisy-OR).
- Temporal factors: linking adjacent years in both directions, so the years of a persistent error reinforce each other.
- Inference: loopy belief propagation across levels and years, with few parameters, fitted to injected labels.

Reporting errors resemble fraud rings in one useful way: a group behaves in a coordinated way that no single member reveals. They differ in not being adversarial. Explaining-away is the main benefit: when a district-level error explains its schools' residuals, the model assigns the error to the district instead of flagging many independent schools.

**M6, lockstep detector.** Adapted from CopyCatch and FRAUDAR. In each group-year, build a graph linking schools with nearly identical FRL rates, compare the density to a binomial null that accounts for school size, and score groups by excess density. This catches copying, including at levels we have not anticipated. It stands alone and also feeds M5.

**M7, heterogeneous GNN.** The proposal's R-GCN with difference messages into schools and PNA aggregation into hubs, trained on injected labels and negative controls. Also includes the proposal's baselines (GraphSAGE, plain R-GCN) and ablations of each relation and each model change. One change: class-weighted loss distorts probabilities in a way temperature scaling cannot fully repair, so calibration follows Section 6.

**M8, masked-FRL autoencoder.** Same graph, but FRL is hidden at target nodes and the model must predict it from the graph. The reconstruction residual feeds the two-groups model of M4. Unlike DOMINANT, it only reconstructs FRL. It needs no injected labels, so it should generalize better than M7 to new error types. DOMINANT remains an optional reference.

**M9, boosted trees on graph aggregates.** Features from each node's 1-hop and 2-hop neighbors, per relation, go to XGBoost. This is the RF-Graph and XGB-Graph approach, which ranked at or near the top in GADBench. It is cheap, so it runs first among the learned graph methods and sets the bar for the deep models.

**M10, spectral GNN.** BWGNN-style band-pass filters per relation. Anomalies tend to show up as high-frequency signal on a graph, which matches the proposal's concern that ordinary message passing smooths deviations away.

**M11, heterogeneous graph transformer.** HGT-style attention lets the model learn how much to trust each relation and neighbor, instead of the fixed averaging in M7. This may help when some peers or years are themselves wrong.

**M12, sequence plus graph.** A bidirectional GRU or small transformer encodes each school's full series, and message passing then compares schools within each district-year and state-year. M7 sees only adjacent years per layer, while this sees the whole trajectory directly.

**Ensemble.** Stacked logistic regression over method logits, fitted in nested folds on design types only, so that locked novel types still test it fairly.

### Choosing the final model

- **Selection metric.** Mean AUPRC across design error types, each weighted equally. Supervised methods are scored leave-one-type-out, which trains on the other types and tests on the one left out, so the choice rewards detecting errors the model was not trained on.
- **Generalization figure (D8).** Generic-stage recall on the held-back types, from `src/eval/generic_stage.py`, is the measure of how much an unnamed error type would surface for review. Any model built for a named type (a type expert) is selected on that type only, since leave-one-type-out is trivially poor for it.
- **Procedure.** Screen every method on `dev`. Compare the top few and their stack on `full`, using design types only.
- **Outcome.** The winner can be any single method or a stack, graph-based or not. It is fixed before the locked novel types are unlocked, and those results are reported once, without changing the choice.
- **Scope.** Every method keeps the common score interface, so a new graph method can be added and compared without other changes.

---

## 6. From scores to real probabilities

The current work calibrates on held-out injected data. Injected data has an error rate that we choose, so the calibrated value means P(error) given an assumed error rate, and the output must be documented that way.

**Current approach.**

1. Fit beta or isotonic calibration on held-out injected folds, per level, on unweighted scores.
2. Keep the assumed error rate as a parameter. A prior-shift adjustment (Saerens et al., 2002) restates probabilities for any other rate without retraining.
3. Use the error rate estimated by M4's two-groups model as the default. It comes from the real data and needs no labels, but it is an estimate and also absorbs real changes that look like errors.
4. Report calibration across a range of injected rates, so that sensitivity to this assumption is visible.

**Later stage, deferred.** A stratified random audit would replace the assumed rate with a measured one: sample by score with known probabilities, hand-code with scores hidden, and fit a design-weighted calibration. About 500 records is a starting size. The hand-coded known errors would add a recall test on real errors. Until then, results show performance on synthetic errors only.

---

## 7. Evaluation

### Splits

- **School and district-level errors:** hold out whole districts, as proposed. Held-out districts are removed from training-graph hub aggregates.
- **State-year errors:** leave one state out. Holding out only districts would leave the same state-year error visible in training districts, so results would be optimistic.
- State-year sample size is small (about 160 in 10 states over 16 years), so all state-level metrics carry confidence intervals from cluster bootstrapping.

### Metrics, by error type and level

| Question | Measure |
|---|---|
| Ranking | AUPRC, recall in top 1% of flags |
| Unknown errors | Same metrics on locked novel types; leave-one-type-out on design types |
| Probability quality | Calibration error and Brier score on held-out injected data, across injected rates |
| CEP threshold | Separation of inflation at or above 10 points from smaller inflation |
| Persistent errors | Recall by position within a break; false flags in clean years next to a one-year shock |
| Edge years | Recall and calibration for 2008 and the most recent year, compared with interior years |
| Target masking | Automated test that changing a record's own FRL value leaves its expected value unchanged |
| Level attribution | Accuracy in naming the originating level |
| FRL specificity | Score change when non-FRL fields are corrupted, which should be near zero |
| False flags on real change | Flag rate around documented reorganizations, recession and pandemic periods |
| Sensitivity | Recall against error magnitude; stability across injection rates |

Comparing injected to real performance, which tests the benchmark weakness noted by Liu et al., waits for the deferred hand-coded labels.

---

## 8. Phases

| Phase | Work | Finished when |
|---|---|---|
| 0 | Set up repo, config, level registry, sample profiles, environment | Pipeline runs end to end on `smoke` |
| 1 | Data audit and panel: field profiling, ID crosswalk, join quality, rules, structural-change table, first review of the most extreme records | Panel passes reconciliation tests; report of observed error patterns |
| 2 | Injection framework, label schema, folds, negative controls, metrics harness | Each injector tested; split-leakage and target-masking tests pass |
| 3 | M1, M2, M3 | First benchmark table |
| 4 | M4 with three masks and two-groups model | Beats M2 on shared errors; review of top residuals |
| 5 | Graph build; M9, M6, M5 | Benchmark table updated; level attribution compared with unit-independent scoring |
| 6 | M7, M8, M10-M12, GNN baselines, ablations on `dev` | All methods in the benchmark table; ablation table finished |
| 7 | Stack; choose final model by the Section 5 rule; calibrate on held-out injected data | Choice recorded; calibration across injected rates reported |
| 8 | Unlock novel types once; final evaluation on the 10-state sample; retrain production model; write-up and release | Final tables; output files delivered |

### Sample sizes for testing

Development and method comparison run on small samples to save compute. Samples take whole districts with all their years, because sampling individual schools would break district statistics and copying signals. Seeds are fixed so runs can be compared.

| Profile | Scope | Use |
|---|---|---|
| `smoke` | 2 states, about 20 districts each, 1 fold | Checking that code runs |
| `dev` | 4 states, about 15% of districts, 2-3 folds, fewer GNN epochs | Method development and comparison |
| `full` | 10 states, all districts, all folds | Finalist comparison, final evaluation, and production scores only |

Sizes are starting points, to be adjusted after Phase 1. In small samples, state-level statistics rest on fewer districts, so state-level results from `dev` are only rough.

### Project layout

```
config/       levels, injection, model settings
src/data/     panel build, crosswalks, rules
src/inject/   error injectors, negative controls
src/features/ masked and relational features
src/models/   one module per method, common score interface
src/calibrate/ audit sampling, calibration
src/eval/     metrics, splits, reports
tests/        injector, leakage, and panel tests
```

Stack: Python, pandas or polars, scikit-learn, XGBoost or LightGBM, ruptures, PyTorch Geometric.

---

## 9. Main risks

| Risk | Mitigation |
|---|---|
| Persistent breaks are ambiguous about which side is wrong | Anchor to SAIPE and state notes; injected labels mark all post-break years |
| Years inside a persistent error resemble each other | Iterative downweighting of flagged years; SAIPE and peer comparisons that do not depend on own history; recall measured by position within the break |
| Weaker evidence in the most recent year | Training with later years hidden; edge years reported separately |
| Synthetic-only design may not transfer to real errors | Locked novel types; review of top-scoring real records; deferred hand-coded test |
| Few independent state-year events | Partial pooling across states; intervals |
| SAIPE noise or charter mismatch creating false flags | Treat SAIPE as noisy context; host-district mapping; test charters separately |
| GNNs learn only the injected patterns | Locked novel types; M8 and M4 as label-free alternatives |
| GNN no better than XGBoost | A legitimate finding; reported as is |
| Assumed error rate drives the probabilities | Rate is an explicit parameter; sensitivity reported; deferred audit can replace it |

---

## 10. Decisions

- **D1, CEP:** Inflation of at least 10 points counts as incorrect, reported with and without CEP.
- **D2, time:** Retroactive and two-sided. Each year uses earlier and later years that exist, and the most recent data year uses earlier years only.
- **D3, hand labels:** Design uses synthetic injection. Hand-coded labels and audit are deferred.
- **D4, geography:** Errors can be shared at school, district, state, or other groupings, and can include exchanges such as values swapped between schools.
- **D5, scope:** 10 states, 2008-2023, no deadline. Small samples for testing.
- **D6, goal:** Best detection performance, with a focus on trying relevant graph methods. No method is favored in advance, including the proposal's GNN and the fraud-derived methods.
- **D9, known types unlocked (2026-11-14):** The goal is to find as many instances of the known error types as possible, so all 14 named types (design and formerly locked) are used for training and for type-aimed features. Overlap between types is accepted. `config/injection.yaml` sets `unlocked: true`, and the locked list is kept only for reporting by set. The locked-type results in D8 become a record of the generic stage before the unlock. Results on formerly locked types are no longer evidence about unknown error types; the generic-stage test is the only such evidence. Type experts are M13 (`src/models/m13_experts.py`), one boosted model with a softmax head over `none` and every type, benchmarked by `src/eval/expert_benchmark.py`.
- **D8, locked set (2026-11-14):** The locked types test the label-free generic stage as well as the final model. Generic-stage recall on them is the generalization figure, type experts are selected on their own types, and the four partly covered types (scrambled state-year, sector, regional, reduced dropped) carry a caveat. The lock on supervised training and on type-aimed features stays until Phase 8.
- **D7, injection types after the audit:** Near-zero runs join the design set as a trial, and scrambled state-years join the locked novel set. Both patterns were seen in real data (Texas 2008-11, California 2011).

## References added to the proposal

Akoglu, Chandy, Faloutsos (2013), FraudEagle. Rayana, Akoglu (2015), SpEagle. Beutel et al. (2013), CopyCatch. Hooi et al. (2016), FRAUDAR. Efron (2004), large-scale simultaneous testing. Bates et al. (2023), conformal p-values for outliers. Killick et al. (2012), PELT. Hou et al. (2022), GraphMAE. Kiryo et al. (2017), non-negative PU learning. Hu et al. (2020), Heterogeneous Graph Transformer.
