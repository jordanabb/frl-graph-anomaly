# FRL anomaly detection

Estimates the probability that each reported free or reduced-price lunch value in the CCD is incorrect. `PLAN.md` is the research plan. Phases 0 to 6 are implemented.

## Setup

```bash
python3.11 -m venv .venv && .venv/bin/pip install -e '.[dev]'    # add ,gnn for Phase 6
```

Raw extracts live in `data/raw/`, copied from the earlier `anomaly_detection` project and checked against its snapshot manifest.

## Run

```bash
python -m src.data.frac                 # copy study-state FRAC matches from frac_matching
python -m src.data.panel                # build data/processed/ (under a minute)
python -m src.data.audit                # write reports/phase1_audit.md
python -m src.pipeline --profile smoke  # smoke, dev, or full; scores, injects, and writes runs/<profile>/
python -m src.eval.gnn_benchmark --profile dev  # GNNs and ablations, after the main benchmark
python -m src.eval.review               # write reports/phase4_review.md (top residuals on real data)
python -m src.eval.generic_stage --profile dev  # label-free recall on locked types, reports/generic_stage_dev.md (D8)
python -m src.eval.expert_benchmark --profile dev  # M13 type experts on all known types, reports/expert_benchmark_dev.md (D9)
pytest
```

## Where things are

| Path | Contents |
|---|---|
| `config/levels.yaml` | Level registry; one line adds a grouping |
| `config/profiles.yaml` | `smoke`, `dev`, and `full` samples |
| `config/rules.yaml` | M1 rules and clean-base screens |
| `config/structural_periods.yaml` | CEP windows, pandemic years, documented and observed state-year issues |
| `src/data/` | Panel, ID crosswalk, rules, structural flags, sampling, audit |
| `config/injection.yaml` | Design, locked, and control types with their rates and magnitudes |
| `src/inject/` | Injectors; locked types refuse to run without `allow_locked=True` |
| `src/features/masked.py` | Leave-unit-out context for the three masks |
| `src/eval/splits.py`, `src/eval/metrics.py` | District and state hold-outs; Section 7 metrics |
| `src/models/base.py` | Common score interface for every method |
| `src/models/m1_rules.py`, `m2_series.py`, `m3_xgb.py`, `m4_conditional.py`, `m5_factor_graph.py`, `m6_lockstep.py`, `m9_graph_xgb.py` | Implemented methods |
| `src/models/gnn/` | M7, M8, M10, M11, M12, GNN baselines |
| `src/features/graph.py` | Temporal, peer, lockstep edges and multi-hop aggregates |
| `src/models/two_groups.py` | Empirical-Bayes posteriors and conformal p-values |
| `src/eval/benchmark.py`, `reports/benchmark_<profile>.md` | Method comparison and its report |
| `src/eval/generic_stage.py`, `reports/generic_stage_<profile>.md` | Generic-stage test on the locked types with label-free methods only (D8) |
| `src/models/m13_experts.py`, `src/features/type_features.py` | Multi-class type experts and type-aimed features (D9) |
| `src/eval/expert_benchmark.py`, `reports/expert_benchmark_<profile>.md` | Benchmark of M13 against M3 and M4 on every known type |
| `src/eval/output.py` | Output table from Section 1 of the plan |
| `reports/phase1_findings.md` | Observed error patterns and open items |
| `reports/rule_based_anomaly_candidates.csv` | Suspected anomalies from fixed pattern checks, for human review; `..._summary.md` defines each rule. Built by `python -m src.eval.rule_based_candidates`, and must not feed the models |

Probability columns in the output are empty until calibration exists (Phase 7).
