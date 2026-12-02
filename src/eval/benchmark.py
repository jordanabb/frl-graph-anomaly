"""Method comparison on held-out injected errors (Sections 5 and 7).

Each method is scored on the same test injections. Supervised methods are also
scored leave-one-type-out, which is what the selection metric uses.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import REPORTS, RUNS
from src.data.panel import load_panel
from src.data.sample import get_profile, sample_districts
from src.eval import metrics as M
from src.eval.splits import district_rotations, role_frames, state_rotations
from src.inject import design_types, inject, state_level_types
from src.models.m1_rules import M1Rules
from src.models.m2_series import M2ESD, M2PELT, M2Series
from src.models.m3_xgb import M3XGB
from src.models.m4_conditional import M4Conditional
from src.models.m5_factor_graph import M5FactorGraph
from src.models.m6_lockstep import M6Lockstep, lockstep_table
from src.models.m9_graph_xgb import M9GraphXGB

UNSUPERVISED = (M1Rules, M2Series, M2ESD, M2PELT, M4Conditional, M6Lockstep)
SHARED_TYPES = ["state_zero", "near_zero_run", "district_copy"]  # errors a whole unit shares
EVENT_FLAGS = ["ev_id_change", "ev_leaid_change", "ev_possible_absorb", "ev_possible_split", "pandemic"]
RECALL = "recall@1%"
RECALL_FPR = "recall_fpr@1%"


def _fit_booster(cls, frames, types, seed, multiplier, residuals=False):
    """Train on injected train-role data; validate on separately injected val-role data."""
    train = inject(frames["train"], types=types, seed=[seed, 1], rate_multiplier=multiplier)
    val = inject(frames["val"], types=types, seed=[seed, 2], rate_multiplier=multiplier)
    return cls(seed=seed, residuals=residuals).fit(train.frame, train.labels, val=(val.frame, val.labels))


def build_jobs(sample: pd.DataFrame, profile: dict) -> list[tuple]:
    """(rotation, types tested there). School and district errors hold out districts;
    state-year errors leave a state out. Positions are stable, so seeds can be matched."""
    state_types = [t for t in design_types() if t in state_level_types()]
    other_types = [t for t in design_types() if t not in state_level_types()]
    jobs = [(r, other_types) for r in district_rotations(sample, profile["folds"], profile["seed"])]
    return jobs + [(r, state_types) for r in state_rotations(sample, profile["seed"], profile["folds"])]


def _clean_rows(labels: pd.DataFrame) -> np.ndarray:
    return M.eval_mask(labels) & labels.is_error.eq(0).to_numpy() & ~labels.control.to_numpy(bool)


def _per_type(score, labels) -> pd.DataFrame:
    table = M.evaluate_types(score, labels)
    return table[~table.index.str.startswith("macro")].reset_index()


def _pooled(rows: list[pd.DataFrame], value: list[str], keys: list[str]) -> pd.DataFrame:
    """Average recall across runs, weighted by positives."""
    data = pd.concat(rows, ignore_index=True)
    data = data[data.n_pos > 0].assign(_w=lambda x: x.recall * x.n_pos)
    grouped = data.groupby(keys, sort=False)
    return pd.DataFrame({"n_pos": grouped.n_pos.sum(), "recall": grouped._w.sum() / grouped.n_pos.sum()}).reset_index()


def run_benchmark(profile_name: str = "smoke", out_dir=None, report: bool = True) -> pd.DataFrame:
    profile = get_profile(profile_name)
    seed = profile["seed"]
    sample = sample_districts(load_panel(profile["states"]).schools, profile)
    jobs = build_jobs(sample, profile)

    results, magnitude, position, edges, flags, control_flags, extras, m5_params = [], [], [], [], [], [], [], []
    first, last = int(sample.year.min()), int(sample.year.max())
    for number, (rotation, test_types) in enumerate(jobs):
        frames = role_frames(sample, rotation)
        run_seed = seed + number
        mult = profile["train_rate_multiplier"]
        without = {t: [x for x in design_types() if x != t] for t in test_types}
        variants = {"m3": (M3XGB, False), "m9": (M9GraphXGB, False)}
        if profile.get("include_m3r"):
            variants["m3r"] = (M3XGB, True)
        held = {(variant, t): _fit_booster(cls, frames, types, run_seed, mult, residuals=res)
                for variant, (cls, res) in variants.items() for t, types in without.items()}

        # M5's few parameters come from separately injected validation data.
        val = inject(frames["val"], types=design_types(), seed=[run_seed, 3], rate_multiplier=mult)
        val_m4 = M4Conditional(seed=run_seed).run(val.frame).table
        val_m6 = lockstep_table(val.frame)
        m5_full = M5FactorGraph().fit(val.frame, val_m4, val_m6, val.labels)
        m5_held = {t: M5FactorGraph().fit(val.frame, val_m4, val_m6, val.labels, exclude=t) for t in test_types}
        m5_params.append({"rotation": rotation.name, **m5_full.params})
        methods = {cls.name: cls() for cls in UNSUPERVISED}
        for variant, (cls, res) in variants.items():
            methods[variant] = _fit_booster(cls, frames, design_types(), run_seed, mult, residuals=res)

        for draw in range(profile["test_draws"]):
            test = inject(frames["test"], types=test_types, seed=[seed, number, draw],
                          rate_multiplier=profile["test_rate_multiplier"])
            context = dict(rotation=rotation.name, scheme=rotation.scheme, draw=draw)
            for name, method in methods.items():
                score = method.score(test.frame).score
                results.append(_per_type(score, test.labels).assign(method=name, **context))
                tagged = dict(method=name, rotation=rotation.name, draw=draw)
                magnitude.append(M.recall_by_magnitude(score, test.labels).assign(**tagged))
                position.append(M.recall_by_position(score, test.labels).assign(**tagged))
                edges.append(M.edge_year_report(score, test.labels, first, last).assign(**tagged))
                flags.append(M.false_flag_rate(score, test.frame, test.labels, EVENT_FLAGS).assign(**tagged))
                control_flags.append(M.control_flag_rate(score, test.labels).assign(**tagged))
                extras.append({"method": name, "metric": "cep_threshold_auprc", "rotation": rotation.name,
                               "value": M.cep_threshold_separation(score, test.labels)})
                if name == "m4":
                    details = method.details.table
                    m4_table = details
                    results.append(_per_type(-np.log(details.conformal_p), test.labels).assign(method="m4_conformal", **context))
                    extras.append({"method": name, "metric": "level_attribution", "rotation": rotation.name,
                                   "value": M.level_attribution(details.level_pred.to_numpy(dtype=object), test.labels)})
                    extras.append({"method": name, "metric": "conformal_share_below_5pct_on_clean", "rotation": rotation.name,
                                   "value": float(details.conformal_p.to_numpy()[_clean_rows(test.labels)].__le__(0.05).mean())})
            m6_table = methods["m6"].details
            m5_result = m5_full.infer(test.frame, m4_table, m6_table)
            score = m5_result.p_error.where(test.frame.scorable)
            results.append(_per_type(score, test.labels).assign(method="m5", **context))
            tagged = dict(method="m5", rotation=rotation.name, draw=draw)
            magnitude.append(M.recall_by_magnitude(score, test.labels).assign(**tagged))
            position.append(M.recall_by_position(score, test.labels).assign(**tagged))
            edges.append(M.edge_year_report(score, test.labels, first, last).assign(**tagged))
            flags.append(M.false_flag_rate(score, test.frame, test.labels, EVENT_FLAGS).assign(**tagged))
            control_flags.append(M.control_flag_rate(score, test.labels).assign(**tagged))
            extras.append({"method": "m5", "metric": "cep_threshold_auprc", "rotation": rotation.name,
                           "value": M.cep_threshold_separation(score, test.labels)})
            for label, predicted in (("m5", m5_result.level_pred), ("always_school", pd.Series("school", index=test.frame.index))):
                extras.append({"method": label, "metric": "level_attribution", "rotation": rotation.name,
                               "value": M.level_attribution(predicted.to_numpy(dtype=object), test.labels)})
            for t, model in m5_held.items():
                score = model.infer(test.frame, m4_table, m6_table).p_error.where(test.frame.scorable)
                table = _per_type(score, test.labels)
                results.append(table[table.type == t].assign(method="m5_loto", **context))
            for (variant, t), model in held.items():
                score = model.score(test.frame).score
                table = _per_type(score, test.labels)
                results.append(table[table.type == t].assign(method=f"{variant}_loto", **context))

    per_run = pd.concat(results, ignore_index=True)
    summary = _summarize(per_run)
    target = out_dir or RUNS / profile_name
    target.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(target / "benchmark_runs.csv", index=False)
    summary.to_csv(target / "benchmark.csv")
    (target / "m5_params.json").write_text(json.dumps(m5_params, indent=2))
    if report:
        supplements = {
            "Recall by error size": _pooled(magnitude, ["recall"], ["method", "magnitude"]).pivot(index="magnitude", columns="method", values="recall"),
            "Recall by position within a run": _pooled(position, ["recall"], ["method", "position"]).pivot(index="position", columns="method", values="recall"),
            "Recall in edge and interior years": _pooled(edges, ["recall"], ["method", "years"]).pivot(index="years", columns="method", values="recall"),
            "Flag rate on uncorrupted records (threshold flags 1% of clean records)": pd.concat(flags).groupby(["group", "method"], sort=False).flag_rate.mean().unstack(),
            "Flag rate on negative controls (same threshold)": pd.concat(control_flags).groupby(["control", "method"]).flag_rate.mean().unstack(),
            "Other checks": pd.DataFrame(extras).groupby(["metric", "method"]).value.mean().unstack(),
        }
        _write_report(profile_name, profile, summary, supplements)
    return summary


def _summarize(per_run: pd.DataFrame) -> pd.DataFrame:
    """Type-by-method AUPRC with macro rows, equally weighting each design type."""
    grouped = per_run.groupby(["type", "method"])
    table = grouped.auprc.mean().unstack("method")
    design = table.loc[table.index.isin(design_types())]
    table.loc["macro_design"] = design.mean()
    table.loc["macro_design_no_cep"] = design.drop(index="cep_ceiling", errors="ignore").mean()
    table.loc["macro_shared"] = table.loc[table.index.isin(SHARED_TYPES)].mean()
    recall = grouped[RECALL].mean().unstack("method").add_prefix("top1_")
    fpr = grouped[RECALL_FPR].mean().unstack("method").add_prefix("fpr1_")
    design_fpr = fpr.loc[fpr.index.isin(design_types())]
    fpr.loc["macro_design"] = design_fpr.mean()
    fpr.loc["macro_design_no_cep"] = design_fpr.drop(index="cep_ceiling", errors="ignore").mean()
    fpr.loc["macro_shared"] = fpr.loc[fpr.index.isin(SHARED_TYPES)].mean()
    n_pos = per_run[per_run.method == "m1"].groupby("type").n_pos.sum().rename("n_pos_total")
    return table.join(fpr, how="left").join(recall, how="left").join(n_pos, how="left")


def _write_report(name: str, profile: dict, summary: pd.DataFrame, supplements: dict) -> None:
    methods = [c for c in summary.columns if not c.startswith(("top1_", "fpr1_")) and c != "n_pos_total"]
    fprs = [f"fpr1_{m}" for m in methods]
    tops = [f"top1_{m}" for m in methods]
    lines = [f"# Benchmark: `{name}` profile", "",
             f"States {', '.join(profile['states'])}. Test rate multiplier {profile['test_rate_multiplier']}, "
             f"{profile['folds']} folds, {profile['test_draws']} injection draws. Scores come from held-out roles only. "
             "`_loto` columns train without the type they are scored on, which is the figure the selection rule uses. "
             "`macro_shared` averages the errors a whole unit shares.", "",
             "## AUPRC", "", summary[methods].round(3).to_markdown(), "",
             "## Recall at a 1% false-flag rate", "",
             "Share of each type above the score that flags 1% of clean records. It does not depend on the injection rate.", "",
             summary[fprs].round(3).to_markdown(), "",
             "## Recall in the top 1%", "",
             "Each type against the negatives only. A state-year event can be larger than 1% of records, which caps this figure.", "",
             summary[tops].round(3).to_markdown(), "",
             "## Positives", "", summary[["n_pos_total"]].to_markdown(), ""]
    for title, table in supplements.items():
        lines += [f"## {title}", "", table.round(3).to_markdown(), ""]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"benchmark_{name}.md").write_text("\n".join(lines))
