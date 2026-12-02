"""Generic-stage test on held-back error types (Section 4, decision D8).

    python -m src.eval.generic_stage --profile dev

Only label-free methods run here, so nothing is trained or tuned on the locked
types, and the locked injectors can be used without compromising Phase 8. The
question is whether the generic stage surfaces enough of a held-back type that a
reviewer would notice the pattern. Design types run through the same protocol so
the two sets can be compared like for like.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import REPORTS, RUNS
from src.data.panel import load_panel
from src.data.sample import get_profile, sample_districts
from src.eval import metrics as M
from src.inject import design_types, inject, locked_types
from src.models.m1_rules import M1Rules
from src.models.m2_series import M2ESD, M2PELT, M2Series
from src.models.m4_conditional import M4Conditional
from src.models.m5_factor_graph import M5FactorGraph
from src.models.m6_lockstep import M6Lockstep

GENERIC = (M1Rules, M2Series, M2ESD, M2PELT, M4Conditional, M6Lockstep)
# One event covers a whole unit-year. These are injected sparingly, and apart from
# the school-level types, whose context they would otherwise disturb.
UNIT_WIDE = ("state_zero", "scrambled_state_year", "coarsening", "sector_state_year", "regional_shift")
UNIT_RATE_MULTIPLIER = 2
RANKED = ("m2", "m4", "m6")
FRACS = (0.01, 0.05)
# Locked types that general-purpose features already partly cover, so their
# results overstate novelty (Section 4).
PARTLY_COVERED = {
    "scrambled_state_year": "observed in CA 2011 and listed in structural_periods.yaml",
    "sector_state_year": "unit statistics exist at the state_charter_sector level",
    "regional_shift": "unit statistics exist at the county level",
    "reduced_dropped": "free_share and reduced_rate are M3 features",
}


def type_groups() -> dict[str, list[str]]:
    """Unit-wide and school-level types, design and locked together."""
    everything = [*design_types(), *locked_types()]
    return {"unit": [t for t in everything if t in UNIT_WIDE], "school": [t for t in everything if t not in UNIT_WIDE]}


def generic_scores(frame: pd.DataFrame, methods=GENERIC) -> dict[str, pd.Series]:
    """Every label-free score, plus M5 at its default parameters and a rank average."""
    scores, fitted = {}, {}
    for cls in methods:
        method = cls()
        scores[cls.name] = method.score(frame).score
        fitted[cls.name] = method
    if "m4" in fitted:
        table = fitted["m4"].details.table
        scores["m4_conformal"] = (-np.log(table.conformal_p)).where(frame.scorable)
        if "m6" in fitted:
            scores["m5_default"] = M5FactorGraph().infer(frame, table, fitted["m6"].details).p_error.where(frame.scorable)
    ranked = [scores[name].rank(pct=True) for name in RANKED if name in scores]
    if ranked:
        scores["rank_mean"] = pd.concat(ranked, axis=1).mean(axis=1)
    return scores


def event_table(score, labels: pd.DataFrame, fpr: float = 0.01) -> pd.DataFrame:
    """Per type: share of injected events with any flagged record, and the mean
    share of an event's records flagged, at the threshold set on clean records."""
    threshold = M.negative_threshold(score, labels, fpr)
    flagged = np.nan_to_num(np.asarray(score, float), nan=M.UNSCORED) > threshold
    use = M.eval_mask(labels) & labels.is_error.eq(1).to_numpy()
    d = pd.DataFrame({"type": labels.type.to_numpy(dtype=object)[use], "event": labels.event_id.to_numpy()[use],
                      "flagged": flagged[use]})
    per_event = d.groupby(["type", "event"]).flagged.mean()
    out = per_event.groupby("type").agg(events="size", event_hit=lambda s: float((s > 0).mean()), event_flag_share="mean")
    return out.reset_index()


def evaluate(scores: dict[str, pd.Series], labels: pd.DataFrame) -> pd.DataFrame:
    """Per type and method: AUPRC, recall at 1% false flags, top 1% and 5%, and event figures."""
    rows = []
    for name, score in scores.items():
        parts = [M.evaluate_types(score, labels, frac) for frac in FRACS]
        table = parts[0].join([p.drop(columns=["n_pos", "auprc"]) for p in parts[1:]])
        table = table[~table.index.str.startswith("macro")]
        table = table.join(event_table(score, labels).set_index("type"))
        rows.append(table.reset_index().assign(method=name))
    return pd.concat(rows, ignore_index=True)


def summarize(per_run: pd.DataFrame) -> pd.DataFrame:
    """Mean over draws, with macro rows for the locked and design sets."""
    counts = ["n_pos", "events"]
    metrics = [c for c in per_run.columns if c not in ("type", "method", "draw", "group", *counts)]
    grouped = per_run.groupby(["type", "method"])
    table = grouped[metrics].mean().join(grouped[counts].sum())
    sets = {"macro_locked": locked_types(),
            "macro_locked_unit": [t for t in locked_types() if t in UNIT_WIDE],
            "macro_locked_school": [t for t in locked_types() if t not in UNIT_WIDE],
            "macro_design": design_types()}
    macros = []
    for name, types in sets.items():
        part = table[table.index.get_level_values("type").isin(types)]
        macro = part.groupby("method")[metrics].mean().join(part.groupby("method")[counts].sum())
        macro.index = pd.MultiIndex.from_product([[name], macro.index], names=["type", "method"])
        macros.append(macro)
    return pd.concat([table, *macros])


def run_generic_stage(profile_name: str = "smoke", out_dir=None, report: bool = True, draws: int | None = None,
                      methods=GENERIC) -> pd.DataFrame:
    profile = get_profile(profile_name)
    sample = sample_districts(load_panel(profile["states"]).schools, profile)
    multipliers = {"school": profile["test_rate_multiplier"], "unit": UNIT_RATE_MULTIPLIER}
    per_run = []
    for draw in range(draws or profile["test_draws"]):
        for group, types in type_groups().items():
            result = inject(sample, types=types, seed=[profile["seed"], 8, draw, group == "unit"],
                            rate_multiplier=multipliers[group], allow_locked=True)
            table = evaluate(generic_scores(result.frame, methods), result.labels)
            per_run.append(table.assign(group=group, draw=draw))
    per_run = pd.concat(per_run, ignore_index=True)
    summary = summarize(per_run)
    target = out_dir or RUNS / profile_name
    target.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(target / "generic_stage_runs.csv", index=False)
    summary.to_csv(target / "generic_stage.csv")
    if report:
        _write_report(profile_name, profile, summary, draws or profile["test_draws"])
    return summary


def _pivot(summary: pd.DataFrame, metric: str, order: list[str]) -> pd.DataFrame:
    table = summary[metric].unstack("method")
    return table.reindex([t for t in order if t in table.index])


def _write_report(name: str, profile: dict, summary: pd.DataFrame, draws: int) -> None:
    order = [*locked_types(), "macro_locked", "macro_locked_unit", "macro_locked_school", *design_types(), "macro_design"]
    sections = {
        "AUPRC": "auprc",
        "Recall at a 1% false-flag rate": "recall_fpr@1%",
        "Recall at a 5% false-flag rate": "recall_fpr@5%",
        "Recall in the top 1%": "recall@1%",
        "Recall in the top 5%": "recall@5%",
        "Share of injected events with at least one record above the 1% false-flag threshold": "event_hit",
        "Mean share of an event's records above the 1% false-flag threshold": "event_flag_share",
    }
    lines = [f"# Generic stage on held-back error types: `{name}` profile", "",
             f"States {', '.join(profile['states'])}, {draws} injection draws, label-free methods only. Nothing here is "
             "trained or tuned on any injected type, so the locked types are safe to inject (decision D8). Each draw "
             f"injects the school-level types into one copy of the sample (rate multiplier {profile['test_rate_multiplier']}) "
             f"and the unit-wide types (state-year, sector, county) into another (multiplier {UNIT_RATE_MULTIPLIER}). "
             "Design types go through the same protocol for comparison. `m5_default` uses the parameters in "
             "`config/models.yaml`, and `rank_mean` averages the percentile ranks of m2, m4, and m6.", "",
             "The question is whether the generic stage would surface a type that no reviewer has been told about. "
             "Event figures matter most for that: a unit-wide error with a third of its records flagged is visible "
             "to a reviewer even when record-level recall is modest.", "",
             "Locked types with partial coverage from general-purpose features, whose results overstate novelty:", ""]
    lines += [f"- `{t}`: {why}" for t, why in PARTLY_COVERED.items()] + [""]
    for title, metric in sections.items():
        lines += [f"## {title}", "", _pivot(summary, metric, order).round(3).to_markdown(), ""]
    counts = summary[["n_pos", "events"]].unstack("method")
    counts = pd.DataFrame({"n_pos_total": counts["n_pos"].iloc[:, 0], "events_total": counts["events"].iloc[:, 0]})
    lines += ["## Positives, summed over draws", "", counts.reindex([t for t in order if t in counts.index]).astype(int).to_markdown(), ""]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"generic_stage_{name}.md").write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="smoke", choices=["smoke", "dev", "full"])
    p.add_argument("--draws", type=int, default=None)
    args = p.parse_args()
    print(run_generic_stage(args.profile, draws=args.draws).round(3).to_string())


if __name__ == "__main__":
    main()
