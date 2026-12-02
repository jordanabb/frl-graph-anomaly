"""Detection of every known error type (D9). Naming the type does not count.

    python -m src.eval.expert_benchmark --profile dev

M13 (multi-class experts), M3T (binary, same features), and M3 (binary, original
features) are trained on the same injections of every known type. M4 is the
label-free reference. Stacks combine M3T, M13, and M4. School, district, and county types hold
out districts; state-year types leave a state out, as in the main benchmark.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import REPORTS, RUNS
from src.data.panel import load_panel
from src.data.sample import get_profile, sample_districts
from src.eval import metrics as M
from src.eval.benchmark import EVENT_FLAGS
from src.eval.generic_stage import UNIT_WIDE, event_table
from src.eval.splits import district_rotations, role_frames, state_rotations
from src.inject import design_types, inject, known_types, locked_types, state_level_types
from src.models.m3_xgb import M3XGB
from src.models.m4_conditional import M4Conditional
from src.models.m13_experts import M3TypeFeatures, M13Experts
from src.models.stack import StackLogit, rank_max, rank_mean

UNIT_RATE_MULTIPLIER = 2
FPR = "recall_fpr@1%"


def multipliers(base: float) -> dict:
    """Unit-wide types run at a lower rate so they do not crowd out school-level ones."""
    return {"default": base, **{t: UNIT_RATE_MULTIPLIER for t in UNIT_WIDE}}


def build_jobs(sample: pd.DataFrame, profile: dict) -> list[tuple]:
    state = [t for t in known_types() if t in state_level_types()]
    other = [t for t in known_types() if t not in state_level_types()]
    jobs = [(r, other) for r in district_rotations(sample, profile["folds"], profile["seed"])]
    return jobs + [(r, state) for r in state_rotations(sample, profile["seed"], profile["folds"])]


def run_expert_benchmark(profile_name: str = "smoke", out_dir=None, report: bool = True,
                         draws: int | None = None, with_m4: bool = True) -> pd.DataFrame:
    profile = get_profile(profile_name)
    seed = profile["seed"]
    sample = sample_districts(load_panel(profile["states"]).schools, profile)
    results, events, flags, controls = [], [], [], []
    for number, (rotation, test_types) in enumerate(build_jobs(sample, profile)):
        frames = role_frames(sample, rotation)
        run_seed = seed + number
        train_mult = multipliers(profile["train_rate_multiplier"])
        train = inject(frames["train"], types=known_types(), seed=[run_seed, 1], rate_multiplier=train_mult)
        val = inject(frames["val"], types=known_types(), seed=[run_seed, 2], rate_multiplier=train_mult)
        pair = (val.frame, val.labels)
        methods = {"m13": M13Experts(seed=run_seed).fit(train.frame, train.labels, val=pair),
                   "m3t": M3TypeFeatures(seed=run_seed).fit(train.frame, train.labels, val=pair),
                   "m3": M3XGB(seed=run_seed).fit(train.frame, train.labels, val=pair)}
        if with_m4:
            methods["m4"] = M4Conditional(seed=run_seed)
        # The fitted stack learns its weights on the validation injections.
        parts = [n for n in ("m3t", "m13", "m4") if n in methods]
        val_scores = {n: methods[n].score(val.frame).score for n in parts}
        stack = StackLogit(parts).fit(val_scores, val.labels)
        for draw in range(draws or profile["test_draws"]):
            test = inject(frames["test"], types=test_types, seed=[seed, number, draw, 9],
                          rate_multiplier=multipliers(profile["test_rate_multiplier"]))
            context = dict(rotation=rotation.name, scheme=rotation.scheme, draw=draw)
            scores = {name: method.score(test.frame).score for name, method in methods.items()}
            if "m4" in scores:
                scores["rank_mean_m3t_m4"] = rank_mean(scores, ["m3t", "m4"])
                scores["rank_max_m3t_m4"] = rank_max(scores, ["m3t", "m4"])
            scores["stack"] = stack.score(scores, test.frame.index).where(test.frame.scorable)
            for name, score in scores.items():
                table = M.evaluate_types(score, test.labels)
                results.append(table[~table.index.str.startswith("macro")].reset_index().assign(method=name, **context))
                events.append(event_table(score, test.labels).assign(method=name, **context))
                flags.append(M.false_flag_rate(score, test.frame, test.labels, EVENT_FLAGS).assign(method=name))
                controls.append(M.control_flag_rate(score, test.labels).assign(method=name))
    per_run = pd.concat(results, ignore_index=True)
    per_event = pd.concat(events, ignore_index=True)
    summary = summarize(per_run, per_event)
    target = out_dir or RUNS / profile_name
    target.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(target / "expert_benchmark_runs.csv", index=False)
    summary.to_csv(target / "expert_benchmark.csv")
    if report:
        _write_report(profile_name, profile, summary,
                      pd.concat(flags).groupby(["group", "method"], sort=False).flag_rate.mean().unstack(),
                      pd.concat(controls).groupby(["control", "method"]).flag_rate.mean().unstack(),
                      draws or profile["test_draws"])
    return summary


def summarize(per_run: pd.DataFrame, per_event: pd.DataFrame) -> pd.DataFrame:
    metrics = ["auprc", FPR, "recall@1%"]
    table = per_run.groupby(["type", "method"])[metrics].mean()
    table = table.join(per_event.groupby(["type", "method"])[["event_hit", "event_flag_share"]].mean())
    table = table.join(per_run.groupby(["type", "method"]).n_pos.sum())
    sets = {"macro_known": known_types(), "macro_design": design_types(), "macro_formerly_locked": locked_types()}
    macros = []
    for name, types in sets.items():
        part = table[table.index.get_level_values("type").isin(types)]
        macro = part.drop(columns="n_pos").groupby("method").mean().join(part.groupby("method").n_pos.sum())
        macro.index = pd.MultiIndex.from_product([[name], macro.index], names=["type", "method"])
        macros.append(macro)
    return pd.concat([table, *macros])


def _write_report(name, profile, summary, flags, controls, draws) -> None:
    order = [*design_types(), *locked_types(), "macro_known", "macro_design", "macro_formerly_locked"]

    def pivot(metric):
        t = summary[metric].unstack("method")
        return t.reindex([x for x in order if x in t.index]).round(3).to_markdown()

    lines = [f"# Detection of every known error type: `{name}` profile", "",
             f"States {', '.join(profile['states'])}, {profile['folds']} folds, {draws} injection draws. All 14 known "
             "types are unlocked for training (decision D9). Only detection counts; naming the type does not. `m13` has a "
             "softmax head over `none` and every type, scored as 1 - P(none). `m3t` is binary on the same features, and "
             "`m3` is binary on the original features, all trained on the same injections. `m4` is the label-free "
             "reference. `rank_mean` and `rank_max` combine percentile ranks of m3t and m4 without fitting, and `stack` "
             "is a logistic regression over the logits of m3t, m13, and m4, fitted on validation injections. School, district, "
             "and county types hold out districts; state-year types leave a state out. Unit-wide types are injected "
             f"at rate multiplier {UNIT_RATE_MULTIPLIER}.", "",
             "## AUPRC", "", pivot("auprc"), "",
             "## Recall at a 1% false-flag rate", "", pivot(FPR), "",
             "## Share of injected events with at least one record flagged at 1%", "", pivot("event_hit"), "",
             "## Flag rate on uncorrupted records (threshold flags 1% of clean records)", "", flags.round(3).to_markdown(), "",
             "## Flag rate on negative controls", "", controls.round(3).to_markdown(), "",
             "## Positives, summed over runs", "", summary.n_pos.unstack("method").iloc[:, :1].rename(columns=lambda _: "n_pos")
             .reindex([x for x in order if x in summary.index.get_level_values(0)]).astype(int).to_markdown(), ""]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"expert_benchmark_{name}.md").write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="smoke", choices=["smoke", "dev", "full"])
    p.add_argument("--draws", type=int, default=None)
    p.add_argument("--no-m4", action="store_true")
    args = p.parse_args()
    print(run_expert_benchmark(args.profile, draws=args.draws, with_m4=not args.no_m4).round(3).to_string())


if __name__ == "__main__":
    main()
