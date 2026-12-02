"""Graph networks and ablations (Phase 6), on the same test injections as the other methods.

    python -m src.eval.gnn_benchmark --profile dev

Networks run on a subset of rotations to save compute. Other methods are restricted
to those rotations in the combined table, so every column sees the same test data.
"""
from __future__ import annotations

import argparse

import xgboost  # noqa: F401  load before torch (macOS libomp)
import pandas as pd

from src.config import REPORTS, RUNS
from src.data.panel import load_panel
from src.data.sample import get_profile, sample_districts
from src.eval import metrics as M
from src.eval.benchmark import EVENT_FLAGS, _per_type, _summarize, build_jobs
from src.eval.splits import role_frames
from src.inject import design_types, inject
from src.models.gnn.train import GNNScorer, M8MaskedAutoencoder

KINDS = ["m7", "m10", "m11", "m12", "sage", "rgcn"]
ABLATIONS = {
    "no_temporal": {"drop": ("temporal",)}, "no_district": {"drop": ("district",)}, "no_state": {"drop": ("state",)},
    "no_peer": {"drop": ("peer",)}, "no_lockstep": {"drop": ("lockstep",)}, "no_difference_messages": {"use_diff": False},
    "hub_mean_only": {"hub_aggrs": ("mean",)},
}


def _train_pair(frames, types, seed, multiplier):
    train = inject(frames["train"], types=types, seed=[seed, 1], rate_multiplier=multiplier)
    val = inject(frames["val"], types=types, seed=[seed, 2], rate_multiplier=multiplier)
    return train, (val.frame, val.labels)


def _fit(kind, frames, types, seed, multiplier, epochs, **options) -> GNNScorer:
    train, val = _train_pair(frames, types, seed, multiplier)
    return GNNScorer(kind, epochs, seed=seed, **options).fit(train.frame, train.labels, val=val)


def run_gnn_benchmark(profile_name: str = "dev", out_dir=None, report: bool = True, kinds=None, epochs: int | None = None,
                      tag: str = "") -> pd.DataFrame:
    """A `tag` marks a partial rerun: only `kinds` are refit at `epochs`, with M7's
    ablations if M7 is included. The untagged results appear beside them as `@<epochs>`."""
    profile = get_profile(profile_name)
    kinds = list(kinds or KINDS)
    epochs = epochs or profile["gnn_epochs"]
    seed, mult = profile["seed"], profile["train_rate_multiplier"]
    sample = sample_districts(load_panel(profile["states"]).schools, profile)
    jobs = build_jobs(sample, profile)
    results, ablation_rows, flags, control_flags = [], [], [], []
    for number in profile["gnn_rotations"]:
        rotation, test_types = jobs[number]
        frames = role_frames(sample, rotation)
        run_seed = seed + number
        models = {kind: _fit(kind, frames, design_types(), run_seed, mult, epochs) for kind in kinds}
        if not tag:
            models["m8"] = M8MaskedAutoencoder(epochs, seed=run_seed).fit(frames["train"])
        held = {(kind, t): _fit(kind, frames, [x for x in design_types() if x != t], run_seed, mult, epochs)
                for kind in kinds for t in test_types}
        ablated = {name: _fit("m7", frames, design_types(), run_seed, mult, epochs, **options) for name, options in ABLATIONS.items()} if "m7" in kinds else {}
        print(f"fitted {rotation.name}", flush=True)
        for draw in range(profile["test_draws"]):
            test = inject(frames["test"], types=test_types, seed=[seed, number, draw], rate_multiplier=profile["test_rate_multiplier"])
            context = dict(rotation=rotation.name, scheme=rotation.scheme, draw=draw)
            for name, model in models.items():
                score = model.score(test.frame).score
                results.append(_per_type(score, test.labels).assign(method=name, **context))
                flags.append(M.false_flag_rate(score, test.frame, test.labels, EVENT_FLAGS).assign(method=name))
                control_flags.append(M.control_flag_rate(score, test.labels).assign(method=name))
                if name == "m7":
                    ablation_rows.append(_per_type(score, test.labels).assign(variant="m7 (all parts)", rotation=rotation.name, draw=draw))
            for (kind, t), model in held.items():
                table = _per_type(model.score(test.frame).score, test.labels)
                results.append(table[table.type == t].assign(method=f"{kind}_loto", **context))
            for name, model in ablated.items():
                ablation_rows.append(_per_type(model.score(test.frame).score, test.labels).assign(variant=name, rotation=rotation.name, draw=draw))

    per_run = pd.concat(results, ignore_index=True)
    target = out_dir or RUNS / profile_name
    target.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(target / f"benchmark_gnn{tag}_runs.csv", index=False)
    combined = per_run
    untagged = target / "benchmark_gnn_runs.csv"
    if tag and untagged.exists():
        earlier = pd.read_csv(untagged)
        earlier["method"] = earlier.method + f"@{profile['gnn_epochs']}"
        combined = pd.concat([combined, earlier], ignore_index=True)
    classical = target / "benchmark_runs.csv"
    if classical.exists():
        earlier = pd.read_csv(classical)
        keep = earlier.rotation.isin(per_run.rotation.unique()) & earlier.method.isin(
            ["m1", "m2", "m3", "m3_loto", "m4", "m5", "m5_loto", "m6", "m9", "m9_loto"])
        combined = pd.concat([earlier[keep], combined], ignore_index=True)
    summary = _summarize(combined)
    summary.to_csv(target / f"benchmark_gnn{tag}.csv")
    table = pd.DataFrame()
    if ablation_rows:
        ablations = pd.concat(ablation_rows, ignore_index=True)
        table = ablations.groupby(["type", "variant"]).auprc.mean().unstack("variant")
        table.loc["macro_design"] = table.loc[table.index.isin(design_types())].mean()
    if report:
        _write_report(profile_name, profile, summary, table, flags, control_flags, epochs, tag)
    return summary


def _write_report(name, profile, summary, ablation, flags, control_flags, epochs, tag) -> None:
    methods = [c for c in summary.columns if not c.startswith(("top1_", "fpr1_")) and c != "n_pos_total"]
    lines = [f"# Graph networks and ablations: `{name}` profile", "",
             f"Rotations {profile['gnn_rotations']}, {epochs} epochs, {profile['test_draws']} injection draws. "
             "All columns use the same test injections. `_loto` columns train without the type they are scored on. "
             f"Columns ending in `@{profile['gnn_epochs']}` come from the earlier shorter run.", "",
             "## AUPRC", "", summary[methods].round(3).T.to_markdown(), "",
             "## Recall at a 1% false-flag rate", "", summary[[f"fpr1_{m}" for m in methods]].round(3).T.to_markdown(), "",
             "## Flag rate on uncorrupted records", "",
             pd.concat(flags).groupby(["group", "method"], sort=False).flag_rate.mean().unstack().round(3).to_markdown(), "",
             "## Flag rate on negative controls", "",
             pd.concat(control_flags).groupby(["control", "method"]).flag_rate.mean().unstack().round(3).to_markdown(), "",
             "## M7 ablations (AUPRC, all types trained)", "", ablation.round(3).to_markdown(), ""]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"benchmark_{name}_gnn{tag}.md").write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="dev", choices=["smoke", "dev", "full"])
    p.add_argument("--kinds", nargs="*", choices=KINDS)
    p.add_argument("--epochs", type=int)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    print(run_gnn_benchmark(a.profile, kinds=a.kinds, epochs=a.epochs, tag=a.tag).to_string())


if __name__ == "__main__":
    main()
