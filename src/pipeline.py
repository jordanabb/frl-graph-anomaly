"""End-to-end run for a sample profile.

    python -m src.pipeline --profile smoke
"""
from __future__ import annotations

import argparse
import json

from src.config import RUNS
from src.data.panel import load_panel
from src.data.sample import get_profile, sample_districts
from src.eval.benchmark import run_benchmark
from src.eval.output import build_output, unit_table
from src.levels import registry
from src.models.m1_rules import M1Rules


def run(profile_name: str = "smoke", out_dir=None) -> dict:
    profile = get_profile(profile_name)
    bundle = load_panel(profile["states"])
    # M1 scores whole states before sampling, so state-year shares stay true.
    scored = M1Rules().fit(bundle.schools).score(bundle.schools)
    sample = sample_districts(bundle.schools.assign(_row=range(len(bundle.schools))), profile)
    rows = sample.pop("_row").to_numpy()
    scored.score = scored.score.iloc[rows].set_axis(sample.index)
    scored.evidence = scored.evidence.iloc[rows].set_axis(sample.index)

    out = build_output(sample, {"m1": scored})
    target = out_dir or RUNS / profile_name
    target.mkdir(parents=True, exist_ok=True)
    out.to_parquet(target / "school_year_scores.parquet", index=False)
    for level in registry():
        if level != "school":
            unit_table(sample, out, level, "score_m1").to_parquet(target / f"{level}_year_scores.parquet", index=False)

    manifest = {
        "profile": profile_name, "seed": profile["seed"], "states": profile["states"],
        "last_data_year": int(sample.year.max()), "methods": ["m1"],
        "districts": int(sample.home_leaid.nunique()), "rows": int(len(out)),
        "scored": int(out.score_m1.notna().sum()), "flagged": int(out.score_m1.gt(0).sum()),
        "calibrated": False,
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="smoke", choices=["smoke", "dev", "full"])
    profile = p.parse_args().profile
    print(json.dumps(run(profile), indent=2))
    print(run_benchmark(profile).to_string())


if __name__ == "__main__":
    main()
