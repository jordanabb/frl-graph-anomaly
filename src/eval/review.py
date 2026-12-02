"""M4 on real data, with no injected errors: what does it find?

    python -m src.eval.review [--profile dev]

The sample is whole districts, so known state-year problems appear in it, but
state-level figures rest on the sampled districts only.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.config import REPORTS, RUNS, load_config, study_states
from src.data.panel import load_panel
from src.data.sample import get_profile, sample_districts
from src.models.m4_conditional import M4Conditional
from src.models.m5_factor_graph import M5FactorGraph
from src.models.m6_lockstep import lockstep_table

FLAG_AT = 0.5


def known_issues(frame: pd.DataFrame) -> pd.DataFrame:
    """Flag rate in each state-year the Phase 1 audit listed, against the state's others."""
    cfg = load_config("structural_periods")
    fips = study_states()
    rows = []
    for item in [*cfg["observed_issues"], *cfg["documented_changes"]]:
        if item["state"] not in frame.state.values:
            continue
        here = frame[(frame.fips == fips[item["state"]]) & frame.scorable]
        year = here.year == item["year"]
        rows.append({"state": item["state"], "year": item["year"], "type": item["type"], "n": int(year.sum()),
                     "flag_rate": here.loc[year, "p_error"].ge(FLAG_AT).mean(),
                     "flag_rate_other_years": here.loc[~year, "p_error"].ge(FLAG_AT).mean(),
                     "mean_p_state": here.loc[year, "p_error_state"].mean()})
    return pd.DataFrame(rows)


def texas_near_zero(frame: pd.DataFrame) -> pd.Series:
    """Recovery of the Phase 1 pattern, which M4 never saw as a rule or a label."""
    usual = frame[frame.scorable].groupby("psid").frl_rate.transform("median")
    s = frame.loc[usual.index]
    hit = (s.state == "TX") & s.year.between(2008, 2011) & (s.frl_rate < 0.05) & (usual >= 0.5)
    return pd.Series({"records in sample": int(hit.sum()), "share flagged": s.loc[hit, "p_error"].ge(FLAG_AT).mean() if hit.any() else np.nan})


def series_text(frame: pd.DataFrame, psid: str) -> str:
    rows = frame[(frame.psid == psid) & frame.scorable].sort_values("year")
    return " ".join(f"{r:.2f}" for r in rows.frl_rate)


def _m5_section(profile_name: str, sample: pd.DataFrame, m4: pd.DataFrame, r: pd.DataFrame) -> list[str]:
    """M5 on the same real data, using parameters fitted in the last benchmark."""
    path = RUNS / profile_name / "m5_params.json"
    if not path.exists():
        return []
    params = {k: v for k, v in json.loads(path.read_text())[0].items() if k != "rotation"}
    m5 = M5FactorGraph(params).infer(sample, m4, lockstep_table(sample))
    p5 = m5.p_error.loc[r.index]
    usual = r.groupby("psid").frl_rate.transform("median")
    groups = {
        "all reported": pd.Series(True, index=r.index), "clean base": r.clean_base, "outside clean base": ~r.clean_base,
        "Texas 2008-11 near-zero": (r.state == "TX") & r.year.between(2008, 2011) & (r.frl_rate < 0.05) & (usual >= 0.5),
        "WV 2013": (r.state == "WV") & (r.year == 2013), "NM 2014": (r.state == "NM") & (r.year == 2014),
        "NM 2016-21": (r.state == "NM") & r.year.between(2016, 2021),
    }
    table = pd.DataFrame({name: {"records": int(g.sum()), "M4 flagged": r.p_error[g].ge(FLAG_AT).mean(), "M5 flagged": p5[g].ge(FLAG_AT).mean()}
                          for name, g in groups.items()}).T
    return ["## M5 on the same data", "", f"Parameters from the first benchmark rotation: `{params}`.", "", table.round(3).to_markdown(), ""]


def write_review(profile_name: str = "dev") -> str:
    profile = get_profile(profile_name)
    sample = sample_districts(load_panel(profile["states"]).schools, profile)
    table = M4Conditional(seed=profile["seed"]).run(sample).table
    frame = sample.join(table)
    r = frame[frame.scorable]
    lines = [f"# Phase 4 review: M4 on real data (`{profile_name}` sample)", "",
             f"{len(r):,} reported school-years in {r.home_leaid.nunique():,} districts. No errors injected. "
             f"A record counts as flagged when `p_error` is at least {FLAG_AT}. No real labels exist, "
             "so these flags are candidates for human review, not confirmed errors.", ""]
    groups = {"all reported": r, "clean base": r[r.clean_base], "outside clean base": r[~r.clean_base]}
    summary = pd.DataFrame({k: {"records": len(v), "flagged share": v.p_error.ge(FLAG_AT).mean(), "mean p_error": v.p_error.mean()}
                            for k, v in groups.items()}).T
    lines += ["## How much is flagged", "", summary.round(3).to_markdown(), ""]
    clean_p = r.loc[r.clean_base, "conformal_p"]
    lines += [f"Conformal check: {clean_p.le(0.05).mean():.3f} of clean records have p at most 0.05. "
              "A value near 0.05 means the residual scale is honest for those records.", ""]
    lines += ["## Known problems from the Phase 1 audit", "", known_issues(frame).round(3).to_markdown(index=False), "",
              "Texas 2008-11 near-zero records:", "", texas_near_zero(frame).round(3).to_frame("value").to_markdown(), ""]
    by_state_year = r.pivot_table(index="year", columns="state", values="p_error", aggfunc=lambda s: s.ge(FLAG_AT).mean())
    lines += ["## Flagged share by state-year", "", by_state_year.round(2).to_markdown(), ""]

    r = r.assign(gap=r.frl_rate - r.frl_expected)
    top = r.sort_values(["p_error", "z_school"], key=lambda s: s.abs(), ascending=False).head(25)
    top = top.assign(series=[series_text(frame, p) for p in top.psid])
    lines += ["## Top 25 records", "", top[["state", "year", "school_name", "enrollment", "frl_rate", "frl_expected", "z_school",
                                             "p_error", "cep_status", "series"]].round(2).to_markdown(index=False), ""]
    district = (r.groupby(["state", "leaid", "lea_name", "year"], sort=False)
                .agg(schools=("psid", "size"), mean_rate=("frl_rate", "mean"), mean_expected=("expected_district", "mean"),
                     p_district=("p_error_district", "first")).reset_index().query("schools >= 3")
                .sort_values("p_district", ascending=False).head(20))
    lines += ["## Top 20 district-years", "", district.round(2).to_markdown(index=False), ""]
    lines += _m5_section(profile_name, sample, table, r)
    text = "\n".join(lines)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "phase4_review.md").write_text(text)
    return text


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="dev", choices=["smoke", "dev", "full"])
    print(write_review(p.parse_args().profile))


if __name__ == "__main__":
    main()
