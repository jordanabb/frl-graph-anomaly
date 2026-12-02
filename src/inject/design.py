"""Design error types and negative controls."""
from __future__ import annotations

import numpy as np


def state_zero(e, p):
    for key, rows in e.pick(e.units(["fips", "year"], p["min_rows"]), p["rate"]):
        e.write(rows, np.zeros(len(rows)), "state_zero", "state", f"{int(key[0])}-{int(key[1])}")


def near_zero_run(e, p):
    """Modeled on Texas 2008-11: a district's high-poverty schools report almost nobody."""
    rate = e.rate()
    for key, rows in e.pick(e.units(["leaid"], p["min_rows"]), p["rate"]):
        years = np.unique(e.year[rows])
        if len(years) < p["min_years"]:
            continue
        length = int(e.rng.integers(p["years"][0], p["years"][1] + 1))
        start = int(e.rng.integers(0, len(years) - length + 1))
        span = years[start:start + length]
        target = rows[np.isin(e.year[rows], span) & (rate[rows] >= p["min_rate"])]
        keep = e.rng.random(len(target)) < e.rng.uniform(*p["school_share"])
        target = target[keep]
        if len(target) == 0:
            continue
        zero = e.rng.random(len(target)) < p["zero_share"]
        ceiling = np.maximum(1, np.round(p["max_nonzero_rate"] * e.enrollment[target])).astype(int)
        new = np.where(zero, 0, e.rng.integers(1, ceiling + 1))
        e.write(target, new, "near_zero_run", "district", f"{key}-{int(span[0])}")
        e.run_pos[target] = e.year[target] - span[0]


def district_copy(e, p):
    for key, rows in e.pick(e.units(["leaid", "year"], p["min_rows"]), p["rate"]):
        shared = e.frl[rows].sum() / e.enrollment[rows].sum()
        e.write(rows, shared * e.enrollment[rows], "district_copy", "district", f"{key[0]}-{int(key[1])}")


def one_year_shock(e, p):
    for i in e.sample_free(p["rate"]):
        new = e.frl[i] * e.factor(p["factor"], 1)
        e.write([i], new, "one_year_shock", "school", str(e.d.psid.iloc[i]))


def level_break(e, p):
    """All years from the break onward are wrong, so all are labeled."""
    for key, rows in e.school_runs(p["rate"], p["min_years"]):
        start = int(e.rng.integers(1, len(rows)))
        run = rows[start:]
        e.write(run, e.frl[run] * e.factor(p["factor"], 1)[0], "level_break", "school", str(key))
        e.write_positions(run)


def cep_ceiling(e, p):
    """Inflation to near 100%, always at least the D1 threshold of 10 points."""
    rate = e.rate()
    for key, rows in e.school_runs(p["rate"], p["min_years"]):
        start = int(e.rng.integers(0, len(rows)))
        run = rows[start:start + int(e.rng.integers(1, len(rows) - start + 1))]
        target = e.rng.uniform(*p["ceiling"], len(run))
        keep = (rate[run] <= p["max_rate"]) & (target - rate[run] >= p["min_gain"])
        run, target = run[keep], target[keep]
        if len(run) == 0:
            continue
        e.write(run, target * e.enrollment[run], "cep_ceiling", "school", str(key))
        e.write_positions(run)
        # Half the runs also claim CEP, so a CEP flag alone cannot clear a record.
        if e.rng.random() < p["mark_cep_share"]:
            e.d.loc[run, "cep_status"] = "cep"
            e.d.loc[run, "lunch_program"] = 2.0


def ctrl_enrollment(e, p):
    rows = e.sample_free(p["rate"])
    if len(rows):
        e.enrollment[rows] = np.round(e.enrollment[rows] * e.factor(p["factor"], len(rows)))
        e.mark_control(rows, "ctrl_enrollment")


def ctrl_race(e, p):
    rows = e.sample_free(p["rate"])
    if len(rows):
        white, black = e.d.loc[rows, "race_white"].to_numpy(), e.d.loc[rows, "race_black"].to_numpy()
        e.d.loc[rows, "race_white"], e.d.loc[rows, "race_black"] = black, white
        e.mark_control(rows, "ctrl_race")


def cep_under_10(e, p):
    """CEP-style inflation below the D1 threshold: changed, but not an error."""
    rate = e.rate()
    rows = e.sample_free(p["rate"])
    for i in rows[rate[rows] <= p["max_rate"]]:
        new = (rate[i] + e.rng.uniform(*p["gain"])) * e.enrollment[i]
        e.write([i], new, "cep_under_10", "school", str(e.d.psid.iloc[i]), is_error=False, control=True)
