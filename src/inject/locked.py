"""Locked novel error types (Section 4).

Formerly locked novel types. Since decision D9 they are unlocked through
`unlocked: true` in `config/injection.yaml` and used for training like the design
types. Setting it to false restores the lock, and `inject` then refuses them
unless the caller passes `allow_locked=True`.
"""
from __future__ import annotations

import numpy as np


def scrambled_state_year(e, p):
    rate = e.rate()
    for key, rows in e.pick(e.units(["fips", "year"], p["min_rows"]), p["rate"]):
        chosen = rows[e.rng.random(len(rows)) < e.rng.uniform(*p["share"])]
        if len(chosen) < 2:
            continue
        e.write(chosen, e.rng.permutation(rate[chosen]) * e.enrollment[chosen],
                "scrambled_state_year", "state", f"{int(key[0])}-{int(key[1])}")


def coarsening(e, p):
    rate = e.rate()
    for key, rows in e.pick(e.units(["fips", "year"], p["min_rows"]), p["rate"]):
        grid = float(e.rng.choice(p["grids"]))
        e.write(rows, np.round(rate[rows] / grid) * grid * e.enrollment[rows], "coarsening", "state",
                f"{int(key[0])}-{int(key[1])}", min_change=p["min_change"])


def sector_state_year(e, p):
    charter = [u for u in e.units(["fips", "year", "charter"], p["min_rows"]) if u[0][2] == 1]
    for key, rows in e.pick(charter, p["rate"]):
        e.write(rows, e.frl[rows] * e.factor(p["factor"], 1)[0], "sector_state_year",
                "state_charter_sector", f"{int(key[0])}-{int(key[1])}-charter")


def regional_shift(e, p):
    for key, rows in e.pick(e.units(["county_code", "year"], p["min_rows"]), p["rate"]):
        e.write(rows, e.frl[rows] * e.factor(p["factor"], 1)[0], "regional_shift", "county",
                f"{int(key[0])}-{int(key[1])}")


def carry_forward(e, p):
    for i in e.sample_free(p["rate"]):
        same = np.flatnonzero((e.d.psid.to_numpy() == e.d.psid.iloc[i]) & e.scorable)
        before = same[e.year[same] == e.year[i] - 1]
        if len(before) == 0 or e.touched[i]:
            continue
        length = int(e.rng.integers(p["years"][0], p["years"][1] + 1))
        run = same[(e.year[same] >= e.year[i]) & (e.year[same] < e.year[i] + length)]
        run = run[~e.touched[run] & e.clean[run]]
        e.write(run, np.repeat(e.frl[before[0]], len(run)), "carry_forward", "school", str(e.d.psid.iloc[i]))


def reduced_dropped(e, p):
    for i in e.sample_free(p["rate"]):
        if e.reduced[i] > 0 and not np.isnan(e.free[i]):
            e.write([i], [e.free[i]], "reduced_dropped", "school", str(e.d.psid.iloc[i]), scale_parts=False)
            e.reduced[i] = 0.0


def within_district_swap(e, p):
    rate = e.rate()
    for key, rows in e.pick(e.units(["leaid", "year"], p["min_rows"]), p["rate"]):
        available = rows[e.available()[rows]]
        if len(available) < 2:
            continue
        a, b = e.rng.choice(available, 2, replace=False)
        event = e.new_event()
        unit = f"{key[0]}-{int(key[1])}"
        e.write([a], [rate[b] * e.enrollment[a]], "within_district_swap", "school", unit, event=event)
        e.write([b], [rate[a] * e.enrollment[b]], "within_district_swap", "school", unit, event=event)


def scale_error(e, p):
    rate = e.rate()
    for i in e.sample_free(p["rate"]):
        kind = int(e.rng.integers(0, 3))
        new = [100 * rate[i], e.frl[i] / 10, e.frl[i] * 10][kind]
        e.write([i], [new], "scale_error", "school", str(e.d.psid.iloc[i]), clip=False)
