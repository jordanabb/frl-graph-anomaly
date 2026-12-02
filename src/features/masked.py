"""Leave-unit-out context for each school-year (Principle 2).

Every value here excludes the record being explained. The `district` mask also
drops same-year values from the record's district, and `state` from its state.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MASKS = ("school", "district", "state")


def _totals(values: pd.Series, keys: list) -> tuple[pd.Series, pd.Series]:
    grouped = values.groupby(keys)
    return grouped.transform("sum"), grouped.transform("count")


def _ratio(total: pd.Series, count: pd.Series) -> pd.Series:
    return (total / count.where(count > 0)).replace([np.inf, -np.inf], np.nan)


def masked_context(panel: pd.DataFrame, mask: str) -> pd.DataFrame:
    """Means of other years and other units, with a simple expected rate."""
    if mask not in MASKS:
        raise ValueError(f"unknown mask {mask!r}")
    value = panel.frl_rate.where(panel.scorable)
    own_value, own_count = value.fillna(0.0), value.notna().astype(int)
    school_sum, school_n = _totals(value, [panel.psid])
    lea_sum, lea_n = _totals(value, [panel.leaid, panel.year])
    state_sum, state_n = _totals(value, [panel.fips, panel.year])
    year_sum, year_n = _totals(value, [panel.year])

    out = pd.DataFrame(index=panel.index)
    out["own_other_mean"] = _ratio(school_sum - own_value, school_n - own_count)
    out["own_other_n"] = school_n - own_count
    if mask == "school":
        out["district_mean"] = _ratio(lea_sum - own_value, lea_n - own_count)
        out["state_mean"] = _ratio(state_sum - own_value, state_n - own_count)
    elif mask == "district":
        out["district_mean"] = np.nan
        out["state_mean"] = _ratio(state_sum - lea_sum, state_n - lea_n)
    else:
        out["district_mean"] = np.nan
        out["state_mean"] = np.nan
    out["other_states_mean"] = _ratio(year_sum - state_sum, year_n - state_n)
    out["expected"] = (out.own_other_mean.fillna(out.district_mean).fillna(out.state_mean)
                       .fillna(out.other_states_mean))
    return out
