"""M4 features: everything except the value being explained (Principles 1 and 2).

Nothing here reads a record's own FRL value. The `district` mask also leaves out
same-year values from its district, and the `state` mask from its state.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.masked import masked_context
from src.features.relational import TRAITS, _column, _own_history


def _adjacent_unit_means(d: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Unit means in the previous and next year, which are never the scored year."""
    rate = d.frl_rate.where(d.scorable)
    means = rate.groupby([d[k] for k in keys] + [d.year]).mean()
    name = keys[0]
    out = {}
    for step, label in ((-1, "prev"), (1, "next")):
        lookup = pd.MultiIndex.from_arrays([d[k] for k in keys] + [d.year + step], names=means.index.names)
        out[f"{name}_{label}_mean"] = means.reindex(lookup).to_numpy()
    return pd.DataFrame(out, index=d.index)


def conditional_features(d: pd.DataFrame, mask: str) -> pd.DataFrame:
    context = masked_context(d, mask)
    x = _own_history(d).drop(columns=[])
    x["own_other_mean"] = context.own_other_mean
    x["own_other_n"] = context.own_other_n
    x["district_peers"] = context.district_mean
    x["state_peers"] = context.state_mean
    x["other_states"] = context.other_states_mean
    x = x.join(_adjacent_unit_means(d, ["leaid"])).join(_adjacent_unit_means(d, ["fips"]))

    enrollment = d.enrollment.where(d.enrollment > 0)
    x["log_enrollment"] = np.log1p(enrollment)
    x["enrollment_vs_typical"] = np.log(enrollment / enrollment.groupby(d.psid).transform("median"))
    x["saipe_pov"] = _column(d, "saipe_pov")
    x["saipe_direct"] = d.saipe_source.eq("direct").astype(float) if "saipe_source" in d else np.nan
    for name in TRAITS:
        x[name] = _column(d, name)
    for name in ("white", "black", "hispanic"):
        x[f"share_{name}"] = _column(d, f"race_{name}") / enrollment
    x["cep_known"] = d.cep_status.map({"cep": 1.0, "not_cep": 0.0}).astype(float)
    x["provision2"] = _column(d, "lunch_program").eq(4).astype(float)
    x["year"] = d.year.astype(float)
    return x.replace([np.inf, -np.inf], np.nan).astype(np.float32)
