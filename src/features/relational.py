"""M3 features: one row per school-year, computed from a single role's frame.

History and peer columns exclude the record's own value. Only `rate`-based
deviations combine that value with its masked context.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.masked import masked_context
from src.levels import registry, unit_ids

# Columns that must not move when a record's own FRL value changes.
MASKED_COLUMNS = ["own_prev", "own_next", "own_other_mean", "own_other_median", "own_other_std",
                  "own_trend", "own_before", "own_after", "district_loo", "state_loo",
                  "state_excl_district", "other_states"]
TRAITS = ["charter", "magnet", "virtual", "school_level", "school_type", "urban_centric_locale",
          "title_i_status", "title_i_schoolwide", "frac_cep", "frac_isp"]
TAIL_THRESHOLD = 0.2


def _column(d: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(d[name], errors="coerce") if name in d else pd.Series(np.nan, index=d.index)


def _leave_one_out_median(values: pd.Series) -> pd.Series:
    a = values.to_numpy(float)
    if len(a) < 2:
        return pd.Series(np.nan, index=values.index)
    return pd.Series([np.median(np.delete(a, i)) for i in range(len(a))], index=values.index)


def _own_history(d: pd.DataFrame) -> pd.DataFrame:
    """Each school's other reported years, in both directions (D2)."""
    o = d.loc[d.scorable, ["psid", "year", "frl_rate"]].sort_values(["psid", "year"])
    g = o.groupby("psid")
    out = pd.DataFrame(index=o.index)
    out["own_prev"] = g.frl_rate.shift(1)
    out["own_next"] = g.frl_rate.shift(-1)
    out["years_since_prev"] = o.year - g.year.shift(1)
    out["years_to_next"] = g.year.shift(-1) - o.year
    out["own_before"] = g.frl_rate.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    out["own_after"] = g.frl_rate.transform(lambda s: s[::-1].shift(1).rolling(3, min_periods=1).mean()[::-1])
    out["own_other_median"] = g.frl_rate.transform(_leave_one_out_median)

    n = g.frl_rate.transform("size")
    x = o.year - 2015.0
    y = o.frl_rate
    s_y = g.frl_rate.transform("sum")
    s_yy = (y**2).groupby(o.psid).transform("sum")
    s_x = x.groupby(o.psid).transform("sum")
    s_xx = (x**2).groupby(o.psid).transform("sum")
    s_xy = (x * y).groupby(o.psid).transform("sum")
    k = n - 1
    sum_x, sum_y, sum_xx, sum_xy, sum_yy = s_x - x, s_y - y, s_xx - x**2, s_xy - x * y, s_yy - y**2
    out["own_other_std"] = np.sqrt(((sum_yy - sum_y**2 / k.where(k > 0)) / (k - 1).where(k > 1)).clip(lower=0))
    denominator = (k * sum_xx - sum_x**2).where(k >= 2)
    denominator = denominator.where(denominator > 0)
    slope = (k * sum_xy - sum_x * sum_y) / denominator
    out["own_trend"] = (sum_y - slope * sum_x) / k.where(k > 0) + slope * x
    return out.reindex(d.index)


def _best_split(d: pd.DataFrame) -> pd.DataFrame:
    """The largest mean shift in each school's whole series, given to every year.

    A level break makes neighboring wrong years agree, so comparing one year with
    the next misses it. These columns show the break from any position in the run.
    """
    columns = ["split_t", "split_shift", "split_after", "split_years_from", "split_after_share", "split_dev_other_side"]
    out = pd.DataFrame(np.nan, index=d.index, columns=columns, dtype=float)
    o = d.loc[d.scorable, ["psid", "year", "frl_rate"]].sort_values(["psid", "year"])
    for _, group in o.groupby("psid", sort=False):
        n = len(group)
        if n < 4:
            continue
        x, year = group.frl_rate.to_numpy(float), group.year.to_numpy()
        k = np.arange(1, n)
        first, squared = np.cumsum(x), np.cumsum(x**2)
        before, after = first[:-1] / k, (first[-1] - first[:-1]) / (n - k)
        residual = squared[-1] - k * before**2 - (n - k) * after**2
        t = (after - before) / ((np.sqrt(np.maximum(residual, 0) / (n - 2)) + 0.02) * np.sqrt(1 / k + 1 / (n - k)))
        best = int(np.argmax(np.abs(t)))
        late = np.arange(n) >= k[best]
        out.loc[group.index, columns] = np.column_stack([
            np.full(n, t[best]), np.full(n, after[best] - before[best]), late, year - year[k[best]],
            np.full(n, (n - k[best]) / n), x - np.where(late, before[best], after[best])])
    return out


def _unit_statistics(d: pd.DataFrame, rate: pd.Series, deviation: pd.Series) -> pd.DataFrame:
    """Shift, spread, ties, zeros, and tails per unit-year, for every registered level."""
    out = {}
    for level, columns in registry().items():
        if level == "school":
            continue
        unit = pd.Series(unit_ids(d, columns), index=d.index).where(lambda s: s >= 0)
        rounded = rate.round(3)
        size = rate.groupby(unit).transform("count")
        ties = rate.groupby([unit, rounded]).transform("count") - 1
        out[f"{level}_n"] = np.log1p(size)
        out[f"{level}_mean_dev"] = deviation.groupby(unit).transform("mean")
        out[f"{level}_median_dev"] = deviation.groupby(unit).transform("median")
        out[f"{level}_sd"] = rate.groupby(unit).transform("std")
        out[f"{level}_zero_share"] = rate.eq(0).where(rate.notna()).astype(float).groupby(unit).transform("mean")
        out[f"{level}_tail_share"] = deviation.abs().gt(TAIL_THRESHOLD).where(deviation.notna()).astype(float).groupby(unit).transform("mean")
        out[f"{level}_tie_share"] = ties / (size - 1).where(size > 1)
    return pd.DataFrame(out, index=d.index)


def relational_features(d: pd.DataFrame) -> pd.DataFrame:
    rate = d.frl_rate.where(d.scorable)
    x = pd.DataFrame(index=d.index)
    x["rate"] = rate
    x["log_frl"] = np.log1p(d.frl.where(d.scorable))
    x["log_enrollment"] = np.log1p(d.enrollment)
    x["is_zero"] = d.frl.eq(0).where(d.scorable).astype(float)
    x["free_share"] = d.free / d.frl.where(d.frl > 0)
    x["reduced_rate"] = d.reduced / d.enrollment.where(d.enrollment > 0)

    x = x.join(_own_history(d)).join(_best_split(d))
    school, district, state = (masked_context(d, m) for m in ("school", "district", "state"))
    x["own_other_mean"] = school.own_other_mean
    x["own_other_n"] = school.own_other_n
    x["district_loo"] = school.district_mean
    x["state_loo"] = school.state_mean
    x["state_excl_district"] = district.state_mean
    x["other_states"] = state.other_states_mean
    for name in ("own_prev", "own_next", "own_before", "own_after", "own_other_mean", "own_other_median",
                 "own_trend", "district_loo", "state_loo", "state_excl_district", "other_states"):
        x[f"dev_{name}"] = rate - x[name]
    x["dev_neighbors"] = rate - x[["own_prev", "own_next"]].mean(axis=1)
    x["step_across"] = x.own_after - x.own_before
    x["robust_z"] = x.dev_own_other_median / (x.own_other_std + 0.02)

    enrollment = d.enrollment.where(d.enrollment > 0)
    typical = enrollment.groupby(d.psid).transform("median")
    x["enrollment_vs_typical"] = np.log(enrollment / typical)

    x = x.join(_unit_statistics(d, rate, x.dev_own_other_median))

    poverty = _column(d, "saipe_pov")
    x["saipe_pov"] = poverty
    x["saipe_gap"] = rate - poverty
    enrolled = d.enrollment.where(d.scorable)
    keys = [d.leaid, d.year]
    x["district_saipe_gap"] = d.frl.where(d.scorable).groupby(keys).transform("sum") / enrolled.groupby(keys).transform("sum") - poverty
    x["saipe_direct"] = d.saipe_source.eq("direct").astype(float) if "saipe_source" in d else np.nan

    for name in TRAITS:
        x[name] = _column(d, name)
    for name in ("black", "hispanic"):
        x[f"share_{name}"] = _column(d, f"race_{name}") / enrollment
    x["cep_known"] = d.cep_status.map({"cep": 1.0, "not_cep": 0.0}).astype(float)
    x["provision2"] = _column(d, "lunch_program").eq(4).astype(float)
    x["pandemic"] = d.year.isin([2019, 2020, 2021]).astype(float)
    x["year"] = d.year.astype(float)
    return x.replace([np.inf, -np.inf], np.nan).astype(np.float32)
