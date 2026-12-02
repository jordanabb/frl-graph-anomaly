"""Features aimed at the known error types (D9).

Each block names the type it targets, but none reads a label, so a block often
helps other types too. Unit-level blocks run at every registered level.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.relational import _best_split, _column, _own_history
from src.features.masked import masked_context
from src.levels import registry, unit_ids

GRIDS = (0.1, 0.2, 0.25)
TEN = np.log(10.0)


def _loo_median(values: pd.Series, keys: pd.Series) -> pd.Series:
    """Leave-one-out median of a school's other years."""
    out = pd.Series(np.nan, index=values.index)
    present = values.notna()
    for _, idx in values[present].groupby(keys[present]).groups.items():
        a = values.loc[idx].to_numpy(float)
        if len(a) > 1:
            out.loc[idx] = [np.median(np.delete(a, i)) for i in range(len(a))]
    return out


def _carry_forward(d: pd.DataFrame) -> pd.DataFrame:
    """Same count as last year while enrollment moved, and runs of repeats."""
    o = d.loc[d.scorable, ["psid", "year", "frl", "enrollment"]].sort_values(["psid", "year"])
    g = o.groupby("psid")
    adjacent = (o.year - g.year.shift(1)).eq(1)
    same = (o.frl.eq(g.frl.shift(1)) & adjacent & o.frl.gt(0)).astype(float)
    enrollment_move = np.log(o.enrollment.where(o.enrollment > 0) / g.enrollment.shift(1).where(lambda s: s > 0)).abs()
    run = same.groupby([o.psid, (same == 0).groupby(o.psid).cumsum()]).cumsum()
    out = pd.DataFrame({"frl_same_as_prev": same, "frl_same_enroll_move": same * enrollment_move,
                        "frl_repeat_run": run, "frl_same_as_next": same.groupby(o.psid).shift(-1)}, index=o.index)
    return out.reindex(d.index)


def _reduced(d: pd.DataFrame) -> pd.DataFrame:
    """Reduced-price students missing where a school usually reports them."""
    frl = d.frl.where(d.scorable & d.frl.gt(0))
    share = d.reduced / frl
    usual = _loo_median(share, d.psid)
    return pd.DataFrame({"reduced_share": share, "reduced_share_usual": usual, "reduced_share_dev": share - usual,
                         "reduced_zero_unusual": (d.reduced.eq(0) & usual.gt(0.05)).astype(float).where(frl.notna()),
                         "frl_equals_free": d.frl.eq(d.free).astype(float).where(frl.notna())}, index=d.index)


def _scale(rate: pd.Series, usual: pd.Series) -> pd.DataFrame:
    """Ratios to the school's usual rate near 10 or 1/10, and rates above 1."""
    ratio = np.log(rate.where(rate > 0) / usual.where(usual > 0))
    return pd.DataFrame({"log_ratio_usual": ratio, "ratio_off_ten": (ratio.abs() - TEN).abs(),
                         "rate_over_one": rate.gt(1).astype(float).where(rate.notna()),
                         "rate_over_ten": rate.gt(10).astype(float).where(rate.notna())})


def _grid(d: pd.DataFrame, rate: pd.Series) -> pd.DataFrame:
    """Whether a rate lands on a coarse grid within the rounding of one student."""
    tolerance = 0.6 / d.enrollment.where(d.enrollment > 0)
    out = {}
    for g in GRIDS:
        out[f"on_grid_{g}"] = ((rate - (rate / g).round() * g).abs() <= tolerance).astype(float).where(rate.notna())
    frame = pd.DataFrame(out, index=d.index)
    frame["on_any_grid"] = frame.max(axis=1).where(rate.notna())
    return frame


def _swap(d: pd.DataFrame, rate: pd.Series, usual: pd.Series) -> pd.DataFrame:
    """How well exchanging values with another school in the district-year explains both."""
    gain = pd.Series(np.nan, index=d.index)
    fit = pd.Series(np.nan, index=d.index)
    keep = rate.notna() & usual.notna()
    units = pd.Series(unit_ids(d, ["leaid"]), index=d.index)[keep]
    for _, idx in units.groupby(units).groups.items():
        if len(idx) < 2:
            continue
        r, u = rate.loc[idx].to_numpy(float), usual.loc[idx].to_numpy(float)
        stay = np.abs(r - u)
        crossed = np.abs(r[:, None] - u[None, :]) + np.abs(r[None, :] - u[:, None])
        np.fill_diagonal(crossed, np.inf)
        best = crossed.min(axis=1)
        partner = crossed.argmin(axis=1)
        gain.loc[idx] = stay + stay[partner] - best
        fit.loc[idx] = best
    return pd.DataFrame({"swap_gain": gain, "swap_fit": fit})


def _rank_corr(rate: pd.Series, usual: pd.Series, unit: pd.Series, min_rows: int = 4) -> pd.Series:
    """Spearman correlation of rates with usual rates within each unit-year."""
    both = pd.DataFrame({"unit": unit, "r": rate, "u": usual}).dropna()
    g = both.groupby("unit")
    r, u = g.r.rank(), g.u.rank()
    r, u = r - r.groupby(both.unit).transform("mean"), u - u.groupby(both.unit).transform("mean")
    num = (r * u).groupby(both.unit).sum()
    den = np.sqrt((r**2).groupby(both.unit).sum() * (u**2).groupby(both.unit).sum())
    corr = (num / den.where(den > 0)).where(both.groupby("unit").size() >= min_rows)
    return unit.map(corr).astype(float)


def _unit_shape(d: pd.DataFrame, rate: pd.Series, usual: pd.Series, grid: pd.Series) -> pd.DataFrame:
    """Per unit-year: rank agreement with usual values, multiplicative shift, grid share."""
    ratio = np.log(rate.where(rate > 0) / usual.where(usual > 0))
    out = {}
    for level, columns in registry().items():
        if level == "school":
            continue
        unit = pd.Series(unit_ids(d, columns), index=d.index).where(lambda s: s >= 0)
        out[f"{level}_rank_corr"] = _rank_corr(rate, usual, unit)
        out[f"{level}_log_ratio_median"] = ratio.groupby(unit).transform("median")
        out[f"{level}_log_ratio_iqr"] = ratio.groupby(unit).transform(lambda s: s.quantile(0.75) - s.quantile(0.25))
        out[f"{level}_grid_share"] = grid.groupby(unit).transform("mean")
        out[f"{level}_distinct_share"] = rate.round(4).groupby(unit).transform("nunique") / rate.groupby(unit).transform("count")
    return pd.DataFrame(out, index=d.index)


def _anchors(d: pd.DataFrame, rate: pd.Series) -> pd.DataFrame:
    """Direct certification and ISP, which do not come from the FRL report."""
    enrollment = d.enrollment.where(d.enrollment > 0)
    dc_rate = _column(d, "dc") / enrollment
    free_rate = d.free.where(d.scorable) / enrollment
    ratio = rate / dc_rate.where(dc_rate > 0)
    isp = _column(d, "frac_isp")
    return pd.DataFrame({
        "dc_rate": dc_rate, "dc_gap": rate - dc_rate, "free_dc_gap": free_rate - dc_rate,
        "dc_ratio_vs_usual": np.log(ratio / _loo_median(ratio, d.psid)),
        "isp_gap": rate - np.minimum(1.0, 1.6 * isp), "at_ceiling": rate.ge(0.95).astype(float).where(rate.notna()),
    }, index=d.index)


def _peer_break(d: pd.DataFrame) -> pd.DataFrame:
    """The largest break in a school's series after removing its district and state peers."""
    peers = masked_context(d, "school")
    reference = peers.district_mean.fillna(peers.state_mean)
    shifted = d.assign(frl_rate=d.frl_rate - reference)
    return _best_split(shifted).add_prefix("peer_")


def type_features(d: pd.DataFrame) -> pd.DataFrame:
    rate = d.frl_rate.where(d.scorable)
    usual = _own_history(d).own_other_median
    grid = _grid(d, rate)
    parts = [_carry_forward(d), _reduced(d), _scale(rate, usual).set_axis(d.index), grid, _swap(d, rate, usual),
             _unit_shape(d, rate, usual, grid.on_any_grid), _anchors(d, rate), _peer_break(d)]
    out = pd.concat(parts, axis=1)
    return out.replace([np.inf, -np.inf], np.nan).astype(np.float32)
