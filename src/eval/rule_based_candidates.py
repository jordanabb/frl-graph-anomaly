"""Rule-based list of suspected FRL anomalies, for human review.

    python -m src.eval.rule_based_candidates

Each rule describes a pattern in the reported data. A match is a suspicion, not a
confirmed error. Thresholds were chosen by looking at this same data.

Nothing in `src/models`, `src/features`, or `src/inject` may import this module.
Several rules resemble locked error types (Section 4 of PLAN.md), so using them as
features or M1 rules before the final evaluation would break that test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import REPORTS, study_states
from src.data.panel import load_panel

OUTPUT = REPORTS / "rule_based_anomaly_candidates.csv"
SUMMARY = REPORTS / "rule_based_anomaly_candidates_summary.md"
ID_COLUMNS = ["state", "year", "psid", "ncessch", "school_name", "lea_name", "leaid", "frl_rate", "frl", "free", "reduced", "dc",
              "enrollment", "saipe_pov", "cep_status", "prev", "next", "usual"]

# name: (origin, plain description, resembles a locked type)
RULES = {
    "rate_above_1": ("original", "FRL rate above 100%", False),
    "near_zero_in_high_school": ("original", "Rate under 5% in a school usually at 50% or more", False),
    "one_year_spike_or_dip": ("original", "Moves 30+ points from both adjacent years, which agree within 15 points, with stable enrollment", False),
    "zero_in_high_zero_state_year": ("original", "Zero in a state-year with 20%+ zeros, in a school usually at 20% or more", False),
    "district_tied_rates": ("original", "All of 4+ schools in a district within half a point, in a year next to one with varied rates", False),
    "out_of_step_state_year_move": ("original", "Moves 20+ points from both adjacent years within a state-year that correlates poorly with its neighbors", True),
    "cep_ceiling_vs_isp": ("original", "CEP school at 95%+ with ISP x 1.6 at 70% or lower", False),
    "cep_ceiling_vs_noncep_years": ("original", "CEP school at 95%+ whose non-CEP years have a median of 80% or lower", False),
    "persistent_break": ("original", "Non-CEP school with a lasting 20+ point shift and stable values on both sides; later years listed", False),
    "direct_cert_exceeds_free": ("new", "Directly certified students exceed free-lunch students in a non-CEP school, excluding cases where the field just repeats total FRL", False),
    "district_frl_below_poverty": ("new", "District FRL rate at least 10 points under its Census child-poverty rate", False),
    "reduced_collapses_to_zero": ("new", "Zero reduced-price students where they are usually 8%+ of FRL and the rate falls 5+ points below usual, outside CEP and Provision 2, in a state-year that normally reports them", True),
    "free_share_one_year_shift": ("new", "Free share of FRL moves 25+ points from both adjacent years while the total FRL rate holds", False),
    "partial_district_tie": ("new", "At least 4 schools and half of a district share one exact rate, without being all tied. Mostly Georgia CEP districts", False),
    "repeated_swings": ("new", "Three alternating moves of 20+ points in consecutive years, in a school of 50+ students", False),
    "district_one_year_shift": ("new", "A district's mean moves 20+ points from both adjacent years, schools move together, and its state does not", True),
    "denominator_suspect": ("new", "Rate moves 15+ points while FRL count is stable and enrollment moves 40%+ (50+ students), pointing to enrollment and not FRL", False),
}
# These point to another field, so they do not count as suspected errors in total FRL.
NOT_FRL_ERRORS = {"denominator_suspect", "free_share_one_year_shift"}


def _leave_one_out_median(s: pd.Series) -> pd.Series:
    a = s.to_numpy(float)
    if len(a) < 4:
        return pd.Series(np.nan, index=s.index)
    return pd.Series([np.median(np.delete(a, i)) for i in range(len(a))], index=s.index)


def prepare(schools: pd.DataFrame) -> pd.DataFrame:
    r = schools[schools.scorable].sort_values(["psid", "year"]).copy()
    g = r.groupby("psid")
    r["prev"], r["next"] = g.frl_rate.shift(1), g.frl_rate.shift(-1)
    r["adjacent"] = (r.year - g.year.shift(1)).eq(1) & (g.year.shift(-1) - r.year).eq(1)
    r["usual"] = g.frl_rate.transform(_leave_one_out_median)
    r["enrollment_stable"] = (r.enrollment / g.enrollment.transform("median")).between(0.75, 1.33)
    r["is_cep"] = r.cep_status.eq("cep")
    r["free_share"] = r.free / r.frl.where(r.frl > 0)
    r["reduced_share"] = r.reduced / r.frl.where(r.frl > 0)
    return r


def _against_both_neighbors(r: pd.DataFrame, gap: float, column: str = "frl_rate", before: str = "prev", after: str = "next") -> pd.Series:
    up, down = r[column] - r[before], r[column] - r[after]
    return r.adjacent & up.abs().ge(gap) & down.abs().ge(gap) & (np.sign(up) == np.sign(down))


def _out_of_step_state_years(r: pd.DataFrame) -> pd.Series:
    rows = []
    for (state, year), h in r[r.adjacent].groupby(["state", "year"]):
        if len(h) >= 30:
            rows.append((state, year, h.frl_rate.corr(h.prev), h.frl_rate.corr(h.next), h.prev.corr(h.next)))
    c = pd.DataFrame(rows, columns=["state", "year", "with_prev", "with_next", "neighbors"])
    bad = c[(c.neighbors >= 0.75) & (c.with_prev < c.neighbors - 0.1) & (c.with_next < c.neighbors - 0.1)]
    keys = set(zip(bad.state, bad.year))
    return pd.Series([k in keys for k in zip(r.state, r.year)], index=r.index)


def _persistent_break(r: pd.DataFrame) -> pd.Series:
    listed = []
    for _, h in r.groupby("psid"):
        x = h.frl_rate.to_numpy(float)
        if len(x) < 7 or (np.diff(h.year.to_numpy()) > 2).any():
            continue
        best, split = 0.0, None
        for i in range(3, len(x) - 2):
            shift = abs(x[i:].mean() - x[:i].mean())
            if x[:i].std() <= 0.07 and x[i:].std() <= 0.07 and shift >= 0.2 and shift > best:
                best, split = shift, i
        if split is not None and h.is_cep.iloc[split:].mean() < 0.5:
            listed.extend(h.index[split:])
    return pd.Series(r.index.isin(listed), index=r.index)


def _district_adjacent_sd(r: pd.DataFrame, keys: list) -> tuple[np.ndarray, np.ndarray]:
    table = r.assign(_sd=r.groupby(keys).frl_rate.transform("std")).drop_duplicates(["leaid", "year"])[["leaid", "year", "_sd"]]
    table = table.sort_values(["leaid", "year"])
    table["_prev"], table["_next"] = table.groupby("leaid")._sd.shift(1), table.groupby("leaid")._sd.shift(-1)
    found = table.set_index(["leaid", "year"]).reindex(pd.MultiIndex.from_frame(r[["leaid", "year"]]))
    return found._prev.fillna(0).to_numpy(), found._next.fillna(0).to_numpy()


def _partial_tie(r: pd.DataFrame, keys: list, size: pd.Series) -> pd.Series:
    rounded = r.frl_rate.round(3)
    tied = rounded.groupby(keys + [rounded]).transform("size")
    return tied.ge(4) & (tied / size).ge(0.5) & (tied < size) & r.frl_rate.between(0.05, 0.93)


def _district_shift(r: pd.DataFrame) -> pd.Series:
    d = r[r.adjacent].assign(up=lambda x: x.frl_rate - x.prev, down=lambda x: x.frl_rate - x.next)
    g = d.groupby(["leaid", "year"])
    t = g.agg(n=("up", "size"), up=("up", "mean"), down=("down", "mean"), state=("state", "first")).reset_index()
    t["same"] = g.up.apply(lambda s: max((s >= 0.1).mean(), (s <= -0.1).mean())).to_numpy()
    state = d.groupby(["state", "year"]).agg(s_up=("up", "mean"), s_down=("down", "mean")).reset_index()
    t = t.merge(state, on=["state", "year"])
    hit = t[(t.n >= 3) & (t.up.abs() >= 0.2) & (t.down.abs() >= 0.2) & (np.sign(t.up) == np.sign(t.down)) & (t.same >= 0.7)
            & (t.s_up.abs() < 0.05) & (t.s_down.abs() < 0.05)]
    keys = set(zip(hit.leaid, hit.year))
    return pd.Series([k in keys for k in zip(r.leaid, r.year)], index=r.index) & r.adjacent


def _repeated_swings(r: pd.DataFrame) -> pd.Series:
    g = r.groupby("psid")
    step = g.frl_rate.diff().where(g.year.diff().eq(1))
    big = step.abs().ge(0.2)
    sign = np.sign(step)
    grouped = sign.groupby(r.psid)
    a, b = grouped.shift(1), grouped.shift(2)
    first = big & big.groupby(r.psid).shift(1).fillna(False).astype(bool) & big.groupby(r.psid).shift(2).fillna(False).astype(bool) & (sign == -a) & (a == -b)
    return first | first.groupby(r.psid).shift(-1).fillna(False).astype(bool) | first.groupby(r.psid).shift(-2).fillna(False).astype(bool)


def flags(r: pd.DataFrame) -> pd.DataFrame:
    keys = [r.leaid, r.year]
    size = r.groupby(keys).frl_rate.transform("size")
    spread = r.groupby(keys).frl_rate.transform(lambda s: s.max() - s.min())
    mean = r.groupby(keys).frl_rate.transform("mean")
    cep_share = r.is_cep.groupby(keys).transform("mean")
    prev_sd, next_sd = _district_adjacent_sd(r, keys)
    isp_estimate = (pd.to_numeric(r.frac_isp, errors="coerce") * 1.6).clip(upper=1)
    noncep_median = r.frl_rate.where(~r.is_cep).groupby(r.psid).transform("median")
    state_zero_share = r.frl_rate.eq(0).groupby([r.state, r.year]).transform("mean")
    not_cep_or_p2 = ~r.is_cep & ~r.provision2.fillna(False).astype(bool)
    g = r.groupby("psid")

    f = pd.DataFrame(index=r.index)
    f["rate_above_1"] = r.frl_rate > 1
    f["near_zero_in_high_school"] = (r.frl_rate < 0.05) & (r.usual >= 0.5)
    f["one_year_spike_or_dip"] = _against_both_neighbors(r, 0.3) & r.enrollment_stable & (r.prev - r.next).abs().le(0.15)
    f["zero_in_high_zero_state_year"] = (state_zero_share >= 0.2) & (r.frl_rate == 0) & (r.usual >= 0.2)
    f["district_tied_rates"] = (size >= 4) & (spread <= 0.005) & mean.between(0.05, 0.93) & (cep_share < 0.5) & ((prev_sd >= 0.04) | (next_sd >= 0.04))
    f["out_of_step_state_year_move"] = _out_of_step_state_years(r) & _against_both_neighbors(r, 0.2)
    f["cep_ceiling_vs_isp"] = r.is_cep & (r.frl_rate >= 0.95) & (isp_estimate <= 0.7)
    f["cep_ceiling_vs_noncep_years"] = r.is_cep & (r.frl_rate >= 0.95) & (noncep_median <= 0.8)
    f["persistent_break"] = _persistent_break(r)

    f["direct_cert_exceeds_free"] = not_cep_or_p2 & r.dc.gt(r.free * 1.05 + 5) & r.free.notna() & r.dc.ne(r.frl)
    district_rate = r.frl.groupby(keys).transform("sum") / r.enrollment.groupby(keys).transform("sum")
    f["district_frl_below_poverty"] = (size >= 3) & r.saipe_source.eq("direct") & (district_rate <= r.saipe_pov - 0.10)
    reports_reduced = r.reduced_share.groupby([r.state, r.year]).transform("median").ge(0.03)
    f["reduced_collapses_to_zero"] = r.reduced.eq(0) & r.frl.ge(50) & (g.reduced_share.transform("median") >= 0.08) & not_cep_or_p2 & ~r.cep_possible.astype(bool) & reports_reduced & (r.usual - r.frl_rate).ge(0.05)
    f["free_share_one_year_shift"] = (_against_both_neighbors(r.assign(_p=g.free_share.shift(1), _n=g.free_share.shift(-1)), 0.25, "free_share", "_p", "_n")
                                      & (r.frl_rate - r.prev).abs().le(0.08) & (r.frl_rate - r.next).abs().le(0.08) & r.frl.ge(30))
    f["partial_district_tie"] = _partial_tie(r, keys, size)
    f["repeated_swings"] = _repeated_swings(r) & r.enrollment.ge(50)
    f["district_one_year_shift"] = _district_shift(r)
    count_stable = (r.frl / g.frl.shift(1) - 1).abs().le(0.05)
    enrollment_jump = (r.enrollment / g.enrollment.shift(1) - 1).abs().ge(0.4)
    f["denominator_suspect"] = count_stable & enrollment_jump & (r.frl_rate - r.prev).abs().ge(0.15) & g.year.diff().eq(1) & r.enrollment.ge(50) & g.enrollment.shift(1).ge(50)
    return f.fillna(False).astype(bool)[list(RULES)]


def summary_table(r: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in f:
        hit = f[name]
        place = r[hit].groupby(["state", "year"]).size().sort_values(ascending=False)
        rows.append({"rule": name, "origin": RULES[name][0], "records": int(hit.sum()), "schools": r.psid[hit].nunique(),
                     "share_clean_base": round(float(r.clean_base[hit].mean()), 3) if hit.any() else np.nan,
                     "top_state_year": f"{place.index[0][0]} {place.index[0][1]} ({place.iloc[0] / hit.sum():.0%})" if hit.any() else "",
                     "resembles_locked_type": RULES[name][2], "description": RULES[name][1]})
    return pd.DataFrame(rows)


def main() -> None:
    bundle = load_panel(list(study_states()))
    r = prepare(bundle.schools)
    f = flags(r)
    table = summary_table(r, f)
    suspected = f.drop(columns=sorted(NOT_FRL_ERRORS))
    matched = f.any(axis=1)
    out = r.loc[matched, ID_COLUMNS].copy()
    names = np.array(f.columns)
    out["patterns"] = ["+".join(names[row]) for row in f.loc[matched].to_numpy()]
    out["n_patterns"] = f.loc[matched].sum(axis=1).to_numpy()
    out["only_other_field_patterns"] = (~suspected.loc[matched].any(axis=1)).to_numpy()
    out.round(4).to_csv(OUTPUT, index=False)

    anyone = suspected.any(axis=1)
    lines = ["# Rule-based anomaly candidates", "",
             "Suspected FRL anomalies from fixed pattern checks across the 10 study states. These are candidates for human review. "
             "None is a confirmed error, and thresholds were chosen on this same data.", "",
             f"{int(anyone.sum()):,} of {len(r):,} reported school-years ({anyone.mean():.1%}) match at least one FRL pattern, in {r.psid[anyone].nunique():,} schools. "
             f"`denominator_suspect` and `free_share_one_year_shift` point to another field instead of total FRL and are excluded from that count.", "",
             "Rules marked as resembling a locked type must not be used as model features or M1 rules before the final evaluation.", "",
             table.to_markdown(index=False), "",
             "## Tested and dropped", "",
             "- Identical FRL counts within a district: 6,511 matches against 8,382 when counts are shuffled within state-year, so no better than chance.",
             "- FRL count equal to the school's usual percentage: 147 matches, against 119 to 167 at deliberately wrong offsets.",
             "- The same FRL count of 100 or more three years running: 32 matches, against about 70 expected from the two-year repeat rate.",
             "- Three or more years at 100% outside CEP: 6 records, too few to be useful.", ""]
    SUMMARY.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
