"""One test per injector, on a synthetic panel where the right answer is known."""
import numpy as np
import pandas as pd
import pytest

from src.inject import LockedTypeError, control_types, design_types, inject, locked_types
from src.inject.base import LEAKY_COLUMNS


def run(frame, types, **kwargs):
    kwargs.setdefault("rate_multiplier", 10.0)
    kwargs.setdefault("controls", False)
    return inject(frame, types=types, seed=1, **kwargs)


def errors(result, type_):
    return result.labels[(result.labels.type == type_) & (result.labels.is_error == 1)]


def changed_rows(frame, result):
    return np.flatnonzero(frame.frl.to_numpy() != result.frame.frl.to_numpy())


def test_locked_types_are_refused_when_locked(synthetic):
    for name in locked_types():
        with pytest.raises(LockedTypeError):
            inject(synthetic, types=[name], seed=0, allow_locked=False)


def test_per_type_rate_multiplier(synthetic):
    few = inject(synthetic, types=["one_year_shock"], seed=0, rate_multiplier={"default": 5.0, "one_year_shock": 1.0}).labels
    many = inject(synthetic, types=["one_year_shock"], seed=0, rate_multiplier=5.0).labels
    assert 0 < few.is_error.sum() < many.is_error.sum()


def test_default_run_is_design_only(synthetic):
    labels = inject(synthetic, seed=0, rate_multiplier=5.0).labels
    assert not set(labels.type.dropna()) & set(locked_types())
    assert set(design_types()) >= set(labels.type[labels.is_error == 1])


def test_injected_frame_has_no_leaky_columns(synthetic):
    assert not set(LEAKY_COLUMNS) & set(inject(synthetic, seed=0).frame.columns)


def test_labels_record_true_changes(synthetic):
    result = inject(synthetic, seed=3, rate_multiplier=5.0)
    labels = result.labels
    assert (labels.original_frl.to_numpy() == synthetic.frl.to_numpy()).all()
    assert (labels.injected_frl.to_numpy() == result.frame.frl.to_numpy()).all()
    moved = labels[labels.type.fillna("").ne("") & ~labels.control]
    expected = (moved.injected_frl - moved.original_frl) / synthetic.enrollment.loc[moved.index]
    assert np.allclose(moved.magnitude, expected)


def test_small_changes_are_ignored_not_labeled(synthetic):
    labels = run(synthetic, ["district_copy"], rate_multiplier=100.0).labels
    small = labels[labels["ignore"]]
    assert len(small) and small.is_error.eq(0).all() and small.magnitude.abs().lt(0.05).all()


def test_reproducible_with_same_seed(synthetic):
    a, b = (inject(synthetic, seed=9, rate_multiplier=5.0).labels for _ in range(2))
    pd.testing.assert_frame_equal(a, b)


def test_clean_base_is_respected_by_school_level_types(synthetic):
    frame = synthetic.copy()
    frame.loc[frame.year == 2012, "clean_base"] = False
    result = run(frame, ["one_year_shock", "level_break", "cep_ceiling"])
    assert frame.loc[changed_rows(frame, result), "clean_base"].all()


def test_rate_multiplier_scales_error_count(synthetic):
    few = run(synthetic, ["one_year_shock"], rate_multiplier=1.0).labels.is_error.sum()
    many = run(synthetic, ["one_year_shock"], rate_multiplier=30.0).labels.is_error.sum()
    assert many > few


def test_free_and_reduced_scale_with_frl(synthetic):
    result = run(synthetic, ["one_year_shock"])
    i = changed_rows(synthetic, result)
    ratio = result.frame.frl.iloc[i] / synthetic.frl.iloc[i]
    assert np.allclose(result.frame.free.iloc[i], np.round(synthetic.free.iloc[i] * ratio))


def test_state_zero_covers_a_whole_state_year(synthetic):
    result = run(synthetic, ["state_zero"], rate_multiplier=1.0)
    hits = errors(result, "state_zero")
    (fips, year), = hits.groupby(["fips", "year"]).groups.keys()
    unit = (synthetic.fips == fips) & (synthetic.year == year)
    assert result.frame.loc[unit, "frl"].eq(0).all() and hits.level.eq("state").all()


def test_near_zero_run_hits_high_rate_schools_across_consecutive_years(synthetic):
    result = run(synthetic, ["near_zero_run"], rate_multiplier=1.0)
    hits = errors(result, "near_zero_run")
    assert result.frame.frl_rate.loc[hits.index].le(0.035).all()
    assert synthetic.frl_rate.loc[hits.index].ge(0.40).all()
    assert hits.level.eq("district").all()
    years = np.sort(hits.year.unique())
    assert 2 <= len(years) <= 4 and (np.diff(years) == 1).all()
    assert (hits.run_pos == hits.year - years.min()).all()


def test_district_copy_makes_rates_equal(synthetic):
    result = run(synthetic, ["district_copy"], rate_multiplier=1.0)
    hits = errors(result, "district_copy")
    leaid, year = hits.leaid.iloc[0], hits.year.iloc[0]
    unit = (synthetic.leaid == leaid) & (synthetic.year == year)
    assert result.frame.loc[unit, "frl_rate"].round(2).nunique() == 1


def test_one_year_shock_changes_only_one_year_per_school(synthetic):
    hits = errors(run(synthetic, ["one_year_shock"]), "one_year_shock")
    assert hits.groupby("psid").event_id.nunique().ge(1).all() and hits.groupby("event_id").size().eq(1).all()


def test_level_break_labels_every_later_year(synthetic):
    result = run(synthetic, ["level_break"], rate_multiplier=1.0)
    hits = errors(result, "level_break")
    psid = hits.psid.iloc[0]
    event = hits[hits.psid == psid]
    start = result.labels[(result.labels.psid == psid) & (result.labels.type == "level_break")].year.min()
    assert sorted(event.year) == list(range(start, 2018))
    assert event.sort_values("year").run_pos.tolist() == list(range(len(event)))


def test_cep_ceiling_always_clears_ten_points(synthetic):
    result = run(synthetic, ["cep_ceiling"], rate_multiplier=20.0)
    hits = errors(result, "cep_ceiling")
    assert len(hits) and hits.magnitude.ge(0.10 - 0.005).all()
    assert synthetic.frl_rate.loc[hits.index].le(0.90).all()
    assert result.frame.frl_rate.loc[hits.index].between(0.94, 1.0).all()
    assert (result.frame.frl_rate.loc[hits.index] - synthetic.frl_rate.loc[hits.index]).ge(0.095).all()


def test_cep_ceiling_marks_some_runs_as_cep(synthetic):
    result = run(synthetic, ["cep_ceiling"], rate_multiplier=20.0)
    status = result.frame.cep_status.loc[errors(result, "cep_ceiling").index]
    assert status.eq("cep").any() and status.eq("not_cep").any()


def test_controls_are_negative_and_do_not_change_frl_except_cep_under_10(synthetic):
    labels = inject(synthetic, types=[], seed=2, rate_multiplier=20.0, controls=True).labels
    controls = labels[labels.control]
    assert set(controls.type) == set(control_types())
    assert controls.is_error.eq(0).all() and not labels.is_error.any()
    other = controls[controls.type != "cep_under_10"]
    assert (other.original_frl == other.injected_frl).all()


def test_enrollment_control_changes_rate_not_count(synthetic):
    result = inject(synthetic, types=[], seed=2, rate_multiplier=20.0)
    i = result.labels.index[result.labels.type == "ctrl_enrollment"]
    assert (result.frame.frl.loc[i] == synthetic.frl.loc[i]).all()
    assert (result.frame.enrollment.loc[i] != synthetic.enrollment.loc[i]).all()


def test_race_control_swaps_columns(synthetic):
    result = inject(synthetic, types=[], seed=2, rate_multiplier=20.0)
    i = result.labels.index[result.labels.type == "ctrl_race"]
    assert (result.frame.race_white.loc[i] == synthetic.race_black.loc[i]).all()


def test_cep_under_10_stays_below_threshold(synthetic):
    labels = inject(synthetic, types=[], seed=2, rate_multiplier=20.0).labels
    hits = labels[labels.type == "cep_under_10"]
    assert len(hits) and hits.magnitude.between(0.02, 0.10).all() and hits.is_error.eq(0).all()


# Locked injectors: synthetic data only, with the gate opened explicitly.
def locked(frame, type_, multiplier=20.0):
    return inject(frame, types=[type_], seed=4, rate_multiplier=multiplier, controls=False, allow_locked=True)


@pytest.mark.parametrize("name", ["scrambled_state_year", "coarsening", "sector_state_year", "regional_shift",
                                  "carry_forward", "reduced_dropped", "within_district_swap", "scale_error"])
def test_locked_injector_produces_labeled_errors(synthetic, name):
    labels = locked(synthetic, name).labels
    assert labels.loc[labels.is_error == 1, "type"].eq(name).all() and labels.is_error.sum() > 0


def test_scramble_preserves_the_state_year_rate_values(synthetic):
    result = locked(synthetic, "scrambled_state_year", 1.0)
    hits = result.labels[result.labels.type == "scrambled_state_year"]
    assert np.isclose(np.sort(result.frame.frl_rate.loc[hits.index]).mean(),
                      np.sort(synthetic.frl_rate.loc[hits.index]).mean(), atol=0.01)


def test_reduced_dropped_leaves_free_only(synthetic):
    result = locked(synthetic, "reduced_dropped")
    i = result.labels.index[result.labels.type == "reduced_dropped"]
    assert (result.frame.frl.loc[i] == synthetic.free.loc[i]).all() and result.frame.reduced.loc[i].eq(0).all()


def test_swap_exchanges_rates_between_two_schools(synthetic):
    result = locked(synthetic, "within_district_swap", 1.0)
    hits = result.labels[result.labels.type == "within_district_swap"]
    event = hits.groupby("event_id").filter(lambda g: len(g) == 2).groupby("event_id").head(2)
    a, b = event.index[:2]
    assert np.isclose(result.frame.frl_rate[a], synthetic.frl_rate[b], atol=0.01)


def test_sector_error_stays_in_one_sector(synthetic):
    result = locked(synthetic, "sector_state_year")
    hits = result.labels[result.labels.type == "sector_state_year"]
    assert synthetic.charter.loc[hits.index].eq(1).all()


def test_carry_forward_repeats_prior_year(synthetic):
    result = locked(synthetic, "carry_forward", 5.0)
    row = errors(result, "carry_forward").iloc[0]
    earlier = synthetic[(synthetic.psid == row.psid) & (synthetic.year < row.year)]
    assert row.injected_frl in set(earlier.frl)
