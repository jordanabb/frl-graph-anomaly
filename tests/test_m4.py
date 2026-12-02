import numpy as np
import pandas as pd
import pytest

from src.features.conditional import conditional_features
from src.features.masked import MASKS
from src.inject import inject
from src.models.m4_conditional import M4Conditional, residual_features
from src.models.two_groups import conformal_pvalues, posterior_error


def change(frame, rows, value=0.99):
    out = frame.copy()
    out.loc[rows, "frl_rate"] = value
    out.loc[rows, "frl"] = value * out.loc[rows, "enrollment"]
    return out


def same(a, b):
    np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-4, atol=1e-4)


@pytest.fixture
def null_sample():
    return np.random.default_rng(0).normal(0, 1, 5000)


def test_null_data_is_almost_never_flagged(null_sample):
    p = posterior_error(null_sample)
    assert (p > 0.5).mean() < 0.002 and p.mean() < 0.05


def test_posterior_at_the_center_is_zero():
    x = np.r_[np.random.default_rng(1).normal(0, 1, 2000), 0.0]
    assert posterior_error(x)[-1] < 0.05


def test_posterior_finds_planted_outliers(null_sample):
    x = np.r_[null_sample, np.full(100, 10.0)]
    p = posterior_error(x)
    assert (p[-100:] > 0.9).all() and np.mean(p[:-100]) < 0.05


def test_right_side_ignores_low_values(null_sample):
    x = np.r_[null_sample, -10.0, 10.0]
    p = posterior_error(x, side="right")
    assert p[-2] == 0 and p[-1] > 0.5


def test_missing_values_get_zero(null_sample):
    x = np.r_[null_sample, np.nan]
    assert posterior_error(x)[-1] == 0


def test_few_units_use_tail_area_and_still_find_extremes():
    x = np.r_[np.random.default_rng(2).normal(0, 1, 15), 25.0]
    p = posterior_error(x)
    assert p[-1] > 0.9 and np.median(p[:-1]) < 0.3


def test_zero_inflated_share_does_not_flag_the_mass():
    x = np.r_[np.zeros(800), np.random.default_rng(3).uniform(0, 0.1, 150), np.full(20, 0.9)]
    p = posterior_error(x, side="right", min_scale=0.05)
    assert p[:800].max() < 0.05 and p[-20:].min() > 0.5


def test_conformal_pvalues_are_uniform_under_the_null(null_sample):
    p = conformal_pvalues(null_sample, np.arange(len(null_sample)) % 50)
    assert abs((p <= 0.05).mean() - 0.05) < 0.015


def test_conformal_small_for_an_outlier(null_sample):
    x = np.r_[null_sample, 30.0]
    assert conformal_pvalues(x, np.arange(len(x)) % 50)[-1] < 0.01


@pytest.mark.parametrize("mask", MASKS)
def test_conditional_features_exclude_own_value(synthetic, mask):
    i = synthetic.index[37]
    same(conditional_features(synthetic, mask).loc[[i]], conditional_features(change(synthetic, [i]), mask).loc[[i]])


def test_district_mask_excludes_same_year_district(synthetic):
    i = synthetic.index[37]
    row = synthetic.loc[i]
    unit = synthetic.index[(synthetic.leaid == row.leaid) & (synthetic.year == row.year)]
    same(conditional_features(synthetic, "district").loc[[i]], conditional_features(change(synthetic, unit), "district").loc[[i]])


def test_state_mask_excludes_same_year_state(synthetic):
    i = synthetic.index[37]
    row = synthetic.loc[i]
    unit = synthetic.index[(synthetic.fips == row.fips) & (synthetic.year == row.year)]
    same(conditional_features(synthetic, "state").loc[[i]], conditional_features(change(synthetic, unit), "state").loc[[i]])


@pytest.mark.parametrize("mask", MASKS)
def test_expected_value_ignores_own_value_end_to_end(synthetic, mask):
    """Target masking through the fitted model, not only the features."""
    i = synthetic.index[37]
    before = M4Conditional(n_jobs=1, passes=1).run(synthetic).table.loc[i, f"expected_{mask}"]
    after = M4Conditional(n_jobs=1, passes=1).run(change(synthetic, [i])).table.loc[i, f"expected_{mask}"]
    assert before == pytest.approx(after, abs=1e-6)


def test_state_mask_hides_a_state_year_from_its_own_fit(synthetic):
    row = synthetic.loc[synthetic.index[37]]
    unit = synthetic.index[(synthetic.fips == row.fips) & (synthetic.year == row.year)]
    before = M4Conditional(n_jobs=1, passes=1).run(synthetic).table.loc[unit, "expected_state"]
    after = M4Conditional(n_jobs=1, passes=1).run(change(synthetic, unit)).table.loc[unit, "expected_state"]
    np.testing.assert_allclose(before.to_numpy(float), after.to_numpy(float), atol=1e-6)


def test_m4_outputs_probabilities_and_bounds(synthetic):
    t = M4Conditional(n_jobs=1, passes=1).run(synthetic).table
    assert t.p_error.between(0, 1).all() and (t.frl_lo <= t.frl_hi + 1e-9).all()
    assert {"p_error_school", "p_error_district", "p_error_state", "p_error_county"} <= set(t.columns)


def test_m4_finds_a_zeroed_state_year_without_labels(synthetic):
    result = inject(synthetic, types=["state_zero"], seed=0, controls=False)
    score = M4Conditional(n_jobs=1).score(result.frame).score
    hit = result.labels.is_error.eq(1)
    assert score[hit].mean() > score[~hit].mean() + 0.5


def test_m4_leaves_unreported_records_blank(synthetic):
    frame = synthetic.copy()
    frame.loc[5, "scorable"] = False
    assert np.isnan(M4Conditional(n_jobs=1, passes=1).score(frame).score[5])


def test_residual_features_align_with_panel(synthetic):
    out = residual_features(synthetic, n_jobs=1)
    assert out.index.equals(synthetic.index) and "m4_abs_z_state" in out


def residuals_for(enrollment, frl, typical_years=(100.0,) * 8):
    """Residual for the last year of a school with stable earlier enrollment."""
    years = len(typical_years) + 1
    panel = pd.DataFrame({"psid": "a", "year": range(2010, 2010 + years), "scorable": True,
                          "enrollment": [*typical_years, enrollment], "frl": [50.0] * (years - 1) + [frl]})
    panel["frl_rate"] = panel.frl / panel.enrollment
    q = np.tile([0.45, 0.48, 0.5, 0.52, 0.55], (years, 1))
    return M4Conditional(n_jobs=1, passes=1)._residuals(panel, q).z.iloc[-1]


def test_real_enrollment_growth_is_not_an_frl_error():
    assert abs(residuals_for(500.0, 250.0)) < 1


def test_wrong_enrollment_is_not_an_frl_error():
    assert abs(residuals_for(250.0, 50.0)) < 1


def test_wrong_frl_at_a_jumped_school_is_still_found():
    assert abs(residuals_for(500.0, 10.0)) > 3
