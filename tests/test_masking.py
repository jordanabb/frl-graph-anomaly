"""Target masking: a record's expected value cannot depend on what is being scored."""
import numpy as np
import pytest

from src.features.masked import MASKS, masked_context


def change(frame, rows, value=0.99):
    out = frame.copy()
    out.loc[rows, "frl_rate"] = value
    out.loc[rows, "frl"] = value * out.loc[rows, "enrollment"]
    return out


def assert_same(a, b):
    np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("mask", MASKS)
def test_own_value_cannot_change_its_context(synthetic, mask):
    target = synthetic.index[37]
    before = masked_context(synthetic, mask).loc[[target]]
    after = masked_context(change(synthetic, [target]), mask).loc[[target]]
    assert_same(before, after)


@pytest.mark.parametrize("mask", ["district", "state"])
def test_district_mask_ignores_same_year_district_values(synthetic, mask):
    target = synthetic.index[37]
    row = synthetic.loc[target]
    same = synthetic.index[(synthetic.leaid == row.leaid) & (synthetic.year == row.year)]
    before = masked_context(synthetic, mask).loc[[target]]
    after = masked_context(change(synthetic, same), mask).loc[[target]]
    assert_same(before, after)


def test_state_mask_ignores_same_year_state_values(synthetic):
    target = synthetic.index[37]
    row = synthetic.loc[target]
    same = synthetic.index[(synthetic.fips == row.fips) & (synthetic.year == row.year)]
    before = masked_context(synthetic, "state").loc[[target]]
    after = masked_context(change(synthetic, same), "state").loc[[target]]
    assert_same(before, after)


def test_school_mask_does_use_district_peers(synthetic):
    """Guards against a mask so strict that it ignores everything."""
    target = synthetic.index[37]
    row = synthetic.loc[target]
    peers = synthetic.index[(synthetic.leaid == row.leaid) & (synthetic.year == row.year) & (synthetic.index != target)]
    before = masked_context(synthetic, "school").loc[target, "district_mean"]
    after = masked_context(change(synthetic, peers), "school").loc[target, "district_mean"]
    assert not np.isclose(before, after)


@pytest.mark.parametrize("mask", MASKS)
def test_masks_hold_on_real_data(small_bundle, mask):
    panel = small_bundle.schools
    target = panel.index[panel.scorable][1000]
    before = masked_context(panel, mask).loc[[target]]
    after = masked_context(change(panel, [target]), mask).loc[[target]]
    assert_same(before, after)
