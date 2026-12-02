"""Split leakage: no school, district, or injected event crosses roles."""
import numpy as np
import pandas as pd

from src.eval.splits import ROLES, district_rotations, role_frames, state_rotations
from src.features.masked import masked_context
from src.inject import inject


def test_district_roles_do_not_share_districts_or_schools(small_bundle):
    panel = small_bundle.schools
    for rotation in district_rotations(panel, 5, seed=1):
        frames = role_frames(panel, rotation)
        for a in ROLES:
            for b in ROLES:
                if a < b:
                    assert not set(frames[a].home_leaid) & set(frames[b].home_leaid)
                    assert not set(frames[a].psid) & set(frames[b].psid)
        assert sum(map(len, frames.values())) == len(panel)


def test_each_district_is_tested_exactly_once(small_bundle):
    panel = small_bundle.schools
    tested = pd.concat([r.roles[r.roles == "test"] for r in district_rotations(panel, 5, seed=1)])
    assert tested.index.is_unique and set(tested.index) == set(panel.home_leaid)


def test_state_rotation_holds_out_the_whole_state(small_bundle):
    panel = small_bundle.schools
    for rotation in state_rotations(panel, seed=1):
        frames = role_frames(panel, rotation)
        assert frames["test"].fips.nunique() == 1
        assert frames["test"].fips.iloc[0] not in set(frames["train"].fips) | set(frames["val"].fips)


def test_injection_in_one_role_leaves_others_untouched(synthetic):
    rotation = district_rotations(synthetic, 1, seed=1)[0]
    frames = role_frames(synthetic, rotation)
    before = {r: f.frl.copy() for r, f in frames.items()}
    inject(frames["test"], seed=0, rate_multiplier=10.0)
    assert frames["train"].frl.equals(before["train"]) and frames["test"].frl.equals(before["test"])


def test_injected_events_stay_inside_a_role(synthetic):
    rotation = district_rotations(synthetic, 1, seed=1)[0]
    frames = role_frames(synthetic, rotation)
    units = {}
    for number, role in enumerate(ROLES):
        labels = inject(frames[role], seed=[7, number], rate_multiplier=10.0).labels
        hit = labels[labels.is_error == 1]
        assert set(hit.leaid) <= set(frames[role].leaid)
        units[role] = set(hit.leaid)
    assert not units["train"] & units["test"]


def test_training_aggregates_do_not_see_held_out_districts(synthetic):
    rotation = district_rotations(synthetic, 1, seed=1)[0]
    train = role_frames(synthetic, rotation)["train"]
    context = masked_context(train, "school")
    altered = synthetic.copy()
    held_out = altered.home_leaid.map(rotation.roles) == "test"
    altered.loc[held_out, "frl_rate"] = 0.99
    again = masked_context(role_frames(altered, rotation)["train"], "school")
    pd.testing.assert_frame_equal(context, again)


def test_same_seed_gives_the_same_rotations(small_bundle):
    panel = small_bundle.schools
    a, b = (district_rotations(panel, 3, seed=5) for _ in range(2))
    assert all(x.roles.equals(y.roles) for x, y in zip(a, b))
    other = district_rotations(panel, 3, seed=6)[0].roles.reindex(a[0].roles.index)
    assert not np.array_equal(a[0].roles.to_numpy(dtype=str), other.to_numpy(dtype=str))
