import pandas as pd

from src.data.sample import get_profile, sample_districts
from src.eval import output
from src.levels import unit_ids


def test_sample_takes_whole_districts_and_years(small_bundle):
    p = small_bundle.schools
    profile = {"states": ["DE", "WV"], "seed": 1, "n_districts": 5}
    s = sample_districts(p, profile)
    picked = s.home_leaid.unique()
    assert s.groupby("state").home_leaid.nunique().eq(5).all()
    assert len(s) == p.home_leaid.isin(picked).sum()
    # Each picked school keeps every year, even under a former district.
    assert s.groupby("psid").size().eq(p[p.psid.isin(s.psid)].groupby("psid").size()).all()


def test_sample_is_reproducible(small_bundle):
    profile = {"states": ["DE", "WV"], "seed": 1, "n_districts": 5}
    a, b = (sample_districts(small_bundle.schools, profile) for _ in range(2))
    assert a.psid.tolist() == b.psid.tolist()


def test_profile_settings():
    smoke, dev, full = (get_profile(n) for n in ("smoke", "dev", "full"))
    assert smoke["states"] == ["TX", "WV"] and smoke["n_districts"] == 20
    assert len(dev["states"]) == 4 and dev["district_frac"] == 0.15
    assert len(full["states"]) == 10


def test_unit_ids_null_key_has_no_unit():
    df = pd.DataFrame({"county_code": [1.0, 1.0, None], "year": [2010, 2011, 2010]})
    ids = unit_ids(df, ["county_code"])
    assert ids[2] == -1 and ids[0] != ids[1]


def test_registry_line_adds_output_columns(monkeypatch):
    monkeypatch.setattr(output, "registry", lambda: {"school": ["psid"], "region": ["county_code"]})
    assert "p_error_region" in output.probability_columns()
