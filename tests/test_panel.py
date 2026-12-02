"""Reconciliation of the built panel against the raw files."""
import numpy as np
import pandas as pd

from src.config import load_config
from src.data.panel import saipe_join_key, split_count
from src.data.raw import read_raw

DE, WV = 10, 54
YEARS = list(range(2008, 2024))


def raw_open(fips=(DE, WV)):
    raw = read_raw("directory", list(fips), YEARS)
    status = pd.to_numeric(raw.school_status, errors="coerce")
    return raw[status.notna() & ~status.isin(load_config("study")["closed_status"])]


def test_one_row_per_school_year(small_bundle):
    p = small_bundle.schools
    assert not p.duplicated(["psid", "year"]).any()
    assert not p.duplicated(["ncessch", "year"]).any()


def test_row_accounting_closes(small_bundle):
    a = small_bundle.accounting
    assert a["raw_rows"] - a["dropped_null_status"] - a["dropped_closed_status"] == a["panel_rows"]
    assert a["panel_rows"] == len(raw_open())


def test_frl_totals_match_raw_by_state_year(small_bundle):
    raw = raw_open()
    v = pd.to_numeric(raw.free_or_reduced_price_lunch, errors="coerce")
    expected = v.where(v >= 0).groupby([raw.fips.astype(int), raw.year.astype(int)]).sum()
    actual = small_bundle.schools.groupby(["fips", "year"]).frl.sum()
    pd.testing.assert_series_equal(expected, actual, check_names=False)


def test_counts_keep_missing_reasons():
    value, status = split_count(pd.Series([12, 0, -1, -2, -3, -7, None]))
    assert list(status) == ["reported", "reported", "missing", "not_applicable",
                            "suppressed", "negative_other", "absent"]
    assert value.iloc[:2].tolist() == [12, 0] and value.iloc[2:].isna().all()


def test_panel_has_no_negative_counts(small_bundle):
    p = small_bundle.schools
    for col in ("frl", "free", "reduced", "enrollment", "dc"):
        assert not p[col].lt(0).any()


def test_scorable_and_rate_definitions(small_bundle):
    p = small_bundle.schools
    assert (p.scorable == (p.frl.notna() & p.enrollment.gt(0))).all()
    assert p.loc[p.scorable, "frl_rate"].notna().all()
    assert p.loc[~p.enrollment.gt(0).fillna(False), "frl_rate"].isna().all()


def test_zeros_are_scorable_but_missing_codes_are_not(small_bundle):
    p = small_bundle.schools
    assert p.loc[p.frl.eq(0) & p.enrollment.gt(0), "scorable"].all()
    assert not p.loc[p.frl_status.ne("reported"), "scorable"].any()


def test_free_and_reduced_stay_separate(small_bundle):
    p = small_bundle.schools.dropna(subset=["free", "reduced", "frl"])
    assert ((p.free + p.reduced - p.frl).abs() <= 1).all()
    assert p.reduced.gt(0).any()


def test_saipe_filled_and_sourced(small_bundle):
    p = small_bundle.schools
    assert p.saipe_source.isin(["direct", "alias", "host_nearest", "none"]).all()
    assert p.loc[p.saipe_source.ne("none"), "saipe_pov"].between(0, 1).all()
    assert p.loc[p.saipe_source.eq("host_nearest"), "saipe_host_leaid"].notna().all()


def test_saipe_alias_maps_nyc_only():
    d = pd.DataFrame({
        "leaid": ["3600077", "3612510", "3600135"], "state": ["NY", "NY", "NY"],
        "lea_name": ["NEW YORK CITY GEOGRAPHIC DISTRICT # 2", "Yonkers", "NYC SPECIAL SCHOOLS - DISTRICT 75"],
    })
    assert saipe_join_key(d).tolist() == ["3620580", "3612510", "3620580"]


def test_clean_base_excludes_cep_and_flagged(small_bundle):
    p = small_bundle.schools
    assert not p.loc[p.clean_base, "cep_status"].eq("cep").any()
    assert not p.loc[p.clean_base, "cep_possible"].any()
    assert not p.loc[p.clean_base, "sy_observed_issue"].any()
    assert not p.loc[p.clean_base, "frl"].eq(0).any()


def test_events_flag_first_and_last_appearance(small_bundle):
    p = small_bundle.schools.sort_values(["psid", "year"])
    first = p.groupby("psid").head(1)
    assert first.loc[first.year.gt(2008), "ev_open"].all()
    assert not p[p.year.eq(2008)].ev_open.any()
    assert not p[p.year.eq(2023)].ev_close.any()


def test_race_join_preserves_rows(small_bundle):
    assert np.isclose(small_bundle.schools.race_white.notna().mean(), 1.0, atol=0.05)


def test_frac_listings_stay_unique_and_trusted_subset(small_bundle):
    p = small_bundle.schools
    assert not p.duplicated(["ncessch", "year"]).any()
    assert not p.loc[~p.frac_listed, "frac_trusted"].any()
    assert p.loc[p.frac_isp.notna(), "frac_isp"].between(0, 1).all()
