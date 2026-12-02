import pandas as pd

from src.data.crosswalk import assign_psid, build_crosswalk, home_district


def row(ncessch, year, name="Lincoln Elementary", city="Dover", seasch="A1", lat=39.0, lon=-75.5, leaid=None):
    return {"ncessch": ncessch, "year": year, "fips": 10, "leaid": leaid or ncessch[:7], "school_name": name,
            "city_location": city, "seasch": seasch, "latitude": lat, "longitude": lon, "enrollment": 300.0}


def frame(*rows):
    # Anchor the panel's year range so IDs ending in 2012 are not at its edges.
    edge = [row("9999999900001", 2008, name="Anchor A", seasch="Z1", lat=38.0),
            row("9999999900001", 2020, name="Anchor A", seasch="Z1", lat=38.0)]
    return pd.DataFrame([*edge, *rows])


def test_links_school_that_changed_district():
    df = frame(row("1000001000AA1", 2012, leaid="1000001"), row("1000002000AA1", 2013, leaid="1000002"))
    links = build_crosswalk(df)
    assert links.iloc[0][["ncessch_old", "ncessch_new"]].tolist() == ["1000001000AA1", "1000002000AA1"]
    assert bool(links.leaid_changed.iloc[0])
    psid = assign_psid(df, links)
    assert psid[df.ncessch == "1000002000AA1"].iloc[0] == "1000001000AA1"


def test_ambiguous_match_is_not_linked():
    df = frame(row("1000001000AA1", 2012), row("2000002000BB2", 2013, seasch="B2"),
               row("3000003000CC3", 2013, seasch="C3"))
    assert build_crosswalk(df).empty


def test_distant_same_name_is_not_linked():
    df = frame(row("1000001000AA1", 2012), row("2000002000BB2", 2013, seasch="B2", lat=40.5))
    assert build_crosswalk(df).empty


def test_overlapping_ids_are_not_linked():
    df = frame(row("1000001000AA1", 2012), row("1000001000AA1", 2013),
               row("2000002000BB2", 2013, seasch="B2"), row("2000002000BB2", 2014, seasch="B2"))
    assert build_crosswalk(df).empty


def test_home_district_prefers_most_years_then_latest():
    df = pd.DataFrame({"psid": ["a"] * 3 + ["b"] * 2, "leaid": ["L1", "L1", "L2", "L3", "L4"],
                       "year": [2010, 2011, 2012, 2010, 2011]})
    assert home_district(df).tolist() == ["L1", "L1", "L1", "L4", "L4"]
