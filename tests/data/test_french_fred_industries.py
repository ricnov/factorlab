"""Ken French library, FRED and SIC industry mapping, all parsed from files in the real layouts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import (
    FF12_DEFINITIONS,
    FF49_DEFINITIONS,
    SIC_DIVISIONS,
    DataSourceError,
    FredClient,
    KenFrenchLibrary,
    parse_french_csv,
    parse_sic_definitions,
    sic_to_industry,
    yield_to_period_return,
)
from factorlab.data.sources.fred import _parse_fred_csv
from tests.data.free_data_fixtures import (
    FF3_MONTHLY_CSV,
    FRED_CSV_NEW,
    FRED_CSV_OLD,
    INDUSTRY_12_CSV,
    SICCODES_SMALL_TXT,
    french_routes,
    make_http,
)


@pytest.fixture
def french() -> KenFrenchLibrary:
    return KenFrenchLibrary(http=make_http(french_routes()))


# ---------------------------------------------------------------- Ken French


def test_parser_splits_a_file_into_its_tables():
    tables = parse_french_csv(FF3_MONTHLY_CSV)
    assert list(tables) == ["", "Annual Factors: January-December"]
    monthly, annual = tables[""], tables["Annual Factors: January-December"]
    assert monthly.attrs["frequency"] == "monthly" and annual.attrs["frequency"] == "annual"
    assert list(monthly.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert monthly.index.tolist() == [pd.Timestamp("2023-01-31"), pd.Timestamp("2023-02-28"), pd.Timestamp("2023-03-31")]
    assert annual.index.tolist() == [pd.Timestamp("2022-12-31"), pd.Timestamp("2023-12-31")]
    assert monthly.loc["2023-01-31", "Mkt-RF"] == 6.65                 # raw file values are in percent
    with pytest.raises(DataSourceError):
        parse_french_csv("nothing tabular here\n")


def test_factors_are_decimal_returns_at_each_frequency(french):
    monthly = french.factors("ff3", "monthly")
    assert monthly.loc["2023-02-28"].to_dict() == pytest.approx({"Mkt-RF": -0.0258, "SMB": 0.0121, "HML": -0.0078, "RF": 0.0034})
    annual = french.factors("ff3", "annual")
    assert annual.loc["2022-12-31", "HML"] == pytest.approx(0.2581) and len(annual) == 2
    daily = french.factors("ff3", "daily", start="2023-01-04")
    assert daily.index.tolist() == [pd.Timestamp("2023-01-04"), pd.Timestamp("2023-01-05")]
    assert french.risk_free("daily").loc["2023-01-03"] == pytest.approx(0.00017)
    with pytest.raises(ValueError, match="No weekly file"):
        french.factors("ff5", "weekly")


def test_factor_sets_combine_and_missing_codes_become_nan(french):
    carhart = french.factors("ff3+mom", "daily")
    assert list(carhart.columns) == ["Mkt-RF", "SMB", "HML", "MOM", "RF"]   # momentum renamed, RF kept last
    assert len(carhart) == 3                                                 # inner join on the common dates
    assert carhart.loc["2023-01-03", "MOM"] == pytest.approx(0.012)
    assert np.isnan(carhart.loc["2023-01-04", "MOM"])                        # -99.99 is "missing", not a -100% day


def test_industry_portfolios_pick_the_right_table(french):
    value = french.industry_portfolios(12, "monthly", "value")
    equal = french.industry_portfolios(12, "monthly", "equal")
    annual = french.industry_portfolios(12, "annual", "value")
    assert list(value.columns) == ["NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq", "Telcm", "Utils", "Shops", "Hlth", "Money", "Other"]
    assert value.loc["2023-01-31", "Durbl"] == pytest.approx(0.1555)
    assert equal.loc["2023-01-31", "Durbl"] == pytest.approx(0.1892)
    assert annual.loc["2022-12-31", "Enrgy"] == pytest.approx(0.6304)
    raw = parse_french_csv(INDUSTRY_12_CSV)
    assert np.isnan(raw["Number of Firms in Portfolios"].iloc[-1]["Other"])  # -999 handled too
    with pytest.raises(ValueError):
        french.industry_portfolios(13)


# ----------------------------------------------------------------- industries


def test_fama_french_12_assignment_of_well_known_sic_codes():
    codes = pd.Series({"software": 7372, "bank": 6021, "oil": 1311, "pharma": 2834, "utility": 4911,
                       "retail": 5311, "autos": 3711, "telecom": 4813, "chemicals": 2821, "food": 2000,
                       "machinery": 3559, "airline": 4512, "unknown": np.nan})
    industries = sic_to_industry(codes)
    assert industries.drop("unknown").to_dict() == {
        "software": "BusEq", "bank": "Money", "oil": "Enrgy", "pharma": "Hlth", "utility": "Utils",
        "retail": "Shops", "autos": "Durbl", "telecom": "Telcm", "chemicals": "Chems", "food": "NoDur",
        "machinery": "Manuf", "airline": "Other",
    }
    assert pd.isna(industries["unknown"])
    assert FF12_DEFINITIONS["code"].nunique() == 12
    ranges = FF12_DEFINITIONS.dropna().sort_values("sic_start")
    assert (ranges["sic_start"].to_numpy()[1:] > ranges["sic_end"].to_numpy()[:-1]).all()   # no overlapping ranges


def test_fama_french_49_ships_with_the_package():
    """The 49 industries need no download: the risk model of a daily run must not depend on a web site."""
    codes = pd.Series({"chips": 3674, "software": 7372, "computers": 3571, "pharma": 2834, "devices": 3841, "bank": 6021,
                       "insurer": 6311, "property trust": 6798, "oil": 1311, "refiner": 2911, "utility": 4911, "autos": 3711,
                       "restaurant": 5812, "retail": 5311, "airline": 4512, "unlisted": 9999, "unknown": np.nan})
    industries = sic_to_industry(codes, scheme="ff49")
    assert industries.drop("unknown").to_dict() == {
        "chips": "Chips", "software": "Softw", "computers": "Hardw", "pharma": "Drugs", "devices": "MedEq", "bank": "Banks",
        "insurer": "Insur", "property trust": "Fin", "oil": "Oil", "refiner": "Oil", "utility": "Util", "autos": "Autos",
        "restaurant": "Meals", "retail": "Rtail", "airline": "Trans", "unlisted": "Other",
    }
    assert pd.isna(industries["unknown"])
    assert FF49_DEFINITIONS["code"].nunique() == 49 and list(FF49_DEFINITIONS["industry_id"].unique()) == list(range(1, 50))
    ranges = FF49_DEFINITIONS.sort_values("sic_start")
    assert ranges[["sic_start", "sic_end"]].notna().all().all()                            # "Other" has ranges of its own here
    assert (ranges["sic_start"].to_numpy()[1:] > ranges["sic_end"].to_numpy()[:-1]).all()   # no overlapping ranges
    assert (ranges["sic_end"] >= ranges["sic_start"]).all()
    # chip makers, software and computers are one industry of the twelve, banks and insurers another
    assert set(sic_to_industry([3674, 7372, 3571])) == {"BusEq"} and set(sic_to_industry([6021, 6311, 6798])) == {"Money"}


def test_sic_divisions_and_explicit_unclassified_label():
    assert sic_to_industry([7372, 6021, 1311, 5311, 1731], scheme="division").tolist() == ["Serv", "Fin", "Mining", "Retail", "Constr"]
    assert pd.isna(sic_to_industry([9000], scheme="division").iloc[0])       # a gap in the manual, no catch-all
    assert sic_to_industry([9000], scheme="division", unclassified="n/a").iloc[0] == "n/a"
    assert sic_to_industry("7372").iloc[0] == "BusEq"                        # digit strings are fine
    assert len(SIC_DIVISIONS) == 10
    with pytest.raises(ValueError, match="Unknown scheme"):
        sic_to_industry([1], scheme="gics")


def test_downloaded_definitions_plug_into_the_classifier(french):
    definitions = parse_sic_definitions(SICCODES_SMALL_TXT)
    assert definitions["code"].drop_duplicates().tolist() == ["Cnsmr", "HiTec", "Other"]
    assert definitions.loc[definitions["code"] == "Other", "sic_start"].isna().all()
    pd.testing.assert_frame_equal(french.industry_definitions(5), definitions)
    assert sic_to_industry([2011, 7372, 6021], definitions=definitions).tolist() == ["Cnsmr", "HiTec", "Other"]
    with pytest.raises(ValueError):
        parse_sic_definitions("no definitions")


# ----------------------------------------------------------------------- FRED


@pytest.mark.parametrize("payload", [FRED_CSV_NEW, FRED_CSV_OLD])
def test_fred_csv_is_parsed_under_both_header_spellings(payload):
    series = _parse_fred_csv(payload, "DGS3MO")
    assert series.name == "DGS3MO" and series.index.name == "date"
    assert series.loc["2024-01-03"] == 5.48 and np.isnan(series.loc["2024-01-04"])   # "." and blank mean missing
    with pytest.raises(DataSourceError):
        _parse_fred_csv("<!DOCTYPE html><html>error</html>", "NOPE")


def test_fred_client_builds_the_query_and_aligns_the_risk_free_rate():
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO&cosd=2024-01-01&coed=2024-01-31"
    client = FredClient(http=make_http({url: FRED_CSV_NEW.encode()}), api_key="")
    series = client.series("DGS3MO", "2024-01-01", "2024-01-31")
    assert len(series) == 4
    calendar = pd.bdate_range("2023-12-29", "2024-01-08")
    rf = client.risk_free_rate("2024-01-01", "2024-01-31", calendar=calendar)
    assert np.isnan(rf.loc["2023-12-29"])                                    # before the first observation: no backfill
    assert rf.loc["2024-01-02"] == pytest.approx((1.0546) ** (1 / 252) - 1)
    assert rf.loc["2024-01-04"] == rf.loc["2024-01-03"]                      # a missing day inherits the last published yield
    assert rf.loc["2024-01-08"] == pytest.approx((1.0547) ** (1 / 252) - 1)
    lagged = client.series("DGS3MO", "2024-01-01", "2024-01-31", publication_lag=30)
    assert lagged.index[0] == pd.Timestamp("2024-02-01")
    with pytest.raises(ValueError, match="look into the future"):
        client.series("DGS3MO", publication_lag=-1)


def test_yield_conversion():
    out = yield_to_period_return(pd.Series([0.0, 5.0, 12.0]), periods_per_year=12)
    assert out.tolist() == pytest.approx([0.0, 1.05 ** (1 / 12) - 1, 1.12 ** (1 / 12) - 1])
    with pytest.raises(ValueError):
        yield_to_period_return(pd.Series([1.0]), periods_per_year=0)
