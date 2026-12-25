"""The ECB Data Portal client, on answers in the layout the portal returns (no network)."""
from __future__ import annotations

import urllib.error
import urllib.parse
from typing import Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import DataSourceError, EcbClient, yield_to_period_return
from factorlab.data.sources._http import DataNotFoundError, HttpClient
from factorlab.data.sources.ecb import (
    ECB_DATA_URL,
    ESTR_EONIA_SPREAD,
    ESTR_SERIES,
    ESTR_START,
    EURO_MACRO_SERIES,
    _parse_ecb_csv,
)
from factorlab.risk.characteristics import macro_shocks

# The first days of the euro short-term rate and the last days of EONIA before it, as the portal serves them.
ESTR_ROWS = [
    ("2019-10-01", -0.549), ("2019-10-02", -0.551), ("2019-10-03", -0.555), ("2019-10-04", -0.553),
    ("2019-10-07", -0.549), ("2019-10-08", -0.548),
]
EONIA_ROWS = [
    ("2019-09-25", -0.455), ("2019-09-26", -0.457), ("2019-09-27", -0.452), ("2019-09-30", -0.451),
    ("2019-10-01", -0.464), ("2019-10-02", -0.466),          # EONIA went on until 2021: these must not be used
]
HEADERS = {
    "EST/B.EU000A2X2A25.WT": ("KEY,FREQ,BENCHMARK_ITEM,DATA_TYPE_EST,TIME_PERIOD,OBS_VALUE", "EST.B.EU000A2X2A25.WT,B,EU000A2X2A25,WT"),
    "EON/D.EONIA_TO.RATE": ("KEY,FREQ,EONIA_BANK,EONIA_ITEM,TIME_PERIOD,OBS_VALUE", "EON.D.EONIA_TO.RATE,D,EONIA_TO,RATE"),
    "YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y": (
        "KEY,FREQ,REF_AREA,CURRENCY,PROVIDER_FM,INSTRUMENT_FM,PROVIDER_FM_ID,DATA_TYPE_FM,TIME_PERIOD,OBS_VALUE",
        "YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y,B,U2,EUR,4F,G_N_A,SV_C_YM,SR_10Y"),
    "EXR/D.USD.EUR.SP00.A": ("KEY,FREQ,CURRENCY,CURRENCY_DENOM,EXR_TYPE,EXR_SUFFIX,TIME_PERIOD,OBS_VALUE",
                             "EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A"),
}
# The 10-year yield of the euro area's AAA governments and the dollars one euro buys; no reference rate on 1 May.
YIELD_ROWS = [("2024-04-29", 2.61), ("2024-04-30", 2.64), ("2024-05-01", 2.63), ("2024-05-02", 2.58), ("2024-05-03", 2.55)]
EURO_ROWS = [("2024-04-29", 1.0720), ("2024-04-30", 1.0718), ("2024-05-02", 1.0698), ("2024-05-03", 1.0744)]
ROWS = {"EST/B.EU000A2X2A25.WT": ESTR_ROWS, "EON/D.EONIA_TO.RATE": EONIA_ROWS}


class FakePortal:
    """Answers like the portal: the rows of the window asked for, an empty body when there are none, 404 for an unknown key."""

    def __init__(self, rows: Mapping[str, List[Tuple[str, float]]] = ROWS):
        self.rows = dict(rows)
        self.calls: List[Tuple[str, Dict[str, str]]] = []

    def __call__(self, url: str, headers: Mapping[str, str], timeout: float) -> bytes:
        parsed = urllib.parse.urlsplit(url)
        assert url.startswith(ECB_DATA_URL + "/")
        series = urllib.parse.unquote(parsed.path[len(urllib.parse.urlsplit(ECB_DATA_URL).path) + 1:])
        query = dict(urllib.parse.parse_qsl(parsed.query))
        self.calls.append((series, query))
        if series not in self.rows:
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)
        header, prefix = HEADERS[series]
        lo, hi = query.get("startPeriod", "0000"), query.get("endPeriod", "9999")
        lines = [f"{prefix},{day},{value}" for day, value in self.rows[series] if lo <= day <= hi]
        return ("\n".join([header, *lines]) + "\n").encode() if lines else b""


def _client(portal=None) -> Tuple[EcbClient, FakePortal]:
    portal = portal or FakePortal()
    http = HttpClient(user_agent="factorlab-tests", cache_dir=False, backoff=0.0, transport=portal)
    return EcbClient(http=http), portal


def test_a_series_is_read_from_the_portal_layout():
    client, portal = _client()
    rate = client.series(*ESTR_SERIES, start="2019-10-02", end="2019-10-04")
    assert rate.index.tolist() == [pd.Timestamp("2019-10-02"), pd.Timestamp("2019-10-03"), pd.Timestamp("2019-10-04")]
    assert rate.tolist() == [-0.551, -0.555, -0.553] and rate.index.name == "date" and rate.name == "EST.B.EU000A2X2A25.WT"
    series, query = portal.calls[-1]
    assert series == "EST/B.EU000A2X2A25.WT"
    # "dataonly" leaves out the attribute columns: the answer is eight times smaller on a slow service
    assert query == {"format": "csvdata", "detail": "dataonly", "startPeriod": "2019-10-02", "endPeriod": "2019-10-04"}

    lagged = client.series(*ESTR_SERIES, start="2019-10-02", end="2019-10-04", publication_lag=1)
    assert lagged.index.tolist() == [pd.Timestamp("2019-10-03"), pd.Timestamp("2019-10-04"), pd.Timestamp("2019-10-05")]
    assert lagged.tolist() == rate.tolist()
    with pytest.raises(ValueError, match="look into the future"):
        client.series(*ESTR_SERIES, publication_lag=-1)


def test_a_window_without_observations_is_empty_and_an_unknown_key_is_an_error():
    client, _ = _client()
    nothing = client.series(*ESTR_SERIES, start="2012-01-02", end="2012-02-01")
    assert nothing.empty and nothing.dtype == float and isinstance(nothing.index, pd.DatetimeIndex)
    with pytest.raises(DataNotFoundError):
        client.series("EST", "B.NOT-A-SERIES.WT")


def test_an_answer_that_is_not_the_expected_table_is_refused():
    with pytest.raises(DataSourceError, match="did not return CSV"):
        _parse_ecb_csv("<html><body>Service unavailable</body></html>", "EST.X")
    with pytest.raises(DataSourceError, match="did not return CSV"):
        _parse_ecb_csv('{"detail": "No Series was returned", "status": 404}', "EST.X")
    with pytest.raises(DataSourceError, match="no TIME_PERIOD/OBS_VALUE"):
        _parse_ecb_csv("KEY,FREQ,VALUE\nA,B,1.0\n", "EST.X")
    two_series = "KEY,TIME_PERIOD,OBS_VALUE\nYC.A,2024-01-02,2.0\nYC.B,2024-01-02,3.0\n"
    with pytest.raises(DataSourceError, match="matches 2 series"):
        _parse_ecb_csv(two_series, "YC.*")
    # a value the portal leaves blank stays NaN, a row without a date is dropped, rows come back sorted
    odd = "KEY,TIME_PERIOD,OBS_VALUE\nA,2024-01-03,\nA,2024-01-02,1.5\nA,,9.9\n"
    parsed = _parse_ecb_csv(odd, "A")
    assert parsed.index.tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert parsed.iloc[0] == 1.5 and np.isnan(parsed.iloc[1])


def test_before_october_2019_the_rate_is_eonia_minus_the_fixed_spread():
    client, portal = _client()
    rate = client.euro_short_term_rate("2019-09-26", "2019-10-03")
    assert rate.name == "euro_short_term_rate" and rate.index.is_monotonic_increasing and rate.index.is_unique
    assert rate.index.tolist() == [pd.Timestamp(d) for d in ("2019-09-26", "2019-09-27", "2019-09-30", "2019-10-01", "2019-10-02", "2019-10-03")]
    assert ESTR_EONIA_SPREAD == 0.085 and ESTR_START == pd.Timestamp("2019-10-01")
    assert rate.loc["2019-09-30"] == pytest.approx(-0.451 - 0.085)             # EONIA less 8.5 basis points
    assert rate.loc["2019-10-01"] == -0.549                                     # the published rate, not EONIA's -0.464 less the spread
    assert (rate < 0).all()                                                     # negative rates are kept
    asked = {series: query for series, query in portal.calls}
    assert asked["EST/B.EU000A2X2A25.WT"]["startPeriod"] == "2019-10-01"        # never asked for days before it existed
    assert asked["EON/D.EONIA_TO.RATE"]["endPeriod"] == "2019-09-30"

    only_published = client.euro_short_term_rate("2019-09-26", "2019-10-03", backfill_with_eonia=False)
    assert only_published.index.min() == pd.Timestamp("2019-10-01") and len(only_published) == 3


def test_each_source_is_asked_only_for_the_days_it_covers():
    client, portal = _client()
    client.euro_short_term_rate("2019-10-02", "2019-10-08")
    assert [series for series, _ in portal.calls] == ["EST/B.EU000A2X2A25.WT"]
    client, portal = _client()
    old = client.euro_short_term_rate("2019-09-25", "2019-09-27")
    assert [series for series, _ in portal.calls] == ["EON/D.EONIA_TO.RATE"] and len(old) == 3
    client, portal = _client()
    assert client.euro_short_term_rate("2012-01-02", "2012-02-01").empty         # nothing in either source: empty, not an error
    assert client.euro_short_term_rate("2012-01-02", "2012-02-01").index.name == "date"


def test_a_trading_day_sees_the_latest_rate_published_by_then():
    client, _ = _client()
    days = pd.DatetimeIndex(["2019-09-30", "2019-10-01", "2019-10-02", "2019-10-03", "2019-10-04", "2019-10-07", "2019-10-08"])
    annual = client.risk_free_rate(start=days[0], calendar=days, annual=True)
    assert annual.index.equals(days) and annual.name == "rf_annual" and annual.index.name == "date"
    assert annual.loc["2019-09-30"] == pytest.approx((-0.452 - 0.085) / 100)   # Friday 27 September's rate, published on the 30th
    assert annual.loc["2019-10-01"] == pytest.approx((-0.451 - 0.085) / 100)
    assert annual.loc["2019-10-02"] == pytest.approx(-0.549 / 100)              # 1 October's rate is first seen on the 2nd
    assert annual.loc["2019-10-07"] == pytest.approx(-0.553 / 100)              # a Monday takes Friday's rate
    assert annual.loc["2019-10-08"] == pytest.approx(-0.549 / 100)

    per_day = client.risk_free_rate(start=days[0], calendar=days)
    assert per_day.name == "rf"
    expected = yield_to_period_return(annual * 100.0, 252)
    np.testing.assert_allclose(per_day.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-15)
    assert (per_day < 0).all() and per_day.loc["2019-10-07"] == pytest.approx((1 - 0.00553) ** (1 / 252) - 1)

    same_day = client.risk_free_rate(start=days[0], calendar=days, annual=True, publication_lag=0)
    assert same_day.loc["2019-10-02"] == pytest.approx(-0.551 / 100)
    with pytest.raises(ValueError, match="look into the future"):
        client.risk_free_rate(start=days[0], calendar=days, publication_lag=-1)


def test_days_before_the_first_published_rate_stay_unknown():
    portal = FakePortal({"EST/B.EU000A2X2A25.WT": ESTR_ROWS, "EON/D.EONIA_TO.RATE": []})
    client, _ = _client(portal)
    days = pd.DatetimeIndex(["2019-09-27", "2019-09-30", "2019-10-01", "2019-10-02", "2019-10-03"])
    annual = client.risk_free_rate(start=days[0], calendar=days, annual=True)
    assert annual.iloc[:3].isna().all() and annual.iloc[3:].notna().all()        # no rate is invented for the early days

    no_calendar = client.risk_free_rate(start="2019-10-03", end="2019-10-08", annual=True)
    assert no_calendar.index.min() == pd.Timestamp("2019-10-03")                # 2 October's rate, visible on the 3rd
    assert no_calendar.iloc[0] == pytest.approx(-0.551 / 100)


def test_macro_levels_are_the_yield_and_the_euro_of_the_risk_model():
    assert EURO_MACRO_SERIES == {"rate": ("YC", "B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y"), "euro": ("EXR", "D.USD.EUR.SP00.A")}
    portal = FakePortal({"YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y": YIELD_ROWS, "EXR/D.USD.EUR.SP00.A": EURO_ROWS})
    client, _ = _client(portal)
    levels = client.macro_levels("2024-04-29", "2024-05-03")
    assert list(levels.columns) == ["rate", "euro"] and levels.index.name == "date"
    assert [series for series, _ in portal.calls] == ["YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y", "EXR/D.USD.EUR.SP00.A"]
    assert all(query["startPeriod"] == "2024-04-29" and query["endPeriod"] == "2024-05-03" for _, query in portal.calls)
    assert levels.index.tolist() == [pd.Timestamp(day) for day, _ in YIELD_ROWS]
    # as published, dated on the day each value is for: nothing is carried over the day without a reference rate
    assert levels["rate"].tolist() == [2.61, 2.64, 2.63, 2.58, 2.55]
    assert np.isnan(levels.loc["2024-05-01", "euro"]) and levels["euro"].notna().sum() == 4
    only_euro = client.macro_levels(series={"eurusd": EURO_MACRO_SERIES["euro"]})
    assert list(only_euro.columns) == ["eurusd"] and len(only_euro) == 4
    with pytest.raises(ValueError, match="empty"):
        client.macro_levels(series={})
    # the shocks of a panel's bars: the yield changes, the euro returns ("euro" is read as a price)
    shocks = macro_shocks(levels, pd.bdate_range("2024-04-29", "2024-05-03"))
    assert shocks["rate"].iloc[1:].tolist() == pytest.approx([0.03, -0.01, -0.05, -0.03])
    assert shocks["euro"].iloc[1:].tolist() == pytest.approx([np.log(1.0718 / 1.0720), 0.0, np.log(1.0698 / 1.0718), np.log(1.0744 / 1.0698)])


def test_http_ssl_context_merges_certifi_and_fast_fails_unverified_certs(monkeypatch):
    import ssl
    import factorlab.data.sources._http as http_mod

    http_mod._default_ssl_context.cache_clear()
    ctx = http_mod._default_ssl_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname is True
    if hasattr(ssl, "VERIFY_X509_PARTIAL_CHAIN"):
        assert bool(ctx.verify_flags & ssl.VERIFY_X509_PARTIAL_CHAIN)

    # Deterministic SSLCertVerificationError fails on first attempt without sleeping across max_retries
    attempts = []

    def bad_ssl_transport(url, headers, timeout):
        attempts.append(url)
        err = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] unable to get local issuer certificate")
        raise urllib.error.URLError(err)

    client = HttpClient(cache_dir=False, max_retries=4, backoff=5.0, transport=bad_ssl_transport)
    with pytest.raises(DataSourceError, match="TLS certificate verification failed"):
        client.get("https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT")
    assert len(attempts) == 1

