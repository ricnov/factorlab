"""
Live checks of the free data sources against the real services.

Each test downloads a small, well-known slice and compares it with public
figures (Apple's reported revenue, the Fama-French industry definitions, ...).
A test is skipped, not failed, when its host cannot be reached, so the suite
stays green offline. A failure therefore means the service changed its format
or the parser is wrong.

The SEC tests need ``SEC_USER_AGENT`` to be set (the SEC requires automated
clients to identify themselves, e.g. ``"Your Name you@example.com"``). The
Tiingo and Massive tests need ``TIINGO_API_KEY`` and ``MASSIVE_API_KEY`` (free
accounts) and are skipped without them; together they spend two Tiingo
requests and five Massive requests per run.
Set ``FACTORLAB_SKIP_LIVE_DATA=1`` to skip the whole module.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import (
    FF12_DEFINITIONS,
    sic_to_industry,
    DataQuotaError,
    DataSourceError,
    EdgarClient,
    FredClient,
    HttpClient,
    KenFrenchLibrary,
    MassiveClient,
    TiingoClient,
    fetch_sp500_universe,
    fetch_yfinance_prices,
    filer_universe,
    fundamentals_as_of,
    point_in_time_fundamentals,
)
from factorlab.data.sources.yahoo import PRICE_COLUMNS
from factorlab.data.universe import PointInTimeUniverse, SurvivorshipBiasWarning

pytestmark = pytest.mark.skipif(
    os.environ.get("FACTORLAB_SKIP_LIVE_DATA") == "1", reason="live data tests disabled by FACTORLAB_SKIP_LIVE_DATA"
)

APPLE, TWITTER = "0000320193", "0001418091"
_UNREACHABLE = ("could not reach", "http 403", "http 429", "http 503")


def _live(call):
    """Run a network call; skip when the host is unreachable, fail on anything else."""
    try:
        return call()
    except DataQuotaError as exc:
        pytest.skip(f"the provider's free allowance is used up for now: {exc}")
    except DataSourceError as exc:
        if any(token in str(exc).lower() for token in _UNREACHABLE):
            pytest.skip(f"data host unreachable from this environment: {exc}")
        raise


def _http(tmp_path, **kwargs) -> HttpClient:
    return HttpClient(user_agent=kwargs.pop("user_agent", "python-factorlab"), cache_dir=tmp_path, max_retries=1,
                      timeout=45.0, **kwargs)


@pytest.fixture
def edgar(tmp_path) -> EdgarClient:
    agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if not agent:
        pytest.skip("SEC_USER_AGENT is not set; the SEC requires automated clients to identify themselves")
    return EdgarClient(http=_http(tmp_path, user_agent=agent, min_interval=0.15))


# ---------------------------------------------------------------- Ken French


def test_live_french_factors(tmp_path):
    french = KenFrenchLibrary(http=_http(tmp_path))
    monthly = _live(lambda: french.factors("ff5+mom", "monthly"))
    assert list(monthly.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM", "RF"]
    assert monthly.index[0] == pd.Timestamp("1963-07-31") and monthly.index.is_monotonic_increasing
    assert monthly.abs().max().max() < 0.6 and monthly["RF"].min() >= 0.0
    # October 1987: the market factor fell by more than 20% that month.
    assert monthly.loc["1987-10-31", "Mkt-RF"] < -0.20
    daily = _live(lambda: french.factors("ff3", "daily", start="2020-01-01", end="2020-12-31"))
    assert 250 <= len(daily) <= 254 and daily.loc["2020-03-16", "Mkt-RF"] < -0.10


def test_live_french_industries_match_the_built_in_ff12_table(tmp_path):
    french = KenFrenchLibrary(http=_http(tmp_path))
    live = _live(lambda: french.industry_definitions(12))
    key = ["code", "sic_start", "sic_end"]
    ours = FF12_DEFINITIONS[key].sort_values(key, na_position="last").reset_index(drop=True)
    theirs = live[key].sort_values(key, na_position="last").reset_index(drop=True)
    pd.testing.assert_frame_equal(theirs, ours, check_dtype=False)
    returns = _live(lambda: french.industry_portfolios(12, "monthly", "value"))
    assert list(returns.columns) == FF12_DEFINITIONS["code"].drop_duplicates().tolist()
    # the 49 industries of the package are the published ones, range by range once neighbours are joined
    live49 = _live(lambda: french.industry_definitions(49))
    assert len(live49["code"].unique()) == 49
    codes = pd.Series(range(10000))
    pd.testing.assert_series_equal(sic_to_industry(codes, scheme="ff49"), sic_to_industry(codes, definitions=live49))


# ----------------------------------------------------------------------- FRED


def test_live_fred_treasury_yield(tmp_path):
    fred = FredClient(http=_http(tmp_path))
    yields = _live(lambda: fred.series("DGS3MO", "2020-01-01", "2020-12-31"))
    assert yields.index.min() >= pd.Timestamp("2020-01-01") and yields.index.max() <= pd.Timestamp("2020-12-31")
    assert yields.loc["2020-01-02"] == pytest.approx(1.54, abs=0.02)   # 3-month Treasury on the first trading day of 2020
    assert yields.dropna().between(-0.25, 2.0).all()
    rf = _live(lambda: fred.risk_free_rate("2020-01-01", "2020-12-31", calendar=pd.bdate_range("2020-01-02", "2020-12-31")))
    assert rf.notna().all() and rf.max() < 0.0001


# ------------------------------------------------------------------------ SEC


def test_live_edgar_apple_fundamentals_are_point_in_time(edgar):
    table = _live(edgar.ticker_table)
    assert table.loc[table["ticker"] == "AAPL", "cik"].iloc[0] == APPLE
    facts = _live(lambda: edgar.company_facts(APPLE))
    events = point_in_time_fundamentals(facts, fields=["revenue", "total_assets", "net_income"])
    revenue = events[events["field"] == "revenue"].set_index("filed")
    # Fiscal 2020 (ended 26 Sep 2020): net sales of $274,515 million, 10-K filed 30 Oct 2020.
    assert revenue.loc["2020-10-30", "value"] == 274_515_000_000
    assert revenue.loc["2020-10-30", "period_end"] == pd.Timestamp("2020-09-26")
    # First quarter of fiscal 2021, filed 28 Jan 2021: 274,515 + 111,439 - 91,819.
    assert revenue.loc["2021-01-28", "value"] == 294_135_000_000
    days = pd.bdate_range("2020-10-26", "2020-11-06")
    known = fundamentals_as_of(events, days)
    # On the filing day itself the market still only had the June quarter: 260,174 + 209,817 - 196,134.
    assert known.loc["2020-10-30", "revenue"] == 273_857_000_000
    assert known.loc["2020-11-02", "revenue"] == 274_515_000_000
    assert known.loc["2020-11-02", "total_assets"] == 323_888_000_000
    assert _live(lambda: edgar.sic_codes(["AAPL"])).iloc[0] == 3571


def test_live_edgar_keeps_a_company_that_no_longer_exists(edgar):
    # Twitter was taken private in October 2022: no ticker any more, but its history is still on EDGAR.
    assert pd.isna(_live(lambda: edgar.resolve_ciks(["TWTR"])).iloc[0])
    facts = _live(lambda: edgar.company_facts(TWITTER))
    assert facts["filed"].max() < pd.Timestamp("2023-06-30")
    events = point_in_time_fundamentals(facts, fields=["revenue"])
    fy2021 = events[(events["field"] == "revenue") & (events["period_end"] == "2021-12-31")]
    assert fy2021["value"].iloc[0] == pytest.approx(5.077e9, rel=0.01)
    profile = _live(lambda: edgar.company_profiles([TWITTER]))
    assert profile["sic"].notna().all()

    history = _live(lambda: edgar.filing_history("2022-01-01", "2023-12-31"))
    universe = filer_universe(history, known_through="2023-12-31")
    assert TWITTER in universe.members("2022-06-30")                    # a member while it was reporting ...
    assert TWITTER not in universe.members("2023-12-29")                # ... and gone afterwards
    assert universe.metadata.loc[TWITTER, "status"] != "active"
    assert APPLE in universe.members("2023-12-29")
    described = universe.describe()
    assert described["n_departed"] > 300 and described["n_ids_ever"] > 5000


# ------------------------------------------------------------ Wikipedia, Yahoo


def test_live_sp500_history(tmp_path):
    pytest.importorskip("lxml")
    universe = _live(lambda: fetch_sp500_universe(start="2010-01-01", http=_http(tmp_path)))
    assert not universe.is_survivor_only
    assert 480 <= len(universe.members(pd.Timestamp.today().normalize())) <= 520
    assert 440 <= len(universe.members("2015-06-30")) <= 520            # the change log is not perfect
    assert len(universe.departed()) > 150


def test_live_yfinance_prices_warn_and_carry_split_factors():
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            panel = fetch_yfinance_prices(["AAPL", "MSFT"], "2020-06-01", "2020-12-31")
    except Exception as exc:  # yfinance raises many things when Yahoo is unreachable
        if isinstance(exc, DataSourceError) or any(t in str(exc).lower() for t in ("yahoo", "connection", "timeout", "dns", "proxy", "curl")):
            pytest.skip(f"Yahoo Finance unreachable from this environment: {exc}")
        raise
    assert any(issubclass(w.category, SurvivorshipBiasWarning) for w in caught)   # two of today's tickers: survivors
    apple = panel.xs("AAPL", level=1)
    before, on_split = apple.loc["2020-08-28", "split_factor"], apple.loc["2020-08-31", "split_factor"]
    assert before / on_split == pytest.approx(4.0)                      # the 4-for-1 split of 31 Aug 2020
    traded = apple["close"] * apple["split_factor"]
    assert traded.loc["2020-08-28"] == pytest.approx(499.23, rel=0.01)  # what an Apple share cost that Friday
    assert np.isfinite(panel["adj_close"]).all() and panel.attrs["survivorship"].survivor_only


# -------------------------------------------------------------- Tiingo, Massive


def test_live_tiingo_keeps_delisted_stocks_and_follows_a_bankruptcy(tmp_path):
    if not os.environ.get("TIINGO_API_KEY", "").strip():
        pytest.skip("TIINGO_API_KEY is not set (a free Tiingo account gives one)")
    # Twitter was taken private in October 2022, Silicon Valley Bank failed in March 2023, Monsanto's ticker
    # went to a blank-cheque company after Bayer bought it in June 2018, and LSI's went to Life Storage, a
    # company with a price history of its own, after Avago bought LSI in May 2014.
    ids = ["TWTR", "SIVB", "MON", "LSI"]
    universe = PointInTimeUniverse(
        pd.DataFrame({"id": ids, "start": ["2018-06-07", "2018-03-19", "2002-01-01", "2002-01-01"],
                      "end": ["2022-11-01", "2023-03-15", "2018-06-07", "2014-05-08"]}),
        name="four departures",
        metadata=pd.DataFrame({"name": ["Twitter", "SVB Financial Group", "Monsanto", "LSI Corporation"]}, index=ids),
    )
    tiingo = TiingoClient(cache_dir=tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)                    # the dropped ticker is asserted below
        panel = _live(lambda: tiingo.fetch_prices(ids, "2012-01-03", "2023-06-30", universe=universe, on_bias="ignore"))
    # The public list, three price histories, and two company descriptions (SIVBQ and LSI: the doubtful ones).
    assert list(panel.columns) == PRICE_COLUMNS and tiingo.http.n_requests == 6
    twitter = panel.xs("TWTR", level=1)
    assert twitter.index.max() == pd.Timestamp("2022-10-27")           # its last trade; a later row without volume is cut
    assert twitter.loc["2022-10-27", "close"] == pytest.approx(53.70, abs=0.05)       # Musk paid 54.20 a share
    # The bank's history sits under its bankruptcy ticker, and the prices run on through the collapse.
    assert dict(panel.attrs["ticker_aliases"]) == {"SIVB": "SIVBQ"}
    bank = panel.xs("SIVB", level=1)["close"]
    assert bank.loc["2023-03-08"] == pytest.approx(267.83, abs=0.05) and bank.loc["2023-03-09"] == pytest.approx(106.04, abs=0.05)
    assert bank.loc["2023-04-03":].max() < 2.0                                        # reopened off-exchange at pennies
    # Monsanto cannot be served: by ticker Tiingo answers with the later company, and no request is spent on it.
    # LSI is served, without a pause through LSI's own years, but it is Life Storage: the name gives it away.
    assert list(panel.attrs["recycled_tickers"]) == ["LSI", "MON"] and list(panel.attrs["missing_tickers"]) == ["MON", "LSI"]
    assert list(panel.attrs["name_mismatches"]) == ["LSI"] and "Storage" in panel.attrs["name_mismatches"]["LSI"][1]
    assert (panel["close"] > 0).all() and np.isfinite(panel["adj_close"]).all()


def test_live_massive_recent_bars_and_delisted_tickers(tmp_path):
    if not (os.environ.get("MASSIVE_API_KEY", "").strip() or os.environ.get("POLYGON_API_KEY", "").strip()):
        pytest.skip("MASSIVE_API_KEY is not set (a free Massive account gives one)")
    massive = MassiveClient(cache_dir=tmp_path)
    end = pd.Timestamp.today().normalize() - pd.Timedelta(days=7)
    start = end - pd.Timedelta(days=120)
    panel = _live(lambda: massive.fetch_prices(["AAPL"], start, end, on_bias="ignore"))
    assert list(panel.columns) == PRICE_COLUMNS
    apple = panel.xs("AAPL", level=1)
    assert 70 <= len(apple) <= 90 and apple.index.min() >= start and apple.index.max() <= end
    assert apple.index.dayofweek.max() <= 4                             # bar dates are trading days, not the evening before
    assert (apple["close"] > 0).all() and (apple["adj_close"] <= apple["close"] * (1 + 1e-9)).all()
    assert (apple["dividends"] > 0).sum() >= 1                          # Apple pays every quarter

    # Juniper Networks was bought by HPE and last traded on 1 July 2025.
    dead = _live(lambda: massive.tickers(active=False, ticker="JNPR"))
    assert len(dead) >= 1 and dead["delisted"].notna().all()
    if massive.first_date is not None and massive.first_date > pd.Timestamp("2025-06-02"):
        return                                                          # the free plan's two years have moved past it
    bars = _live(lambda: massive.daily_bars("JNPR", "2025-06-02", "2025-07-31"))
    assert bars.index.max() == pd.Timestamp("2025-07-01") and bars["close"].iloc[-1] == pytest.approx(39.95, abs=0.05)

