"""Tiingo and Massive price sources, and the loader that uses them for the stocks Yahoo no longer has."""
from __future__ import annotations

import io
import json
import sys
import time
import urllib.error
import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import (
    DataQuotaError,
    DataSourceError,
    HttpClient,
    MassiveClient,
    TiingoClient,
    delisting_aware_price_loader,
    fetch_delisting_aware_prices,
    load_us_equity_panel,
)
from factorlab.data.sources._prices import keep_needed_security, need_windows, raw_bars_to_panel, total_return_close
from factorlab.data.sources.massive import MASSIVE_API_URL, massive_symbol, parse_massive_bars
from factorlab.data.sources.sp500 import _clean_symbol
from factorlab.data.sources.tiingo import TIINGO_TICKER_LIST_URL, parse_tiingo_prices, parse_tiingo_ticker_list
from factorlab.data.sources.yahoo import PRICE_COLUMNS
from factorlab.data.universe import PointInTimeUniverse, SurvivorshipBiasWarning
from tests.data.delisted_price_fixtures import (
    NEWONLY_LAST,
    REUSE_RESTART,
    SPLIT_DAY,
    TODAY,
    deadco_raw,
    liveco_raw,
    massive_bars,
    massive_class_b_raw,
    massive_routes,
    raw_history,
    tiingo_list_zip,
    tiingo_price_url,
    tiingo_routes,
)
from tests.data.free_data_fixtures import FakeTransport, FakeYFinance, make_http

START, END = pd.Timestamp("2016-01-04"), TODAY


def _universe() -> PointInTimeUniverse:
    """LIVECO is a member throughout; the other three left the index when (or just before) they stopped trading."""
    intervals = pd.DataFrame(
        {
            "id": ["LIVECO", "DEADCO", "BUST", "REUSE"],
            "start": ["2015-01-02"] * 4,
            "end": [None, "2021-06-21", "2023-03-15", "2019-04-01"],
        }
    )
    return PointInTimeUniverse(intervals, name="toy index")


def _tiingo(routes=None, cache_dir=False, **kwargs) -> TiingoClient:
    return TiingoClient(api_key="tiingo-secret", http=make_http(routes if routes is not None else tiingo_routes(), cache_dir=cache_dir), **kwargs)


def _massive(routes, cache_dir=False, **kwargs) -> MassiveClient:
    return MassiveClient(api_key="massive-secret", http=make_http(routes, cache_dir=cache_dir), **kwargs)


class QuotaTransport(FakeTransport):
    """Serves the routes, but answers HTTP 429 once ``allowance`` price requests have been made."""

    def __init__(self, routes, allowance: int):
        super().__init__(routes)
        self.allowance = allowance
        self.priced = 0

    def __call__(self, url, headers, timeout):
        if "/prices?" in url:
            if self.priced >= self.allowance:
                self.calls.append(url)
                raise urllib.error.HTTPError(url, 429, "Too Many Requests", hdrs=None, fp=None)
            self.priced += 1
        return super().__call__(url, headers, timeout)


# ------------------------------------------------- symbols on the Wikipedia page


def test_sp500_symbols_lose_the_stray_characters_wikipedia_leaves_on_them():
    # The change log has cells such as "ITT |" and "JCP |". Kept as written they are tickers no source knows.
    assert _clean_symbol("ITT |") == "ITT" and _clean_symbol(" jcp |") == "JCP"
    assert _clean_symbol("BRK.B") == "BRK-B" and _clean_symbol("GOOG[5]") == "GOOG"
    assert _clean_symbol("—") is None and _clean_symbol("| x") is None and _clean_symbol(float("nan")) is None


# ------------------------------------------------------------------ HTTP layer


def test_http_errors_carry_the_status_and_the_rate_limit_spaces_requests():
    def refuse(code):
        def transport(url, headers, timeout):
            raise urllib.error.HTTPError(url, code, "nope", hdrs=None, fp=None)
        return transport

    for code in (401, 403, 404, 429):
        client = HttpClient(cache_dir=False, backoff=0.0, max_retries=2, transport=refuse(code))
        with pytest.raises(DataSourceError) as caught:
            client.get("https://example.com/x")
        assert caught.value.status == code
    assert client.n_requests == 2                                       # 429 is retried, then reported

    client = make_http({"https://example.com/a": b"ok"})
    client.rate_limit = (2, 0.3)
    began = time.monotonic()
    for _ in range(2):
        client.get("https://example.com/a")
    assert time.monotonic() - began < 0.2                               # the first two go straight out
    client.get("https://example.com/a")
    assert time.monotonic() - began >= 0.29                             # the third waits for the window
    with pytest.raises(ValueError, match="rate_limit"):
        HttpClient(cache_dir=False, rate_limit=(0, 60.0))


# ------------------------------------------------------- raw bars to the panel


def test_raw_bars_are_put_on_the_yahoo_conventions():
    raw = liveco_raw()
    panel = raw_bars_to_panel({"LIVECO": raw})
    assert list(panel.columns) == PRICE_COLUMNS and panel.index.names == ["date", "ticker"]
    live = panel.xs("LIVECO", level=1)
    before, on_split = live.index[live.index < SPLIT_DAY][-1], SPLIT_DAY
    # The traded price drops by three quarters at the split; the restated close does not.
    assert raw.loc[on_split, "close"] / raw.loc[before, "close"] == pytest.approx(0.25, abs=0.02)
    assert live.loc[on_split, "close"] / live.loc[before, "close"] == pytest.approx(1.0, abs=0.05)
    np.testing.assert_allclose(live["close"] * live["split_factor"], raw["close"])       # price that traded
    assert live.loc[before, "split_factor"] == 4.0 and live.loc[on_split, "split_factor"] == 1.0
    assert live.loc[on_split, "splits"] == 4.0 and (live["splits"] > 0).sum() == 1
    np.testing.assert_allclose(live["close"] * live["volume"], raw["close"] * raw["volume"])  # dollar volume is unchanged
    # Total return over the ex-dividend day includes the 0.50 dividend.
    ex_day = live.index[live["dividends"] > 0][0]
    previous = live.index[live.index.get_loc(ex_day) - 1]
    with_dividend = (live.loc[ex_day, "close"] + 0.5) / live.loc[previous, "close"] - 1.0
    assert live.loc[ex_day, "adj_close"] / live.loc[previous, "adj_close"] - 1.0 == pytest.approx(with_dividend, rel=1e-9)
    assert live["adj_close"].iloc[-1] == pytest.approx(live["close"].iloc[-1])
    # A dividend paid before the split is restated like the price: 2.00 a share becomes 0.50.
    early = raw.copy()
    early["dividend"] = 0.0
    early.loc[before, "dividend"] = 2.0
    assert raw_bars_to_panel({"X": early}).xs("X", level=1).loc[before, "dividends"] == pytest.approx(0.5)
    # A supplied adj_close is used as is; an empty frame adds nothing.
    given = raw.assign(adj_close=raw["close"] * 0.5)
    assert raw_bars_to_panel({"X": given, "EMPTY": raw.iloc[0:0]}).xs("X", level=1)["adj_close"].iloc[0] == raw["close"].iloc[0] * 0.5
    assert raw_bars_to_panel({}).empty
    # 10 -> 9 with a dividend of 1 is a flat total return; a missing price leaves the adjustment alone.
    flat = total_return_close(pd.Series([10.0, 9.0, 9.0]), pd.Series([0.0, 1.0, 0.0]))
    assert flat.tolist() == pytest.approx([9.0, 9.0, 9.0])
    holed = total_return_close(pd.Series([10.0, np.nan, 9.0]), pd.Series([0.0, 1.0, 0.0]))
    assert holed.iloc[0] == 10.0 and np.isnan(holed.iloc[1])


def test_windows_follow_membership_and_a_later_holder_of_the_ticker_is_dropped():
    universe = _universe()
    windows = need_windows(["LIVECO", "DEADCO", "REUSE", "STRANGER"], START, END, universe)
    assert windows["LIVECO"] == (START, END)
    assert windows["DEADCO"] == (START, pd.Timestamp("2021-06-20"))     # the interval is half-open
    assert windows["REUSE"] == (START, pd.Timestamp("2019-03-31"))
    assert windows["STRANGER"] == (START, END)                          # not in the universe: cannot be narrowed
    assert need_windows(["DEADCO"], START, END, None)["DEADCO"] == (START, END)

    old = raw_history("2016-01-04", "2019-03-29", 20.0, 11)
    new = raw_history("2023-02-01", "2023-12-29", 5.0, 12)
    panel = raw_bars_to_panel({"REUSE": pd.concat([old, new]), "LIVECO": liveco_raw(), "LATE": new})
    kept, dropped = keep_needed_security(panel, {**windows, "LATE": (START, pd.Timestamp("2019-03-31"))})
    assert kept.xs("REUSE", level=1).index.max() == pd.Timestamp("2019-03-29")            # the newcomer's rows go
    assert len(kept.xs("LIVECO", level=1)) == len(panel.xs("LIVECO", level=1))
    assert dropped == ["LATE"] and "LATE" not in kept.index.get_level_values(1)           # only ever the newcomer
    # A stock that leaves the index but keeps trading without a break is one security: it is kept whole.
    still, _ = keep_needed_security(panel, {"LIVECO": (START, pd.Timestamp("2018-01-01"))})
    assert len(still.xs("LIVECO", level=1)) == len(panel.xs("LIVECO", level=1))


# ----------------------------------------------------------------------- Tiingo


def test_tiingo_ticker_list_and_what_it_can_serve():
    table = parse_tiingo_ticker_list(tiingo_list_zip())
    assert list(table.columns) == ["ticker", "exchange", "asset_type", "currency", "start", "end"]
    assert len(table[table["ticker"] == "REUSE"]) == 2 and table["start"].dtype.kind == "M"
    with pytest.raises(DataSourceError, match="layout"):
        parse_tiingo_ticker_list(b"symbol,name\nA,B\n")

    client = _tiingo()
    plan = client.availability(["LIVECO", "DEADCO", "BUST", "REUSE", "NOPE", "FAKE", "FUND"], START, END, universe=_universe())
    assert plan.loc["LIVECO", "status"] == "listed" and plan.loc["DEADCO", "request_as"] == "DEADCO"
    assert plan.loc["DEADCO", "listing_end"] == pd.Timestamp("2021-06-18")
    # BUST is unknown, BUSTQ trades off-exchange and covers the window: the bankruptcy ticker is used.
    assert plan.loc["BUST", "status"] == "alias" and plan.loc["BUST", "request_as"] == "BUSTQ"
    # The old REUSE was a member until 2019; the ticker now belongs to a 2023 listing Tiingo would serve instead.
    assert plan.loc["REUSE", "status"] == "recycled" and plan.loc["REUSE", "request_as"] == ""
    assert plan.loc["NOPE", "status"] == "unknown"
    # A "Q" ticker on a main exchange, or one that is a fund, is not taken for a bankruptcy rename.
    assert plan.loc["FAKE", "status"] == "unknown" and plan.loc["FUND", "status"] == "unknown"
    assert client.availability(["BUST"], START, END, bankruptcy_suffix=False).loc["BUST", "status"] == "unknown"
    renamed = client.availability(["OLDNAME"], START, END, aliases={"OLDNAME": "deadco"})
    assert renamed.loc["OLDNAME", "status"] == "alias" and renamed.loc["OLDNAME", "request_as"] == "DEADCO"
    # Without a universe the window is the whole range, where the newcomer does trade.
    assert client.availability(["REUSE"], START, END).loc["REUSE", "status"] == "listed"
    assert client.http.n_requests == 1                                  # the public list, once; no price request


def test_tiingo_prices_include_the_delisted_and_leave_out_the_wrong_company():
    client = _tiingo()
    with pytest.warns(SurvivorshipBiasWarning, match="REUSE"):         # the audit names the one it cannot serve
        panel = client.fetch_prices(["LIVECO", "DEADCO", "BUST", "REUSE"], START, END, universe=_universe())

    assert list(panel.columns) == PRICE_COLUMNS
    assert sorted(set(panel.index.get_level_values(1))) == ["BUST", "DEADCO", "LIVECO"]
    assert panel.index.get_level_values(0).min() == START
    dead = panel.xs("DEADCO", level=1)
    assert dead.index.max() == pd.Timestamp("2021-06-18")              # the last day it traded
    np.testing.assert_allclose(dead["close"], deadco_raw().loc[START:, "close"], rtol=1e-6)
    bust = panel.xs("BUST", level=1)["close"]                           # served under BUSTQ, labelled BUST
    assert bust.loc["2023-03-10"] / bust.loc["2023-03-09"] < 0.02       # the collapse is in the prices
    live = panel.xs("LIVECO", level=1)
    assert live.loc[SPLIT_DAY - pd.Timedelta(days=3), "split_factor"] == 4.0
    np.testing.assert_allclose(live["close"] * live["split_factor"], liveco_raw().loc[START:, "close"], rtol=1e-6)

    assert list(panel.attrs["missing_tickers"]) == ["REUSE"] and list(panel.attrs["recycled_tickers"]) == ["REUSE"]
    assert dict(panel.attrs["ticker_aliases"]) == {"BUST": "BUSTQ"} and list(panel.attrs["not_fetched"]) == []
    assert panel.attrs["split_events"] == [(SPLIT_DAY.strftime("%Y-%m-%d"), "LIVECO", 4.0)]
    report = panel.attrs["survivorship"]
    assert report.n_departed == 3 and report.departed_missing_ids == ["REUSE"] and not report.survivor_only

    transport = client.http._transport
    priced = [url for url in transport.calls if "/prices?" in url]
    assert len(priced) == 3 and not any("REUSE" in url for url in priced)   # no request spent on the reused ticker
    assert all("tiingo-secret" not in url for url in transport.calls)       # the key travels in a header only
    assert transport.headers[-1]["Authorization"] == "Token tiingo-secret"
    assert "Authorization" not in transport.headers[0]                      # the public list needs no key


def test_tiingo_drops_a_ticker_whose_only_prices_belong_to_a_later_company():
    # The list is silent about the newcomer here, so the request is made and the answer is checked instead.
    routes = tiingo_routes()
    listing = "ticker,exchange,assetType,priceCurrency,startDate,endDate\nREUSE,NYSE,Stock,USD,2015-01-02,2026-01-01\n"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("supported_tickers.csv", listing)
    routes[TIINGO_TICKER_LIST_URL] = buffer.getvalue()
    with pytest.warns(UserWarning, match="no prices"):
        panel = _tiingo(routes).fetch_prices(["REUSE"], START, END, universe=_universe())
    assert panel.empty and list(panel.attrs["recycled_tickers"]) == ["REUSE"]
    assert list(panel.attrs["missing_tickers"]) == ["REUSE"]


def test_tiingo_cache_makes_a_ticker_cost_one_request(tmp_path):
    first = _tiingo(cache_dir=tmp_path)
    first.fetch_prices(["LIVECO", "DEADCO", "BUST"], START, END, on_bias="ignore")
    assert first.http.n_requests == 4 and first.is_cached("DEADCO") and not first.is_cached("NOPE")

    # A fresh client on the same cache with a dead network: everything is served from disk.
    offline = TiingoClient(api_key="k", http=make_http({}, cache_dir=tmp_path))
    again = offline.fetch_prices(["LIVECO", "DEADCO", "BUST"], "2019-01-01", "2020-12-31", on_bias="ignore")
    assert offline.http.n_requests == 0 and again.index.get_level_values(0).min() == pd.Timestamp("2019-01-01")

    # Once stale, a ticker that still trades is asked for again; one that has stopped trading never is.
    stale = TiingoClient(api_key="k", http=make_http(tiingo_routes(), cache_dir=tmp_path), max_age_days=0.0,
                         ticker_list_max_age_days=1e6)
    stale.fetch_prices(["LIVECO", "DEADCO", "BUST"], START, END, on_bias="ignore")
    assert [url for url in stale.http._transport.calls] == [tiingo_price_url("LIVECO")]


def test_tiingo_allowance_running_out_is_resumable(tmp_path):
    names = ["LIVECO", "DEADCO", "BUST"]
    limited = TiingoClient(api_key="k", http=HttpClient(cache_dir=tmp_path, backoff=0.0, max_retries=2,
                                                        transport=QuotaTransport(tiingo_routes(), allowance=1)))
    with pytest.raises(DataQuotaError, match="1 ticker.*2 are left"):
        limited.fetch_prices(names, START, END, on_bias="ignore")

    limited.http._transport.priced = 0
    with pytest.warns(UserWarning, match="not fetched"):
        partial = limited.fetch_prices(names, START, END, on_bias="ignore", on_quota="warn")
    # LIVECO came from the cache, DEADCO used the one request allowed, BUST is left for the next run.
    assert sorted(set(partial.index.get_level_values(1))) == ["DEADCO", "LIVECO"]
    assert list(partial.attrs["not_fetched"]) == ["BUST"] and "BUST" in partial.attrs["missing_tickers"]

    capped = _tiingo(cache_dir=tmp_path / "fresh")
    with pytest.warns(UserWarning, match="not fetched"):
        capped_panel = capped.fetch_prices(names, START, END, on_bias="ignore", max_requests=1)
    assert list(capped_panel.attrs["not_fetched"]) == ["DEADCO", "BUST"]    # the public list does not count
    with pytest.warns(UserWarning, match="not fetched"):
        capped_panel = capped.fetch_prices(names, START, END, on_bias="ignore", max_requests=1)
    assert list(capped_panel.attrs["not_fetched"]) == ["BUST"]              # nor do tickers already in the cache
    with pytest.raises(ValueError, match="on_quota"):
        capped.fetch_prices(names, START, END, on_quota="wait")


def test_tiingo_errors_are_explained_and_never_cached(tmp_path):
    with pytest.raises(DataSourceError, match="TIINGO_API_KEY"):
        TiingoClient(api_key="", http=make_http(tiingo_routes())).fetch_prices(["LIVECO"], START, END)

    # Over its allowance Tiingo answers HTTP 200 with a message where the prices should be (seen on 12 Dec 2026).
    over = "Error: You have run over your hourly request allocation. Please upgrade at https://api.tiingo.com/pricing"
    for body in (over.encode(), ('{"detail":"%s"}' % over).encode()):
        routes = tiingo_routes()
        routes[tiingo_price_url("LIVECO")] = body
        client = _tiingo(routes, cache_dir=tmp_path)
        with pytest.raises(DataQuotaError, match="allocation"):
            client.daily("LIVECO")
        assert not client.is_cached("LIVECO")                           # the message must not be served as prices later

    def unauthorised(url, headers, timeout):
        raise urllib.error.HTTPError(url, 401, "Unauthorized", hdrs=None, fp=None)

    with pytest.raises(DataSourceError, match="rejected the API key"):
        TiingoClient(api_key="bad", http=HttpClient(cache_dir=False, transport=unauthorised)).daily("LIVECO")
    assert _tiingo().daily("NOPE").empty                                # unknown ticker: HTTP 404, no prices
    assert parse_tiingo_prices("[]").empty and parse_tiingo_prices("").empty
    json_rows = '[{"date":"2022-10-27T00:00:00.000Z","close":53.7,"high":54.0,"low":53.7,"open":53.91,"volume":140831508,' \
                '"adjClose":53.7,"adjHigh":54.0,"adjLow":53.7,"adjOpen":53.91,"adjVolume":140831508,"divCash":0.0,"splitFactor":1.0}]'
    parsed = parse_tiingo_prices(json_rows)
    assert parsed.index[0] == pd.Timestamp("2022-10-27") and parsed["close"].iloc[0] == 53.7 and parsed["split_ratio"].iloc[0] == 1.0


# ---------------------------------------------------------------------- Massive


def test_massive_bar_dates_under_both_timestamp_conventions():
    raw = raw_history("2026-11-30", "2026-12-11", 100.0, 9)
    switch = pd.Timestamp("2026-12-07")                                 # midnight New York before, 9 pm the evening before after
    bars = parse_massive_bars(massive_bars(raw, evening_stamp_from=switch))
    assert list(bars.index) == list(raw.index)
    np.testing.assert_allclose(bars["close"], raw["close"])
    summer = parse_massive_bars([{"t": 1751256000000, "o": 1.0, "h": 1.0, "l": 1.0, "c": 1.0, "v": 1.0}])
    assert summer.index[0] == pd.Timestamp("2025-06-30")                # 04:00 UTC: midnight in New York in summer
    assert parse_massive_bars(None).empty and parse_massive_bars([]).empty
    with pytest.raises(DataSourceError, match="layout"):
        parse_massive_bars([{"close": 1.0}])
    assert massive_symbol("brk-b") == "BRK.B"


def test_massive_prices_restate_splits_and_dividends_and_respect_the_plan():
    universe = PointInTimeUniverse(
        pd.DataFrame({"id": ["NEWONLY", "CLS-B", "SWAP", "ANCIENT"], "start": ["2015-01-02"] * 4,
                      "end": [NEWONLY_LAST + pd.Timedelta(days=3), None, NEWONLY_LAST + pd.Timedelta(days=3), "2019-01-01"]}),
        name="toy index",
    )
    routes = massive_routes(START, END, ["NEWONLY", "CLS.B", "SWAP"])
    client = _massive(routes)
    panel = client.fetch_prices(["NEWONLY", "CLS-B", "SWAP", "ANCIENT"], START, END, universe=universe, on_bias="ignore")

    assert list(panel.columns) == PRICE_COLUMNS
    assert sorted(set(panel.index.get_level_values(1))) == ["CLS-B", "NEWONLY", "SWAP"]     # named as in the universe
    assert panel.xs("NEWONLY", level=1).index.max() == NEWONLY_LAST
    # SWAP: the old company's bars are kept, the unrelated company that took the ticker later is cut off.
    assert panel.xs("SWAP", level=1).index.max() == NEWONLY_LAST < REUSE_RESTART
    # ANCIENT left in 2019, before the two years the free plan serves: it is not even requested.
    assert list(panel.attrs["outside_history"]) == ["ANCIENT"] and list(panel.attrs["missing_tickers"]) == ["ANCIENT"]
    calls = client.http._transport.calls
    assert len(calls) == 5 and not any("ANCIENT" in url for url in calls)
    assert all("massive-secret" not in url for url in calls)
    assert client.http._transport.headers[0]["Authorization"] == "Bearer massive-secret"

    raw = massive_class_b_raw()
    split_day, ex_day = raw.index[100], raw.index[150]
    cls = panel.xs("CLS-B", level=1)
    assert cls.loc[split_day, "splits"] == 2.0 and cls.loc[raw.index[99], "split_factor"] == 2.0
    np.testing.assert_allclose(cls["close"] * cls["split_factor"], raw["close"])
    assert cls.loc[ex_day, "dividends"] == pytest.approx(1.25)          # two US dollar payments; the Canadian one is ignored
    previous = raw.index[149]
    with_dividend = (cls.loc[ex_day, "close"] + 1.25) / cls.loc[previous, "close"] - 1.0
    assert cls.loc[ex_day, "adj_close"] / cls.loc[previous, "adj_close"] - 1.0 == pytest.approx(with_dividend, rel=1e-9)
    assert panel.attrs["split_events"] == [(split_day.strftime("%Y-%m-%d"), "CLS-B", 2.0)]

    # A plan with full history asks for everything; a window before the free plan's history asks for nothing.
    assert MassiveClient(api_key="k", history_years=None, http=make_http({})).first_date is None
    assert _massive({}).daily_bars("NEWONLY", "2015-01-01", "2016-01-01").empty
    with pytest.warns(UserWarning, match="history starts"):
        assert _massive({}).fetch_prices(["ANCIENT"], START, "2019-01-01").empty


def test_massive_reference_pages_whole_market_and_errors():
    first_page = f"{MASSIVE_API_URL}/v3/reference/tickers?active=false&market=stocks&type=CS&limit=1000&sort=ticker&order=asc"
    second_page = f"{MASSIVE_API_URL}/v3/reference/tickers?cursor=abc"
    day = TODAY - pd.Timedelta(days=30)
    grouped = f"{MASSIVE_API_URL}/v2/aggs/grouped/locale/us/market/stocks/{day:%Y-%m-%d}?adjusted=false&include_otc=false"
    routes = {
        first_page: json.dumps({"status": "OK", "count": 1, "next_url": second_page, "results": [
            {"ticker": "AABA", "name": "Altaba Inc.", "market": "stocks", "type": "CS", "active": False,
             "cik": "0001011006", "delisted_utc": "2019-10-07T04:00:00Z"}]}).encode(),
        second_page: json.dumps({"status": "OK", "count": 1, "results": [
            {"ticker": "BF.B", "name": "Old B shares", "market": "stocks", "type": "CS", "active": False,
             "delisted_utc": "2025-07-03T00:00:00Z"}]}).encode(),
        grouped: json.dumps({"status": "OK", "resultsCount": 2, "adjusted": False, "results": [
            {"T": "AAPL", "v": 10.0, "vw": 2.0, "o": 1.0, "c": 2.0, "h": 3.0, "l": 0.5, "t": 1751313600000, "n": 7},
            {"T": "BRK.B", "v": 20.0, "vw": 5.0, "o": 4.0, "c": 5.0, "h": 6.0, "l": 3.5, "t": 1751313600000, "n": 9}]}).encode(),
    }
    client = _massive(routes)
    dead = client.tickers(active=False, asset_type="CS")
    assert dead["ticker"].tolist() == ["AABA", "BF.B"]
    assert dead["delisted"].tolist() == [pd.Timestamp("2019-10-07"), pd.Timestamp("2025-07-03")]
    market = client.grouped_daily(day)
    assert market.index.tolist() == ["AAPL", "BRK-B"] and market.loc["BRK-B", "close"] == 5.0
    assert list(market.columns) == ["open", "high", "low", "close", "volume", "vwap", "trades"]

    with pytest.raises(DataSourceError, match="MASSIVE_API_KEY"):
        MassiveClient(api_key="", http=make_http(routes)).grouped_daily(day)

    def refuse(code):
        def transport(url, headers, timeout):
            raise urllib.error.HTTPError(url, code, "nope", hdrs=None, fp=None)
        return transport

    recent = TODAY - pd.Timedelta(days=30)
    over = MassiveClient(api_key="k", http=HttpClient(cache_dir=False, backoff=0.0, max_retries=2, transport=refuse(429)))
    with pytest.raises(DataQuotaError, match="5 requests a minute"):
        over.daily_bars("AAPL", recent, TODAY)
    # HTTP 403 is how Massive says "not in your plan": for bars that means no history, not a failure.
    plan = MassiveClient(api_key="k", history_years=None, http=HttpClient(cache_dir=False, transport=refuse(403)))
    assert plan.daily_bars("AAPL", "2010-01-01", "2010-12-31").empty
    with pytest.raises(DataSourceError, match="plan does not include"):
        plan.grouped_daily("2010-06-30")
    bad = MassiveClient(api_key="k", http=HttpClient(cache_dir=False, transport=refuse(401)))
    with pytest.raises(DataSourceError, match="rejected the API key"):
        bad.daily_bars("AAPL", recent, TODAY)
    hijack = _massive({first_page: json.dumps({"results": [], "next_url": "https://evil.example/steal"}).encode()})
    with pytest.raises(DataSourceError, match="another host"):
        hijack.tickers(active=False, asset_type="CS")


# -------------------------------------------------- Yahoo first, then the others


def _yahoo_frame() -> pd.DataFrame:
    """What Yahoo has today: LIVECO, and under the REUSE ticker only the company that took it over in 2023."""
    dates = pd.bdate_range("2015-01-02", TODAY, name="Date")
    histories = {"LIVECO": liveco_raw(), "REUSE": raw_history("2023-02-01", f"{TODAY:%Y-%m-%d}", 12.0, 4)}
    columns = {}
    for ticker, raw in histories.items():
        log_ratio = np.log(raw["split_ratio"].to_numpy())
        after = pd.Series(np.exp(log_ratio.sum() - np.cumsum(log_ratio)), index=raw.index)
        close = (raw["close"] / after).reindex(dates)
        columns[("Adj Close", ticker)] = close
        columns[("Close", ticker)] = close
        columns[("High", ticker)] = close * 1.01
        columns[("Low", ticker)] = close * 0.99
        columns[("Open", ticker)] = close
        columns[("Volume", ticker)] = (raw["volume"] * after).reindex(dates)
        columns[("Dividends", ticker)] = raw["dividend"].reindex(dates).fillna(0.0)
        columns[("Stock Splits", ticker)] = raw["split_ratio"].where(raw["split_ratio"] != 1.0, 0.0).reindex(dates).fillna(0.0)
    frame = pd.DataFrame(columns, index=dates)
    frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=["Price", "Ticker"])
    return frame


@pytest.fixture
def fake_yf(monkeypatch) -> FakeYFinance:
    fake = FakeYFinance(_yahoo_frame())
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    return fake


def test_fallback_fills_what_yahoo_lacks_and_says_where_each_ticker_came_from(fake_yf):
    universe = _universe()
    ids = universe.ever_members(START, END) + ["0000222222"]            # a bare CIK is not a ticker: never requested
    tiingo = _tiingo()
    with pytest.warns(SurvivorshipBiasWarning, match="1 of 3 departed"):
        panel = fetch_delisting_aware_prices(ids, START, END, universe=universe, tiingo=tiingo, massive=False)

    assert dict(panel.attrs["price_sources"]) == {"LIVECO": "yahoo", "DEADCO": "tiingo", "BUST": "tiingo"}
    assert dict(panel.attrs["source_counts"]) == {"yahoo": 1, "tiingo": 2, "missing": 1}
    # Yahoo does return prices for REUSE, but they start in 2023 and belong to another company: they are dropped.
    assert "REUSE" not in panel.index.get_level_values(1)
    assert list(panel.attrs["missing_tickers"]) == ["REUSE"] and list(panel.attrs["recycled_tickers"]) == ["REUSE"]
    assert dict(panel.attrs["ticker_aliases"]) == {"BUST": "BUSTQ"}
    assert list(panel.columns) == PRICE_COLUMNS and panel.index.is_monotonic_increasing
    assert panel.attrs["split_events"] == [(SPLIT_DAY.strftime("%Y-%m-%d"), "LIVECO", 4.0)]
    report = panel.attrs["survivorship"]
    assert report.n_departed_with_data == 2 and report.departed_missing_ids == ["REUSE"] and not report.survivor_only
    # Tiingo was consulted only for the three tickers Yahoo could not cover, and two of those cost a request.
    priced = [url for url in tiingo.http._transport.calls if "/prices?" in url]
    assert priced == [tiingo_price_url("BUSTQ"), tiingo_price_url("DEADCO")]

    # Yahoo alone: the same call without keys is the old, survivor-only panel, and says so.
    with pytest.warns(SurvivorshipBiasWarning, match="SURVIVOR-ONLY PRICES"):
        alone = fetch_delisting_aware_prices(ids, START, END, universe=universe, tiingo=False, massive=False)
    assert dict(alone.attrs["source_counts"]) == {"yahoo": 1, "missing": 3}


def test_fallback_uses_massive_for_a_reused_ticker_inside_its_window(fake_yf):
    universe = PointInTimeUniverse(
        pd.DataFrame({"id": ["LIVECO", "DEADCO", "SWAP", "NEWONLY"], "start": ["2015-01-02"] * 4,
                      "end": [None, "2021-06-21", NEWONLY_LAST + pd.Timedelta(days=3), NEWONLY_LAST + pd.Timedelta(days=3)]}),
        name="toy index",
    )
    tiingo = _tiingo()
    massive = _massive(massive_routes(START, END, ["NEWONLY", "SWAP"]))
    with pytest.warns(SurvivorshipBiasWarning, match="INCOMPLETE PRICES"):
        panel = fetch_delisting_aware_prices(universe.ids, START, END, universe=universe, tiingo=tiingo, massive=massive)
    assert dict(panel.attrs["price_sources"]) == {"LIVECO": "yahoo", "DEADCO": "tiingo", "SWAP": "massive", "NEWONLY": "massive"}
    assert list(panel.attrs["missing_tickers"]) == [] and list(panel.attrs["recycled_tickers"]) == []
    # Every departed member now has prices, but Massive's two years leave the earlier membership dates empty,
    # and the audit says so instead of calling the panel complete.
    report = panel.attrs["survivorship"]
    assert report.n_departed_missing == 0 and report.mean_coverage < 0.9
    # Tiingo is tried first for everything Yahoo lacks. Its list shows SWAP was reused and has no NEWONLY: one request.
    priced = [url for url in tiingo.http._transport.calls if "/prices?" in url]
    assert priced == [tiingo_price_url("DEADCO")]
    assert panel.xs("SWAP", level=1).index.max() == NEWONLY_LAST        # the old company from Massive, not the newcomer


def test_fallback_survives_a_source_that_fails_or_runs_out(fake_yf, tmp_path):
    universe = _universe()
    ids = universe.ids
    limited = TiingoClient(api_key="k", http=HttpClient(cache_dir=tmp_path, backoff=0.0, max_retries=2,
                                                        transport=QuotaTransport(tiingo_routes(), allowance=1)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        panel = fetch_delisting_aware_prices(ids, START, END, universe=universe, tiingo=limited, massive=False)
    assert list(panel.attrs["not_fetched"]) == ["DEADCO"] and dict(panel.attrs["price_sources"])["BUST"] == "tiingo"
    assert any("allowance ran out" in str(w.message) for w in caught)
    assert any(issubclass(w.category, SurvivorshipBiasWarning) for w in caught)
    with pytest.raises(DataQuotaError):
        limited.http._transport.priced = 1
        fetch_delisting_aware_prices(ids, START, END, universe=universe, tiingo=limited, massive=False, on_quota="raise")

    def down(url, headers, timeout):
        raise urllib.error.URLError("no route to host")

    broken = TiingoClient(api_key="k", http=HttpClient(cache_dir=False, backoff=0.0, max_retries=1, transport=down))
    with pytest.warns(UserWarning, match="Tiingo could not be used"):
        panel = fetch_delisting_aware_prices(ids, START, END, universe=universe, tiingo=broken, massive=False, on_bias="ignore")
    assert dict(panel.attrs["source_counts"]) == {"yahoo": 1, "missing": 3}
    with pytest.raises(ValueError, match="no ticker symbol"):
        fetch_delisting_aware_prices(["0000222222"], START, END)


def test_environment_keys_switch_the_fallback_on(fake_yf, monkeypatch):
    for name in ("TIINGO_API_KEY", "MASSIVE_API_KEY", "POLYGON_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert TiingoClient(http=make_http({})).api_key is None and MassiveClient(http=make_http({})).api_key is None
    panel = fetch_delisting_aware_prices(["LIVECO", "DEADCO"], START, END, on_bias="ignore")   # no keys: Yahoo only, no error
    assert dict(panel.attrs["price_sources"]) == {"LIVECO": "yahoo"}
    monkeypatch.setenv("POLYGON_API_KEY", "old-brand-key")
    assert MassiveClient(http=make_http({})).api_key == "old-brand-key"
    monkeypatch.setenv("MASSIVE_API_KEY", "new-key")
    monkeypatch.setenv("TIINGO_API_KEY", "t-key")
    assert MassiveClient(http=make_http({})).api_key == "new-key" and TiingoClient(http=make_http({})).api_key == "t-key"


def test_loader_plugs_into_the_equity_panel(fake_yf):
    universe = _universe()
    loader = delisting_aware_price_loader(universe, tiingo=_tiingo(), massive=False)
    with pytest.warns(SurvivorshipBiasWarning, match="PARTIAL"):
        panel = load_us_equity_panel(universe, START, END, price_loader=loader)
    assert {"close", "adj_close", "close_unadj", "in_universe", "dollar_volume"} <= set(panel.columns)
    dead = panel.xs("DEADCO", level=1)
    assert dead.index.max() == pd.Timestamp("2021-06-18") and bool(dead["in_universe"].iloc[-1])
    assert dict(panel.attrs["price_sources"])["DEADCO"] == "tiingo"
    # The audit of the finished panel counts two of the three departed members as covered.
    assert panel.attrs["survivorship"].n_departed_with_data == 2
    bust = panel.xs("BUST", level=1)
    assert not bool(bust["in_universe"].iloc[-1]) and bool(bust.loc["2023-03-10", "in_universe"])
