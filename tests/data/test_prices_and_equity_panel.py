"""Yahoo price panel, split-aware market cap, the S&P 500 history and the assembled panel."""
from __future__ import annotations

import gzip
import socketserver
import sys
import threading
import urllib.error
import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import (
    DataNotFoundError,
    DataSourceError,
    EdgarClient,
    HttpClient,
    add_split_factor,
    build_equity_panel,
    fetch_yfinance_prices,
    load_us_equity_panel,
    market_cap,
    fetch_sp500_universe,
    read_sp500_tables,
    sp500_universe,
    yfinance_to_panel,
)
from factorlab.data.sources._http import _urllib_transport
from factorlab.data.sources.sp500 import SP500_CHANGES_WIKIPEDIA_URL, SP500_WIKIPEDIA_URL
from factorlab.data.universe import PointInTimeUniverse, SurvivorshipBiasError, SurvivorshipBiasWarning
from tests.data.free_data_fixtures import (
    SP500_CHANGES_HTML,
    SP500_HTML,
    SP500_LIST_HTML,
    FakeTransport,
    FakeYFinance,
    edgar_routes,
    make_http,
    yfinance_frame,
)

SPLIT_DAY = pd.bdate_range("2020-01-02", periods=160)[100]            # ACME splits 4-for-1 here


@pytest.fixture
def fake_yf(monkeypatch) -> FakeYFinance:
    fake = FakeYFinance(yfinance_frame())
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    return fake


def _universe() -> PointInTimeUniverse:
    """ACME and BETA live on; OLDCO and GHOST drop out in April 2020."""
    intervals = pd.DataFrame(
        {"id": ["ACME", "BETA", "OLDCO", "GHOST"], "start": ["2019-01-01"] * 4, "end": [None, None, "2020-04-22", "2020-04-22"]}
    )
    return PointInTimeUniverse(intervals, name="toy index", known_through="2020-08-12")


# -------------------------------------------------------------------- prices


def test_yfinance_frame_becomes_a_date_ticker_panel():
    panel = yfinance_to_panel(yfinance_frame())
    assert panel.index.names == ["date", "ticker"] and panel.index.is_monotonic_increasing
    assert list(panel.columns) == ["open", "high", "low", "close", "adj_close", "volume", "dividends", "splits"]
    assert set(panel.index.get_level_values(1)) == {"ACME", "BETA", "OLDCO"}   # GHOST has no rows at all
    assert panel.xs("OLDCO", level=1).index.max() < panel.xs("ACME", level=1).index.max()
    assert str(panel.index.get_level_values(0).dtype) == "datetime64[ns]"
    swapped = yfinance_frame().swaplevel(axis=1).sort_index(axis=1)            # group_by="ticker" layout
    pd.testing.assert_frame_equal(yfinance_to_panel(swapped), panel)
    flat = yfinance_frame().xs("BETA", axis=1, level=1)                        # old single-ticker layout
    single = yfinance_to_panel(flat, tickers=["BETA"])
    pd.testing.assert_frame_equal(single, panel[panel.index.get_level_values(1) == "BETA"])
    with pytest.raises(ValueError):
        yfinance_to_panel(flat)
    assert yfinance_to_panel(None).empty


def test_split_factor_recovers_the_traded_price():
    panel = add_split_factor(yfinance_to_panel(yfinance_frame()))
    acme = panel.xs("ACME", level=1)
    assert (acme.loc[acme.index < SPLIT_DAY, "split_factor"] == 4.0).all()
    assert (acme.loc[acme.index >= SPLIT_DAY, "split_factor"] == 1.0).all()
    assert (panel.xs("BETA", level=1)["split_factor"] == 1.0).all()
    traded = acme["close"] * acme["split_factor"]
    before, after = traded[traded.index < SPLIT_DAY].iloc[-1], traded[traded.index >= SPLIT_DAY].iloc[0]
    assert 3.5 < before / after < 4.5                                           # the 4-for-1 drop is back


def test_loader_warns_on_a_bare_ticker_list(fake_yf):
    with pytest.warns(SurvivorshipBiasWarning, match="SURVIVOR-ONLY DATA"):
        panel = fetch_yfinance_prices(["ACME", "BETA"], "2020-03-02", "2020-07-31")
    assert panel.attrs["survivorship"].survivor_only
    dates = panel.index.get_level_values(0)
    assert dates.min() == pd.Timestamp("2020-03-02") and dates.max() == pd.Timestamp("2020-07-31")
    call = fake_yf.calls[0]
    assert call["end"] is None and call["start"] == "2019-11-03"               # warm-up before, today after
    assert call["auto_adjust"] is False and call["actions"] is True
    # The split after the first rows is known even though the download window was clipped.
    assert panel.loc[(pd.Timestamp("2020-03-02"), "ACME"), "split_factor"] == 4.0
    assert panel.attrs["split_events"] == [(SPLIT_DAY.strftime("%Y-%m-%d"), "ACME", 4.0)]


def test_loader_audits_against_a_point_in_time_universe(fake_yf):
    universe = _universe()
    with pytest.warns(SurvivorshipBiasWarning, match="PARTIAL SURVIVORSHIP BIAS: 1 of 2"):
        panel = fetch_yfinance_prices(universe.ever_members("2020-01-02", "2020-08-12"), "2020-01-02", "2020-08-12", universe=universe)
    assert panel.attrs["missing_tickers"] == ["GHOST"]
    report = panel.attrs["survivorship"]
    assert report.departed_missing_ids == ["GHOST"] and not report.survivor_only
    with pytest.raises(SurvivorshipBiasError):
        fetch_yfinance_prices(["ACME", "BETA", "GHOST"], "2020-01-02", universe=universe, on_bias="raise")
    with pytest.raises(DataSourceError, match="no prices"):
        fetch_yfinance_prices(["GHOST"], "2020-01-02", on_bias="ignore")
    with pytest.raises(ValueError):
        fetch_yfinance_prices([], "2020-01-02")


# ---------------------------------------------------------------- market cap


def test_market_cap_is_continuous_through_a_split():
    prices = add_split_factor(yfinance_to_panel(yfinance_frame()))
    acme = prices[prices.index.get_level_values(1) == "ACME"].copy()
    # One pre-split share count, reported in February and never refreshed.
    acme["shares_outstanding"] = 1_000_000.0
    acme["shares_outstanding_period_end"] = pd.Timestamp("2020-02-14")
    cap = market_cap(acme)
    close = acme["close"]
    # Before the split 1,000,000 shares trade at 4x Yahoo's restated close; after it 4,000,000 at 1x.
    assert np.allclose(cap.to_numpy(), close.to_numpy() * 4_000_000.0)
    naive = close * acme["shares_outstanding"]
    assert np.allclose((cap / naive).to_numpy(), 4.0)                          # what a naive product gets wrong

    # A share count dated after the split is already on the new basis and must not be scaled again.
    acme["shares_outstanding"] = 4_040_000.0
    acme["shares_outstanding_period_end"] = pd.Timestamp("2020-07-31")
    assert np.allclose(market_cap(acme).to_numpy(), close.to_numpy() * 4_040_000.0)

    # Falls back to the weighted share count where there is no cover-page figure.
    acme["shares_outstanding"] = np.nan
    acme["weighted_shares"] = 1_000_000.0
    acme["weighted_shares_period_end"] = pd.Timestamp("2020-03-31")
    assert np.allclose(market_cap(acme).to_numpy(), close.to_numpy() * 4_000_000.0)
    with pytest.raises(ValueError):
        market_cap(acme.drop(columns=["shares_outstanding"]))


# ------------------------------------------------------------ assembled panel


def test_build_equity_panel_joins_everything_point_in_time(fake_yf):
    universe = _universe()
    edgar = EdgarClient(http=make_http(edgar_routes()))
    risk_free = pd.Series([0.0001, 0.0002], index=pd.to_datetime(["2020-01-02", "2020-06-01"]))
    with pytest.warns(SurvivorshipBiasWarning, match="PARTIAL SURVIVORSHIP BIAS"):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*no CIK in the SEC's current ticker list.*")
            panel = load_us_equity_panel(universe, "2020-01-02", "2020-08-12", edgar=edgar, risk_free=risk_free,
                                         fields=["shares_outstanding", "revenue", "book_equity"])
    assert panel.index.names == ["date", "ticker"]
    assert {"open", "high", "low", "close", "close_unadj", "dollar_volume", "revenue", "book_equity", "mkt_cap",
            "in_universe", "sic", "industry", "rf"} <= set(panel.columns)
    assert not any(c.endswith(("_period_end", "_filed")) for c in panel.columns)

    acme = panel.xs("ACME", level=1)
    assert acme.loc[:"2020-02-20", "revenue"].isna().all()                     # nothing before the 10-K was public
    assert acme.loc["2020-02-21", "revenue"] == 1000.0
    assert acme.loc["2020-05-06", "revenue"] == 1020.0
    assert acme.loc["2020-02-21":, "industry"].eq("BusEq").all() and acme["sic"].eq(7372).all()

    # Market cap = traded price x shares outstanding on every day, across the split and the filings.
    raw = yfinance_frame()["Close"]["ACME"]
    assert acme.loc["2020-03-02", "mkt_cap"] == pytest.approx(raw.loc["2020-03-02"] * 4 * 1_000_000)
    day_before, split_day = acme.index[acme.index < SPLIT_DAY][-1], SPLIT_DAY
    assert acme.loc[day_before, "mkt_cap"] == pytest.approx(raw.loc[day_before] * 4 * 1_010_000)
    assert acme.loc[split_day, "mkt_cap"] == pytest.approx(raw.loc[split_day] * 4_040_000)
    assert acme.loc["2020-08-10", "mkt_cap"] == pytest.approx(raw.loc["2020-08-10"] * 4_040_000)
    assert acme.loc[day_before, "close_unadj"] == pytest.approx(raw.loc[day_before] * 4)

    # Prices are on a total-return basis, the traded price is kept separately.
    assert acme.loc["2020-03-02", "close"] == pytest.approx(raw.loc["2020-03-02"] * 0.98)
    assert acme.loc["2020-03-02", "high"] / acme.loc["2020-03-02", "close"] == pytest.approx(1.01)
    assert acme.loc["2020-03-02", "dollar_volume"] == pytest.approx(raw.loc["2020-03-02"] * 1_000_000)

    # Membership is a flag, not a row filter: OLDCO's rows stay, marked out of the universe once it leaves.
    oldco = panel.xs("OLDCO", level=1)
    assert oldco.loc["2020-04-21", "in_universe"] and not oldco.loc["2020-04-22", "in_universe"]
    assert panel.xs("BETA", level=1)["revenue"].isna().all()                   # no CIK, so no fundamentals, not zeros
    assert acme.loc["2020-05-29", "rf"] == 0.0001 and acme.loc["2020-06-01", "rf"] == 0.0002

    report = panel.attrs["survivorship"]
    assert report.point_in_time and report.departed_missing_ids == ["GHOST"]


def test_plain_ticker_list_still_loads_but_is_called_out(fake_yf):
    with pytest.warns(SurvivorshipBiasWarning, match="SURVIVOR-ONLY DATA"):
        panel = load_us_equity_panel(["ACME", "BETA"], "2020-01-02", "2020-08-12")
    assert panel.attrs["survivorship"].survivor_only and "in_universe" in panel.columns
    with pytest.raises(SurvivorshipBiasError):
        load_us_equity_panel(["ACME", "BETA"], "2020-01-02", "2020-08-12", on_bias="raise")


def test_custom_price_loader_with_delisted_names_passes_the_audit():
    def loader(tickers, start, end):
        frame = yfinance_frame()
        ghost = frame.xs("OLDCO", axis=1, level=1, drop_level=False).rename(columns={"OLDCO": "GHOST"}, level=1)
        return add_split_factor(yfinance_to_panel(pd.concat([frame.drop(columns="GHOST", level=1), ghost], axis=1)))

    with warnings.catch_warnings():
        warnings.simplefilter("error", SurvivorshipBiasWarning)
        panel = load_us_equity_panel(_universe(), "2020-01-02", "2020-08-12", price_loader=loader)
    report = panel.attrs["survivorship"]
    assert report.severity == "none" and report.n_departed == 2 and report.n_departed_missing == 0


def test_build_equity_panel_validates_input():
    prices = add_split_factor(yfinance_to_panel(yfinance_frame()))
    with pytest.raises(ValueError):
        build_equity_panel(prices.reset_index())
    with pytest.raises(ValueError, match="share column name"):
        build_equity_panel(prices, fundamentals=prices[["close"]], on_bias="ignore")
    bare = build_equity_panel(prices, adjust_prices=False, on_bias="ignore")
    assert np.allclose(bare["close"].to_numpy(), prices["close"].to_numpy())


# -------------------------------------------------------------------- S&P 500


def test_sp500_history_is_rebuilt_from_the_wikipedia_tables():
    pytest.importorskip("lxml")
    constituents, changes = read_sp500_tables(SP500_HTML)
    assert constituents["ticker"].tolist() == ["ACME", "BRK-B", "META", "NEWCO"]      # BRK.B -> BRK-B
    assert changes["date"].max() == pd.Timestamp("2021-03-22") and len(changes) == 4
    universe = sp500_universe(constituents, changes, as_of="2024-06-01", start="2000-01-01", aliases={"FB": "META"})

    assert universe.members("2005-01-03") == ["ACME", "BNI", "DEAD", "OLDCO"]         # the index as it stood then
    assert universe.members("2012-01-03") == ["ACME", "BRK-B", "DEAD", "OLDCO"]
    assert universe.members("2015-01-02") == ["ACME", "BRK-B", "META", "OLDCO"]
    assert universe.members("2022-01-03") == ["ACME", "BRK-B", "META", "NEWCO"]
    assert set(universe.departed()) == {"BNI", "DEAD", "OLDCO"}
    assert "ANCIENT" not in universe.ids and not universe.is_survivor_only
    assert "bankruptcy" in universe.metadata.loc["DEAD", "removal_reason"]
    with pytest.raises(ValueError, match="no membership records before"):
        universe.members("1999-06-01")

    # Without the alias the renamed ticker is still not backdated, thanks to its "Date added".
    plain = sp500_universe(constituents, changes, as_of="2024-06-01")
    assert "META" not in plain.members("2012-01-03") and "META" in plain.members("2014-01-02")
    assert any("FB" in note for note in plain.notes)
    with pytest.raises(DataSourceError):
        read_sp500_tables("<html><body><table><tr><td>1</td></tr></table></body></html>")


def test_sp500_change_log_is_read_from_its_own_article():
    # Wikipedia moved the log of additions and removals out of the list article.
    pytest.importorskip("lxml")
    with pytest.raises(DataSourceError, match="Historical components"):
        read_sp500_tables(SP500_LIST_HTML)                                           # the list alone has no log
    constituents, changes = read_sp500_tables(SP500_LIST_HTML, changes_html=SP500_CHANGES_HTML)
    assert constituents["ticker"].tolist() == ["ACME", "BRK-B", "META", "NEWCO"]
    assert constituents["gics_sector"].tolist()[:2] == ["Information Technology", "Financials"]
    assert constituents["date_added"].tolist()[0] == pd.Timestamp("1999-06-01")
    assert changes["date"].tolist() == list(pd.to_datetime(
        ["2022-06-30", "2021-03-22", "2013-12-23", "2010-02-16", "1998-07-01"]))
    assert changes["added"].fillna("").tolist() == ["", "NEWCO", "FB", "BRK-B", "ANCIENT"]
    assert changes["removed"].fillna("").tolist() == ["GONE", "OLDCO", "DEAD", "BNI", ""]

    universe = sp500_universe(constituents, changes, as_of="2024-06-01", start="2000-01-01", aliases={"FB": "META"})
    assert universe.members("2005-01-03") == ["ACME", "BNI", "DEAD", "GONE", "OLDCO"]
    assert universe.members("2015-01-02") == ["ACME", "BRK-B", "GONE", "META", "OLDCO"]
    assert universe.members("2022-06-29") == ["ACME", "BRK-B", "GONE", "META", "NEWCO"]
    assert universe.members("2022-06-30") == ["ACME", "BRK-B", "META", "NEWCO"]         # removed, not replaced
    assert set(universe.departed()) == {"BNI", "DEAD", "GONE", "OLDCO"} and not universe.is_survivor_only

    # The old single-page layout and the split one describe the same index where they overlap.
    old = sp500_universe(*read_sp500_tables(SP500_HTML), as_of="2024-06-01", start="2000-01-01", aliases={"FB": "META"})
    for day in ("2005-01-03", "2012-01-03", "2022-01-03"):
        assert [m for m in universe.members(day) if m != "GONE"] == old.members(day)
    with pytest.raises(DataSourceError, match="changes_html"):
        read_sp500_tables(SP500_LIST_HTML, changes_html=SP500_LIST_HTML)                # wrong page for the log


def test_fetch_sp500_universe_follows_the_change_log_to_its_article():
    pytest.importorskip("lxml")

    def client(routes):
        transport = FakeTransport({url: body.encode("utf-8") for url, body in routes.items()})
        return HttpClient(user_agent="factorlab-tests", cache_dir=False, backoff=0.0, transport=transport), transport

    http, transport = client({SP500_WIKIPEDIA_URL: SP500_LIST_HTML, SP500_CHANGES_WIKIPEDIA_URL: SP500_CHANGES_HTML})
    universe = fetch_sp500_universe(start="2000-01-01", aliases={"FB": "META"}, http=http)
    assert transport.calls == [SP500_WIKIPEDIA_URL, SP500_CHANGES_WIKIPEDIA_URL]
    assert set(universe.departed()) == {"BNI", "DEAD", "GONE", "OLDCO"} and not universe.is_survivor_only
    assert universe.members("2012-01-03") == ["ACME", "BRK-B", "DEAD", "GONE", "OLDCO"]
    assert universe.metadata.loc["DEAD", "removal_reason"] == "Dead Inc filed for bankruptcy."

    # A list article that still carries the log (the layout before the split) needs no second download.
    http, transport = client({SP500_WIKIPEDIA_URL: SP500_HTML})
    assert set(fetch_sp500_universe(start="2000-01-01", http=http).departed()) == {"BNI", "DEAD", "OLDCO"}
    assert transport.calls == [SP500_WIKIPEDIA_URL]

    # No change log anywhere: refuse instead of returning today's members as the whole history.
    http, _ = client({SP500_WIKIPEDIA_URL: SP500_LIST_HTML})
    with pytest.raises(DataSourceError, match="moved the log of additions and removals again"):
        fetch_sp500_universe(http=http)
    http, _ = client({SP500_WIKIPEDIA_URL: SP500_LIST_HTML, SP500_CHANGES_WIKIPEDIA_URL: SP500_LIST_HTML})
    with pytest.raises(DataSourceError, match="Neither"):
        fetch_sp500_universe(http=http)
    http, _ = client({SP500_WIKIPEDIA_URL: SP500_CHANGES_HTML})
    with pytest.raises(DataSourceError, match="constituents table"):
        fetch_sp500_universe(http=http)


# ----------------------------------------------------------------------- HTTP


def test_http_client_caches_retries_and_reports_errors(tmp_path):
    url = "https://example.com/data.json"
    transport = FakeTransport({url: b'{"a": 1}'})
    client = HttpClient(cache_dir=tmp_path, backoff=0.0, transport=transport)
    assert client.get_json(url) == {"a": 1} and client.get_json(url) == {"a": 1}
    assert len(transport.calls) == 1                                           # second read came from disk
    assert client.get_json(url, refresh=True) == {"a": 1} and len(transport.calls) == 2
    client.get(url, max_age=0.0)
    assert len(transport.calls) == 3                                           # an expired copy is fetched again
    client.get(url, cache=False)
    assert len(transport.calls) == 4

    with pytest.raises(DataNotFoundError):
        client.get("https://example.com/missing")
    with pytest.raises(ValueError):
        client.get("http://example.com/insecure")

    attempts = []

    def flaky(url, headers, timeout):
        attempts.append(url)
        if len(attempts) < 3:
            raise urllib.error.HTTPError(url, 503, "busy", hdrs=None, fp=None)
        return b"ok"

    assert HttpClient(cache_dir=False, backoff=0.0, transport=flaky).get(url) == b"ok" and len(attempts) == 3

    def down(url, headers, timeout):
        raise urllib.error.URLError("network unreachable")

    with pytest.raises(DataSourceError, match="after 2 attempts"):
        HttpClient(cache_dir=False, backoff=0.0, max_retries=2, transport=down).get(url)

    def forbidden(url, headers, timeout):
        raise urllib.error.HTTPError(url, 403, "Forbidden", hdrs=None, fp=None)

    with pytest.raises(DataSourceError, match="SEC_USER_AGENT"):
        HttpClient(cache_dir=False, transport=forbidden).get(url)
    bad = HttpClient(cache_dir=tmp_path / "bad", transport=FakeTransport({url: b"<html>"}))
    with pytest.raises(DataSourceError, match="valid JSON"):
        bad.get_json(url)
    assert not bad.cache_path(url).exists()                                    # a corrupt body is not kept


@pytest.mark.parametrize("cut", ["chunked", "length", "gzip", "status"])
def test_http_client_retries_an_answer_that_breaks_off(cut):
    """A real socket, because each kind of cut surfaces as another exception of the standard library."""
    body = b"KEY,TIME_PERIOD,OBS_VALUE\n" * 40
    zipped = gzip.compress(body)
    full = b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)
    broken = {
        "chunked": b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n84\r\n" + body[:0x84] + b"\r\n",
        "length": b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body[:132]),
        "gzip": b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Encoding: gzip\r\n\r\n" + zipped[: len(zipped) // 2],
        "status": b"garbage\r\n\r\n",
    }[cut]
    answers = []

    class Portal(socketserver.BaseRequestHandler):
        def handle(self):
            request = b""
            while b"\r\n\r\n" not in request:
                request += self.request.recv(65536)
            self.request.sendall(answers.pop(0))

    with socketserver.TCPServer(("127.0.0.1", 0), Portal) as server:
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        address = "http://127.0.0.1:%d/data" % server.server_address[1]
        http = HttpClient(cache_dir=False, backoff=0.0, max_retries=2, timeout=10.0,
                          transport=lambda url, headers, timeout: _urllib_transport(address, headers, timeout))
        try:
            answers[:] = [broken, full]
            assert http.get("https://example.com/data") == body and not answers       # the second answer is complete
            answers[:] = [broken, broken]
            with pytest.raises(DataSourceError, match="Could not reach .* after 2 attempts") as failure:
                http.get("https://example.com/data")
            assert not isinstance(failure.value.__cause__, OSError)
        finally:
            server.shutdown()
