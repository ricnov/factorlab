"""
Daily alpha example: what happens when the data has gaps (a missing bar, a missing capitalization, a closed exchange,
a company with a new SEC number) and whether the orders written from it can be placed by a small account.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import FORMER_MEMBER_SECTORS, DataSourceError
from factorlab.data.universe import PointInTimeUniverse

DAILY_SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "daily_alpha_forecast_and_portfolio.py"


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("daily_alpha_data_and_orders", DAILY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["daily_alpha_data_and_orders"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. Gaps in the data
# ---------------------------------------------------------------------------


def test_a_missing_close_of_the_benchmark_is_no_calm_day_followed_by_a_jump(runner):
    days = pd.bdate_range("2026-12-01", periods=8)
    price = pd.Series([100.0, 101.0, np.nan, np.nan, 104.0, 105.0, np.nan, np.nan], index=days)
    market = pd.Series([np.nan, 0.01, 0.02, -0.01, 0.01, 0.01, 0.005, -0.005], index=days)
    ret, gaps = runner._fill_benchmark_gaps(price, market)
    assert gaps == [days[2], days[3], days[6], days[7]]
    # the days without a close follow the market, and the day the price is back holds what is left
    assert ret[days[2]] == pytest.approx(0.02) and ret[days[3]] == pytest.approx(-0.01)
    assert np.prod(1.0 + ret.loc[days[2] : days[4]]) == pytest.approx(104.0 / 101.0)
    assert ret[days[5]] == pytest.approx(105.0 / 104.0 - 1.0)
    assert ret[days[6]] == pytest.approx(0.005) and ret[days[7]] == pytest.approx(-0.005)
    # a day that was filled before the next close was known keeps its value afterwards
    before, _ = runner._fill_benchmark_gaps(price.iloc[:4], market.iloc[:4])
    pd.testing.assert_series_equal(before, ret.iloc[:4])
    whole, none = runner._fill_benchmark_gaps(price.ffill(), market)
    assert none == [] and whole.iloc[1:].equals(price.ffill().pct_change().iloc[1:])


def test_the_market_return_weighs_the_companies_of_the_universe_by_size(runner):
    days = pd.bdate_range("2026-12-01", periods=3)
    names = [f"T{i}" for i in range(12)]
    idx = pd.MultiIndex.from_product([days, names], names=["date", "ticker"])
    panel = pd.DataFrame({"ret": 0.0, "mkt_cap": 1.0, "in_universe": True}, index=idx)
    panel.loc[(slice(None), "T0"), "mkt_cap"] = 9.0
    panel.loc[(days[1], "T0"), ["ret", "mkt_cap"]] = [0.10, 9.9]
    panel.loc[(slice(None), "T11"), ["ret", "in_universe"]] = [0.50, False]  # no member: its return does not count
    out = runner._universe_return(panel)
    assert np.isnan(out[days[0]])  # no weight of the day before
    assert out[days[1]] == pytest.approx(0.10 * 9.0 / 19.0) and out[days[2]] == pytest.approx(0.0)
    equal = runner._universe_return(panel.drop(columns="mkt_cap"))
    assert equal[days[1]] == pytest.approx(0.10 / 11.0)


def _bars(closes: pd.DataFrame) -> pd.DataFrame:
    px = closes.stack().dropna().rename("close").to_frame()
    for c in ("open", "high", "low"):
        px[c] = px["close"]
    px["raw_close"] = px["close"] * 2.0
    px["volume"], px["dollar_volume"] = 1e6, 1e6 * px["raw_close"]
    return px


def test_a_stock_whose_last_bar_has_not_arrived_keeps_its_price_for_a_few_days(runner):
    days = pd.bdate_range("2026-12-01", periods=12)
    closes = pd.DataFrame({"AAA": np.arange(10.0, 22.0), "BBB": np.arange(30.0, 42.0), "OLD": np.arange(50.0, 62.0)}, index=days)
    closes.loc[days[-2:], "BBB"] = np.nan        # two bars late
    closes.loc[days[-6:], "OLD"] = np.nan        # gone for longer than the limit
    panel = _bars(closes)
    out, carried = runner._carry_last_bars(panel, days)
    assert carried == {"BBB": days[-3]}
    assert out.loc[(days[-1], "BBB"), "close"] == 39.0 and out.loc[(days[-1], "BBB"), "raw_close"] == 78.0
    assert np.isnan(out.loc[(days[-1], "BBB"), "volume"]) and (days[-1], "OLD") not in out.index
    assert out.loc[panel.index].equals(panel)                   # no known bar is changed
    same, none = runner._carry_last_bars(panel, days, enabled=False)
    assert none == {} and same is panel


def test_a_missing_market_value_comes_from_the_public_float_moved_with_the_price(runner):
    days = pd.bdate_range("2026-06-22", periods=10)
    closes = pd.DataFrame({"VVV": np.linspace(100.0, 118.0, 10), "KKK": 10.0}, index=days)
    panel = _bars(closes)
    panel["raw_close"] = panel["close"]
    vvv = panel.index.get_level_values(1) == "VVV"
    panel["mkt_cap"] = np.where(vvv, np.nan, 5e9)
    panel["public_float"] = np.where(vvv, 600e9, 4e9)
    panel["public_float_period_end"] = days[4]                  # the float was measured at the close of this day
    assert runner._fill_missing_caps(panel, closes) == ["VVV"]
    cap = panel["mkt_cap"].unstack()
    assert cap.loc[days[4], "VVV"] == pytest.approx(600e9)
    assert cap.loc[days[-1], "VVV"] == pytest.approx(600e9 * 118.0 / closes.loc[days[4], "VVV"])
    assert (cap["KKK"] == 5e9).all()                            # a known value is never replaced
    assert runner._fill_missing_caps(panel.drop(columns="public_float"), closes) == []


def test_a_public_float_in_the_wrong_unit_is_not_believed(runner):
    days = pd.bdate_range("2026-01-05", periods=40)
    closes = pd.DataFrame({"VVV": 100.0, "NEW": 50.0}, index=days)
    panel = _bars(closes)
    panel["raw_close"] = panel["close"]
    vvv = panel.index.get_level_values(1) == "VVV"
    late = panel.index.get_level_values(0) >= days[20]
    # The first report was right and a share count was known then; the next one gives millions as if they were dollars
    panel["mkt_cap"] = np.where(vvv & ~late, 25e9, np.nan)
    panel["public_float"] = np.where(vvv, np.where(late, 0.3e6, 25e9), np.where(late, 6e9, 2e9))
    panel["public_float_period_end"] = np.where(late, days[18], days[0]).astype("datetime64[ns]")
    assert runner._fill_missing_caps(panel, closes) == ["NEW", "VVV"]
    cap = panel["mkt_cap"].unstack()
    assert cap["VVV"].iloc[-1] == pytest.approx(25e9)
    assert cap["NEW"].iloc[0] == pytest.approx(2e9) and cap["NEW"].iloc[-1] == pytest.approx(6e9)      # three times as much can be true


class _Wikipedia:
    """Stands in for the HTTP client: serves pages, or fails."""

    pages, down = {}, False

    def __init__(self, *args, **options):
        self.cache_dir = None

    def get_text(self, url, **options):
        if self.down:
            raise DataSourceError("not reachable")
        return self.pages[url]


def test_the_index_members_survive_an_outage_and_a_new_layout(runner, monkeypatch, tmp_path):
    def fetch(http=None):
        text = http.get_text("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", max_age=1.0)
        if not text.startswith("members:"):
            raise DataSourceError("its layout has changed")
        return PointInTimeUniverse.static(text.split(":")[1].split(","), name="index")

    monkeypatch.setattr(runner, "HttpClient", _Wikipedia)
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    monkeypatch.setattr(_Wikipedia, "down", True)
    with pytest.raises(DataSourceError):
        runner.read_index_universe("index", fetch, tmp_path / "index")            # nothing stored: no guess
    monkeypatch.setattr(_Wikipedia, "down", False)
    monkeypatch.setattr(_Wikipedia, "pages", {url: "members:AAA,BBB"})
    good = runner.read_index_universe("index", fetch, tmp_path / "index")
    assert not any(n.startswith(runner.COPY_IN_USE) for n in good.notes)
    monkeypatch.setattr(_Wikipedia, "pages", {url: "<html>new design</html>"})
    for down in (False, True):
        monkeypatch.setattr(_Wikipedia, "down", down)
        copy = runner.read_index_universe("index", fetch, tmp_path / "index")
        assert sorted(copy.ids) == ["AAA", "BBB"] and copy.notes[0].startswith(runner.COPY_IN_USE) and "quarter" not in copy.notes[0]
    for p in (tmp_path / "index").glob("*.html"):
        os.utime(p, (1.6e9, 1.6e9))
    old = runner.read_index_universe("index", fetch, tmp_path / "index")
    assert "2020-09-13" in old.notes[0] and "more than a quarter old" in old.notes[0]
    assert runner.describe_data_gaps({"as_of": "2026-12-23", "members_from_copy": [old.notes[0]]}) == [old.notes[0]]


def test_a_company_that_left_the_index_keeps_its_sector(runner, monkeypatch, tmp_path):
    today = {"AAA": "Energy", "BBB": "Utilities"}

    def fetch(http=None):
        http.get_text("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", max_age=1.0)
        universe = PointInTimeUniverse.static(["AAA", "BBB", "TWTR", "OLD"], name="index")
        universe.metadata = pd.DataFrame({"gics_sector": [today.get(t) for t in ("AAA", "BBB", "TWTR", "OLD")]}, index=["AAA", "BBB", "TWTR", "OLD"])
        return universe

    monkeypatch.setattr(runner, "HttpClient", _Wikipedia)
    monkeypatch.setattr(_Wikipedia, "down", False)
    monkeypatch.setattr(_Wikipedia, "pages", {"https://en.wikipedia.org/wiki/List_of_S%26P_500_companies": "page"})
    first = runner.read_index_universe("index", fetch, tmp_path / "index").metadata["gics_sector"]
    assert first["TWTR"] == "Communication Services" and first["AAA"] == "Energy" and pd.isna(first["OLD"])
    today.pop("BBB")                                    # leaves the index: the page has no sector for it any more
    today["AAA"] = "Materials"
    second = runner.read_index_universe("index", fetch, tmp_path / "index").metadata["gics_sector"]
    assert second["BBB"] == "Utilities" and second["AAA"] == "Materials"
    (tmp_path / "index" / "sectors.json").write_text("{cut off", encoding="utf-8")
    assert runner.read_index_universe("index", fetch, tmp_path / "index").metadata.at["TWTR", "gics_sector"] == "Communication Services"
    assert set(FORMER_MEMBER_SECTORS.values()) == {
        "Communication Services", "Consumer Discretionary", "Consumer Staples", "Energy", "Financials", "Health Care", "Industrials", "Information Technology",
        "Materials", "Real Estate", "Utilities",
    }


def test_a_missing_component_counts_as_average_and_not_as_a_vote(runner):
    days, names = pd.bdate_range("2026-01-05", periods=2), [f"S{i}" for i in range(30)]
    index = pd.MultiIndex.from_product([days, names], names=["date", "ticker"])
    rng = np.random.default_rng(0)
    big, small = pd.Series(rng.standard_normal(60), index=index), pd.Series(rng.standard_normal(60), index=index)
    small.loc[(days[-1], "S0")] = 6.0
    big.loc[(days[-1], "S0")] = np.nan                  # a stock listed for some weeks: only the weak signal knows it
    out = runner._weighted_cs_blend([(big, 0.9), (small, 0.1)], index, None, "alpha")
    assert abs(out[(days[-1], "S0")]) < 1.0 < out.loc[days[-1]].abs().max()
    # where every stock lacks a component, the others are all there is
    big.loc[days[0]] = np.nan
    alone = runner._weighted_cs_blend([(big, 0.9), (small, 0.1)], index, None, "alpha").loc[days[0]]
    pd.testing.assert_series_equal(alone, runner._weighted_cs_blend([(small, 1.0)], index, None, "alpha").loc[days[0]])


def test_a_company_with_a_new_sec_number_keeps_the_accounts_filed_under_the_old_one(runner):
    new, old = next(iter(runner.PREDECESSOR_CIKS.items()))
    days = pd.bdate_range("2026-06-01", periods=4)

    class Client:
        asked = None

        def resolve_ciks(self, held, universe=None):
            return {"XOM": new, "AAPL": "0000320193"}

        def fundamentals(self, tickers, dates, **options):
            Client.asked = list(tickers)
            index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
            return pd.DataFrame({"net_income": [1.0, 2.0, 3.0, 4.0], "equity": 9.0}, index=index)

    index = pd.MultiIndex.from_product([days, ["AAPL", "XOM"]], names=["date", "ticker"])
    fund = pd.DataFrame({"net_income": [7.0, np.nan, 7.0, np.nan, 7.0, np.nan, 7.0, 40.0], "equity": 5.0}, index=index)
    out, joined = runner._join_predecessor_accounts(Client(), fund, ["AAPL", "XOM"], days, None)
    assert Client.asked == [old] and joined == ["XOM"]
    assert out["net_income"].unstack()["XOM"].tolist() == [1.0, 2.0, 3.0, 40.0]     # the new filings win where they exist
    assert out["net_income"].unstack()["AAPL"].tolist() == [7.0] * 4
    assert list(out.columns) == list(fund.columns)


def test_a_symbol_without_the_last_bar_is_asked_for_again(runner):
    days = pd.bdate_range("2026-12-01", periods=6)
    names = [f"S{i}" for i in range(8)]
    raw = pd.concat({"Close": pd.DataFrame(10.0, index=days, columns=names), "Volume": pd.DataFrame(1e6, index=days, columns=names)}, axis=1)
    raw.loc[days[-1], ("Close", "S3")] = np.nan
    asked = []

    class Source:
        @staticmethod
        def download(symbol, **kwargs):
            asked.append(symbol)
            return pd.DataFrame({"Close": 11.0, "Volume": 2e6}, index=days)

    out, missing = runner._retry_missing_downloads(raw, names, "2026-12-01", "2026-12-09", Source)
    assert asked == ["S3"] and missing == []
    assert out.loc[days[-1], ("Close", "S3")] == 11.0
    # most stocks without the last bar: the day is not published yet, one request for each would change nothing
    asked.clear()
    raw.loc[days[-1], ("Close", slice(None))] = np.nan
    raw.loc[days[-1], ("Close", "S0")] = 10.0
    runner._retry_missing_downloads(raw, names, "2026-12-01", "2026-12-09", Source)
    assert asked == []


def test_orders_use_the_close_of_an_exchange_that_traded_while_others_were_closed(runner):
    later = pd.DataFrame({"ASML.AS": [101.0], "ENEL.MI": [np.nan], "OUT.PA": [55.0]}, index=[pd.Timestamp("2026-12-24")])
    table = pd.DataFrame({"price": [100.0, 7.0]}, index=["ASML.AS", "ENEL.MI"])
    fallback = pd.Series({"ASML.AS": 100.0, "ENEL.MI": 7.0})
    assert runner._use_later_closes(table, fallback, later) == {"2026-12-24": ["ASML.AS"]}
    assert table["price"].tolist() == [101.0, 7.0] and fallback.tolist() == [101.0, 7.0]
    assert runner._use_later_closes(table, fallback, None) == {}


def test_every_gap_is_told_in_plain_words(runner):
    notes = {
        "as_of": "2026-12-23", "members_without_price": ["AAA"], "carried_bars": {"BBB": "2026-12-22"},
        "benchmark_days_without_price": ["2026-10-01", "2026-12-18"], "members_without_cap": ["CCC"], "members_without_accounts": ["DDD"],
    }
    text = runner.describe_data_gaps(notes)
    assert len(text) == 5 and "BBB (last price of 2026-12-22)" in text[1]
    assert "2026-12-18" in text[2] and "2026-10-01" not in text[2]            # an old gap changes nothing today
    assert runner.describe_data_gaps({**notes, "simulated": True}) == [] and runner.describe_data_gaps({"as_of": "2026-12-23"}) == []


def test_error_messages_do_not_show_api_keys(runner, monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "abcdef0123456789")
    shown = runner._without_keys("403 for https://api.example.com/v2?apiKey=qqqq1111&x=1 and Token abcdef0123456789")
    assert "qqqq1111" not in shown and "abcdef0123456789" not in shown and "x=1" in shown


# ---------------------------------------------------------------------------
# 2. Orders
# ---------------------------------------------------------------------------


def _table(prices, forecasts=None):
    names = list(prices)
    n = len(names)
    exp = np.asarray(forecasts if forecasts is not None else np.linspace(0.6, -0.6, n), dtype=float)
    return pd.DataFrame(
        {
            "company": names, "sector": "Tech", "country": "US", "exchange": "NYSE", "price": list(prices.values()), "sell_cost_bps": 8.5,
            "ftt_bps": 0.0, "exp_active_21d_pct": exp, "exp_active_ann_pct": exp * 12.0, "alpha_composite": exp * 2.0, "rank": range(1, n + 1),
        },
        index=pd.Index(names, name="ticker"),
    )


def _weights(table, w):
    return {"target_weights": pd.Series(w, index=table.index), "benchmark_weights": pd.Series(1.0 / len(table), index=table.index)}


def test_a_holding_without_a_price_today_is_kept_and_never_sold(runner):
    table = _table({"AAA": 50.0, "BBB": 100.0})
    held = pd.Series({"AAA": 20.0, "BBB": 0.0, "HALT": 30.0, "GONE": 5.0, "NOPX": 7.0})
    extra = pd.Series({"HALT": 40.0, "GONE": 60.0})
    capital = 5_000.0
    now = (held * pd.concat([table["price"], extra]).reindex(held.index)).fillna(0.0) / capital
    book = runner.build_holdings_and_order_blotter(
        table, _weights(table, [0.5, 0.5]), held, now, capital=capital, extra_prices=extra, members=["AAA", "BBB", "HALT"]
    )
    b, s = book["blotter"], book["summary"]
    # still in the universe but not trading, or no price at all: kept and marked; out of the universe with a price: sold
    assert b.loc["HALT", "action"] == "HOLD" and b.loc["NOPX", "action"] == "HOLD" and b.loc["GONE", "action"] == "SELL"
    assert set(s["frozen_holdings"]) == {"HALT", "NOPX"} and s["unpriced_holdings"] == ["NOPX"] and s["n_exited_liquidations"] == 1
    # the kept 1,200 are not spent twice: the two targets share what is left of the account
    spent = float((b.loc[["AAA", "BBB"], "target_shares"] * b.loc[["AAA", "BBB"], "price"]).sum())
    assert spent <= capital - 1_200.0 + 1e-6 and s["cash_after"] >= -1e-6
    # without the list of members the halted stock counts as one that left, as before
    old = runner.build_holdings_and_order_blotter(table, _weights(table, [0.5, 0.5]), held, now, capital=capital, extra_prices=extra)
    assert old["blotter"].loc["HALT", "action"] == "SELL"


def test_targets_below_the_smallest_order_do_not_leave_the_money_idle(runner):
    prices = {f"S{i:02d}": 20.0 + i for i in range(30)}
    table = _table(prices)
    w = np.linspace(2.0, 0.4, 30)
    w = w / w.sum()                                              # 30 targets of 1% to 6% of 5,000: most are below 300
    zero = pd.Series(0.0, index=table.index)
    book = runner.build_holdings_and_order_blotter(table, _weights(table, w), zero, zero, capital=5_000.0, commission_rate=0.0005, min_commission=3.0)
    b, s = book["blotter"], book["summary"]
    orders = b[b["action"] == "BUY"]
    assert s["min_order_value"] == pytest.approx(300.0) and (orders["trade_value"] >= 300.0 - 1e-9).all()
    assert s["cash_after"] >= -1e-6 and s["cash_after"] < 0.05 * 5_000.0      # it used to keep most of the account in cash
    assert float(orders["executed_weight_pct"].max()) <= 20.0 + 1e-6
    # the money goes to the largest targets, and the page says why the others have no order
    assert set(orders.index) <= set(table.index[:20])
    assert "smallest order worth its commission" in b.loc["S29", "reason"]


def test_a_purchase_at_the_limit_price_can_still_be_paid(runner):
    table = _table({"AAA": 10.0, "BBB": 10.0}, [0.5, 0.4])
    zero = pd.Series(0.0, index=table.index)
    book = runner.build_holdings_and_order_blotter(table, _weights(table, [0.5, 0.5]), zero, zero, capital=10_000.0, limit_buffer_bps=50.0)
    b = book["blotter"]
    at_limit = float((b["trade_shares"] * b["limit_price"]).sum())
    assert at_limit + book["summary"]["total_execution_cost"] <= 10_000.0 + 1.0
    # limits lie on the price steps of the exchange: a cent in the US, wider steps in Europe
    euro = _table({"ENEL.MI": 7.0123, "ASML.AS": 912.35}, [0.5, 0.4])
    limits = runner.build_holdings_and_order_blotter(euro, _weights(euro, [0.5, 0.5]), pd.Series(0.0, index=euro.index), pd.Series(0.0, index=euro.index), capital=20_000.0)["blotter"]["limit_price"]
    for price, tick in ((limits["ENEL.MI"], 0.001), (limits["ASML.AS"], 0.1)):
        assert price / tick == pytest.approx(round(price / tick), abs=1e-6)


def test_the_report_describes_what_the_orders_lead_to(runner):
    table = _table({"AAA": 50.0, "BBB": 50.0, "CCC": 50.0}, [1.0, 0.0, -1.0])
    names = list(table.index)
    cov = pd.DataFrame(np.diag([4e-4, 4e-4, 4e-4]), index=names, columns=names)
    blotter = pd.DataFrame({"executed_weight_pct": [60.0, 20.0, 0.0]}, index=names)
    bundle = {"target_weights": pd.Series([0.4, 0.3, 0.3], index=names), "benchmark_weights": pd.Series(1.0 / 3.0, index=names), "portfolio_mode": "long_only"}
    out = runner.describe_executed_portfolio(bundle, blotter, table, {"cov_latest": cov})
    assert out["n_names"] == 2 and out["n_names_target"] == 3 and out["idle_cash_share"] == pytest.approx(0.2)
    assert out["exp_portfolio_active_21d_pct"] == pytest.approx(0.6)          # (0.6 - 1/3) x 1 + (0 - 1/3) x -1
    assert out["predicted_vol_ann"] == pytest.approx(0.02 * np.sqrt(0.36 + 0.04) * np.sqrt(252.0))
    active = np.array([0.6, 0.2, 0.0]) - 1.0 / 3.0
    assert out["predicted_te_ann"] == pytest.approx(0.02 * np.sqrt(float(active @ active)) * np.sqrt(252.0))
    assert out["unranked"] == [] and out["unranked_share"] == 0.0
    halted = pd.concat([blotter, pd.DataFrame({"executed_weight_pct": [15.0, 5.0]}, index=["HALT", "CASH"])])
    out = runner.describe_executed_portfolio(bundle, halted, table, {"cov_latest": cov})
    assert out["unranked"] == ["HALT"] and out["idle_cash_share"] == pytest.approx(0.05) and out["invested_share"] == pytest.approx(0.95)


def test_a_minimum_commission_raises_the_cost_used_for_sizing(runner):
    orders = pd.DataFrame({"trade_value": [500.0, -500.0, 1_000.0, 2_000.0, 1_000.0]})
    none = pd.Series(dtype=float)
    # 3 an order on 5,000 traded is 30 bps, 5 of which the rate already counts
    assert runner._commission_above_the_rate(orders, none, 10_000.0, 0.0005, 3.0) == pytest.approx(0.0025)
    assert runner._commission_above_the_rate(orders, none, 10_000.0, 0.0005, 0.0) == 0.0
    # few orders today: the positions of the portfolio show the usual order size
    held = pd.Series([0.5, 0.5])
    assert runner._commission_above_the_rate(orders.iloc[:1], held, 2_000.0, 0.0005, 3.0) == pytest.approx(0.0025)


# ---------------------------------------------------------------------------
# 3. The holdings file of the per-market mode
# ---------------------------------------------------------------------------


@pytest.fixture()
def read(runner, tmp_path):
    prices = pd.Series({"ENEL.MI": 7.0, "ASML.AS": 900.0})

    def parse(text, name="h.csv"):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return runner.parse_current_holdings(str(path), prices, 1_000.0)

    return parse


def test_italian_numbers_and_one_row_for_each_purchase(read):
    shares, _, capital = read("ticker;shares\nENEL.MI;1.250\nENEL.MI;250\nASML.AS;2\nCASH;3.456,78\n")
    assert shares["ENEL.MI"] == 1_500.0 and shares["ASML.AS"] == 2.0
    assert shares.attrs["cash_balance"] == pytest.approx(3_456.78)
    assert capital == pytest.approx(1_500.0 * 7.0 + 2 * 900.0 + 3_456.78)


@pytest.mark.parametrize("text, message", [
    ("ticker,shares\nENEL.MI,abc\n", "ENEL.MI, column shares"),
    ("ticker,shares\nENEL.MI,10\nCASH,\n", "CASH row has no amount"),
    ("ticker,price\nENEL.MI,7\n", "must contain a 'shares'"),
])
def test_a_file_that_cannot_be_read_is_an_error_and_never_a_zero(read, text, message):
    with pytest.raises(ValueError, match=message):
        read(text)
