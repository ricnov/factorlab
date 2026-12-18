"""The simulated market: stable from day to day, shaped like Yahoo, and with a signal that is really there."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import SyntheticYahoo, fetch_yfinance_prices, simulate_equity_market
from factorlab.data.sources.synthetic import SYNTHETIC_ETFS
from factorlab.data.universe import PointInTimeUniverse, SurvivorshipBiasWarning

TICKERS = [f"S{i:03d}" for i in range(40)]


def test_history_does_not_change_when_the_end_date_or_the_ticker_list_grows():
    """A daily job must see yesterday's data again today, plus one new row."""
    early = simulate_equity_market(TICKERS[:5], "2023-01-02", "2024-06-03", seed=5, split_tickers={})
    later = simulate_equity_market(TICKERS[:12], "2023-01-02", "2024-06-10", seed=5, split_tickers={})
    assert later.prices.index[-1] > early.prices.index[-1]
    shared = later.prices.loc[early.prices.index, early.prices.columns]
    pd.testing.assert_frame_equal(shared, early.prices)
    for ticker in TICKERS[:5]:
        pd.testing.assert_frame_equal(later.fundamentals[ticker].loc[early.fundamentals[ticker].index], early.fundamentals[ticker])

    other_seed = simulate_equity_market(TICKERS[:5], "2023-01-02", "2024-06-03", seed=6, split_tickers={})
    assert not np.allclose(other_seed.prices["Close"].to_numpy(), early.prices["Close"].to_numpy())


def test_frame_has_the_layout_and_conventions_of_a_yahoo_download():
    market = simulate_equity_market(TICKERS, "2022-01-03", "2024-12-31", seed=1, split_tickers={"S003": ("2023-06-15", 4.0)})
    prices = market.prices
    assert set(prices.columns.get_level_values(0)) == {
        "Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"
    }
    assert set(prices.columns.get_level_values(1)) == set(TICKERS) | set(SYNTHETIC_ETFS) | {"^IRX"}
    assert prices.index.is_monotonic_increasing and prices.index.dayofweek.max() <= 4

    stocks = prices.loc[:, prices.columns.get_level_values(1).isin(TICKERS)]
    assert (stocks["High"] >= stocks[["Open", "Close"]].T.groupby(level=1).max().T[stocks["High"].columns] - 1e-12).all().all()
    assert (stocks["Low"] <= stocks[["Open", "Close"]].T.groupby(level=1).min().T[stocks["Low"].columns] + 1e-12).all().all()
    assert (stocks["Volume"] > 0).all().all()

    # Dividends are paid by some stocks, and Adj Close is below Close before a payment, equal after the last.
    payers = [t for t in TICKERS if (prices["Dividends"][t] > 0).any()]
    assert 5 < len(payers) < len(TICKERS)
    ratio = prices["Adj Close"][payers] / prices["Close"][payers]
    assert (ratio.iloc[0] < 1.0).all() and np.allclose(ratio.iloc[-1], 1.0)
    assert (ratio.diff().dropna() >= -1e-12).all().all()

    # A split is flagged on its day and Close is continuous through it, as on Yahoo.
    split_day = prices.index[prices.index.searchsorted(pd.Timestamp("2023-06-15"))]
    assert prices["Stock Splits"]["S003"].loc[split_day] == 4.0 and (prices["Stock Splits"]["S003"] > 0).sum() == 1
    jump = prices["Close"]["S003"].pct_change().loc[split_day]
    assert abs(jump) < 0.25
    reported = market.fundamentals["S003"]["shares"]
    assert reported[reported.index >= split_day].iloc[0] == pytest.approx(4.0 * reported[reported.index < split_day].iloc[-1])
    assert market.fundamentals["S003"]["shares_restated"].nunique() == 1

    # The bill yield is quoted in percent.
    assert prices["Close"]["^IRX"].between(0.05, 9.0).all()


def test_returns_look_like_equity_returns():
    market = simulate_equity_market(TICKERS, "2018-01-01", "2024-12-31", seed=2)
    returns = np.log(market.prices["Adj Close"]).diff().dropna()
    stock_vol = returns[TICKERS].std() * np.sqrt(252)
    assert 0.15 < stock_vol.median() < 0.45
    assert 0.10 < returns["SPY"].std() * np.sqrt(252) < 0.25
    pairwise = returns[TICKERS].corr().to_numpy()[np.triu_indices(len(TICKERS), 1)]
    assert 0.10 < pairwise.mean() < 0.50
    # Volatility clusters: absolute market returns are positively autocorrelated.
    assert returns["SPY"].abs().autocorr(lag=1) > 0.05


def _monthly_ic(signal: pd.DataFrame, log_price: pd.DataFrame) -> pd.Series:
    forward = log_price.shift(-21) - log_price
    return signal.corrwith(forward, axis=1, method="spearman").dropna()


def _t_stat(ic: pd.Series) -> float:
    """t-statistic counting one observation per non-overlapping month."""
    return float(ic.mean() / ic.std() * np.sqrt(len(ic) / 21))


def _book_to_market(market) -> pd.DataFrame:
    """Book equity over market value, using each quarter only from the day it was filed."""
    dates = market.prices.index
    out = {}
    for ticker, fund in market.fundamentals.items():
        known = fund.set_index("filed")[["book_equity", "shares_restated"]].reindex(dates, method="ffill")
        out[ticker] = known["book_equity"] / (market.prices["Close"][ticker] * known["shares_restated"])
    return pd.DataFrame(out)


def test_the_planted_predictability_is_there_and_standard_factors_find_it():
    """What the docstring promises: a pipeline has something real to find."""
    tickers = [f"P{i:03d}" for i in range(120)]
    window = dict(start="2019-01-01", end="2024-12-31", seed=4)

    # Defaults: an investor who knew the model would forecast well; price momentum points the right way.
    market = simulate_equity_market(tickers, **window)
    log_price = np.log(market.prices["Adj Close"][tickers])
    truth = _monthly_ic(market.truth["expected_return"].unstack(), log_price)
    assert truth.mean() > 0.10 and _t_stat(truth) > 6.0
    default_momentum = _monthly_ic(log_price.shift(21) - log_price.shift(126), log_price)
    assert 0.0 < default_momentum.mean() < truth.mean()
    noise = pd.DataFrame(np.random.default_rng(0).standard_normal(log_price.shape), index=log_price.index, columns=tickers)
    assert abs(_t_stat(_monthly_ic(noise, log_price))) < 3.0

    # Momentum alone: 6-month momentum skipping the last month finds the slowly changing drift.
    trending = simulate_equity_market(tickers, value_gap_vol=0.0, **window)
    log_price = np.log(trending.prices["Adj Close"][tickers])
    momentum = _monthly_ic(log_price.shift(21) - log_price.shift(126), log_price)
    assert momentum.mean() > 0.02 and _t_stat(momentum) > 2.5

    # Value alone: book-to-market, known only from the filing date, finds the gap to fundamental value.
    reverting = simulate_equity_market(tickers, momentum_vol=0.0, **window)
    log_price = np.log(reverting.prices["Adj Close"][tickers])
    value = _monthly_ic(np.log(_book_to_market(reverting)), log_price)
    assert value.mean() > 0.015 and _t_stat(value) > 2.0

    # Neither: nothing is left to find.
    flat = simulate_equity_market(tickers, momentum_vol=0.0, value_gap_vol=0.0, **window)
    log_price = np.log(flat.prices["Adj Close"][tickers])
    assert abs(_t_stat(_monthly_ic(log_price.shift(21) - log_price.shift(126), log_price))) < 3.0
    assert abs(_t_stat(_monthly_ic(np.log(_book_to_market(flat)), log_price))) < 3.0
    assert (flat.truth["expected_return"] == 0.0).all()


def test_a_delisted_stock_stops_trading_and_an_unknown_etf_is_refused():
    market = simulate_equity_market(TICKERS[:4], "2023-01-02", "2024-06-03", seed=1, delist={"S001": "2023-09-29"})
    close = market.prices["Close"]["S001"]
    assert close.loc[:"2023-09-29"].notna().all() and close.loc["2023-10-02":].isna().all()
    assert market.fundamentals["S001"]["filed"].max() <= pd.Timestamp("2023-09-29")
    with pytest.raises(ValueError, match="Unknown synthetic ETF"):
        simulate_equity_market(TICKERS[:2], "2023-01-02", "2023-06-01", etfs=["ARKK"])
    with pytest.raises(ValueError, match="must be after start"):
        simulate_equity_market(TICKERS[:2], "2023-01-02", "2023-01-02")


def test_synthetic_yahoo_behaves_like_a_live_feed():
    yahoo = SyntheticYahoo(seed=1, today="2024-03-15", unavailable=["GONE"])
    frame = yahoo.download(["S001", "S002", "GONE", "SPY", "^IRX"], start="2023-01-02", end="2025-01-01")
    assert frame.index[-1] == pd.Timestamp("2024-03-15")       # nothing after "today"
    assert "GONE" not in frame.columns.get_level_values(1)
    assert yahoo.calls[-1]["tickers"] == ["S001", "S002", "GONE", "SPY", "^IRX"]
    assert yahoo.download("S001", start="2030-01-01").empty

    # The next day brings exactly one more row and leaves the rest alone.
    tomorrow = SyntheticYahoo(seed=1, today="2024-03-18", unavailable=["GONE"])
    again = tomorrow.download(["S001", "S002", "GONE", "SPY", "^IRX"], start="2023-01-02")
    assert len(again) == len(frame) + 1
    pd.testing.assert_frame_equal(again.loc[frame.index], frame)

    without_actions = yahoo.download(["S001"], start="2024-01-02", actions=False)
    assert "Dividends" not in without_actions.columns.get_level_values(0)


def test_synthetic_statements_follow_yahoo_limits_and_the_filing_date():
    full = SyntheticYahoo(seed=1, today="2024-03-15").Ticker("S001")
    short = SyntheticYahoo(seed=1, today="2024-03-15", statement_history="yahoo").Ticker("S001")
    assert list(full.quarterly_balance_sheet.index) == ["Ordinary Shares Number", "Stockholders Equity", "Total Assets"]
    assert list(full.income_stmt.index) == ["Net Income", "Total Revenue"]
    assert full.quarterly_income_stmt.shape[1] > 20
    assert short.quarterly_income_stmt.shape[1] == 5 and short.income_stmt.shape[1] == 4
    # Newest period first, and the quarter that ended on 31 December is public (filed 9 February).
    columns = list(short.quarterly_balance_sheet.columns)
    assert columns == sorted(columns, reverse=True) and columns[0] == pd.Timestamp("2023-12-31")
    # Annual income is the sum of its four quarters.
    quarters = full.quarterly_income_stmt.loc["Net Income"]
    year = quarters[(quarters.index > "2022-12-31") & (quarters.index <= "2023-12-31")].sum()
    assert full.income_stmt.loc["Net Income", pd.Timestamp("2023-12-31")] == pytest.approx(year)
    # A quarter is not served before it was filed.
    earlier = SyntheticYahoo(seed=1, today="2024-02-01").Ticker("S001")
    assert earlier.quarterly_balance_sheet.columns[0] == pd.Timestamp("2023-09-30")
    assert SyntheticYahoo(seed=1, today="2024-03-15").Ticker("SPY").balance_sheet.empty
    with pytest.raises(ValueError, match="statement_history"):
        SyntheticYahoo(statement_history="everything")


def test_synthetic_yahoo_plugs_into_the_price_loader(monkeypatch):
    """The data layer's Yahoo loader runs unchanged on the simulation, survivorship audit included."""
    yahoo = SyntheticYahoo(seed=2, today="2024-06-28", unavailable=["DEAD"], delist={"FADE": "2023-08-31"})
    monkeypatch.setitem(sys.modules, "yfinance", yahoo)
    universe = PointInTimeUniverse.from_intervals(
        pd.DataFrame({
            "id": ["S001", "S002", "FADE", "DEAD"],
            "start": ["2023-01-02"] * 4,
            "end": [None, None, "2023-09-01", "2023-06-01"],
        }),
        name="simulated index",
    )
    with pytest.warns(SurvivorshipBiasWarning, match="1 of 2 departed"):
        panel = fetch_yfinance_prices(["S001", "S002", "FADE", "DEAD"], start="2023-01-02", universe=universe)
    assert set(panel.index.get_level_values(1)) == {"S001", "S002", "FADE"}
    assert panel.attrs["missing_tickers"] == ["DEAD"]
    assert panel.xs("FADE", level=1).index.max() == pd.Timestamp("2023-08-31")


def test_a_ticker_dropped_by_a_parallel_download_is_fetched_again(monkeypatch):
    """yfinance sometimes loses a live ticker when its download threads collide; that must not look like a delisting."""
    yahoo = SyntheticYahoo(seed=4, today="2024-06-28")
    calls = []

    class FlakyYahoo:
        @staticmethod
        def download(tickers, **kwargs):
            names = [tickers] if isinstance(tickers, str) else list(tickers)
            calls.append((tuple(names), kwargs.get("threads")))
            frame = yahoo.download(names, **kwargs)
            if kwargs.get("threads", True) and "AAA" in names:
                frame.loc[:, frame.columns.get_level_values(1) == "AAA"] = np.nan
            return frame

    monkeypatch.setitem(sys.modules, "yfinance", FlakyYahoo)
    panel = fetch_yfinance_prices(["AAA", "BBB"], "2023-01-02", "2024-06-28", on_bias="ignore")
    assert set(panel.index.get_level_values(1)) == {"AAA", "BBB"} and panel.attrs["missing_tickers"] == []
    assert calls == [(("AAA", "BBB"), True), (("AAA",), False)]
    direct = fetch_yfinance_prices(["AAA", "BBB"], "2023-01-02", "2024-06-28", on_bias="ignore", threads=False)
    pd.testing.assert_frame_equal(panel, direct)

    calls.clear()
    partial = fetch_yfinance_prices(["AAA", "BBB"], "2023-01-02", "2024-06-28", on_bias="ignore", retry_missing=False)
    assert partial.attrs["missing_tickers"] == ["AAA"] and len(calls) == 1
