"""
Offline tests of the Eurozone run of ``examples/equities_etf_end_to_end_yfinance.py`` (``--market eurozone``)
and of its entry script ``examples/equities_etf_end_to_end_eurozone.py``.

They pin down what differs from the US run: several exchanges with their own holidays, a risk-free
rate that comes from the ECB and may be negative, accounts in another currency, slower and half-yearly
reporting, purchase taxes, and a daily report that keeps its own history.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import re
import sys
import urllib.error
import urllib.parse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factorlab.data import EUROZONE_LARGE_CAP, US_LARGE_CAP
from factorlab.data.sources import EcbClient
from factorlab.data.sources._http import HttpClient
from factorlab.data.sources.synthetic import simulate_equity_market
from factorlab.data.universe import SurvivorshipBiasWarning

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
# Seven exchanges, two companies that report in dollars (TTE.PA, ABI.BR), six that pay a purchase tax
EQUITIES = (
    "SAP.DE", "SIE.DE", "ALV.DE", "BAS.DE", "DTE.DE", "MUV2.DE", "ENEL.MI", "ISP.MI", "NOKIA.HE",
    "MC.PA", "TTE.PA", "AIR.PA", "SAN.PA", "ASML.AS", "ABI.BR", "ITX.MC",
)
TODAY = "2026-12-11"
SLEEVES = ["sleeve_momentum", "sleeve_value", "sleeve_carry", "sleeve_quality", "sleeve_low_risk", "sleeve_reversal"]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def example():
    return _load("equities_etf_end_to_end_yfinance")


def _yahoo(example, today=TODAY, **kwargs):
    kwargs.setdefault("split_tickers", {})
    return example.offline_market("eurozone", seed=3, today=today, **kwargs)


def _fetch(example, yahoo=None, **kwargs):
    kwargs.setdefault("as_of", TODAY)
    kwargs.setdefault("start", "2023-01-02")
    kwargs.setdefault("on_bias", "ignore")
    kwargs.setdefault("market", "eurozone")
    return example.fetch_yfinance_equities_and_macro_factors(
        equities=kwargs.pop("equities", EQUITIES), yf_module=yahoo or _yahoo(example), **kwargs
    )


@pytest.fixture(scope="module")
def fetched(example):
    yahoo = _yahoo(example)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        panel, factor_bench, bench_ret, rf_annual = _fetch(example, yahoo)
    return {"panel": panel, "factor_bench": factor_bench, "bench_ret": bench_ret, "rf_annual": rf_annual,
            "yahoo": yahoo, "warnings": [str(w.message) for w in caught]}


# ---------------------------------------------------------------- the panel


def test_the_panel_is_built_from_the_eurozone_definition(example, fetched):
    panel, factor_bench, bench_ret = fetched["panel"], fetched["factor_bench"], fetched["bench_ret"]
    assert set(panel.index.get_level_values(1)) == set(EQUITIES)
    assert panel.attrs["market"] == "eurozone" and panel.attrs["simulated"] is True
    assert panel.attrs["fundamentals_source"] == "yfinance"
    assert panel.attrs["risk_free_source"] == "euro short-term rate (ECB) (simulated)"

    # every stock carries today's sector and country, read from the market definition
    labels = panel.groupby(level=1)[["sector", "country"]].agg(lambda col: col.unique().tolist())
    assert labels.loc["ASML.AS"].tolist() == [["Tech"], ["Netherlands"]]
    assert labels.loc["ENEL.MI"].tolist() == [["Utilities"], ["Italy"]]
    assert panel["country"].nunique() == 7 and not panel[["sector", "country"]].isna().any().any()

    # the same factor names as the US run, built from the funds of the definition
    assert list(factor_bench.columns) == list(EUROZONE_LARGE_CAP.style_legs) == ["MKT_RF", "SMB", "HML", "MOM", "BAB", "QUAL", "TERM"]
    assert bench_ret.name == "EXW1.DE" and factor_bench.notna().iloc[1:].all().all()
    asked = {symbol for call in fetched["yahoo"].calls for symbol in call["tickers"]}
    assert {*EUROZONE_LARGE_CAP.funds, "EURUSD=X", "EURO-SHORT-TERM-RATE"} <= asked
    assert not {"SPY", "IWM", "TLT"} & asked                               # no US fund is downloaded
    assert (panel["short_borrow_rate"] == EUROZONE_LARGE_CAP.short_borrow_rate / 252.0).all()


def test_trading_days_are_the_days_most_exchanges_were_open(example, fetched):
    panel = fetched["panel"]
    days = panel.index.get_level_values(0).unique()
    calendar = panel.attrs["calendar"]
    assert calendar["rule"] == "at least 75% of the stocks traded" and calendar["n_days"] == len(days)

    # 24 and 31 December: Frankfurt, Milan and Helsinki are closed, 9 of 16 stocks have no bar -> not a trading day
    for year in (2024, 2025):                                               # in 2023 both fell on a Sunday
        assert pd.Timestamp(f"{year}-12-24") not in days and pd.Timestamp(f"{year}-12-31") not in days
    assert calendar["thin_days_dropped"] == 4 and calendar["last_thin_days"] == ["2024-12-31", "2025-12-24", "2025-12-31"]

    # 15 August: only Milan is closed. The day stays, the two Italian stocks have no row, nothing is filled in.
    assumption = pd.Timestamp("2025-08-15")
    assert assumption in days
    present = set(panel.xs(assumption, level=0).index)
    assert present == set(EQUITIES) - {"ENEL.MI", "ISP.MI"}
    assert pd.Timestamp("2025-12-05") in days and "NOKIA.HE" in set(panel.xs(pd.Timestamp("2025-12-05"), level=0).index)
    epiphany = pd.Timestamp("2026-01-06")
    assert epiphany in days and set(panel.xs(epiphany, level=0).index) == set(EQUITIES) - {"NOKIA.HE"}
    counted = len(days) * len(EQUITIES) - len(panel)
    assert calendar["missing_bars"] == counted > 0

    # the return over a closed day is carried by the next bar, not lost
    enel = panel.xs("ENEL.MI", level=1)["close"]
    before, after = enel.index[enel.index < assumption][-1], enel.index[enel.index > assumption][0]
    assert (after - before).days >= 4 and np.isfinite(enel.loc[after] / enel.loc[before])


def test_the_calendar_rule_on_a_small_table(example):
    days = pd.bdate_range("2025-01-06", periods=30)
    close = pd.DataFrame(10.0, index=days, columns=list("ABCDE"))
    close.loc[days[:10], "E"] = np.nan                                     # E lists on day 10: not counted before its first bar
    close.loc[days[20]:, "C"] = np.nan                                     # C stopped trading two weeks ago: no longer listed
    close.loc[days[3], "A"] = np.nan                                       # 3 of the 4 listed trade (75%): the day stays
    close.loc[days[5], ["A", "B"]] = np.nan                                # 2 of 4: the day goes
    close.loc[days[12], "A"] = np.nan                                      # 4 of 5: stays
    close.loc[days[14], ["A", "B"]] = np.nan                               # 3 of 5: goes
    close.loc[days[25], "A"] = np.nan                                      # 3 of the 4 still listed: stays
    benchmark = pd.Series(100.0, index=days.delete(16))                    # the fund lacks one bar
    kept, notes = example._trading_calendar(EUROZONE_LARGE_CAP, close, benchmark)
    assert all(days[i] in kept for i in (3, 12, 16, 25)) and days[5] not in kept and days[14] not in kept
    assert notes["rule"] == "at least 75% of the stocks traded" and notes["n_days"] == len(kept) == 28
    assert notes["thin_days_dropped"] == 2 and notes["last_thin_days"] == [days[5].strftime("%Y-%m-%d"), days[14].strftime("%Y-%m-%d")]
    assert notes["missing_bars"] == 3
    assert notes["benchmark_days_filled"] == 1 and notes["last_benchmark_days_filled"] == [days[16].strftime("%Y-%m-%d")]

    us_days, us_notes = example._trading_calendar(US_LARGE_CAP, close, benchmark)      # one exchange: the fund's own days
    assert us_days.equals(benchmark.index) and us_notes == {"rule": "benchmark", "n_days": 29}


def test_accounts_in_dollars_are_converted_and_nothing_else_is(example, fetched):
    panel = fetched["panel"]
    assert panel.attrs["accounts_converted"] == {"ABI.BR": "USD", "TTE.PA": "USD"}

    unconverted_market = dataclasses.replace(EUROZONE_LARGE_CAP, reporting_currency={})
    raw, *_ = _fetch(example, market=unconverted_market)
    assert "accounts_converted" not in raw.attrs
    eurusd = fetched["yahoo"].download(["EURUSD=X"], start="2023-01-02")["Close"]["EURUSD=X"]
    for column in ("pit_book_equity", "pit_earnings", "pit_revenue", "pit_total_assets"):
        in_dollars, in_euro = raw.xs("TTE.PA", level=1)[column].dropna(), panel.xs("TTE.PA", level=1)[column].dropna()
        assert len(in_euro) > 300 and in_euro.index.equals(in_dollars.index)
        np.testing.assert_allclose((in_dollars / in_euro).to_numpy(), eurusd.reindex(in_euro.index).to_numpy(), rtol=1e-9)
        pd.testing.assert_series_equal(raw.xs("SAP.DE", level=1)[column], panel.xs("SAP.DE", level=1)[column])
    # share counts and prices are never converted: the market cap is price times shares in euro
    pd.testing.assert_series_equal(raw.xs("TTE.PA", level=1)["mkt_cap"], panel.xs("TTE.PA", level=1)["mkt_cap"])

    # without an exchange rate the accounts are left unknown and the run says so
    with pytest.warns(RuntimeWarning, match=r"No exchange rate into EUR for the accounts of \['TTE.PA \(USD\)', 'ABI.BR \(USD\)'\]"):
        lost, *_ = _fetch(example, _yahoo(example, unavailable={"EURUSD=X"}))
    assert lost.xs("TTE.PA", level=1)[["pit_book_equity", "pit_earnings", "pit_revenue", "pit_total_assets"]].isna().all().all()
    assert lost.xs("TTE.PA", level=1)["mkt_cap"].notna().any() and lost.xs("SAP.DE", level=1)["pit_book_equity"].notna().any()
    assert lost.xs("SAP.DE", level=1)["pit_total_assets"].notna().any()
    # dividends are paid per share in the currency the share trades in: never converted either
    pd.testing.assert_series_equal(raw.xs("TTE.PA", level=1)["dividends"], panel.xs("TTE.PA", level=1)["dividends"])


def test_accounts_are_public_later_than_in_the_us(example, fetched):
    """Four months for annual accounts and three for interim ones, against 60 days in the US."""
    slow = fetched["panel"].xs("SAP.DE", level=1)["pit_book_equity"]
    fast, *_ = _fetch(example, filing_lag_days=60)
    fast = fast.xs("SAP.DE", level=1)["pit_book_equity"]
    changes_slow, changes_fast = slow[slow.diff().abs() > 0].index, fast[fast.diff().abs() > 0].index
    assert len(changes_slow) >= 8 and len(changes_fast) >= len(changes_slow)
    # each new figure appears about 30 days later with the 90-day interim lag than with 60 days
    shift = [(s - changes_fast[changes_fast < s][-1]).days for s in changes_slow[1:]]
    assert all(26 <= d <= 35 for d in shift), shift

    with pytest.raises(ValueError, match="needs companies that file with the US SEC"):
        _fetch(example, fundamentals="edgar")


def test_a_trailing_year_needs_four_consecutive_quarters(example):
    days = pd.bdate_range("2024-01-01", "2026-06-30")
    quarters = pd.to_datetime(["2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31", "2025-03-31"])
    statement = pd.DataFrame([[10.0, 20.0, 30.0, 40.0, 50.0]], index=["Net Income"], columns=quarters).iloc[:, ::-1]
    year = example._extract_pit_statement_series(statement, ("Net Income",), days, filing_lag_days=90, quarterly_sum_k=4)
    assert year.dropna().unique().tolist() == [100.0, 140.0]
    assert year.first_valid_index() == pd.Timestamp("2025-03-31")           # 31 December plus 90 days

    gap = statement.drop(columns=[pd.Timestamp("2024-09-30")])                # Yahoo sometimes misses a quarter
    assert example._extract_pit_statement_series(gap, ("Net Income",), days, quarterly_sum_k=4).isna().all()
    half_years = pd.DataFrame(
        [[60.0, 70.0, 80.0, 90.0]], index=["Net Income"],
        columns=pd.to_datetime(["2023-06-30", "2023-12-31", "2024-06-30", "2024-12-31"]),
    )                                                                         # half-year reporters: four rows span two years
    assert example._extract_pit_statement_series(half_years, ("Net Income",), days, quarterly_sum_k=4).isna().all()
    short = statement.iloc[:, :2]                                             # two quarters are not a year
    assert example._extract_pit_statement_series(short, ("Net Income",), days, quarterly_sum_k=4).isna().all()
    # a level, not a flow: the latest value, no sum
    level = example._extract_pit_statement_series(gap, ("Net Income",), days, filing_lag_days=90)
    assert level.dropna().iloc[-1] == 50.0


# ---------------------------------------------------------------- the risk-free rate


class _Portal:
    """The ECB Data Portal for one series: a rate of -0.5% until June 2024 and 2.4% after."""

    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0

    def __call__(self, url, headers, timeout):
        self.calls += 1
        if self.fail:
            raise urllib.error.URLError("portal unreachable")
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        days = pd.bdate_range(query["startPeriod"], query.get("endPeriod", TODAY))
        rows = [f"EST.B.EU000A2X2A25.WT,B,EU000A2X2A25,WT,{d:%Y-%m-%d},{-0.5 if d < pd.Timestamp('2024-06-03') else 2.4}" for d in days]
        return ("KEY,FREQ,BENCHMARK_ITEM,DATA_TYPE_EST,TIME_PERIOD,OBS_VALUE\n" + "\n".join(rows) + "\n").encode()


def _ecb(fail=False):
    portal = _Portal(fail)
    return EcbClient(http=HttpClient(user_agent="factorlab-tests", cache_dir=False, backoff=0.0, max_retries=1, transport=portal)), portal


def _prices_for_rate(days):
    sim = simulate_equity_market(["SAP.DE"], days[0], days[-1], seed=2, split_tickers={}, etfs=["EXW1.DE", "XEON.DE"],
                                 rates=["EURO-SHORT-TERM-RATE"])
    return sim.prices["Close"], sim.prices["Adj Close"]


def test_the_euro_rate_comes_from_the_ecb_and_stays_negative(example):
    days = pd.bdate_range("2024-01-02", "2024-12-20")
    close, adjusted = _prices_for_rate(days)
    client, portal = _ecb()
    rate, source = example._risk_free_annual_rate(EUROZONE_LARGE_CAP, close, adjusted, days, simulated=False, ecb=client)
    assert source == "euro short-term rate (ECB)" and portal.calls == 1 and rate.name == "rf_annual" and rate.index.equals(days)
    assert rate.loc["2024-03-01"] == pytest.approx(-0.005)                     # not clipped at zero
    assert rate.loc["2024-06-03"] == pytest.approx(-0.005)                     # the rate fixed for 3 June is published on the 4th
    assert rate.loc["2024-06-04"] == pytest.approx(0.024) and rate.notna().all()

    # the US definition keeps its floor at zero and never asks the ECB
    us_close = pd.DataFrame({"^IRX": np.linspace(-0.2, 5.0, len(days))}, index=days)
    us_rate, us_source = example._risk_free_annual_rate(US_LARGE_CAP, us_close, us_close, days, simulated=False, ecb=client)
    assert us_rate.min() == 0.0 and us_rate.max() == pytest.approx(0.05) and portal.calls == 1
    assert us_source == US_LARGE_CAP.risk_free_label


def test_when_the_ecb_is_down_the_rate_falls_back_and_says_so(example):
    days = pd.bdate_range("2024-01-02", "2024-12-20")
    close, adjusted = _prices_for_rate(days)
    true_rate = close["EURO-SHORT-TERM-RATE"] / 100.0
    client, portal = _ecb(fail=True)
    with pytest.warns(RuntimeWarning, match="could not be read .* taken from the\\s+return of XEON.DE"):
        rate, source = example._risk_free_annual_rate(EUROZONE_LARGE_CAP, close, adjusted, days, simulated=False, ecb=client)
    assert portal.calls == 1 and source.startswith("return of XEON.DE over the last three months")
    # a three-month average of a moving rate: within half a point of it once the window is full
    error = (rate - true_rate.reindex(days)).iloc[80:].dropna().abs()
    assert rate.notna().all() and len(error) > 150 and error.max() < 0.005 and error.mean() < 0.002

    with pytest.warns(RuntimeWarning, match="XEON.DE has no\\s+prices: the risk-free rate is set to a flat 2% a year"):
        flat, source = example._risk_free_annual_rate(
            EUROZONE_LARGE_CAP, close.drop(columns="XEON.DE"), adjusted.drop(columns="XEON.DE"), days, simulated=False, ecb=client
        )
    assert (flat == 0.02).all() and source == "flat 2% a year (no data)"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_fallback_rate_is_not_read_off_a_few_daily_returns(example, seed):
    # A fund that accrues 1.9% a year and trades a basis point around its value, as XEON.DE does on Xetra. One
    # daily return of it is that noise and not a rate: in a live run in which the ECB did not answer, the mean of
    # the first two returns of January 2023 read 4.7% a year
    days = pd.bdate_range("2023-01-02", "2023-12-29")
    value = 136.60 * 1.019 ** (np.arange(len(days)) / 252.0)
    traded = np.round(value * (1.0 + 0.8e-4 * np.random.default_rng(seed).standard_normal(len(days))), 2)
    prices = pd.DataFrame({"XEON.DE": traded}, index=days)
    client, _ = _ecb(fail=True)
    with pytest.warns(RuntimeWarning, match="could not be read"):
        rate, source = example._risk_free_annual_rate(EUROZONE_LARGE_CAP, prices, prices, days, simulated=False, ecb=client)
    assert source.startswith("return of XEON.DE") and rate.notna().all() and rate.index.equals(days)
    assert (rate - 0.019).abs().max() < 0.005                                  # every day within half a point
    assert rate.iloc[:22].nunique() == 1 and rate.iloc[:23].nunique() == 2     # the first month shows its own accrual

    # a fund with less than a month of prices gives no rate: the flat default, and a warning that says so
    short = prices.copy()
    short.loc[days[15]:] = np.nan
    with pytest.warns(RuntimeWarning, match="XEON.DE has no\\s+prices: the risk-free rate is set to a flat 2% a year"):
        flat, source = example._risk_free_annual_rate(EUROZONE_LARGE_CAP, short, short, days, simulated=False, ecb=client)
    assert (flat == 0.02).all() and source == "flat 2% a year (no data)"


# ---------------------------------------------------------------- cache and survivorship


def test_each_market_has_its_own_cache_files(example, tmp_path):
    yahoo = _yahoo(example)
    first, *_ = _fetch(example, yahoo, cache_dir=str(tmp_path))
    assert {p.name for p in tmp_path.iterdir()} == {
        "yf_eurozone_equity_panel.csv.gz", "yf_eurozone_style_factors.csv.gz", "yf_eurozone_cache_meta.json",
    }
    downloads = len(yahoo.calls)
    again, factor_bench, bench_ret, rf_annual = _fetch(example, yahoo, cache_dir=str(tmp_path))
    assert len(yahoo.calls) == downloads                                    # served from the cache
    pd.testing.assert_frame_equal(again, first, check_freq=False)
    assert bench_ret.name == "EXW1.DE" and again.attrs["calendar"] == first.attrs["calendar"]
    assert again.attrs["accounts_converted"] == first.attrs["accounts_converted"] and again.attrs["market"] == "eurozone"
    assert again["sector"].tolist() == first["sector"].tolist()

    # a US run in the same folder writes its own files and does not read the Eurozone ones
    us_yahoo = example.offline_market("us", seed=3, today=TODAY, split_tickers={})
    us_panel, *_ = example.fetch_yfinance_equities_and_macro_factors(
        equities=("AAPL", "MSFT", "JPM", "XOM"), start="2023-01-02", as_of=TODAY, on_bias="ignore",
        yf_module=us_yahoo, cache_dir=str(tmp_path),
    )
    assert len(us_yahoo.calls) > 0 and set(us_panel.index.get_level_values(1)) == {"AAPL", "MSFT", "JPM", "XOM"}
    assert {"yf_equity_panel.csv.gz", "yf_eurozone_equity_panel.csv.gz"} <= {p.name for p in tmp_path.iterdir()}


def test_the_member_list_of_today_is_flagged_as_survivor_only(example, fetched):
    audit = fetched["panel"].attrs["survivorship"]
    assert audit.severity == "high"
    assert fetched["panel"].attrs["universe"] == "fixed ticker list"        # 16 chosen names, not the index list
    with pytest.warns(SurvivorshipBiasWarning):
        _fetch(example, on_bias="warn")


# ---------------------------------------------------------------- carried scores


def test_scores_are_carried_over_a_closed_exchange_and_returns_are_not(example):
    days = pd.bdate_range("2025-08-11", periods=8)
    index = pd.MultiIndex.from_product([days, ["ENEL.MI", "SAP.DE", "GONE.PA"]], names=["date", "ticker"])
    frame = pd.DataFrame({"score": np.arange(len(index), dtype=float), "ret": 0.01, "fwd_ret_21": 0.02}, index=index)
    frame = frame.drop([(days[2], "ENEL.MI")])                               # Milan closed one day
    frame = frame.drop([(d, "GONE.PA") for d in days[3:]])                   # a stock that stops trading for good
    out, added = example.carry_scores_over_closed_exchanges(frame, ["score"], limit=3)
    assert (days[2], "ENEL.MI") in added and out.loc[(days[2], "ENEL.MI"), "score"] == frame.loc[(days[1], "ENEL.MI"), "score"]
    assert np.isnan(out.loc[(days[2], "ENEL.MI"), "ret"]) and np.isnan(out.loc[(days[2], "ENEL.MI"), "fwd_ret_21"])
    gone = [d for d, t in added if t == "GONE.PA"]
    assert gone == list(days[3:6])                                           # carried three days, then it leaves
    assert len(added) == 4 and out.index.is_monotonic_increasing and len(out) == len(frame) + 4
    pd.testing.assert_frame_equal(out.loc[frame.index], frame)               # the original rows are untouched

    same, none_added = example.carry_scores_over_closed_exchanges(out.loc[frame.index].iloc[:6], ["score"])
    assert len(none_added) == 0 and same.shape == (6, 3)


# ---------------------------------------------------------------- the whole example


def test_the_whole_eurozone_example_runs_offline(example, tmp_path, capsys):
    """All eleven stages on the simulated market, as `--market eurozone --offline --report-dir ...` runs them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = example.run_end_to_end_yfinance_showcase(
            equities=EQUITIES,
            start="2023-01-02",
            eval_start="2025-01-02",
            output_dir=str(tmp_path / "charts"),
            cache_dir=str(tmp_path / "cache"),
            verbose=True,
            yf_module=_yahoo(example, statement_history="yahoo"),
            as_of=TODAY,
            report_dir=str(tmp_path / "report"),
            market="eurozone",
        )
    printed = capsys.readouterr().out
    assert "SIMULATED DATA - NOT MARKET PRICES" in printed and "Survivorship audit: HIGH" in printed
    assert "Eurozone" in printed and "euro short-term rate (ECB) (simulated)" in printed
    assert "Purchase taxes charged on 6 stocks (0.2% to 0.4% of each buy)" in printed
    assert "S&P" not in printed and "SPY" not in printed and "$" not in printed      # nothing American is left in the printout

    assert out["market"] == "eurozone" and out["benchmark_ret"] is out["spy_ret"] and out["benchmark_ret"].name == "EXW1.DE"
    panel = out["panel"]
    assert panel.index.get_level_values(0).max() == pd.Timestamp(TODAY)
    assert set(panel.index.get_level_values(1)) == set(EQUITIES)
    latest = panel.xs(pd.Timestamp(TODAY), level=0)
    assert latest["composite_alpha"].notna().all() and latest["signal"].notna().sum() >= len(EQUITIES) - 3

    stage8 = out["stage8_backtesting"]
    returns = stage8["returns_matrix"]
    assert returns.shape[1] == 15 and returns.index.max() == pd.Timestamp(TODAY) and np.isfinite(returns.to_numpy()).all()
    assert stage8["purchase_tax"] == {
        "ENEL.MI": 0.002, "ISP.MI": 0.002, "ITX.MC": 0.002, "MC.PA": 0.004, "SAN.PA": 0.004, "TTE.PA": 0.004,
    }
    table = out["stage9_analytics"]["performance_table"]
    assert "EUROSTOXX50_Benchmark" in table.index and "SPY_Benchmark" not in table.index
    assert "TotalTCost(€)" in table.columns
    assert np.isfinite(table.loc[returns.columns, ["CAGR", "AnnVol", "Sharpe", "MaxDD"]].to_numpy()).all()
    charts = [Path(p) for p in out["stage10_charts"]]
    assert len(charts) == 20 and all(p.is_file() and p.stat().st_size > 5_000 for p in charts)
    assert {"01_equity_curves_vs_benchmark.png", "20_factor_risk_sources.png"} <= {p.name for p in charts}

    # Stage 7: sixteen stocks in seven countries carry the market, Germany against the rest, and three styles
    risk = out["stage7_risk"]["factor_risk_model"]
    info = risk["structure"]
    assert info["n_names"] == 16 and info["max_free_factors"] == 5 and info["left_out"]["sectors"] == "no sector has 5 stocks"
    assert info["groups"]["country"]["labels"] == ["Germany", "Other countries"]
    assert info["groups"]["country"]["names"] == {"Other countries": 10, "Germany": 6}
    assert info["groups"]["country"]["pooled"] == ["Belgium", "Finland", "France", "Italy", "Netherlands", "Spain"]
    assert list(risk["model"].factors_) == ["market", "Germany", "Other countries", *info["styles"]] and len(info["styles"]) == 3
    comparison = out["stage7_risk"]["covariance_comparison"]
    assert comparison.index[-1] == "FactorRiskModel" and comparison.loc["FactorRiskModel", "MinEig"] > 0.0
    split = risk["risk_decomposition"]
    assert list(split.columns[:5]) == ["predicted_vol", "Market", "Countries", "Styles", "Stock-specific"]
    assert np.allclose(split[["Market", "Countries", "Styles", "Stock-specific"]].astype(float).sum(axis=1), 1.0)
    assert "Structural Factor Risk Model: 6 factors for 16 stocks (market, 2 countries, 3 styles)" in printed
    assert "Countries: Germany (6), Other countries (10: Belgium, Finland, France, Italy, Netherlands, Spain)" in printed

    monitor = out["stage11_signal_monitor"]
    report = monitor["report"]
    assert report.as_of == TODAY and report.previous_as_of is None and set(report.snapshot.index) == set(EQUITIES)
    warned = [item["text"] for item in report.news if item["level"] == "warning"]
    assert len(warned) == 2 and warned[0].startswith("SIMULATED DATA") and warned[1].startswith("Survivor-only universe")
    notes = " ".join(report.notes)
    assert "Market: Eurozone large caps (EURO STOXX 50), prices in EUR. Benchmark: EURO STOXX 50 (EXW1.DE)" in notes
    assert "converted to EUR at the day's exchange rate: ABI.BR (USD), TTE.PA (USD)" in notes
    assert "Trading days: at least 75% of the stocks traded. 4 days" in notes
    assert "taken as public 120 days after a fiscal year ends and 90 days after an interim period" in notes
    page = Path(monitor["paths"]["html"]).read_text(encoding="utf-8")
    assert "FactorLab daily signal report: Eurozone (simulated data)" in page and page.count("data:image/png;base64,") == 6
    text = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", page)
    assert "EURO STOXX 50" in text and "SPY" not in text and "S&amp;P" not in text
    # the risk of the long-short portfolio, with the model's groups named as the example names them
    assert report.risk["volatility"] == pytest.approx(split.loc["Long-short on composite_alpha", "predicted_vol"], abs=1e-6)
    assert report.risk["source_names"] == {"market": "Market", "country": "Countries", "style": "Styles", "specific": "Stock-specific"}
    assert "<h2>Risk of the long-short portfolio</h2>" in text and "Countries" in text and "Industries" not in text


def test_the_daily_run_on_a_day_milan_is_closed(example, tmp_path):
    """`--daily` on 14, 15 and 18 August 2025. On the 15th the Italian stocks have no bar."""
    report_dir, cache_dir = tmp_path / "reports", tmp_path / "cache"

    def run(today: str):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return example.run_end_to_end_yfinance_showcase(
                equities=EQUITIES, start="2023-01-02", eval_start="2025-01-02", cache_dir=str(cache_dir), verbose=False,
                yf_module=_yahoo(example, today=today), as_of=today, report_dir=str(report_dir), daily=True, market="eurozone",
            )

    first = run("2025-08-14")
    assert first["stage6_learning"] is None and first["stage8_backtesting"] is None and first["stage10_charts"] == []
    thursday = first["stage11_signal_monitor"]["report"]
    assert thursday.as_of == "2025-08-14" and thursday.previous_as_of is None
    assert not any("No bar on" in note for note in thursday.notes)

    second = run("2025-08-15")
    panel = second["panel"]
    on_the_day = set(panel.xs(pd.Timestamp("2025-08-15"), level=0).index)
    assert on_the_day == set(EQUITIES) - {"ENEL.MI", "ISP.MI"}                         # the panel itself is not filled in
    friday = second["stage11_signal_monitor"]["report"]
    assert friday.as_of == "2025-08-15" and friday.previous_as_of == "2025-08-14"
    # ... but the report still ranks them, on the scores of their latest bar, and says why
    assert set(friday.snapshot.index) == set(EQUITIES)
    for name in ("ENEL.MI", "ISP.MI"):
        assert friday.snapshot.loc[name, "score"] == pytest.approx(thursday.snapshot.loc[name, "score"], abs=1e-12)
    remark = [note for note in friday.notes if note.startswith("No bar on 2025-08-15")]
    assert remark == [
        "No bar on 2025-08-15 for 2 stocks (ENEL.MI, ISP.MI): Borsa Italiana did not trade. They keep the scores of their latest bar."
    ]
    assert not any(item["kind"] == "revision" for item in friday.news)
    # One of the two is held short. A stock without a bar keeps its place in the risk model for three bars
    # (`holiday_bars`), so the risk of the whole portfolio is today's forecast and nothing is left out or announced.
    assert {"ENEL.MI", "ISP.MI"} & (set(friday.summary["long"]) | set(friday.summary["short"])) == {"ENEL.MI"}
    assert thursday.risk["date"] == "2025-08-14" and thursday.risk["uncovered"] == []
    assert friday.risk["date"] == "2025-08-15" and friday.risk["uncovered"] == [] and friday.risk["n_short"] == 3
    risk_news = [item for item in friday.news if item["kind"] == "risk"]
    assert [item["level"] for item in risk_news] == ["info"]                              # and it is not announced as a change
    assert "latest forecast" not in risk_news[0]["text"] and "no forecast" not in risk_news[0]["text"]
    assert friday.risk["volatility"] == pytest.approx(thursday.risk["volatility"], rel=0.10)
    fitted = second["stage7_risk"]["factor_risk_model"]
    assert fitted["model"].max_stale_bars == 3
    assert fitted["structure"]["as_of"] == pd.Timestamp("2025-08-15") and fitted["structure"]["n_names"] == 16
    assert fitted["structure"]["groups"]["country"]["names"] == {"Other countries": 10, "Germany": 6}
    table = fitted["risk_decomposition"]
    assert table.loc["Equal-weighted universe", "n_names"] == 16                         # the closed stocks stay in the universe
    # the report keeps six decimals
    assert friday.risk["volatility"] == pytest.approx(float(table.loc["Long-short on composite_alpha", "predicted_vol"]), abs=1e-6)

    monday = run("2025-08-18")
    third = monday["stage11_signal_monitor"]["report"]
    assert third.as_of == "2025-08-18" and third.previous_as_of == "2025-08-15"
    assert set(third.snapshot.index) == set(EQUITIES) and not any("No bar on" in note for note in third.notes)
    assert third.snapshot.loc["ENEL.MI", "score"] != pytest.approx(friday.snapshot.loc["ENEL.MI", "score"], abs=1e-12)
    state = example.load_signal_state(report_dir / "signal_state.json")
    assert [r["as_of"] for r in state["runs"]] == ["2025-08-14", "2025-08-15", "2025-08-18"]

    # Replaying the closed day from the later panel gives the same ranking: the carried scores hold nothing from later days
    replay = example.run_signal_monitor_stage(
        monday["panel"], SLEEVES, monday["stage7_risk"], monday["spy_ret"], str(tmp_path / "replay"),
        data_notes=monday["data_notes"], as_of="2025-08-15",
    )["report"]
    assert replay.as_of == "2025-08-15" and replay.summary["long"] == friday.summary["long"]
    assert replay.summary["scores"] == pytest.approx(friday.summary["scores"], abs=1e-6)
    assert third.risk["date"] == "2025-08-18" and [item["level"] for item in third.news if item["kind"] == "risk"] == ["info"]
    assert replay.risk["date"] == "2025-08-15" and replay.risk["volatility"] == pytest.approx(friday.risk["volatility"], rel=1e-6)


# ---------------------------------------------------------------- the Eurozone script


def test_the_eurozone_script_runs_the_index_members_into_their_own_report_folder(example, tmp_path, monkeypatch):
    script = _load("equities_etf_end_to_end_eurozone")
    assert script.load_showcase() is example
    monkeypatch.chdir(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = script.run_end_to_end_eurozone_showcase(
            start="2024-01-02", eval_start="2025-06-02", verbose=False, daily=True, as_of=TODAY,
            yf_module=example.offline_market("eurozone", seed=3, today=TODAY, split_tickers={}),
        )
    assert out["market"] == "eurozone"
    assert set(out["panel"].index.get_level_values(1)) == set(EUROZONE_LARGE_CAP.tickers)   # the 50 members by default
    assert out["data_notes"]["universe"] == "EURO STOXX 50 members on 2026-12-13 (fixed list)"
    report = out["stage11_signal_monitor"]["report"]
    assert len(report.snapshot) == 50
    # fifty stocks carry sectors, countries and styles; the report names the model's groups as the example does
    info = out["stage7_risk"]["factor_risk_model"]["structure"]
    assert info["n_names"] == 50 and info["n_free_factors"] == info["max_free_factors"] == 16
    assert {"Financials", "Other sectors"} <= set(info["groups"]["industry"]["labels"])
    assert {"France", "Germany", "Other countries"} <= set(info["groups"]["country"]["labels"])
    assert set(report.risk["sources"]) == {"market", "industry", "country", "style", "specific"}
    assert report.risk["source_names"]["industry"] == "Sectors" and report.risk["n_long"] == 10 and report.risk["n_short"] == 10
    assert sum(report.risk["sources"].values()) == pytest.approx(1.0, abs=1e-5) and abs(report.risk["sources"]["market"]) < 1e-6
    warned = [item["text"] for item in report.news if item["level"] == "warning"]
    assert warned[1].startswith("Survivor-only universe: the stocks are the EURO STOXX 50 members on 2026-12-13")
    assert "Companies that left the index before that date are missing" in warned[1]
    # a daily run without --report-dir: the Eurozone history is kept apart from the US one
    assert (tmp_path / "factorlab_reports_eurozone" / "latest.html").is_file()
    assert (tmp_path / "factorlab_reports_eurozone" / "signal_state.json").is_file()
    assert not (tmp_path / "factorlab_reports").exists()


def test_the_command_line_picks_the_market(example, monkeypatch):
    script = _load("equities_etf_end_to_end_eurozone")
    seen = []
    monkeypatch.setattr(example, "run_end_to_end_yfinance_showcase", lambda **kwargs: seen.append(kwargs))

    script.main(["--daily", "--offline", "--seed", "5"])
    assert seen[-1]["market"] is EUROZONE_LARGE_CAP and seen[-1]["equities"] == EUROZONE_LARGE_CAP.tickers
    assert seen[-1]["daily"] is True and seen[-1]["report_dir"] is None and seen[-1]["yf_module"].seed == 5
    assert set(seen[-1]["yf_module"].simulation["holidays"]) == {"DE", "MI", "HE"}     # the simulated market has the closures

    script.main(["--tickers", "asml.as, sap.de", "--cache-dir", "somewhere"])
    assert seen[-1]["equities"] == ("ASML.AS", "SAP.DE") and seen[-1]["yf_module"] is None and seen[-1]["cache_dir"] == "somewhere"

    example.main(["--offline"])                                                        # the main script: the US by default
    assert seen[-1]["market"] is US_LARGE_CAP and seen[-1]["equities"] == US_LARGE_CAP.tickers
    assert "holidays" not in seen[-1]["yf_module"].simulation
    example.main(["--market", "eurozone", "--score", "signal"])
    assert seen[-1]["market"] is EUROZONE_LARGE_CAP and seen[-1]["score"] == "signal"
    with pytest.raises(SystemExit):
        example.main(["--market", "japan"])
