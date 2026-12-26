"""
Tests of ``examples/short_selling_factors_real_prices.py`` without network: the whole study on a simulated market, the
verdict on a planted effect, and what an investor who only buys gets, on a case small enough to work out by hand.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factorlab.factors.library.equity import EQUITY_FACTORS, simulate_equity_panel

EXAMPLE_FILE = Path(__file__).resolve().parents[1] / "examples" / "short_selling_factors_real_prices.py"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("short_selling_factors_real_prices", EXAMPLE_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["short_selling_factors_real_prices"] = module
    spec.loader.exec_module(module)
    return module


def test_the_offline_study_runs_and_finds_nothing_in_noise(example, tmp_path):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        out = example.main(["--offline", "--n-boot", "1000", "--save", str(tmp_path / "study.pkl")])
    assert list(out["interest"].index) == example.INTEREST_FACTORS and (out["interest"]["family_verdict"] == "not shown").all()
    assert set(out["volume"]) == set(example.VOLUME_FACTORS)
    assert "Main test" in printed.getvalue() and "described, not judged" in printed.getvalue()
    with open(tmp_path / "study.pkl", "rb") as handle:
        assert set(pickle.load(handle)) == set(out)


def test_the_rules_are_those_of_the_catalogue(example):
    for name in example.INTEREST_FACTORS + example.VOLUME_FACTORS:
        assert EQUITY_FACTORS[name].sign == -1 and EQUITY_FACTORS[name].theme == "shorting"
    assert {EQUITY_FACTORS[name].holding_bars for name in example.INTEREST_FACTORS} == {21}
    assert {EQUITY_FACTORS[name].holding_bars for name in example.VOLUME_FACTORS} == {5}


def test_a_planted_effect_holds_and_its_mirror_image_does_not(example):
    panel = simulate_equity_panel(n_dates=700, n_assets=80, seed=5)
    ahead = panel["ret"].groupby(level=1).transform(lambda x: x.rolling(21).sum().shift(-22))
    noise = pd.Series(np.random.default_rng(1).normal(0.0, 1.0, len(panel)), index=panel.index)
    rank = lambda x: x.groupby(level=0).rank(pct=True)
    known = pd.DataFrame({"short_interest_ratio": -(rank(ahead) + 0.5 * noise), "days_to_cover": noise,
                          "short_interest_change": rank(ahead) + 0.5 * noise})
    start = panel.index.get_level_values(0).unique()[100]
    costs = pd.Series(2.0, index=panel.index)
    table, result = example.main_test(known, panel, costs, example.INTEREST_FACTORS, start, {}, n_boot=1000)
    assert table["family_verdict"].to_dict() == {"short_interest_ratio": "holds", "days_to_cover": "not shown", "short_interest_change": "not shown"}
    row = table.loc["short_interest_ratio"]
    # the fee that takes the net return to zero: the fee charged plus what is left after it
    left = result.net_returns["short_interest_ratio"].mean() * 252
    assert row["borrow_breakeven"] == pytest.approx(30.0 + left * 1e4, rel=0.01)


def test_the_rank_correlation_has_the_delay_of_the_portfolios(example):
    panel = simulate_equity_panel(n_dates=300, n_assets=60, seed=6)
    ret, member = panel["ret"], pd.Series(True, index=panel.index)
    tomorrow = ret.groupby(level=1).shift(-1)                              # knows the next day, which nobody can trade on
    later = ret.groupby(level=1).transform(lambda x: x.rolling(5).sum().shift(-6))     # the five days after it
    factors = pd.DataFrame({"short_volume_ratio": -tomorrow, "abnormal_short_volume": -later})
    table = example.delayed_ic(factors, ret, member, panel.index.get_level_values(0)[0])
    assert abs(table.loc["short_volume_ratio", "ic"]) < 0.03 and table.loc["abnormal_short_volume", "ic"] > 0.95
    assert table.loc["abnormal_short_volume", "ic_t"] > 50


def test_a_departed_company_starts_from_its_last_day_in_the_index(example):
    days = pd.bdate_range("2024-01-01", periods=6)
    index = pd.MultiIndex.from_product([days, ["AAA", "BBB", "CCC"]], names=["date", "ticker"])
    member = pd.Series(1.0, index=index)
    member[(days[4], "BBB")] = member[(days[5], "BBB")] = 0.0
    member.loc[(slice(None), "CCC")] = 0.0
    last = example.last_member_days(member.to_frame("in_universe"))
    assert last == {"AAA": days[5], "BBB": days[3], "CCC": None}


def test_a_symbol_with_another_companys_volume_is_left_out(example, monkeypatch):
    days = pd.bdate_range("2017-10-02", "2018-04-30")
    index = pd.MultiIndex.from_product([days, ["GOOD", "WRONG"]], names=["date", "ticker"])
    panel = pd.DataFrame({"close": 10.0, "volume": 4000.0, "split_factor": 4.0, "in_universe": 1.0}, index=index)     # 1,000 shares as traded
    reports = example.trace_finra_symbols.__globals__["finra_settlement_dates"]("2017-12-29", "2018-04-15")
    table = pd.DataFrame({"short_interest": 50.0, "average_daily_volume": 1000.0, "days_to_cover": 1.0},
                         index=pd.MultiIndex.from_product([reports, ["GOOD", "WRONG"]], names=["settlement_date", "ticker"]))
    table.loc[(slice(None), "WRONG"), "average_daily_volume"] = 90.0
    seen = {}

    class Client:
        def short_interest_panel(self, start, end, symbol_history):
            return table[table.index.get_level_values(1).isin(symbol_history["ticker"])]

        def short_volume_panel(self, start, end, symbol_history):
            seen["volume for"] = list(symbol_history["ticker"])
            return pd.DataFrame({"short_volume": [], "short_total_volume": []}, index=index[:0])

    def trace(client, tickers, start, end, last_dates, former_symbols):
        seen["last dates"] = last_dates
        return pd.DataFrame({"ticker": list(tickers), "symbol": list(tickers), "first_settlement": reports[0], "last_settlement": reports[-1], "begins": "window"})

    monkeypatch.setattr(example, "trace_finra_symbols", trace)
    joined, info = example.add_short_selling(panel, Client())
    assert info["symbol_history"].set_index("ticker")["fits"].to_dict() == {"GOOD": True, "WRONG": False} and seen["volume for"] == ["GOOD"]
    assert seen["last dates"]["GOOD"] == [days[-1], days[-1]]
    late = joined.loc["2018-02-01":, "short_interest"].unstack()
    assert (late["GOOD"] == 50.0).all() and late["WRONG"].isna().all()


def test_the_size_of_effect_and_the_periods_that_the_report_names(example):
    from scipy.stats import norm
    needed = example.detectable(3)                                         # three independent tests, one of them real
    assert norm.cdf(norm.ppf(0.95 ** (1 / 3))) ** 3 == pytest.approx(0.95) and norm.sf(norm.ppf(0.95 ** (1 / 3)) - needed) == pytest.approx(0.8)
    periods = example.market_periods()
    assert list(periods)[0] == "Feb 2018-Feb 2020" and periods["Feb 2018-Feb 2020"] == ("2018-02-01", "2020-02-19")
    assert "Covid crash" in periods


def test_buying_only_is_measured_against_the_equally_weighted_members(example):
    days = pd.bdate_range("2024-01-01", periods=120)
    names = [f"A{i}" for i in range(10)]
    index = pd.MultiIndex.from_product([days, names], names=["date", "ticker"])
    shorted = np.tile(np.arange(10.0), len(days))                       # A9 is the most shorted
    ret = np.tile(np.where(np.arange(10) >= 8, -0.002, np.where(np.arange(10) < 2, 0.001, 0.0)), len(days))
    panel = pd.DataFrame({"ret": ret, "in_universe": 1}, index=index)
    out = example.without_short_selling(pd.Series(shorted, index=index), panel, pd.Series(0.0, index=index), -1, 21, days[30])
    average = (2 * -0.002 + 2 * 0.001) / 10
    assert out["least shorted"] == pytest.approx((0.001 - average) * 252)
    assert out["without the most shorted"] == pytest.approx((2 * 0.001 / 8 - average) * 252)


def test_a_saved_panel_is_read_back_with_its_dates_and_text_columns(example, tmp_path):
    panel = simulate_equity_panel(n_dates=30, n_assets=4, seed=1)[["close", "ret"]].assign(cik="0000012345", revenue_fiscal_period=pd.Timestamp("2020-03-31"))
    panel.index = panel.index.set_names(["date", "ticker"])
    panel.reset_index().to_csv(tmp_path / "panel.csv.gz", index=False)
    panel.to_pickle(tmp_path / "panel.pkl")
    for name in ("panel.csv.gz", "panel.pkl"):
        back = example.read_panel(str(tmp_path / name))
        assert back["cik"].iloc[0] == "0000012345" and back["revenue_fiscal_period"].iloc[0] == pd.Timestamp("2020-03-31")
        np.testing.assert_allclose(back["close"], panel["close"])
