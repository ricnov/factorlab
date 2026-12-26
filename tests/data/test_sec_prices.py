"""Prices of all US stocks from the SEC's fails-to-deliver files: companies behind the security numbers, one series each, splits and dividends."""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import SecInsiderClient, sec_insiders
from factorlab.data.sources._http import DataSourceError, HttpClient
from factorlab.data.sources.sec_prices import _is_common, _names_agree, _tickers, companies_of_cusips, company_prices, issuer_symbols

SESSIONS = pd.bdate_range("2020-01-01", periods=300)
A, B, C = "00000010", "00000020", "00000030"


def _fails(series: dict) -> pd.DataFrame:
    """``{(cusip, symbol, name): prices by session}`` as the files give it: the settlement date is the session after."""
    rows = []
    for (cusip, symbol, name), prices in series.items():
        for day, price in prices.dropna().items():
            rows.append((SESSIONS[SESSIONS.get_loc(day) + 1], cusip, symbol, 100.0, name, price))
    return pd.DataFrame(rows, columns=["date", "cusip", "symbol", "fails", "name", "price"])


def _walk(seed: int, start: int = 0, stop: int = 299, level: float = 50.0) -> pd.Series:
    steps = np.random.default_rng(seed).normal(0.0, 0.01, stop - start)
    return pd.Series(level * np.exp(np.cumsum(steps)), index=SESSIONS[start:stop])


def _companies(**pairs) -> pd.DataFrame:
    return pd.DataFrame({"cusip": list(pairs), "cik": list(pairs.values())}).assign(cusip=lambda t: t["cusip"].str[1:])


def test_a_dead_company_keeps_its_prices_and_dates_are_those_of_the_close():
    alive, dead = _walk(1), _walk(2, 0, 120)
    panel = company_prices(_fails({(A + "1", "LIVE", "LIVE CO"): alive, (B + "1", "DEAD", "DEAD CO"): dead}),
                           _companies(**{"_" + A + "1": "live", "_" + B + "1": "dead"}), SESSIONS)
    assert panel.index.names == ["date", "asset"]
    got = panel["close_unadj"].unstack()
    assert got["dead"].last_valid_index() == SESSIONS[119]
    np.testing.assert_allclose(got["dead"].dropna(), dead)
    np.testing.assert_allclose(got["live"].dropna(), alive)
    assert (panel["split_factor"] == 1.0).all() and np.allclose(panel["close"], panel["adj_close"])
    assert panel.attrs["prices"]["companies"] == 2


@pytest.mark.parametrize("late", [0, 3])
def test_a_split_is_put_where_the_price_steps_even_when_the_files_are_late(late):
    true = _walk(3)
    traded = true.copy()
    traded.iloc[100 + late:] /= 4.0                                              # the files show the old price for ``late`` more sessions
    splits = pd.DataFrame({"date": [SESSIONS[100], SESSIONS[200]], "ticker": ["SPL", "SPL"], "ratio": [4.0, 2.0]})
    panel = company_prices(_fails({(A + "1", "SPL", "SPLIT CO"): traded}), _companies(**{"_" + A + "1": "x"}), SESSIONS, splits=splits)
    np.testing.assert_allclose(panel["close"].to_numpy(), true.to_numpy() / 4.0)
    assert panel["split_factor"].iloc[99 + late] == 1.0 and panel["split_factor"].iloc[100 + late] == 4.0
    assert panel.attrs["prices"]["splits"] == 2 and panel.attrs["prices"]["splits placed"] == 1   # the second never happened


def test_dividends_go_back_into_the_adjusted_price():
    price = pd.Series(100.0, index=SESSIONS[:299])
    price.iloc[50:] = 98.0
    panel = company_prices(_fails({(A + "1", "DIV", "DIV CO"): price}), _companies(**{"_" + A + "1": "x"}), SESSIONS,
                           dividends=pd.DataFrame({"date": [SESSIONS[50]], "ticker": ["DIV"], "amount": [2.0]}))
    assert np.allclose(panel["adj_close"], 98.0) and panel["close"].iloc[0] == 100.0
    assert panel.attrs["prices"]["dividends"] == 1


def test_a_preferred_share_s_dividend_is_not_the_common_one_s():
    price = pd.Series(100.0, index=SESSIONS[:299])
    panel = company_prices(_fails({(A + "1", "DIVP", "DIVP CO"): price}), _companies(**{"_" + A + "1": "x"}), SESSIONS,
                           dividends=pd.DataFrame({"date": [SESSIONS[50]], "ticker": ["DIVp"], "amount": [2.0]}))
    assert np.allclose(panel["adj_close"], 100.0)


def test_two_share_classes_never_mix_and_a_new_number_continues_the_old_one():
    first, second = _walk(4, 0, 150), _walk(4, 150, 299, level=float(_walk(4, 0, 150).iloc[-1]) * 10.0)
    other = _walk(5, level=9.0)
    other.iloc[np.random.default_rng(0).random(len(other)) < 0.4] = np.nan       # the second class has fewer prices
    fails = _fails({(A + "1", "ONE", "ONE CO CL A"): first, (A + "2", "ONE", "ONE CO CL A NEW"): second, (B + "1", "ONEB", "ONE CO CL B"): other})
    pairs = _companies(**{"_" + A + "1": "one", "_" + A + "2": "one", "_" + B + "1": "one"})
    splits = pd.DataFrame({"date": [SESSIONS[150]], "ticker": ["ONE"], "ratio": [0.1]})
    panel = company_prices(fails, pairs, SESSIONS, splits=splits)
    assert set(panel["cusip"]) == {A + "1", A + "2"} and len(panel) == 299
    assert np.abs(np.diff(np.log(panel["close"].to_numpy()))).max() < 0.06
    # with the money held in each class, the other one is chosen
    size = pd.Series({A + "1": 1.0, A + "2": 1.0, B + "1": 5.0})
    assert set(company_prices(fails, pairs, SESSIONS, splits=splits, size=size)["cusip"]) == {B + "1"}


def test_a_split_goes_to_the_company_that_had_the_ticker_then():
    old, new = _walk(6, 0, 100), _walk(7, 150, 299)
    new.iloc[50:] /= 2.0
    fails = _fails({(A + "1", "TKR", "OLD CO"): old, (B + "1", "TKR", "NEW CO"): new})
    panel = company_prices(fails, _companies(**{"_" + A + "1": "old", "_" + B + "1": "new"}), SESSIONS,
                           splits=pd.DataFrame({"date": [SESSIONS[200]], "ticker": ["TKR"], "ratio": [2.0]}))
    factor = panel["split_factor"].unstack()
    assert factor["old"].max() == 1.0 and factor["new"].max() == 2.0


# ------------------------------------------------------------------------------- one investment or two, true prices or not
def test_new_shares_after_a_bankruptcy_are_another_series():
    old, new = _walk(8, 0, 100, level=0.05), _walk(9, 101, 299, level=60.0)
    fails = _fails({(A + "1", "ACIIQ", "ARCH CO"): old, (A + "2", "ARCH", "ARCH CO NEW"): new})
    panel = company_prices(fails, _companies(**{"_" + A + "1": "0001", "_" + A + "2": "0001"}), SESSIONS)
    series = panel["adj_close"].unstack()
    assert list(series.columns) == ["0001", "0001/2"] and set(panel["company"]) == {"0001"}
    assert series["0001"].last_valid_index() == SESSIONS[99] and series["0001/2"].first_valid_index() == SESSIONS[101]
    assert panel.attrs["prices"]["new series after a jump"] == 1


def test_a_crash_at_a_change_of_number_stays_in_the_series():
    panel = company_prices(_fails({(A + "1", "SPAC", "BLANK CHECK CO"): _walk(8, 0, 100, level=10.0), (A + "2", "CAR", "CAR CO"): _walk(9, 101, 299, level=2.0)}),
                           _companies(**{"_" + A + "1": "0001", "_" + A + "2": "0001"}), SESSIONS)
    series = panel["adj_close"].unstack()
    assert list(series.columns) == ["0001"] and series["0001"].iloc[-1] < 0.4 * series["0001"].iloc[0]


def test_a_company_goes_on_under_another_sec_number():
    price = _walk(10)
    fails = _fails({(A + "1", "GOOG", "GOOGLE INC"): price.iloc[:150], (B + "1", "GOOG", "ALPHABET INC"): price.iloc[150:]})
    pairs = _companies(**{"_" + A + "1": "old", "_" + B + "1": "new"})
    panel = company_prices(fails, pairs, SESSIONS)
    assert set(panel.index.get_level_values("asset")) == {"new"} and len(panel) == 299
    assert panel["company"].iloc[149] == "old" and panel["company"].iloc[150] == "new"
    assert set(company_prices(fails, pairs, SESSIONS, join_successors=False).index.get_level_values("asset")) == {"old", "new"}


def test_a_late_line_under_the_old_number_does_not_hide_the_new_one():
    price = _walk(11)
    old = price.iloc[:100].copy()
    old.loc[SESSIONS[290]] = 24.0
    fails = _fails({(A + "1", "DISCA", "DISCOVERY"): old, (B + "1", "WBD", "WARNER"): price.iloc[100:]})
    panel = company_prices(fails, _companies(**{"_" + A + "1": "x", "_" + B + "1": "x"}), SESSIONS)
    np.testing.assert_allclose(panel["close_unadj"], price)


def test_placeholders_and_single_false_prices_are_left_out():
    price = _walk(12)
    old, new = price.iloc[:100], price.iloc[100:].copy()
    new.iloc[0] = 1.0
    new.iloc[60] = 500.0
    fails = _fails({(A + "1", "FOSL", "FOSSIL"): old, (A + "2", "FOSL", "FOSSIL NEW"): new})
    panel = company_prices(fails, _companies(**{"_" + A + "1": "x", "_" + A + "2": "x"}), SESSIONS)
    np.testing.assert_allclose(panel["close_unadj"], price.drop(SESSIONS[[100, 160]]))
    assert panel.attrs["prices"]["false prices left out"] == 2


def test_prices_after_the_last_session_are_not_moved_into_it():
    price = _walk(13)
    fails = _fails({(A + "1", "ONE", "ONE CO"): price, (B + "1", "TWO", "TWO CO"): price.iloc[200:]})
    pairs = _companies(**{"_" + A + "1": "one", "_" + B + "1": "two"})
    panel = company_prices(fails, pairs, SESSIONS[:100])
    assert set(panel.index.get_level_values("asset")) == {"one"}
    np.testing.assert_allclose(panel["close_unadj"], price.iloc[:100])


def test_the_exchange_s_own_calendar_is_the_default():
    fails = pd.DataFrame({"date": pd.to_datetime(["2024-02-16", "2024-02-20", "2024-02-21"]), "cusip": A + "1", "symbol": "WMT", "name": "WALMART",
                          "price": [170.0, 171.0, 172.0]})
    panel = company_prices(fails, _companies(**{"_" + A + "1": "x"}))
    assert list(panel.index.get_level_values("date")) == list(pd.to_datetime(["2024-02-15", "2024-02-16", "2024-02-20"]))   # the 19th was a holiday


# ------------------------------------------------------------------------------------------------------- splits
def _split_panel(price: pd.Series, splits: list, dividends=None, extra=None):
    fails = _fails({(A + "1", "SPL", "SPLIT CO"): price, **(extra or {})})
    numbers = {"_" + key[0]: "x" for key in [(A + "1",), *(extra or {})]}
    table = pd.DataFrame(splits, columns=["date", "ticker", "ratio"])
    return company_prices(fails, _companies(**numbers), SESSIONS, splits=table, dividends=dividends)


@pytest.mark.parametrize("seed", range(5))
def test_two_splits_close_to_each_other_keep_their_days(seed):
    true = _walk(20 + seed)
    traded = true.copy()
    traded.iloc[100:] /= 2.0
    traded.iloc[105:] /= 3.0
    panel = _split_panel(traded, [(SESSIONS[100], "SPL", 2.0), (SESSIONS[105], "SPL", 3.0)])
    np.testing.assert_allclose(panel["close"], true / 6.0)


def test_a_split_between_two_distant_prices_is_found():
    true = _walk(30)
    traded = true.copy()
    traded.iloc[102:] /= 4.0
    traded.iloc[102:118] = np.nan
    panel = _split_panel(traded, [(SESSIONS[100], "SPL", 4.0)])
    np.testing.assert_allclose(panel["close"], true[traded.notna()] / 4.0)


@pytest.mark.parametrize("ratio", [1.05, 1.1, 1.0 / 1.1])
def test_a_stock_dividend_is_taken_at_its_day(ratio):
    true = _walk(31) * np.exp(np.random.default_rng(1).normal(0.0, 0.03, 299))
    traded = true.copy()
    traded.iloc[100:] /= ratio
    panel = _split_panel(traded, [(SESSIONS[100], "SPL", ratio)])
    np.testing.assert_allclose(panel["close"], true / ratio)


def test_a_reverse_split_with_a_large_dividend_on_the_same_day():
    before, after = pd.Series(20.0, index=SESSIONS[:100]), pd.Series(18.0, index=SESSIONS[100:299])       # 14 dollars paid, then 3 old shares for a new one
    panel = _split_panel(before, [(SESSIONS[100], "SPL", 1.0 / 3.0)], extra={(A + "2", "SPL", "SPLIT CO NEW"): after},
                         dividends=pd.DataFrame({"date": [SESSIONS[100]], "ticker": ["SPL"], "amount": [14.0]}))
    assert panel["split_factor"].iloc[-1] == pytest.approx(1.0 / 3.0)
    np.testing.assert_allclose(panel["adj_close"], 18.0)


def test_a_dividend_and_a_split_without_a_price_between_them():
    price = pd.Series(np.r_[np.full(100, 40.0), np.full(199, 395.0)], index=SESSIONS[:299])
    price.iloc[100:106] = np.nan
    panel = _split_panel(price, [(SESSIONS[100], "SPL", 0.1)], pd.DataFrame({"date": [SESSIONS[104]], "ticker": ["SPL"], "amount": [5.0]}))
    np.testing.assert_allclose(panel["adj_close"], 395.0)


def test_a_list_that_uses_the_latest_ticker():
    true = _walk(32)
    traded = true.copy()
    traded.iloc[100:] /= 2.0
    fails = _fails({(A + "1", "BLL", "BALL CORP"): traded.iloc[:200], (A + "1", "BALL", "BALL CORP"): traded.iloc[200:]})
    panel = company_prices(fails, _companies(**{"_" + A + "1": "x"}), SESSIONS, splits=pd.DataFrame({"date": [SESSIONS[100]], "ticker": ["BALL"], "ratio": [2.0]}))
    np.testing.assert_allclose(panel["close"], true / 2.0)


def _flat(start: int, stop: int, level: float) -> pd.Series:
    return pd.Series(float(level), index=SESSIONS[start:stop])


def _one_company(series: dict, splits=(), dividends=()) -> pd.DataFrame:
    """Every security number of ``series`` belongs to the company ``"x"``."""
    pairs = pd.DataFrame({"cusip": sorted({key[0] for key in series}), "cik": "x"})
    return company_prices(_fails(series), pairs, SESSIONS, splits=pd.DataFrame(list(splits), columns=["date", "ticker", "ratio"]),
                          dividends=pd.DataFrame(list(dividends), columns=["date", "ticker", "amount"]))


def _largest_step(panel: pd.DataFrame) -> float:
    return float(np.log(panel["adj_close"]).groupby(level="asset").diff().abs().max())


def test_a_split_listed_under_the_ticker_of_a_later_series():
    panel = _one_company({(A + "1", "OLD", "X CO"): _flat(0, 60, 0.5), (B + "1", "OLD", "X CO"): _flat(60, 160, 5.0), (C + "1", "NEW", "X CO"): _flat(161, 299, 60.0)},
                         splits=[(SESSIONS[60], "NEW", 0.1)])
    assert set(panel.index.get_level_values("asset")) == {"x", "x/2"} and _largest_step(panel) < 1e-9


def test_two_changes_of_number_within_three_sessions():
    panel = _one_company({(A + "1", "OLD", "X CO"): _flat(0, 100, 3.0), (B + "1", "OLD", "X CO"): _flat(100, 103, 15.0), (C + "1", "NEW", "X CO"): _flat(103, 299, 15.0)},
                         splits=[(SESSIONS[100], "NEW", 0.2)])
    np.testing.assert_allclose(panel["close"], 15.0)


@pytest.mark.parametrize("order", [1, -1])
def test_two_ratios_on_the_day_of_a_merger(order):
    rows = [(SESSIONS[100], "NEW", 2.0), (SESSIONS[100], "OLD", 0.05)][::order]
    panel = _one_company({(A + "1", "OLD", "X CO"): _flat(0, 100, 0.3), (B + "1", "NEW", "Y CO"): _flat(100, 299, 6.0)}, splits=rows)
    np.testing.assert_allclose(panel["close"], 6.0)
    assert panel["split_factor"].iloc[-1] == pytest.approx(0.05)                                # the acquirer's holders got nothing of the 2.0


def test_a_split_that_never_shows_does_not_take_the_next_one_s_number():
    panel = _one_company({(A + "1", "X", "X CO"): _flat(0, 130, 0.5), (B + "1", "X", "X CO"): _flat(130, 299, 5.0)},
                         splits=[(SESSIONS[100], "X", 0.05), (SESSIONS[130], "X", 0.1)])
    np.testing.assert_allclose(panel["close"], 5.0)
    assert panel.attrs["prices"]["splits placed"] == 1


def test_a_split_in_a_long_pause_with_a_change_of_ticker():
    panel = _one_company({(A + "1", "OLD", "X CO"): _flat(0, 100, 260.0), (A + "1", "NEW", "X CO"): _flat(140, 299, 13.0)}, splits=[(SESSIONS[124], "OLD", 20.0)])
    np.testing.assert_allclose(panel["close"], 13.0)


def test_the_old_number_can_show_the_new_price_already():
    panel = _one_company({(A + "1", "X", "X CO"): pd.concat([_flat(0, 100, 1.02), _flat(100, 101, 10.2)]), (B + "1", "X", "X CO"): _flat(101, 299, 10.2)},
                         splits=[(SESSIONS[101], "X", 0.1)])
    np.testing.assert_allclose(panel["close"], 10.2)


@pytest.mark.parametrize("opening", [1.18, 1.0])
def test_the_new_number_can_show_the_old_price_still(opening):
    panel = _one_company({(A + "1", "ZLCS", "X CO"): _flat(0, 100, 1.18), (B + "1", "EPRS", "X CO"): pd.concat([_flat(100, 102, opening), _flat(102, 299, 11.8)])},
                         splits=[(SESSIONS[100], "ZLCS", 0.1)])
    assert _largest_step(panel) < 0.17 and panel["split_factor"].iloc[-1] == pytest.approx(0.1)


def test_no_new_series_when_the_split_shows_a_few_sessions_later():
    new = pd.concat([_flat(100, 102, 0.10), _flat(102, 299, 0.68)])
    panel = _one_company({(A + "1", "MEDA", "X CO"): _flat(0, 100, 0.03), (B + "1", "MEDAD", "X CO"): new}, splits=[(SESSIONS[100], "MEDA", 0.05)])
    assert set(panel.index.get_level_values("asset")) == {"x"} and panel["close"].iloc[0] == pytest.approx(0.6)


def test_an_exchange_ratio_near_one_does_not_block_a_split():
    panel = _one_company({(A + "1", "UA", "X CO"): pd.concat([_flat(0, 100, 80.0), _flat(100, 150, 40.0)]), (A + "1", "UAA", "X CO"): _flat(150, 299, 40.0)},
                         splits=[(SESSIONS[100], "UAA", 2.0), (SESSIONS[130], "UA", 1.0071)])
    np.testing.assert_allclose(panel["close"].iloc[[0, 99, 100]] * 1.0071, panel["close"].iloc[-1], rtol=0.01)


# ------------------------------------------------------------------------------------------------- dividends of another, and wrong ones
def test_dividends_of_a_fund_that_had_the_ticker_before():
    price = {(A + "1", "OLD", "X CO"): _flat(0, 150, 10.0), (A + "1", "NEW", "X CO"): _flat(150, 299, 10.0)}
    fund = _fails({(B + "1", "NEW", "SOME ETF"): _flat(0, 120, 25.0)})
    rows = pd.DataFrame({"date": SESSIONS[[50, 90]], "ticker": "NEW", "amount": 0.5})
    pairs = _companies(**{"_" + A + "1": "x"})
    own = company_prices(_fails(price), pairs, SESSIONS, dividends=rows)
    shared = company_prices(pd.concat([_fails(price), fund]), pairs, SESSIONS, dividends=rows)
    assert own.attrs["prices"]["dividends"] == 2 and own["adj_close"].iloc[0] < 9.2                 # the list uses the company's latest ticker
    assert shared.attrs["prices"]["dividends"] == 0
    np.testing.assert_allclose(shared["adj_close"], 10.0)


def test_a_large_dividend_has_to_fit_the_prices():
    price = _walk(40)
    wrong = _split_panel(price, [], pd.DataFrame({"date": [SESSIONS[100]], "ticker": ["SPL"], "amount": [25.0]}))       # 0.25 mistyped
    np.testing.assert_allclose(wrong["adj_close"], price)
    assert wrong.attrs["prices"]["dividends"] == 0 and wrong.attrs["prices"]["large dividends that no fall confirms"] == 1
    late = price.copy()
    cash = 0.4 * price.iloc[119]
    late.iloc[120:] *= 0.6                                                                       # the price falls 20 sessions after the listed day
    panel = _split_panel(late, [], pd.DataFrame({"date": [SESSIONS[100]], "ticker": ["SPL"], "amount": [cash]}))
    assert panel.attrs["prices"]["dividends"] == 1 and _largest_step(panel) < 0.05


# ------------------------------------------------------------------------------------------------- numbers and false prices
def _two_users(first_pays, second_pays, own_ticker_pays=()):
    """Two companies with the ticker SR one after the other; the second was LG before. The list has all of SR's dividends under SR."""
    days = range(20, 290, 30)
    rows = [(SESSIONS[d], "SR", v) for v, d in zip(first_pays, days) if v] + [(SESSIONS[d + 5], "SR", v) for v, d in zip(second_pays, days) if v]
    rows += [(SESSIONS[d + 5], "LG", v) for v, d in zip(own_ticker_pays, days) if v]
    fails = _fails({(A + "1", "SR", "STANDARD CO"): _walk(51, 0, 150, 7.0), (B + "1", "LG", "LACLEDE CO"): _walk(52, 0, 180), (B + "2", "SR", "SPIRE CO"): _walk(52).iloc[180:]})
    pairs = _companies(**{"_" + A + "1": "register", "_" + B + "1": "gas", "_" + B + "2": "gas"})
    panel = company_prices(fails, pairs, SESSIONS, dividends=pd.DataFrame(rows, columns=["date", "ticker", "amount"]))
    income = (np.log(panel["adj_close"]) - np.log(panel["close"])).groupby(level="asset").agg(lambda x: x.iloc[-1] - x.iloc[0])
    return income["register"] > 1e-9, round(float(income["gas"]), 3), panel.attrs["prices"]["dividends"]


def test_dividends_listed_under_a_ticker_that_was_another_company_s():
    gas = [0.46, 0.46, 0.46, 0.46, 0.46, 0.49, 0.49, 0.49, 0.49]
    none = [0.0] * 9
    first, income, n = _two_users(none, gas)
    assert not first and n == 9 and income > 0.07                                                # all of them are the later user's
    first, income, n = _two_users([0.05] * 5, gas)                                               # two payers in one list
    assert first and n == 14 and income > 0.07
    special = [0.46, 0.46, 4.0, 0.46, 0.46, 0.49, 0.49, 0.49, 0.49]
    first, more, n = _two_users(none, special)
    assert not first and more > income + 0.05
    first, income, n = _two_users([0.05] * 5, [0.0] * 6 + [0.49] * 3)                            # amounts that do not run on
    assert first and n == 8
    first, income, n = _two_users([0.46] * 5, [0.0] * 6 + [0.49] * 3, [0.44] * 6)                # the list has the later user's own under its old ticker
    assert first and n == 14


def test_a_split_of_a_ticker_that_was_another_company_s():
    true = _walk(53, level=30.0)
    traded = true.copy()
    traded.iloc[:100] *= 2.0
    fails = _fails({(A + "1", "WTW", "WEIGHT CO"): _walk(54, 0, 150), (B + "1", "WSH", "WILLIS CO"): traded.iloc[:180], (B + "2", "WTW", "WILLIS CO"): traded.iloc[180:]})
    pairs = _companies(**{"_" + A + "1": "a", "_" + B + "1": "b", "_" + B + "2": "b"})
    panel = company_prices(fails, pairs, SESSIONS, splits=pd.DataFrame({"date": [SESSIONS[100]], "ticker": ["WTW"], "ratio": [2.0]}))
    np.testing.assert_allclose(panel["close"].xs("b", level="asset"), true)
    assert (panel["split_factor"].xs("a", level="asset") == 1.0).all()
    assert panel.attrs["prices"]["splits"] == panel.attrs["prices"]["splits placed"] == 1


def test_half_of_a_reverse_and_forward_split():
    old, new = _walk(55, 0, 150, 0.6), _walk(56, 150, 299, 7.0)
    panel = _one_company({(A + "1", "FTLF", "X CO"): old, (A + "2", "FTLFD", "X CO"): new}, splits=[(SESSIONS[150], "FTLF", 1.0 / 8000.0)])
    assert panel.index.get_level_values("asset").nunique() == 2 and _largest_step(panel) < 0.1                          # no loss of 99.8%


def test_a_split_that_is_listed_weeks_early():
    true = _walk(57)
    traded = true.copy()
    traded.iloc[114:] /= 1.5
    panel = _one_company({(A + "1", "X", "X CO"): traded}, splits=[(SESSIONS[100], "X", 1.5)])
    np.testing.assert_allclose(panel["close"], true / 1.5)
    traded = true.copy()
    traded.iloc[114:] /= 1.2                                                                     # a fall that the split does not explain
    assert (_one_company({(A + "1", "X", "X CO"): traded}, splits=[(SESSIONS[100], "X", 1.5)])["split_factor"] == 1.0).all()


@pytest.mark.parametrize("after, taken", [(0.65, True), (1.15, False)])
def test_a_split_in_a_pause(after, taken):
    price = pd.concat([_walk(58).iloc[:100], _walk(58).iloc[145:] * after])
    panel = _one_company({(A + "1", "X", "X CO"): price}, splits=[(SESSIONS[120], "X", 2.0)])
    assert panel["split_factor"].iloc[-1] == (2.0 if taken else 1.0)


def test_a_large_dividend_does_not_hide_a_crash():
    price = _walk(59, level=1.0)
    price.iloc[110:] *= 0.4                                                                      # two weeks after a payout that is not this share's
    panel = _one_company({(A + "1", "X", "X CO"): price}, dividends=[(SESSIONS[100], "X", 0.25)])
    np.testing.assert_allclose(panel["adj_close"], panel["close"])


def test_a_unit_that_becomes_a_warrant():
    share, unit = _walk(60, level=10.0), _walk(61, 0, 200, 10.5)
    share.iloc[:200] = share.iloc[:200].where(np.arange(200) % 3 == 0)
    unit.iloc[40:] = 2.0 + 0.01 * np.arange(160)
    panel = _one_company({(A + "1", "FEAC", "X CO"): share, (B + "1", "FEAC", "X CO"): unit.iloc[:40], (B + "1", "FEACWS", "X CO"): unit.iloc[40:]})
    np.testing.assert_allclose(panel["close_unadj"], share.dropna())


def test_days_with_a_zone_and_as_text():
    price = _walk(62)
    fails, pairs = _fails({(A + "1", "X", "X CO"): price}), _companies(**{"_" + A + "1": "x"})
    splits = pd.DataFrame({"date": [SESSIONS[100]], "ticker": ["X"], "ratio": [1.05]})
    plain = company_prices(fails, pairs, SESSIONS, splits=splits)
    for some, days, table in ((fails.assign(date=fails["date"].dt.tz_localize("UTC")), SESSIONS.tz_localize("America/New_York"), splits),
                              (fails, SESSIONS, splits.assign(date=splits["date"].dt.tz_localize("UTC"))),
                              (fails.assign(date=fails["date"].astype(str)), SESSIONS.astype(str), splits.assign(date=splits["date"].astype(str)))):
        pd.testing.assert_frame_equal(company_prices(some, pairs, days, splits=table), plain)


def test_a_label_like_that_of_a_second_series():
    risen = pd.concat([_walk(63).iloc[:150] / 50.0, _walk(63).iloc[150:]])
    fails = _fails({(A + "1", "ONE", "ONE CO"): risen.iloc[:150], (A + "2", "ONE", "ONE CO"): risen.iloc[150:], (B + "1", "TWO", "TWO CO"): _walk(64)})
    panel = company_prices(fails, _companies(**{"_" + A + "1": "a", "_" + A + "2": "a", "_" + B + "1": "a/2"}), SESSIONS)
    assert panel.groupby(level="asset").size().to_dict() == {"a": 150, "a/2": 299, "a/3": 149}


def test_two_numbers_of_one_class_side_by_side():
    price = _walk(41)
    panel = _one_company({(A + "1", "BALY", "X CO"): price.iloc[:137], (B + "1", "BALY", "X CO"): price.iloc[100:]})
    np.testing.assert_allclose(panel["close_unadj"], price)


def test_the_preferred_share_is_not_the_company():
    common, preferred = _walk(42), _walk(43, level=80.0)
    common.iloc[::3] = np.nan                                                                    # the preferred has more prices
    for ticker in ("DDPRA", "DDP"):
        panel = _one_company({(A + "1", "DD", "X CO"): common, (B + "1", ticker, "X CO"): preferred})
        assert set(panel["symbol"]) == {"DD"}
    # a company whose ticker ends in PR is not one, nor is one that has lost another ticker before
    renamed = _one_company({(A + "1", "COH", "COACH"): _walk(44).iloc[:150], (B + "1", "TPR", "TAPESTRY"): _walk(44).iloc[150:]})
    assert len(renamed) == 299
    renamed = _one_company({(A + "1", "FG", "X CO"): _walk(44).iloc[:150], (B + "1", "FGP", "X CO"): _walk(44).iloc[150:]})
    assert len(renamed) == 299


def test_a_single_price_that_nobody_paid():
    price = _walk(45)
    shown = price.copy()
    shown.iloc[80] *= 1.9
    panel = _one_company({(A + "1", "X", "X CO"): shown})
    np.testing.assert_allclose(panel["close_unadj"], price.drop(SESSIONS[80]))
    shown.iloc[80] = price.iloc[80] * 1.6                                                        # most of these are true
    np.testing.assert_allclose(_one_company({(A + "1", "X", "X CO"): shown})["close_unadj"], shown)
    shown.iloc[80:] = price.iloc[80:] * 0.5
    shown.iloc[80] = 0.8                                                                         # below both, though the price halved around it
    assert len(_one_company({(A + "1", "X", "X CO"): shown})) == 298
    lasting = price.copy()
    lasting.iloc[80:] *= 1.6                                                                     # a jump that stays is true
    np.testing.assert_allclose(_one_company({(A + "1", "X", "X CO"): lasting})["close_unadj"], lasting)


@pytest.mark.parametrize("level, times, left", [(30.0, 3, False), (30.0, 2, True), (20.0, 2, False), (51.0, 3, True)])
def test_a_false_price_that_is_repeated(level, times, left):
    price = _walk(45)
    shown = price.copy()
    shown.iloc[80:80 + times] = level
    panel = _one_company({(A + "1", "X", "X CO"): shown})
    np.testing.assert_allclose(panel["close_unadj"], shown if left else price.drop(SESSIONS[80:80 + times]))


def test_of_two_levels_that_take_turns_one_stays():
    price = pd.Series(10.0, index=SESSIONS[:299])
    for at in range(20, 100, 10):
        price.iloc[at:at + 4] = 25.0
    assert (_one_company({(A + "1", "X", "X CO"): price})["close_unadj"] == 10.0).all()
    cents = pd.Series(0.03, index=SESSIONS[:299])                                                # a cent is a large step there
    cents.iloc[50:60] = 0.02
    assert len(_one_company({(A + "1", "X", "X CO"): cents})) == 299


def test_a_new_share_that_stays_at_one_dollar_for_weeks():
    price = _walk(48)
    shown = price.copy()
    shown.iloc[:15] = 1.0
    np.testing.assert_allclose(_one_company({(A + "1", "X", "X CO"): shown})["close_unadj"], price.iloc[15:])


def test_nothing_to_price():
    fails = _fails({(A + "1", "X", "X CO"): _walk(46)})
    pairs = _companies(**{"_" + A + "1": "x"})
    full = company_prices(fails, pairs, SESSIONS)
    for some, table in ((fails, pairs.assign(cusip="999999999")), (fails.assign(price=0.001), pairs), (fails.iloc[:0], pairs), (fails, pairs.iloc[:0])):
        empty = company_prices(some, table, SESSIONS)
        assert len(empty) == 0 and list(empty.columns) == list(full.columns) and empty.index.names == full.index.names
        assert empty.attrs["prices"]["companies"] == 0


def test_labels_of_a_category_and_numbers():
    price = _walk(47)
    fails = _fails({(A + "1", "ONE", "ONE CO"): price, (B + "1", "TWO", "TWO CO"): price})
    pairs = pd.DataFrame({"cusip": [A + "1", B + "1"], "cik": [7, 9]})
    for table in (pairs, pairs.astype({"cik": "category"})):
        panel = company_prices(fails, table, SESSIONS)
        assert set(panel.index.get_level_values("asset")) == {"7", "9"} and len(panel) == 598



# ------------------------------------------------------------------------------------------------- who is who
def _insider_zip(rows) -> bytes:
    head = "ACCESSION_NUMBER\tFILING_DATE\tISSUERCIK\tISSUERNAME\tISSUERTRADINGSYMBOL\n"
    body = "".join(f"{i}\t{day}\t{cik}\t{name}\t{symbol}\n" for i, (day, cik, name, symbol) in enumerate(rows))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("2020q1/SUBMISSION.tsv", head + body)
    return out.getvalue()


def test_companies_are_found_by_ticker_and_name():
    issuers = issuer_symbols(_insider_zip([
        ("15-JAN-2020", 111, "ACME INTERNATIONAL INC", "NYSE: ACM"), ("20-FEB-2020", 111, "ACME INTERNATIONAL INC", "ACM, ACMXU"),
        ("20-FEB-2020", 222, "BERKSHIRE HATHAWAY INC", "BRK.B"), ("21-FEB-2020", 333, "ZEBRA FOODS CORP", "ZZF"), ("21-FEB-2020", 444, "NOBODY", "NONE"),
    ]))
    assert list(dict.fromkeys(issuers["cik"])) == ["0000000111", "0000000222", "0000000333"]
    assert issuers.loc[0, "symbol"] == "ACM" and issuers.loc[0, "forms"] == 2
    price = pd.Series(10.0, index=SESSIONS[10:40])
    fails = _fails({("000361105", "ACM", "ACME INTL INC"): price, ("084670702", "BRKB", "BERKSHIRE HATHWY INC(HLDG CO)B"): price,
                    ("99999A105", "ZZF", "SOMETHING ELSE LTD"): price, ("0003611AB", "ACM", "ACME INTL INC"): price,
                    ("000361113", "ACM", "ACME INTL INC WTS"): price, ("000361121", "ACMXU", "ACME INTL INC"): price})
    table = companies_of_cusips(fails, issuers).set_index("cusip")["cik"].to_dict()
    assert table == {"000361105": "0000000111", "084670702": "0000000222"}      # another company's ticker, a bond and a warrant are left out
    assert "000361113" in set(companies_of_cusips(fails, issuers, common_only=False)["cusip"])


@pytest.mark.parametrize("field, tickers", [
    ("HEI, HEI.A", ["HEI", "HEIA"]), ("NYSE: MOG.A, MOG.B", ["MOGA", "MOGB"]), ("BRK B", ["BRKB"]), ("BF/B", ["BFB"]), ("HEI/HEI.A", ["HEI", "HEIA"]),
    ("VIA and VIAB", ["VIA", "VIAB"]), ("NYSE American: XYZ", ["XYZ"]), ("ABC.OB", ["ABC"]), ("N/A", []), ("none", []),
])
def test_a_field_with_several_tickers(field, tickers):
    assert _tickers(field) == tickers


def test_common_stock_by_name():
    common = ["MPLX LP COM UIT REPSTG LTD PAR", "UNIT CORP", "PREFORMED LINE PRODS CO", "PREFERRED BANK LOS ANGELES", "PURPLE INNOVATION INC COM (UT)"]
    other = ["UNIT CORP WTS", "CITIGROUP INC PREF SER A", "TWC TECH HLDGS II CORP UNIT 1", "SLAM CORP UNIT 1 CL A & 1/4 WT", "GARRETT MOTION INC PFD CONV",
             "DU PONT DE NEMOURS $3.50PFD", "X CO CUM RED P", "X CO 5.20% CL-A PRF", "X CO 6 1/8% SER", "X CO 9% S"]
    assert _is_common(pd.Series(common)).all() and not _is_common(pd.Series(other)).any()


def test_columns_of_categories():
    price = _walk(14)
    fails = _fails({(A + "1", "ONE", "ONE CO"): price}).astype({"cusip": "category", "symbol": "category", "name": "category"})
    issuers = issuer_symbols(_insider_zip([("15-JAN-2020", 111, "ONE CO", "ONE")]))
    pairs = companies_of_cusips(fails, issuers)
    np.testing.assert_allclose(company_prices(fails, pairs, SESSIONS)["close"], price)


@pytest.mark.parametrize("one, other, same", [
    ("INTL BUSINESS MACHS CORP", "INTERNATIONAL BUSINESS MACHINES CORP", True), ("AT&T INC", "AT&T INC.", True),
    ("GENERAL MTRS CO", "GENERAL MOTORS CO", True), ("APPLE INC", "BANK OF AMERICA CORP", False), ("THE GAP INC", "GAP INC", True),
    ("F N B CORP", "FNB CORP/PA/", True), ("A A R CORP", "AAR CORP", True),
])
def test_names(one, other, same):
    assert _names_agree(one, other) is same


def test_the_client_joins_the_quarters_it_is_asked_for():
    base = "https://www.sec.gov/files/"
    pages = {sec_insiders.INSIDER_DATA_PAGE: "".join(f'<a href="{base}{q}_form345.zip">x</a>' for q in ("2019q4", "2020q1", "2020q2")).encode(),
             f"{base}2020q1_form345.zip": _insider_zip([("15-JAN-2020", 111, "ACME INC", "ACM")]),
             f"{base}2020q2_form345.zip": _insider_zip([("15-APR-2020", 111, "ACME INC", "NEW")])}
    client = SecInsiderClient(http=HttpClient(user_agent="test", cache_dir=False, transport=lambda url, headers, timeout: pages[url]))
    table = client.issuers("2020-01-01")
    assert table["symbol"].tolist() == ["ACM", "NEW"] and set(table["cik"]) == {"0000000111"}
    with pytest.raises(DataSourceError, match="2021Q1"):
        client.issuers("2021-01-01")


def test_wrong_input():
    fails = _fails({(A + "1", "X", "X CO"): _walk(1)})
    with pytest.raises(ValueError, match="sessions"):
        company_prices(fails, _companies(**{"_" + A + "1": "x"}), [])
    with pytest.raises(ValueError, match="max_jump"):
        company_prices(fails, _companies(**{"_" + A + "1": "x"}), SESSIONS, max_jump=1.0)
