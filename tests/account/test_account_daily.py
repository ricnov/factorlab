"""One day after another: share splits, evenings on which New York is still open, prices that stop coming."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from account_worlds import market_world

from factorlab.portfolio.account import AccountBook, Holdings, PaperAccount, account_inputs, complete_through, fineco_fees, plan_day, run_state
from factorlab.portfolio.account.simulation import AccountPrices

FEES = fineco_fees("band4")
QUICK = {"alternative_shares": (), "polish": False}


@pytest.fixture(scope="module")
def world():
    return market_world(seed=1, days=420, ic=0.02)


def cut(world, day, us_day=None):
    """The data as they were on the evening of ``day``; the US only up to ``us_day``."""
    markets = [
        replace(m, **{k: getattr(m, k).loc[: us_day if m.key == "us" and us_day is not None else day] for k in ("close", "ret", "size", "member", "half_spread")})
        for m in world.markets
    ]
    return replace(world, markets=markets, fund_close=world.fund_close.loc[:day], fund_ret=world.fund_ret.loc[:day], fx=world.fx.loc[:day])


def after_split(world, ticker, ratio):
    """The provider's data after a split: every past close of ``ticker`` divided by ``ratio``."""
    markets = [replace(m, close=m.close.assign(**{ticker: m.close[ticker] / ratio})) if ticker in m.close.columns else m for m in world.markets]
    return replace(world, markets=markets)


def evening(day, hour=23):
    return (pd.Timestamp(day.date()) + pd.Timedelta(hours=hour)).tz_localize("Europe/Rome")


# -- share splits
def test_a_split_blocks_every_run_until_the_file_is_corrected(world):
    days = world.calendar()[-4:]
    old = Holdings(pd.Series({"AAPL": 20.0, "VUAA.MI": 30.0}), pd.Series({"AAPL": 90.0, "VUAA.MI": 95.0}), {"EUR": 2000.0})
    # On the first evening New York has not closed yet: the state holds the US close of the day before
    first = cut(world, days[0], us_day=world.calendar()[-5])
    day = plan_day(first, FEES, old, now=evening(days[0], 19), **QUICK)
    assert day.blocking == []
    state = json.loads(json.dumps(run_state(day, first, old)))
    assert state["dates"] == {"AAPL": f"{world.calendar()[-5].date()}", "VUAA.MI": f"{days[0].date()}"}
    split = after_split(world, "AAPL", 10.0)
    for d in days[1:]:
        now = cut(split, d)
        day = plan_day(now, FEES, old, now=evening(d), last_run=state, **QUICK)
        assert any("AAPL" in b and "split (10 new" in b for b in day.blocking), d
        state = json.loads(json.dumps(run_state(day, now, old, state)))
    # Two ways out: the right number of shares in the file, or a word that the number is right
    right = Holdings(pd.Series({"AAPL": 200.0, "VUAA.MI": 30.0}), old.avg_cost, old.cash)
    fixed = plan_day(now, FEES, right, now=evening(d), last_run=state, **QUICK)
    assert fixed.blocking == [] and any("AAPL had a share split" in w for w in fixed.warnings)
    assert "AAPL had" not in " ".join(plan_day(now, FEES, right, now=evening(d), last_run=run_state(fixed, now, right, state), **QUICK).warnings)
    told = plan_day(now, FEES, old, now=evening(d), last_run=state, shares_checked=["AAPL"], **QUICK)
    assert told.blocking == []
    assert plan_day(now, FEES, old, now=evening(d), last_run=run_state(told, now, old, state), **QUICK).blocking == []


def test_only_whole_shares_are_sold(world):
    d = world.calendar()[-1]
    held = Holdings(pd.Series({"AAPL": 7.6, "SAP.DE": 0.4, "QDVE.DE": 11.5}), pd.Series({"AAPL": 90.0, "SAP.DE": 9e6, "QDVE.DE": 0.1}), {"EUR": 9000.0})
    day = plan_day(world, FEES, held, now=evening(d), **QUICK)
    text = " ".join(day.warnings)
    assert "0.6 of a share of AAPL" in text and "0.4 of a share of SAP.DE" in text and "0.5 of a share of QDVE.DE" in text
    assert "average cost of QDVE.DE" in text
    sold = day.sheet[day.sheet["side"] == "SELL"]
    assert (sold["shares"] <= [np.floor(held.shares[t]) for t in sold.index]).all()
    assert (day.plan.shares % 1.0 == 0.0).all()


def test_a_fund_the_account_holds_but_nobody_prices_stops_the_orders(world):
    d = world.calendar()[-1]
    data = replace(world, fund_close=world.fund_close.drop(columns="QDVE.DE"), fund_ret=world.fund_ret.drop(columns="QDVE.DE"))
    held = Holdings(pd.Series({"QDVE.DE": 40.0}), pd.Series({"QDVE.DE": 90.0}), {"EUR": 9000.0})
    assert any("QDVE.DE" in b for b in plan_day(data, FEES, held, now=evening(d), **QUICK).blocking)


# -- the paper account
def test_complete_through():
    assert complete_through("us", "2026-12-22") == pd.Timestamp("2026-12-22")
    assert complete_through("us", "2026-12-24") == pd.Timestamp("2026-12-27")          # Christmas and the weekend
    assert complete_through("eurozone", "2026-12-24") == pd.Timestamp("2026-12-27")


def test_a_paper_account_run_before_new_york_closes_misses_nothing(world):
    days = world.calendar()[300:309]
    paid = [replace(m, ret=m.ret.copy()) for m in world.markets]
    paid[0].ret.loc[days[4]] += 0.01                        # every US share pays a dividend of 1% on one day
    data = replace(world, markets=paid)
    late, early = PaperAccount(20000.0, {}), PaperAccount(20000.0, {})
    rules = {"min_stock_share": 0.4, "polish": False}
    for before, d in zip(days[:-1], days[1:]):
        late.advance(cut(data, before), FEES, before, 126.0, **rules)
        early.advance(cut(data, d, us_day=before), FEES, d, 126.0, **rules)
        assert early.last == late.last == before.strftime("%Y-%m-%d")
    assert early.account.to_dict() == late.account.to_dict() and early.history == late.history
    assert any("." not in t for t in early.account.shares) and early.account.cash > 0.0


def paper_with(world, shares, days):
    book = PaperAccount(20000.0, {})
    book.advance(cut(world, days[0]), FEES, days[0], 126.0, max_stocks=0, polish=False)
    prices = AccountPrices(world, days[:1])
    book.account.pending = []
    for t, n in shares.items():
        book.account.shares[t] = float(n)
        book.account.costs.buy(t, n, n * float(prices.px.at[days[0], t]))
    book.prices = {t: float(world.markets[0].close.at[days[0], t]) for t in shares if t in world.markets[0].close.columns}
    return book


@pytest.mark.parametrize("ticker", ["PEP", "QDVE.DE"])
def test_a_holding_that_vanishes_from_the_data_keeps_its_price_and_is_paid_out_later(world, ticker):
    days = world.calendar()[300:330]
    book = paper_with(world, {ticker: 9}, days)
    rules = {"max_stocks": 0, "polish": False}
    book.advance(cut(world, days[1]), FEES, days[1], 126.0, **rules)
    price = book.account.marks[ticker][0]
    markets = [replace(m, **{k: getattr(m, k).drop(columns=ticker, errors="ignore") for k in ("close", "ret", "size", "member", "half_spread")}) for m in world.markets]
    gone = replace(world, markets=markets, fund_close=world.fund_close.drop(columns=ticker, errors="ignore"), fund_ret=world.fund_ret.drop(columns=ticker, errors="ignore"))
    held = []
    for d in days[2:]:
        restored = PaperAccount(20000.0, {})
        restored.account, restored.reference = AccountBook.from_dict(json.loads(json.dumps(book.account.to_dict()))), book.reference
        restored.history, restored.last, restored.prices, restored.dates = book.history, book.last, book.prices, book.dates
        book = restored
        cash = book.account.cash
        book.advance(cut(gone, d), FEES, d, 126.0, **rules)
        held.append(book.account.shares.get(ticker, 0.0))
        if held[-1] == 0.0:
            assert book.account.cash > cash + 8.0 * price - 200.0
            break
    away = (d - days[1]).days
    assert held[0] == 9.0 and held[-1] == 0.0 and 30 < away <= 34
    values = [h["value"] for h in book.history]
    assert np.isfinite(values).all() and min(values) > 15000.0


def test_a_share_that_stops_trading_is_paid_out_in_a_day_by_day_account(world):
    days = world.calendar()[300:320]
    book = paper_with(world, {"PEP": 9}, days)
    halted = [replace(m, close=m.close.copy()) for m in world.markets]
    halted[0].close.loc[days[2]:, "PEP"] = np.nan
    data = replace(world, markets=halted)
    for d in days[1:]:
        book.advance(cut(data, d), FEES, d, 126.0, max_stocks=0, polish=False)
        if "PEP" not in book.account.shares:
            break
    assert 10 < (d - days[1]).days <= 14


# -- a fund that pays out
def test_the_dividends_of_a_distributing_fund_are_taxed_in_the_plan(world):
    day = world.calendar()[330]
    spain = [t for t in world.markets[1].close.columns if t.endswith(".MC")]
    markets = [replace(m, ret=m.ret.copy()) for m in world.markets]
    markets[1].ret.loc[world.calendar()[300], spain] += 0.05
    data = replace(world, markets=[replace(m) for m in markets])     # the dividends are worked out from the returns
    table = account_inputs(data, day).assets
    y = float(table.at["LYXIB.MC", "dividend_yield"])
    assert y > 0.03
    accumulating = {**data.funds, "LYXIB.MC": replace(data.funds["LYXIB.MC"], distributing=False)}
    other = account_inputs(replace(data, funds=accumulating), day).assets
    assert table.at["LYXIB.MC", "drag"] - other.at["LYXIB.MC", "drag"] == pytest.approx(0.26 * y * 0.9)
