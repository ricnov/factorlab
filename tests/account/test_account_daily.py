"""One day after another: share splits, evenings on which New York is still open, prices that stop coming."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from account_worlds import market_world

from factorlab.portfolio.account import AccountBook, Holdings, MarketFactors, PaperAccount, account_inputs, check_data, complete_through, fineco_fees, plan_day, run_state
from factorlab.portfolio.account.report import to_json
from factorlab.portfolio.account.simulation import AccountPrices
from factorlab.risk import AveragedRiskModel, StatisticalRiskModel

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


def test_free_shares_warn_and_do_not_stop_the_orders(world):
    """One new share for ten held: small enough to trade on, and asked about until the file or a word settles it."""
    days = world.calendar()[-4:]
    old = Holdings(pd.Series({"SAP.DE": 20.0, "VUAA.MI": 30.0}), pd.Series({"SAP.DE": 90.0, "VUAA.MI": 95.0}), {"EUR": 2000.0})
    first = cut(world, days[0])
    state = run_state(plan_day(first, FEES, old, now=evening(days[0]), **QUICK), first, old)
    split = after_split(world, "SAP.DE", 1.1)
    for d in days[1:3]:
        now = cut(split, d)
        day = plan_day(now, FEES, old, now=evening(d), last_run=state, **QUICK)
        assert day.blocking == [] and any("SAP.DE seems to have given out free shares (1.1 " in w for w in day.warnings), d
        state = json.loads(json.dumps(run_state(day, now, old, state)))
    right = Holdings(pd.Series({"SAP.DE": 22.0, "VUAA.MI": 30.0}), old.avg_cost, old.cash)
    fixed = plan_day(now, FEES, right, now=evening(d), last_run=state, **QUICK)
    assert fixed.blocking == [] and not any("free shares" in w for w in fixed.warnings)
    # nine held give no whole new share: the number is right and nothing is asked
    few = Holdings(pd.Series({"SAP.DE": 9.0, "VUAA.MI": 30.0}), old.avg_cost, old.cash)
    state = run_state(plan_day(first, FEES, few, now=evening(days[0]), **QUICK), first, few)
    now = cut(split, days[1])
    assert not any("SAP.DE seems" in w or "SAP.DE had" in w for w in plan_day(now, FEES, few, now=evening(days[1]), last_run=state, **QUICK).warnings)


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


# -- prices that are missing or old
NOTHING = Holdings(pd.Series(dtype=float), pd.Series(dtype=float))


def with_close(world, ticker, change):
    """The data with the closes of one share or fund changed by ``change``."""
    if ticker in world.fund_close.columns:
        fund_close = world.fund_close.copy()
        fund_close[ticker] = change(fund_close[ticker].copy())
        return replace(world, fund_close=fund_close)
    markets = [replace(m, close=m.close.assign(**{ticker: change(m.close[ticker].copy())})) if ticker in m.close.columns else m for m in world.markets]
    return replace(world, markets=markets)


def without_last(n):
    def change(s):
        s.iloc[-n:] = np.nan
        return s

    return change


def test_a_download_that_left_shares_out_is_noticed(world):
    day = world.markets[0].close.index[-1]
    few = [replace(m, close=m.close.iloc[:, :30], member=m.member.iloc[:, :30], expected=tuple(m.close.columns)) if m.key == "us" else m for m in world.markets]
    blocking, _, _ = check_data(replace(world, markets=few), evening(day))
    assert any("only 30 of 50 US shares" in b for b in blocking)
    one = [replace(m, expected=(*m.close.columns, "GONE")) if m.key == "us" else m for m in world.markets]
    blocking, warnings, _ = check_data(replace(world, markets=one), evening(day))
    assert not blocking and any("No recent price for 1 of the 51 US shares: GONE" in w for w in warnings)


def test_a_core_fund_or_an_exchange_rate_that_stopped_is_reported(world):
    day = world.markets[0].close.index[-1]
    assert not check_data(with_close(world, "VUAA.MI", without_last(1)), evening(day))[0]
    assert any("VUAA.MI has no price after" in b for b in check_data(with_close(world, "VUAA.MI", without_last(3)), evening(day))[0])
    late = replace(world, fx=world.fx.iloc[:-1])
    blocking, warnings, _ = check_data(late, evening(day))
    assert not blocking and any("exchange rate of the USD" in w for w in warnings)
    assert any("exchange rate of the USD" in b for b in check_data(replace(world, fx=world.fx.iloc[:-4]), evening(day))[0])


def test_an_order_at_an_old_price_blocks_and_a_holding_without_one_too(world):
    day = world.markets[0].close.index[-1]
    rules = {**QUICK, "now": evening(day), "capital": 20_000.0}
    fresh = plan_day(world, FEES, NOTHING, **rules)
    ticker = next(t for t in fresh.sheet.index if t not in ("VUAA.MI", "CSSX5E.MI")) if len(fresh.sheet) > 2 else None
    assert not fresh.blocking and str(fresh.sheet["price_date"].iloc[0]) == str(day.date())
    if ticker is not None:
        old = plan_day(with_close(world, ticker, without_last(3)), FEES, NOTHING, **rules)
        assert (ticker not in old.sheet.index) or any("trading days old" in b for b in old.blocking)
    kept = plan_day(with_close(world, "SAP.DE", without_last(8)), FEES, Holdings(pd.Series({"SAP.DE": 10.0}), pd.Series({"SAP.DE": 90.0}), {"EUR": 9000.0}), now=evening(day), **QUICK)
    assert any("no recent price came back for SAP.DE" in b for b in kept.blocking)


def test_a_fund_on_a_market_that_is_not_researched_is_no_missing_price(world):
    day = world.markets[0].close.index[-1]
    only_us = replace(world, markets=world.markets[:1], mix={"us": 1.0})
    held = Holdings(pd.Series({"CSMIB.MI": 20.0, "VUAA.MI": 50.0}), pd.Series({"CSMIB.MI": 90.0, "VUAA.MI": 90.0}), {"EUR": 500.0})
    out = plan_day(only_us, FEES, held, now=evening(day), **QUICK)
    assert not out.blocking and "CSMIB.MI" in out.unresearched.index
    assert out.unresearched.at["CSMIB.MI", "value"] == pytest.approx(20.0 * world.fund_close["CSMIB.MI"].iloc[-1])


def test_the_paper_account_as_a_table(world):
    paper = PaperAccount(20_000.0, {})
    days = world.markets[0].close.index[-6:]
    for d in days:
        paper.advance(cut(world, d), FEES, d, 126.0, "all", risk_aversion=3.0, hurdle=1.0)
    table = paper.holdings_table()
    assert len(table) and set(table.index) >= set(paper.account.shares)
    held = next(iter(paper.account.shares))
    assert float(table.at[held, "Average cost"].replace(",", "")) == pytest.approx(paper.account.costs.average_cost(held), abs=0.006)


def test_the_paper_account_gets_the_dividend_of_a_day_whose_close_came_late(world):
    days, m = world.calendar()[-5:], world.markets[1]
    paying = replace(m, ret=m.ret.assign(**{"SAP.DE": m.ret["SAP.DE"] + 0.05 * (m.ret.index == days[2])}))
    late = replace(paying, close=m.close.assign(**{"SAP.DE": m.close["SAP.DE"].where(m.close.index != days[2])}))
    cash = []
    for on_the_day in (paying, late):
        paper = PaperAccount(20_000.0, {})
        paper.account.shares, paper.account.cash = {"SAP.DE": 40.0}, 0.0
        paper.account.costs.buy("SAP.DE", 40.0, 4_000.0)
        for k, d in enumerate(days):
            data = replace(world, markets=[world.markets[0], on_the_day if k == 2 else paying])
            paper.advance(cut(data, d), FEES, d, 126.0, "all", risk_aversion=3.0, hurdle=1e9)
        cash.append(paper.account.cash)
    dividend = float(paying.dividends.at[days[2], "SAP.DE"])
    assert dividend > 0.03 * float(m.close.at[days[2], "SAP.DE"]) and cash[0] == pytest.approx(40.0 * dividend * (1.0 - 0.26375) * 0.74, rel=0.01)
    assert cash[1] == pytest.approx(cash[0], rel=1e-3)


def test_a_paper_account_goes_on_under_the_same_settings_only(tmp_path):
    settings = {"max_stock_weight": 1.1 / 10, "max_stocks": 10, "max_sector_weight": 0.3, "markets": ["us", "eurozone"], "note": None}
    path = tmp_path / "paper.json"
    path.write_text(to_json(PaperAccount(20_000.0, settings).to_dict()), encoding="utf-8")
    assert PaperAccount.load(path, 20_000.0, settings).capital == 20_000.0
    with pytest.raises(ValueError, match="max_stocks"):
        PaperAccount.load(path, None, {**settings, "max_stocks": 8})
    with pytest.raises(ValueError, match="capital"):
        PaperAccount.load(path, 10_000.0, settings)


def test_a_large_tax_on_gains_is_a_warning(world):
    day = world.calendar()[-1]
    rules = {"style": "picks", "max_stocks": 8, "max_stock_weight": 0.14, "min_stock_share": 0.9, "risk_aversion": 0.1, "hurdle": 3.0, "cash_buffer": 0.01, **QUICK}
    price = float(world.fund_close["VUAA.MI"].dropna().iloc[-1])

    def told(cost, **changes):
        held = Holdings(pd.Series({"VUAA.MI": float(int(20_000 / price))}), pd.Series({"VUAA.MI": cost * price}), {"EUR": 500.0})
        plan = plan_day(world, FEES, held, now=evening(day), **{**rules, **changes})
        return plan.plan.summary["gains_tax"] / plan.plan.summary["account_value"], [w for w in plan.warnings if "realise gains" in w]

    tax, words = told(0.5)
    assert tax > 0.05 and len(words) == 1 and "--stock-share" in words[0] and f"({tax * 100:.0f}% of the account)" in words[0]
    assert told(0.5, min_stock_share=0.3)[0] < tax
    assert not told(0.99)[1]


def test_an_account_on_an_average_of_two_risk_models(world):
    day = world.markets[0].close.index[-1]
    markets, whole = [], {}
    for m in world.markets:
        models = {str(k): StatisticalRiskModel(n_factors=k, n_first=2).fit(m.ret) for k in (4, 6)}
        average = AveragedRiskModel(models, weights=[3.0, 1.0])
        whole[m.key] = average.covariance(day) * 252

        def factors(date, average=average):
            return [
                MarketFactors(b, f * 252, average.models[k].factor_returns(date), float(average.weights[k]))
                for k, (b, f, _) in average.parts(date).items()
            ]

        markets.append(replace(m, covariance=lambda date, average=average: average.covariance(date) * 252, factors=factors))
    out = account_inputs(replace(world, markets=markets), day)
    assert out.info["linked"]
    for m in markets:
        own = [t for t in whole[m.key].index if t in out.risk.covariance.index]
        cov = out.risk.covariance.loc[own, own]
        if m.currency == "EUR":
            assert len(own) > 30 and np.allclose(cov, whole[m.key].loc[own, own])
    assert np.linalg.eigvalsh(out.risk.covariance).min() > -1e-10
    # a model without the exposures of some share: the markets are joined through their indices
    holes = [replace(m, factors=lambda date, f=m.factors: [f(date)[0], replace(f(date)[1], exposures=f(date)[1].exposures.iloc[1:])]) for m in markets]
    assert not account_inputs(replace(world, markets=holes), day).info["linked"]
