"""The account carried through time: cash that adds up, no look-ahead, the paper account and the daily run."""
import json

import numpy as np
import pandas as pd
import pytest
from account_worlds import market_world

from factorlab.portfolio.account import (
    AccountBook,
    Holdings,
    PaperAccount,
    account_html,
    account_inputs,
    check_data,
    compare_accounts,
    fineco_fees,
    orders_markdown,
    plan_day,
    run_state,
    simulate_account,
)
from factorlab.portfolio.account.simulation import AccountPrices

FEES = fineco_fees("under30")


@pytest.fixture(scope="module")
def world():
    return market_world(seed=1, days=420, ic=0.02)


@pytest.fixture(scope="module")
def simulated(world):
    start = world.calendar()[300]
    account = simulate_account(world, FEES, 20000.0, start, min_stock_share=0.3, max_stocks=8)
    reference = simulate_account(world, FEES, 20000.0, start, stocks=False, funds="core")
    return account, reference


def test_value_changes_only_by_returns_costs_and_taxes(world, simulated):
    """Rebuild the value of every day from the trades: nothing appears and nothing gets lost."""
    account, _ = simulated
    prices = AccountPrices(world, account.history.index)
    shares, cash = {}, 20000.0
    trades = account.trades.groupby("date")
    for day, row in account.history.iterrows():
        cash += row["dividends"]
        if day in trades.groups:
            for _, t in trades.get_group(day).iterrows():
                shares[t["ticker"]] = shares.get(t["ticker"], 0.0) + t["shares"]
                cash -= t["shares"] * t["price"] + t["cost"] + t["gains_tax"]
        cash -= row["stamp"]
        value = cash + sum(n * prices.px.at[day, t] for t, n in shares.items())
        assert value == pytest.approx(row["value"], abs=1e-6)
        assert cash == pytest.approx(row["cash"], abs=1e-6)
    assert (account.history["cash"] > -1.0).all()
    assert account.summary()["stock_share"] > 0.2


def test_reference_buys_the_core_funds_once(simulated):
    _, reference = simulated
    assert set(reference.trades["ticker"]) == {"VUAA.MI", "CSSX5E.MI"}
    assert len(reference.trades) <= 4
    stats = compare_accounts(*simulated)
    assert np.isfinite(stats["tracking_error"]) and stats["end_value"] > 0.0


def test_nothing_later_than_the_date_is_used(world):
    """The inputs of a day are the same when everything after it is replaced by nonsense."""
    day = world.calendar()[330]
    before = account_inputs(world, day)
    cut = market_world(seed=1, days=420, ic=0.02)
    for m in cut.markets:
        for frame in (m.close, m.ret, m.size, m.half_spread, m.dividends):
            frame.loc[frame.index > day] = np.nan
        m.index_ret.loc[m.index_ret.index > day] = 0.5
    for frame in (cut.fund_close, cut.fund_ret, cut.fx):
        frame.loc[frame.index > day] *= 7.0
    after = account_inputs(cut, day)
    pd.testing.assert_frame_equal(before.assets, after.assets)
    pd.testing.assert_frame_equal(before.risk.covariance, after.risk.covariance)


def test_a_book_stored_every_ten_days_gives_the_same_account(world):
    days = world.calendar()[300:360]
    whole = simulate_account(world, FEES, 15000.0, days[0], days[-1], min_stock_share=0.3)
    book, values = AccountBook(15000.0), []
    for a in range(0, len(days), 10):
        part = days[a : a + 10]
        prices = AccountPrices(world, part)
        for d in part:
            row, _ = book.step(d, prices, world, FEES)
            values.append(row["value"])
            if d in days[:-1][::21]:
                book.plan(world, FEES, d, 126.0, True, "all", min_stock_share=0.3)
        book = AccountBook.from_dict(json.loads(json.dumps(book.to_dict())))
    assert np.allclose(values, whole.history["value"], rtol=0, atol=1e-6)


def test_dollars_stay_in_a_multicurrency_account(world):
    fees = FEES.with_multicurrency()
    start = world.calendar()[300]
    rules = dict(min_stock_share=0.4, max_stocks=8, step=10)
    single = simulate_account(world, FEES, 30000.0, start, **rules)
    multi = simulate_account(world, fees, 30000.0, start, **rules)
    assert multi.history["fx_cost"].sum() < single.history["fx_cost"].sum()
    cash = 30000.0 + multi.history["dividends"].sum() - multi.history["stamp"].sum()
    flows = multi.trades["shares"] * multi.trades["price"] + multi.trades["cost"] + multi.trades["gains_tax"]
    # Dollars held for a while move with the exchange rate, everything else adds up
    assert multi.history["cash"].iloc[-1] == pytest.approx(cash - flows.sum(), abs=60.0)
    assert (multi.history["cash"] > -1.0).all()


def test_book_exchanges_only_the_net_amount(world):
    fees = FEES.with_multicurrency()
    days = world.calendar()[300:303]
    prices = AccountPrices(world, days)
    book = AccountBook(10000.0)
    book.shares = {"AAPL": 20.0}
    book.costs.buy("AAPL", 20, 20 * float(prices.px.at[days[0], "AAPL"]))
    order = {"date": days[0], "currency": "USD", "half_spread": 0.0}
    held = 20 * float(prices.px.at[days[1], "AAPL"])
    buy = int(0.5 * held / float(prices.px.at[days[1], "MSFT"]))
    book.pending = [{**order, "ticker": "MSFT", "shares": buy}, {**order, "ticker": "AAPL", "shares": -20}]
    row, trades = book.step(days[1], prices, world, fees)
    assert [t["ticker"] for t in trades] == ["AAPL", "MSFT"]
    assert row["fx_cost"] == 0.0
    rate = float(world.fx["USD"].loc[days[1]])
    assert book.pockets["USD"] / rate == pytest.approx(held - buy * float(prices.px.at[days[1], "MSFT"]), abs=1e-6)
    # A fund in euro that costs more than the euro there are is paid with the dollars left
    left = book.pockets["USD"]
    n = int((book.cash + 0.5 * left / rate) / float(prices.px.at[days[2], "VUAA.MI"]))
    book.pending = [{**order, "ticker": "VUAA.MI", "shares": n, "currency": "EUR"}]
    row, _ = book.step(days[2], prices, world, fees)
    assert book.shares["VUAA.MI"] == n
    assert 0.0 < book.pockets["USD"] < left and row["fx_cost"] > 0.0
    assert book.cash == pytest.approx(0.0, abs=2.0)


def test_paper_account_day_by_day(world, tmp_path):
    path = tmp_path / "paper.json"
    settings = {"fees": "under30", "holding_days": 126.0}
    days = world.calendar()[300:306]
    for d in days:
        paper = PaperAccount.load(path, 20000.0, settings)
        paper.advance(world, FEES, d, 126.0, min_stock_share=0.2)
        assert paper.advance(world, FEES, d, 126.0) == []           # a second run the same evening
        path.write_text(json.dumps(paper.to_dict()), encoding="utf-8")
    card = PaperAccount.load(path, 20000.0, settings).scorecard()
    assert card["days"] == 5 and card["orders"] > 0
    assert card["value"] == pytest.approx(20000.0, rel=0.1)
    with pytest.raises(ValueError, match="other settings .fees"):
        PaperAccount.load(path, 20000.0, {**settings, "fees": "standard"})
    # the money it starts with is a setting too, unless the caller leaves it to the file
    with pytest.raises(ValueError, match="other settings .capital"):
        PaperAccount.load(path, 30000.0, settings)
    assert PaperAccount.load(path, None, settings).capital == 20000.0


def test_plan_day_end_to_end(world):
    day = world.calendar()[-1]
    holdings = Holdings(
        pd.Series({"AAPL": 5.0, "ENEL.MI": 20.0, "VUAA.MI": 30.0, "FOO.MI": 3.0}),
        pd.Series({"AAPL": 90.0, "ENEL.MI": 120.0, "VUAA.MI": np.nan, "FOO.MI": np.nan}),
        {"EUR": 8000.0, "USD": 500.0},
    )
    now = pd.Timestamp(day.date()) + pd.Timedelta(hours=23)
    out = plan_day(world, FEES, holdings, now=now.tz_localize("Europe/Rome"), alternative_fees={"Standard fees": fineco_fees("standard")})
    assert out.blocking == []
    text = " ".join(out.warnings)
    assert "FOO.MI" in text and "USD" in text and "No average cost for VUAA.MI" in text
    assert "Standard fees" in out.alternatives.index and "Index funds only" not in out.alternatives.index
    spent = float((out.sheet["value"] * np.where(out.sheet["side"] == "BUY", 1, -1)).sum() + out.sheet["total"].sum() + out.sheet["gains_tax"].sum())
    assert out.plan.cash == pytest.approx(out.plan.summary["cash_before"] - spent, abs=0.01)
    as_of = {m.key: str(m.close.index[-1].date()) for m in world.markets}
    text = orders_markdown(out.sheet, out.plan, FEES, as_of, out.blocking, out.warnings, out.inputs.spot)
    page = account_html(
        out.plan, out.inputs, out.sheet, out.ideas, FEES, as_of, world.mix, out.status, alternatives=out.alternatives,
        unresearched=out.unresearched, my_ideas=["MSFT", "ZZZ"],
    )
    for ticker in out.sheet.index:
        assert ticker in text and ticker in page
    assert "DO NOT TRADE" not in text
    # The next run recognises a split that the holdings file does not show yet
    state = run_state(out, world, holdings)
    state["prices"]["AAPL"] *= 4.0
    again = plan_day(world, FEES, holdings, now=now.tz_localize("Europe/Rome"), last_run=state)
    assert any("AAPL" in b and "split" in b for b in again.blocking)


def test_multicurrency_run_uses_the_dollars(world):
    day = pd.Timestamp(world.calendar()[-1].date()) + pd.Timedelta(hours=23)
    holdings = Holdings(pd.Series(dtype=float), pd.Series(dtype=float), {"EUR": 9000.0, "USD": 6000.0})
    out = plan_day(world, FEES.with_multicurrency(), holdings, now=day.tz_localize("Europe/Rome"), min_stock_share=0.3)
    rate = out.inputs.spot["USD"]
    assert out.plan.summary["account_value"] == pytest.approx(9000.0 + 6000.0 / rate)
    assert not any("Multicurrency" in w for w in out.warnings)
    dollar = out.sheet[(out.sheet["currency"] == "USD")]
    if len(dollar) and float(dollar["value"].sum()) < 6000.0 / rate:
        assert float(dollar["fx_cost"].sum()) == 0.0


def test_stale_or_simulated_prices_stop_the_orders(world):
    day = pd.Timestamp(world.calendar()[-1].date())
    late = (day + pd.Timedelta(days=9, hours=23)).tz_localize("Europe/Rome")
    blocking, _, _ = check_data(world, now=late)
    assert any("trading days behind" in b for b in blocking)
    blocking, _, _ = check_data(world, now=(day + pd.Timedelta(hours=23)).tz_localize("Europe/Rome"))
    assert blocking == []
    assert check_data(world, simulated=True)[0] == ["the prices are simulated, not real."]
