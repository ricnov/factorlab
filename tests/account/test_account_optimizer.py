"""The whole-share optimizer against full enumeration, its limits, and the account that keeps dollars."""
import itertools

import numpy as np
import pandas as pd
import pytest
from account_worlds import small_world

from factorlab.portfolio.account import fineco_fees, optimize_account, order_costs
from factorlab.portfolio.account import optimizer as opt

SPOT = {"USD": 1.07}


def solve_with_problem(monkeypatch, *args, **kwargs):
    """The plan together with the problem object the optimizer solved."""
    seen = {}
    original = opt._plan

    def spy(tab, prob, n, *rest):
        seen["prob"], seen["n"] = prob, n
        return original(tab, prob, n, *rest)

    monkeypatch.setattr(opt, "_plan", spy)
    plan = optimize_account(*args, **kwargs)
    return plan, seen["prob"], seen["n"]


def enumerate_best(prob, budget):
    best = -np.inf
    counts = [range(int(c) + 1) for c in np.minimum(prob.cap, np.floor(budget / prob.p))]
    for combo in itertools.product(*counts):
        n = np.array(combo, dtype=float)
        if (n * prob.p).sum() > budget or not (n <= prob.cap).all() or int(((n > 0) & ~prob.is_fund).sum()) > prob.max_stocks:
            continue
        if prob.true_cash(n) < min(prob.reserve, prob.cash0) - 1e-6:
            continue
        best = max(best, prob.true_utility(n))
    return best


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("multi, hurdle", [(False, 1.0), (True, 1.0), (False, 2.0), (True, 2.0)])
def test_matches_full_enumeration(monkeypatch, seed, multi, hurdle):
    table, risk = small_world(2, 2, seed, skill=0.06, price_range=(500.0, 1500.0))
    budget = 6000.0
    held = {table.index[0]: 2, "SPX.MI": 1} if seed % 2 else {}
    cash = budget - sum(table.price[t] * n for t, n in held.items())
    fees = fineco_fees(["standard", "band2", "band4"][seed % 3])
    if multi:
        fees = fees.with_multicurrency()
    pockets = {"USD": 0.4 * cash} if multi and seed % 3 == 0 else None
    _, prob, n = solve_with_problem(
        monkeypatch, table, risk, fees, cash, held, spot=SPOT, max_stock_weight=0.4, pockets=pockets, hurdle=hurdle
    )
    best = enumerate_best(prob, budget)
    # A local search: with shares this dear for the account it may miss by up to a basis point (60 cents here)
    assert best - 1e-4 <= prob.true_utility(n) <= best + 1e-9


@pytest.mark.parametrize("plan_name", ["standard", "under30", "trading"])
def test_accounting_adds_up(plan_name):
    table, risk = small_world(12, 8, 3, skill=0.05)
    table["avg_cost"] = table["price"] * 0.8
    held = {"U0": 10, "E1.DE": 5, "SPX.MI": 8}
    plan = optimize_account(table, risk, fineco_fees(plan_name), 9000.0, held, spot=SPOT, cash_buffer=0.01)
    before = 9000.0 + sum(table.price[t] * n for t, n in held.items())
    after = plan.cash + float((plan.shares * table.price.reindex(plan.shares.index)).sum())
    assert before - after == pytest.approx(float(plan.orders["total"].sum() + plan.orders["gains_tax"].sum()), abs=1e-6)
    assert plan.cash == pytest.approx(9000.0 + plan.orders["cash_flow"].sum(), abs=1e-6)
    assert plan.cash >= 0.01 * before - 1e-6
    assert (plan.shares == plan.shares.round()).all()
    stocks = plan.positions[~plan.positions["is_fund"]]
    assert (stocks["value"] <= 0.10 * plan.summary["capital"] + stocks["price"] * stocks["shares_before"] + 1e-6).all()
    parts = {k: v for k, v in plan.summary["utility"].items() if k != "total"}
    assert plan.summary["utility"]["total"] == pytest.approx(sum(parts.values()))


def test_without_forecasts_the_answer_is_the_index_funds():
    table, risk = small_world(30, 20, 1, skill=0.0)
    plan = optimize_account(table, risk, fineco_fees("standard"), 20000.0, {}, spot=SPOT)
    assert plan.summary["n_stocks"] == 0
    assert set(plan.shares.index) <= {"SPX.MI", "ESX.DE", "SEC.MI", "SEC.DE"}
    assert plan.summary["fund_share"] > 0.93
    assert plan.summary["te_after"] < 0.02


def test_high_fees_keep_small_accounts_out_of_single_shares():
    table, risk = small_world(30, 20, 4, skill=0.02)
    cheap = optimize_account(table, risk, fineco_fees("band4"), 100000.0, {}, spot=SPOT)
    dear = optimize_account(table, risk, fineco_fees("standard"), 3000.0, {}, spot=SPOT)
    assert cheap.summary["n_stocks"] > dear.summary["n_stocks"]


def test_the_hurdle_is_how_often_an_order_has_to_earn_its_costs():
    table, risk = small_world(3, 2, 8, skill=0.0)
    fees = fineco_fees("under30")
    base = optimize_account(table, risk, fees, 20000.0, {}, spot=SPOT)
    held, cash = base.shares.to_dict(), base.cash
    share = table.index[~table["is_fund"].astype(bool)][0]
    others = [t for t in table.index if t != share]
    table.loc[others, "can_buy"] = False
    trade = {}
    for gain in np.arange(0.002, 0.08, 0.002):
        table.loc[share, "alpha"] = gain
        for hurdle in (1.0, 2.0, 4.0):
            plan = optimize_account(table, risk, fees, cash + 2000.0, held, spot=SPOT, hurdle=hurdle, cash_buffer=0.09)
            if share in plan.orders.index and hurdle not in trade:
                trade[hurdle] = gain
                assert plan.summary["hurdle"] == hurdle
    # the forecast that is enough rises with the hurdle, and the costs in the plan are always the true ones
    assert trade[1.0] < trade[2.0] < trade[4.0]
    one, two = (optimize_account(table, risk, fees, 20000.0, {}, spot=SPOT, hurdle=h) for h in (1.0, 2.0))
    for plan in (one, two):
        assert plan.summary["costs"] == pytest.approx(plan.orders["total"].sum())
        assert plan.summary["utility"]["costs_now"] == pytest.approx(-plan.orders["total"].sum() / plan.summary["capital"])
    assert two.summary["costs"] <= one.summary["costs"] + 1e-9


def test_does_nothing_when_nothing_helps():
    table, risk = small_world(10, 10, 5, skill=0.0)
    first = optimize_account(table, risk, fineco_fees("standard"), 20000.0, {}, spot=SPOT)
    again = optimize_account(table, risk, fineco_fees("standard"), first.cash, first.shares.to_dict(), spot=SPOT)
    assert again.orders.empty
    assert again.shares.to_dict() == first.shares.to_dict()


def test_forced_share_and_number_of_stocks():
    table, risk = small_world(30, 20, 6, skill=0.005)
    plan = optimize_account(
        table, risk, fineco_fees("under30"), 30000.0, {}, spot=SPOT, min_stock_share=0.3, max_stocks=6, max_stock_weight=0.08
    )
    assert plan.summary["stock_share"] >= 0.3
    assert plan.summary["n_stocks"] <= 6
    assert plan.summary["forced_bonus"] > 0.0


def test_what_may_not_be_bought_is_only_sold():
    table, risk = small_world(6, 6, 7, skill=0.05)
    best = table.loc[~table.is_fund, "alpha"].idxmax()
    table["can_buy"] = True
    table.loc[best, "can_buy"] = False
    plan = optimize_account(table, risk, fineco_fees("band4"), 50000.0, {best: 3}, spot=SPOT)
    assert plan.shares.get(best, 0.0) <= 3


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(cash=-1.0), "cash"),
        (dict(holdings={"U0": -1}), "Short"),
        (dict(holdings={"XX": 1}), "No price"),
        (dict(risk_aversion=np.nan), "risk_aversion"),
        (dict(min_stock_share=1.0), "min_stock_share"),
        (dict(cash_buffer=1.0), "cash_buffer"),
        (dict(pockets={"USD": 10.0}), "keeps it"),
        (dict(spot={}), "exchange rate"),
    ],
)
def test_refuses_bad_input(change, message):
    table, risk = small_world(3, 3, 0)
    kwargs = {"cash": 1000.0, "holdings": {}, "spot": SPOT, **change}
    with pytest.raises((ValueError, KeyError), match=message):
        optimize_account(table, risk, fineco_fees("standard"), kwargs.pop("cash"), kwargs.pop("holdings"), **kwargs)


# -- the account that keeps dollars
def test_exchange_needs_only_the_net_amount():
    rates = {"USD": (0.004, 0.003)}
    # A purchase of 1,000 paid half by the pocket
    done, cost = opt.conversions({"USD": 1000.0}, 0.0, 5000.0, {"USD": 500.0}, rates)
    assert done == {"USD": pytest.approx(500.0)} and cost == pytest.approx(2.0)
    # Dollars received stay: nothing is exchanged
    assert opt.conversions({"USD": -1000.0}, 100.0, 5000.0, {}, rates) == ({}, 0.0)
    # Euro are missing: dollars are sold, enough to pay for the exchange as well
    done, cost = opt.conversions({"USD": 0.0}, 800.0, 300.0, {"USD": 2000.0}, rates)
    assert -done["USD"] - cost == pytest.approx(500.0)
    assert cost == pytest.approx(-done["USD"] * 0.003)


def test_swapping_dollar_shares_needs_no_exchange():
    table, risk = small_world(8, 4, 9, skill=0.0)
    table.loc["U0", "alpha"], table.loc["U1", "alpha"] = -0.20, 0.20
    held = {"U0": float(np.floor(2000 / table.price["U0"]))}
    free = fineco_fees("under30").with_multicurrency()
    plan = optimize_account(table, risk, free, 18000.0, held, spot=SPOT)
    single = optimize_account(table, risk, fineco_fees("under30"), 18000.0, held, spot=SPOT)
    assert "U0" not in plan.shares.index and plan.shares.get("U1", 0.0) > 0
    bought = plan.orders[(plan.orders.side == "BUY") & plan.orders.index.str.startswith("U")]["value"].sum()
    sold = plan.orders[(plan.orders.side == "SELL") & plan.orders.index.str.startswith("U")]["value"].sum()
    rate = free.fx_rate("USD", SPOT["USD"], True)
    assert plan.orders["fx_cost"].sum() == pytest.approx(max(bought - sold, 0.0) * rate, rel=0.02, abs=0.3)
    assert single.orders["fx_cost"].sum() > plan.orders["fx_cost"].sum()
    assert plan.cash == pytest.approx(18000.0 + plan.orders["cash_flow"].sum(), abs=1e-6)


def test_order_costs_table():
    table, _ = small_world(2, 2, 0)
    table["purchase_tax"] = 0.002
    orders = order_costs(table, fineco_fees("standard"), pd.Series({"U0": 10, "E0.DE": -4, "E1.DE": 0}), spot=SPOT)
    assert list(orders["side"]) == ["BUY", "SELL"]
    assert orders.at["E0.DE", "tax"] == 0.0 and orders.at["E0.DE", "fx_cost"] == 0.0
    assert orders.at["U0", "tax"] == pytest.approx(0.002 * orders.at["U0", "value"])
    assert orders.at["U0", "commission"] == pytest.approx(12.95 / 1.07)
