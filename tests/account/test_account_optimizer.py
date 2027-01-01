"""The whole-share optimizer against full enumeration, its limits, and the account that keeps dollars."""
import itertools

import numpy as np
import pandas as pd
import pytest
from account_worlds import small_world

from factorlab.portfolio.account import fineco_fees, optimize_account, order_costs
from factorlab.portfolio.account import optimizer as opt
from factorlab.portfolio.account.switching import SwitchRule

SPOT = {"USD": 1.07}
SWITCH = SwitchRule(places=3, candidates=40, place=2000.0, spread=0.03, trust=0.6)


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
        if prob.true_cash(n) < (prob.reserve if (n > prob.n0).any() else min(prob.reserve, prob.cash0)) - 1e-6:
            continue
        best = max(best, prob.true_utility(n))
    return best


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("multi, hurdle", [(False, 1.0), (True, 1.0), (False, 2.0), (True, 2.0), (False, SWITCH), (True, SWITCH)])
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
    fees = fineco_fees("band4")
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


def two_shares(held_alpha, new_alpha, new="U1", hurdle=SWITCH, least=0.5, old="U0", multi=False, tax=0.0, cash=30.0):
    """An account full of one share, another one that can be bought, and nothing else to do with the money."""
    table, risk = small_world(3, 3, 8, skill=0.0, price_range=(4.0, 6.0))
    table["can_buy"] = table.index == new
    table["drag"] = 0.0
    table.loc[old, "alpha"], table.loc[new, "alpha"] = held_alpha, new_alpha
    table.loc[new, "purchase_tax"] = tax
    held = {old: round(2000.0 / table.price[old])}
    fees = fineco_fees("under30").with_multicurrency() if multi else fineco_fees("under30")
    return optimize_account(
        table, risk, fees, cash, held, spot=SPOT, hurdle=hurdle, max_stocks=1, max_stock_weight=1.0, risk_aversion=0.0,
        min_stock_share=least, polish=False,
    ), table


@pytest.mark.parametrize(
    "old, new, multi, tax, dollars",
    [
        ("U0", "U1", False, 0.0, True), ("U0", "E1.DE", False, 0.0, True), ("E0.DE", "E1.DE", False, 0.006, True),
        ("U0", "U1", True, 0.0, False), ("E0.DE", "U1", True, 0.0, True), ("E0.DE", "E1.DE", True, 0.0, True),
    ],
)
def test_a_switch_has_to_bring_the_gain_of_the_rule_and_no_more(old, new, multi, tax, dollars):
    step = 0.0005
    first = next(a for a in np.arange(0.0, 0.08, step) if new in two_shares(0.01, 0.01 + a, new, old=old, multi=multi, tax=tax)[0].orders.index)
    plan, table = two_shares(0.01, 0.01 + first, new, old=old, multi=multi, tax=tax)
    # what buying and selling it again costs; dollars that a sale brought do not have to be bought, and stay dollars later
    fees = fineco_fees("under30").with_multicurrency() if multi else fineco_fees("under30")
    shares = round(2000.0 / table.price[new])
    buy, sell = (order_costs(table, fees, pd.Series({new: side * shares}), SPOT).iloc[0] for side in (1.0, -1.0))
    cost = buy["total"] - (0.0 if dollars else buy["fx_cost"]) + sell["total"] - (sell["fx_cost"] if multi else 0.0)
    assert first == pytest.approx(float(SWITCH.gain(cost / (shares * table.price[new]))), abs=2 * step)
    # what the switch costs today is in the plan as it is, not as the rule weighs it
    assert plan.summary["utility"]["costs_now"] == pytest.approx(-plan.orders["total"].sum() / plan.summary["capital"])
    assert plan.summary["hurdle"] is None


@pytest.mark.parametrize("hurdle", [2.0, SWITCH])
def test_the_worth_of_orders_does_not_depend_on_what_the_search_took_a_dollar_for(monkeypatch, hurdle):
    table, risk = small_world(4, 4, 3, skill=0.03, price_range=(40.0, 60.0))
    problems, original = [], opt._Problem

    def spy(*args, **kwargs):
        problems.append(original(*args, **kwargs))
        return problems[-1]

    monkeypatch.setattr(opt, "_Problem", spy)
    held = {"U0": 40, "E0.DE": 40}
    optimize_account(table, risk, fineco_fees("under30").with_multicurrency(), 3000.0, held, spot=SPOT, max_stock_weight=0.5, hurdle=hurdle, polish=False)
    assert len(problems) == 4
    at = {t: i for i, t in enumerate(table.index)}
    for orders in ({"U0": -20, "U1": 45}, {"U0": -20, "U1": 10}, {"U0": -20, "E1.DE": 30}, {"E0.DE": -20, "U1": 15, "U2": 15}):      # dollars from a sale, and more
        n = problems[0].n0.copy()
        for t, change in orders.items():
            n[at[t]] += change
        worth = [prob.true_utility(n) for prob in problems]
        assert worth == pytest.approx([worth[0]] * 4, abs=1e-12)
        assert len({round(prob.utility(n), 9) for prob in problems}) > 1


def test_a_cheap_share_replaces_a_dear_one_earlier_than_the_other_way_round():
    def first(new):
        return next(a for a in np.arange(0.0, 0.08, 0.001) if new in two_shares(0.01, 0.01 + a, new)[0].orders.index)

    assert first("E1.DE") < 0.75 * first("U1")


def test_a_sale_only_has_to_pay_for_itself():
    # The forecast of what is held turns bad: with nothing to buy, the rule must not hold the sale back
    free, _ = two_shares(-0.08, -0.5, "U1", 1.0, 0.0)
    ruled, _ = two_shares(-0.08, -0.5, "U1", SWITCH, 0.0)
    assert free.orders["side"].tolist() == ["SELL"] and ruled.shares.to_dict() == free.shares.to_dict()

    def first(hurdle):
        return next(a for a in np.arange(0.0, 0.2, 0.001) if len(two_shares(-a, -0.5, "U1", hurdle, 0.0)[0].orders))

    assert first(1.0) == first(SWITCH) < first(3.0)


@pytest.mark.parametrize("cash", [220.0, 2000.0])
def test_new_cash_buys_more_of_a_pick_for_what_the_rule_asks_of_an_order_of_that_size(cash):
    table, risk = small_world(3, 3, 8, skill=0.0, price_range=(4.0, 6.0))
    table["can_buy"], table["drag"] = table.index.isin(["E0.DE", "U2"]), 0.0
    table.loc["U2", "alpha"] = -0.5                       # the distance between the best and the worst forecast must not decide
    held, fees = {"E0.DE": 400}, fineco_fees("under30")

    def first(hurdle):
        for a in np.arange(-0.03, 0.2, 0.0005):
            table.loc["E0.DE", "alpha"] = a
            plan = optimize_account(table, risk, fees, cash, held, spot=SPOT, hurdle=hurdle, max_stock_weight=1.0, risk_aversion=0.0, polish=False)
            if "BUY" in plan.orders["side"].tolist():
                return a, plan.orders.iloc[0]

    (free, _), (asked, order) = first(1.0), first(SWITCH)
    assert order["value"] > 0.8 * cash
    cost = 2.0 * order["total"] / order["value"]
    assert asked - free == pytest.approx(float(SWITCH.gain(cost)) - cost, abs=0.002)


def test_an_index_fund_only_has_to_earn_its_own_costs():
    table, risk = small_world(4, 4, 2, skill=0.02, price_range=(4.0, 6.0))
    table["can_buy"] = table.index == "SPX.MI"
    for alpha in np.arange(-0.03, 0.03, 0.001):
        table.loc["SPX.MI", "alpha"] = alpha
        once, ruled = (optimize_account(table, risk, fineco_fees("under30"), 3000.0, {}, spot=SPOT, hurdle=h, polish=False) for h in (1.0, SWITCH))
        assert once.shares.equals(ruled.shares)
    assert once.shares.sum() > 0


def test_an_infinite_gain_keeps_what_is_held_and_still_invests_free_cash():
    table, risk = small_world(6, 6, 8, skill=0.02, price_range=(20.0, 60.0))
    never = SwitchRule(places=6, candidates=12, place=2000.0, spread=0.02)
    assert np.isinf(never.gain(0.005))
    options = dict(spot=SPOT, max_stocks=6, max_stock_weight=0.2, risk_aversion=0.1, min_stock_share=0.9)
    hopeless = table.assign(alpha=table["alpha"].where(table.index != "U5", -0.5), can_buy=table.index != "U5")      # not for sale: does not count
    for table, days in ((hopeless, 21.0), (table, 21.0), (table, 63.0), (table, 126.0)):
        plan = optimize_account(table, risk, fineco_fees("under30"), 12_000.0, {}, hurdle=never, holding_days=days, **options)
        assert plan.summary["min_share_met"] and plan.summary["pick_share"] >= 0.9
    held = {t: n for t, n in plan.shares.items() if n > 0}
    better = table.assign(alpha=table["alpha"].where(table.index.isin(list(held)), 0.03), can_buy=~table["is_fund"])
    again = optimize_account(better, risk, fineco_fees("under30"), plan.cash, held, hurdle=never, **options)
    once = optimize_account(better, risk, fineco_fees("under30"), plan.cash, held, hurdle=1.0, **options)
    assert again.orders.empty and len(once.orders) >= 4


def test_does_nothing_when_nothing_helps():
    table, risk = small_world(10, 10, 5, skill=0.0)
    first = optimize_account(table, risk, fineco_fees("standard"), 20000.0, {}, spot=SPOT)
    again = optimize_account(table, risk, fineco_fees("standard"), first.cash, first.shares.to_dict(), spot=SPOT)
    assert again.orders.empty
    assert again.shares.to_dict() == first.shares.to_dict()


def test_forced_share_and_number_of_stocks():
    table, risk = small_world(30, 20, 6, skill=0.005)
    plan = optimize_account(
        table, risk, fineco_fees("band4"), 30000.0, {}, spot=SPOT, min_stock_share=0.3, max_stocks=6, max_stock_weight=0.08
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
    free = fineco_fees("band4").with_multicurrency()
    plan = optimize_account(table, risk, free, 18000.0, held, spot=SPOT)
    single = optimize_account(table, risk, fineco_fees("band4"), 18000.0, held, spot=SPOT)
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


# -- top picks: funds as picks, limits on groups, a least part in picks

def picks_problem(seed, skill=0.06, price_range=(500.0, 1500.0), n_us=2, n_eu=2):
    table, risk = small_world(n_us, n_eu, seed, skill=skill, price_range=price_range)
    table["tactical"] = ~table.index.isin(["SPX.MI", "ESX.DE"])
    table.loc[~table["tactical"], "can_buy"] = False
    names = [t for t in table.index if not table.at[t, "is_fund"]]
    expo = pd.DataFrame(0.0, table.index, ["A", "B"])
    for i, t in enumerate(names):
        expo.at[t, "A" if i % 2 == 0 else "B"] = 1.0
    expo.loc["SEC.MI"] = [0.7, 0.3]
    expo.loc["SEC.DE"] = [0.0, 1.0]
    return table, risk, expo


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("multi", [False, True])
def test_picks_match_full_enumeration(monkeypatch, seed, multi):
    table, risk, expo = picks_problem(seed)
    budget = 6000.0
    held = {table.index[0]: 2, "SPX.MI": 1} if seed % 2 else {}
    cash = budget - sum(table.price[t] * n for t, n in held.items())
    fees = fineco_fees("band4").with_multicurrency() if multi else fineco_fees("band4")
    limits = {"A": 0.5, "B": 0.45}
    _, prob, n = solve_with_problem(
        monkeypatch, table, risk, fees, cash, held, spot=SPOT, max_stock_weight=0.45, max_stocks=3, risk_aversion=1.0, exposures=expo, limits=limits,
    )
    best = -np.inf
    counts = [range(int(c) + 1) for c in np.minimum(prob.cap, np.floor(budget / prob.p))]
    for combo in itertools.product(*counts):
        x = np.array(combo, dtype=float)
        if (x * prob.p).sum() > budget or not prob.feasible(x) or prob.true_cash(x) < min(prob.reserve, prob.cash0) - 1e-6:
            continue
        best = max(best, prob.true_utility(x))
    assert best - 2e-4 <= prob.true_utility(n) <= best + 1e-9


def test_an_account_of_picks_has_the_best_forecasts():
    table, risk, _ = picks_problem(3, skill=0.03, price_range=(20.0, 80.0), n_us=40, n_eu=40)
    rules = dict(spot=SPOT, max_stock_weight=0.13, max_stocks=10, min_stock_share=0.9)
    bold = optimize_account(table, risk, fineco_fees("band4"), 50_000.0, risk_aversion=0.5, **rules)
    near = optimize_account(table, risk, fineco_fees("band4"), 50_000.0, risk_aversion=5.0, **rules)
    stocks = table[~table["is_fund"]]
    assert bold.summary["pick_share"] >= 0.9 and bold.summary["n_picks"] <= 10 and bold.summary["min_share_met"]
    assert bold.positions["weight"].max() <= 0.131
    top = set(stocks["alpha"].nlargest(20).index)
    chosen = [t for t in bold.shares.index if t in stocks.index]
    assert len(top & set(chosen)) >= 0.7 * len(chosen)
    assert bold.summary["utility"]["alpha"] > near.summary["utility"]["alpha"]
    assert bold.summary["te_after"] > near.summary["te_after"]


@pytest.mark.parametrize("seed", range(6))
def test_a_forced_part_in_shares_is_not_overshot(seed):
    table, risk = small_world(50, 50, seed, skill=0.004)
    plan = optimize_account(table, risk, fineco_fees("standard"), 10_000.0, spot=SPOT, hurdle=2.0, min_stock_share=0.25)
    s = plan.summary
    assert s["min_share_met"] and 0.25 <= s["pick_share"] <= 0.25 + 0.10 + 1e-9       # at most one more position
    without = optimize_account(table, risk, fineco_fees("standard"), 10_000.0, spot=SPOT, hurdle=2.0)
    assert without.summary["pick_share"] < 0.25


def test_an_account_just_below_the_forced_part_is_left_alone():
    table, risk = small_world(20, 20, 1, skill=0.0)
    first = optimize_account(table, risk, fineco_fees("standard"), 20_000.0, spot=SPOT, hurdle=2.0, min_stock_share=0.25)
    later = optimize_account(
        table, risk, fineco_fees("standard"), first.cash, first.shares.to_dict(), spot=SPOT, hurdle=2.0, min_stock_share=first.summary["pick_share"] + 0.01
    )
    assert not len(later.orders)


def test_a_part_the_limits_do_not_allow_is_reported():
    table, risk = small_world(20, 20, 1, skill=0.0)
    plan = optimize_account(table, risk, fineco_fees("standard"), 20_000.0, spot=SPOT, min_stock_share=0.5, max_stocks=2)
    assert not plan.summary["min_share_met"] and 0.15 < plan.summary["pick_share"] <= 0.2


@pytest.mark.parametrize("seed", range(8))
def test_orders_never_leave_an_account_with_dollars_worse_than_none(monkeypatch, seed):
    table, risk = small_world(6, 4, seed, skill=0.0)
    fees = fineco_fees("band2").with_multicurrency()
    start = optimize_account(table, risk, fees, 18_000.0, spot=SPOT)
    _, prob, n = solve_with_problem(
        monkeypatch, table, risk, fees, start.cash + 900.0, start.shares.to_dict(), spot=SPOT, hurdle=2.0, pockets={"USD": 900.0}
    )
    assert prob.true_utility(n) >= prob.true_utility(prob.n0) - 1e-12


def test_group_limits_count_what_funds_hold_and_let_an_old_excess_stand():
    table, risk, expo = picks_problem(1, skill=0.05, price_range=(20.0, 60.0), n_us=8, n_eu=8)
    a = [t for t in table.index if expo.at[t, "A"] == 1.0]
    table.loc[a, "alpha"] += 0.10                                    # everything speaks for group A
    table.loc["SEC.MI", "alpha"] += 0.07
    rules = dict(spot=SPOT, risk_aversion=1.0, max_stock_weight=0.25, exposures=expo, limits={"A": 0.35, "B": 0.6})
    plan = optimize_account(table, risk, fineco_fees("band4"), 20_000.0, **rules)
    weight = plan.positions["value"] / plan.summary["capital"]
    assert float((weight * expo["A"].reindex(weight.index)).sum()) <= 0.35 + 1e-9
    assert plan.summary["groups"]["A"]["weight"] > 0.30
    # An account that starts above the limit is not forced to sell, and does not buy more of the group
    held = {a[0]: int(6000 / table.price[a[0]]), a[1]: int(6000 / table.price[a[1]])}
    cash = 20_000.0 - sum(table.price[t] * n for t, n in held.items())
    plan = optimize_account(table, risk, fineco_fees("band4"), cash, held, **{**rules, "max_stock_weight": 0.35})
    before = sum(table.price[t] * n for t, n in held.items()) / plan.summary["capital"]
    weight = plan.positions["value"] / plan.summary["capital"]
    assert float((weight * expo["A"].reindex(weight.index)).sum()) <= before + 1e-9


def test_a_pick_that_is_a_fund_pays_its_sale_and_counts():
    table, risk, _ = picks_problem(2, skill=0.0, n_us=4, n_eu=4, price_range=(20.0, 60.0))
    table["alpha"] = 0.0
    table.loc[["SEC.MI", "SEC.DE"], "alpha"] = 0.08
    plan = optimize_account(
        table, risk, fineco_fees("band4"), 20_000.0, spot=SPOT, risk_aversion=1.0, max_stock_weight=0.3, max_stocks=2
    )
    assert set(plan.shares.index) == {"SEC.MI", "SEC.DE"} and plan.summary["n_picks"] == 2
    assert (plan.positions["exit_cost"] > 0).all()
    assert plan.positions["weight"].max() <= 0.3
    with pytest.raises(KeyError, match="exposures"):
        optimize_account(table, risk, fineco_fees("band4"), 20_000.0, spot=SPOT, limits={"A": 0.3})


def test_purchases_leave_the_cash_reserve_also_when_there_is_less_today():
    table, risk = small_world(12, 8, 3, skill=0.08)
    price = table["price"]
    held = {"SPX.MI": int(20_000 / price["SPX.MI"])}
    wealth = 10.0 + held["SPX.MI"] * price["SPX.MI"]
    plan = optimize_account(table, risk, fineco_fees("band4"), 10.0, held, spot=SPOT, cash_buffer=0.01, risk_aversion=1.0)
    assert (plan.orders["side"] == "BUY").any() and plan.cash >= 0.01 * wealth - 1e-6
    # nothing worth buying: the account may stay as it is, short of the reserve
    flat = table.assign(alpha=0.0)
    plan = optimize_account(flat, risk, fineco_fees("standard"), 10.0, {"SPX.MI": held["SPX.MI"]}, spot=SPOT, cash_buffer=0.01, risk_aversion=1e-6)
    assert not len(plan.orders) and plan.cash == pytest.approx(10.0)
