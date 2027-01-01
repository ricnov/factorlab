"""
Tests of `factorlab.portfolio.construction.whole_shares`: the whole-share portfolio closest in risk to a
target, the cost of orders with a minimum commission, and the three usual rounding rules.
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from factorlab.portfolio.construction import (
    OrderCosts,
    WholeSharePortfolio,
    round_to_whole_shares,
    whole_share_portfolio,
)
from factorlab.portfolio.construction.whole_shares import _cost, _prepare
from factorlab.portfolio.cost_models.fixed import PerTradeCommissionModel


def _case(seed, n, with_costs=False, with_holdings=False):
    rng = np.random.default_rng(seed)
    names = [f"s{i}" for i in range(n)]
    prices = pd.Series(np.exp(rng.uniform(np.log(20), np.log(600), n)), index=names)
    capital = float(np.exp(rng.uniform(np.log(800), np.log(4000))))
    target = pd.Series(rng.dirichlet(np.ones(n) * rng.uniform(0.5, 5)) * rng.uniform(0.9, 1.0), index=names)
    load = rng.normal(1.0, 0.4, (n, 2)) * np.array([0.15, 0.08])
    cov = pd.DataFrame(load @ load.T + np.diag(rng.uniform(0.15, 0.45, n) ** 2), index=names, columns=names)
    costs = None
    if with_costs:
        costs = OrderCosts(min_fee=float(rng.choice([0.0, 0.35, 1.0, 3.0])), rate=float(rng.choice([0.0, 0.0005, 0.002])),
                           half_spread=float(rng.choice([0.0, 0.0005])), buy_tax=float(rng.choice([0.0, 0.002])),
                           max_fee_rate=(0.01 if rng.random() < 0.3 else None))
    held = None
    if with_holdings:
        held = np.floor(pd.Series(rng.dirichlet(np.ones(n)) * rng.uniform(0.3, 0.95), index=names) * capital / prices)
    return dict(target_weights=target, prices=prices, capital=capital, covariance=cov, current_shares=held,
                costs=costs, risk_aversion=3.0, horizon=float(rng.choice([0.1, 0.25, 1.0])))


def _exhaustive(kw):
    """The best affordable share counts by trying all of them."""
    problem, assets = _prepare(kw["target_weights"], kw["prices"], kw["capital"], kw["covariance"], kw["current_shares"],
                               kw["costs"], 0.0, None, 1.0, False, kw["risk_aversion"] * kw["horizon"])
    grid = np.array(list(itertools.product(*[np.arange(0, int(m) + 1) for m in problem.k_max])), dtype=float)
    d = grid * problem.unit - problem.target
    cost = _cost((grid - problem.k0) * problem.lot, problem.price, problem.spread, problem.tax, problem.costs).sum(axis=1)
    value = problem.scale * np.einsum("ij,jk,ik->i", d, problem.raw_cov, d) + cost / problem.capital
    value[(grid * problem.value).sum(axis=1) + cost > problem.budget * (1.0 + 1e-12)] = np.inf
    return float(value.min())


# ---------------------------------------------------------------------------------------------------
# Against an exhaustive search
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("with_costs, with_holdings", [(False, False), (True, False), (True, True)])
def test_finds_the_optimum_of_an_exhaustive_search_on_small_problems(with_costs, with_holdings):
    checked = 0
    for seed in range(12):
        kw = _case(seed, 3 + seed % 3, with_costs, with_holdings)
        problem, _ = _prepare(kw["target_weights"], kw["prices"], kw["capital"], kw["covariance"], kw["current_shares"],
                              kw["costs"], 0.0, None, 1.0, False, 1.0)
        if np.prod(problem.k_max + 1) > 4e5:
            continue
        res = whole_share_portfolio(**kw)
        best = _exhaustive(kw)
        assert res.objective == pytest.approx(best, rel=1e-9, abs=1e-15)
        checked += 1
    assert checked >= 8


def test_never_worse_than_the_rounding_rules_and_always_affordable():
    for seed in range(25):
        kw = _case(100 + seed, 12 + seed % 9, with_costs=seed % 2 == 0, with_holdings=seed % 3 == 0)
        res = whole_share_portfolio(**kw)
        table = res.comparison
        own = table.loc["whole_share_portfolio"]
        assert own["feasible"]
        assert res.cash >= -1e-9 * kw["capital"]
        for rule in ("floor", "greedy", "nearest"):
            if table.loc[rule, "feasible"]:
                assert own["objective"] <= table.loc[rule, "objective"] * (1.0 + 1e-9) + 1e-15
        assert (res.shares >= 0).all()
        assert res.shares.dtype.kind == "i"


# ---------------------------------------------------------------------------------------------------
# What the covariance matrix adds
# ---------------------------------------------------------------------------------------------------
def test_rounding_errors_of_correlated_stocks_are_set_against_each_other():
    # two pairs of near-twins; in each pair the target asks for half a share more than a whole number
    names = ["a1", "a2", "b1", "b2"]
    prices = pd.Series(100.0, index=names)
    target = pd.Series([0.245, 0.245, 0.245, 0.245], index=names)           # 2.45 shares each on 1,000
    vol, rho = 0.3, 0.98
    cov = np.full((4, 4), 0.2 * vol * vol)
    cov[:2, :2] = cov[2:, 2:] = rho * vol * vol
    np.fill_diagonal(cov, vol * vol)
    cov = pd.DataFrame(cov, index=names, columns=names)
    res = whole_share_portfolio(target, prices, 1000.0, covariance=cov)
    by_pair = res.shares.groupby(res.shares.index.str[0]).sum()
    assert by_pair["a"] == 5 and by_pair["b"] == 5                           # 2 + 3 in each pair, 4.9 wanted
    assert sorted(res.shares[["a1", "a2"]]) == [2, 3]
    floor = res.comparison.loc["floor"]
    assert floor["tracking_error"] > 4.0 * res.tracking_error
    # without a covariance matrix every position is rounded on its own, here down: 20% of the account stays in cash
    plain = whole_share_portfolio(target, prices, 1000.0)
    assert (plain.shares == 2).all()
    d = res.weights - target
    assert res.tracking_error == pytest.approx(float(np.sqrt(d @ cov @ d)))


def test_a_cheap_stock_stands_in_for_one_the_account_cannot_buy_when_substitutes_are_allowed():
    names = ["dear", "twin", "other"]
    prices = pd.Series([900.0, 45.0, 50.0], index=names)
    target = pd.Series([0.5, 0.0, 0.5], index=names)
    cov = pd.DataFrame([[0.09, 0.085, 0.01], [0.085, 0.09, 0.01], [0.01, 0.01, 0.09]], index=names, columns=names)
    plain = whole_share_portfolio(target, prices, 1000.0, covariance=cov)
    assert list(plain.shares.index) == ["dear", "other"]
    assert plain.shares["dear"] in (0, 1)
    sub = whole_share_portfolio(target, prices, 1000.0, covariance=cov, substitutes=True)
    assert sub.shares["twin"] > 0
    assert sub.tracking_error < 0.5 * plain.tracking_error
    with pytest.raises(ValueError, match="needs a covariance"):
        whole_share_portfolio(target, prices, 1000.0, substitutes=True)


# ---------------------------------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------------------------------
def test_order_cost_is_the_commission_of_the_per_trade_model_plus_spread_and_tax():
    prices = pd.Series({"a": 50.0, "b": 400.0, "c": 3.0})
    orders = pd.Series({"a": 10.0, "b": -2.0, "c": 1.0})
    costs = OrderCosts(min_fee=1.0, rate=0.0005, per_share=0.005, max_fee_rate=0.01)
    got = costs.order_cost(orders, prices)
    model = PerTradeCommissionModel(min_fee=1.0, rate=0.0005, per_share=0.005, max_fee_rate=0.01)
    capital = 10_000.0
    for name in orders.index:
        new = pd.Series({name: abs(orders[name]) * prices[name] / capital})
        assert got[name] == pytest.approx(model.compute_cost(pd.Series({name: 0.0}), new, prices, capital))
    assert got["a"] == pytest.approx(1.0)                 # the minimum
    assert got["c"] == pytest.approx(0.03)                # capped at 1% of a 3-dollar order
    full = OrderCosts(min_fee=1.0, half_spread=pd.Series({"a": 0.001}), buy_tax=0.002).order_cost(orders, prices)
    assert full["a"] == pytest.approx(1.0 + 0.5 + 1.0)    # commission, spread, tax on the purchase
    assert full["b"] == pytest.approx(1.0)                # no tax on a sale, no spread given for b
    assert OrderCosts().order_cost(pd.Series({"a": 0.0}), prices)["a"] == 0.0
    assert not OrderCosts().any and OrderCosts(buy_tax=pd.Series({"a": 0.001})).any


@pytest.mark.parametrize("kwargs", [dict(min_fee=-1.0), dict(rate=-0.1), dict(max_fee_rate=0.0),
                                    dict(half_spread=-0.001), dict(buy_tax=pd.Series({"a": -0.1}))])
def test_order_costs_refuse_negative_values(kwargs):
    with pytest.raises(ValueError):
        OrderCosts(**kwargs)


def test_minimum_commission_stops_trades_that_do_not_pay_for_it():
    names = [f"s{i}" for i in range(8)]
    prices = pd.Series([40.0, 55.0, 70.0, 85.0, 100.0, 115.0, 130.0, 145.0], index=names)
    target = pd.Series(0.12, index=names)
    cov = pd.DataFrame(0.04 * np.eye(8) + 0.02, index=names, columns=names)
    capital = 5000.0
    held = round_to_whole_shares(target, prices, capital, method="nearest")
    held["s0"] += 1                                       # one share too many of the cheapest stock
    held["s7"] -= 1                                       # one too few of the dearest
    free = whole_share_portfolio(target, prices, capital, covariance=cov, current_shares=held)
    assert free.orders["s0"] == -1 and free.orders["s7"] == 1
    dear = whole_share_portfolio(target, prices, capital, covariance=cov, current_shares=held,
                                 costs=OrderCosts(min_fee=5.0), horizon=0.25)
    assert (dear.orders == 0).all() and dear.cost == 0.0
    cheap = whole_share_portfolio(target, prices, capital, covariance=cov, current_shares=held,
                                  costs=OrderCosts(min_fee=0.01), horizon=0.25)
    assert cheap.orders["s7"] == 1 and cheap.cost > 0.0
    assert cheap.cost == pytest.approx(float(OrderCosts(min_fee=0.01).order_cost(cheap.orders.astype(float), prices).sum()))
    # a longer holding period makes the same order worth its commission
    long = whole_share_portfolio(target, prices, capital, covariance=cov, current_shares=held,
                                 costs=OrderCosts(min_fee=5.0), horizon=50.0)
    assert long.orders["s7"] == 1


def test_costs_need_a_horizon():
    kw = _case(3, 6, with_costs=False)
    kw.pop("horizon")
    whole_share_portfolio(**kw)                                              # no costs: no horizon needed
    with pytest.raises(ValueError, match="horizon is needed"):
        whole_share_portfolio(**{**kw, "costs": OrderCosts(min_fee=1.0)})
    whole_share_portfolio(**{**kw, "costs": OrderCosts()}, horizon=None)     # costs of zero count as none
    with pytest.raises(ValueError, match="must be positive"):
        whole_share_portfolio(**kw, horizon=0.0)
    with pytest.raises(ValueError, match="must be positive"):
        whole_share_portfolio(**{**kw, "risk_aversion": -1.0})


def test_orders_and_their_cost_are_paid_from_the_account():
    kw = _case(7, 15, with_costs=True, with_holdings=True)
    kw["costs"] = OrderCosts(min_fee=1.0, rate=0.001, half_spread=0.0005, buy_tax=0.001)
    res = whole_share_portfolio(**kw)
    assert isinstance(res, WholeSharePortfolio)
    held = kw["current_shares"].reindex(res.shares.index).fillna(0.0)
    assert (res.orders == res.shares - held).all()
    cost = float(kw["costs"].order_cost(res.orders.astype(float), kw["prices"]).sum())
    assert res.cost == pytest.approx(cost)
    value = float((res.shares * kw["prices"].reindex(res.shares.index)).sum())
    assert res.cash == pytest.approx(kw["capital"] - value - cost)
    assert res.cash >= 0.0
    assert res.weights.sum() == pytest.approx(value / kw["capital"])
    own = res.comparison.loc["whole_share_portfolio"]
    assert own["n_orders"] == int((res.orders != 0).sum())
    assert own["objective"] == pytest.approx(res.objective)
    assert res.objective == pytest.approx(3.0 * kw["horizon"] * res.tracking_error ** 2 + cost / kw["capital"])


# ---------------------------------------------------------------------------------------------------
# Constraints and options
# ---------------------------------------------------------------------------------------------------
def test_cash_buffer_and_position_limit_hold():
    kw = _case(11, 10)
    res = whole_share_portfolio(**kw, cash_buffer=0.1, max_weight=0.2)
    assert res.cash >= 0.1 * kw["capital"] - 1e-9
    assert (res.weights <= 0.2 + 1e-12).all()
    # a holding above the limit is brought down even when the order costs more than it gains
    names = list(kw["prices"].index)
    held = pd.Series(0.0, index=names)
    held[names[0]] = np.floor(0.6 * kw["capital"] / kw["prices"][names[0]])
    res = whole_share_portfolio(**{**kw, "current_shares": held, "costs": OrderCosts(min_fee=50.0), "horizon": 0.01},
                                max_weight=0.2)
    assert res.weights[names[0]] <= 0.2 + 1e-12
    for bad in (dict(cash_buffer=1.0), dict(cash_buffer=-0.1), dict(max_weight=0.0), dict(max_weight=1.5)):
        with pytest.raises(ValueError):
            whole_share_portfolio(**kw, **bad)


def test_lot_sizes_fractional_shares_and_board_lots():
    kw = _case(5, 6)
    whole = whole_share_portfolio(**kw)
    frac = whole_share_portfolio(**kw, lot_size=0.0001)
    assert frac.shares.dtype.kind == "f"
    assert np.allclose(frac.shares * 1e4, np.round(frac.shares * 1e4))
    assert frac.tracking_error < 0.05 * max(whole.tracking_error, 1e-12) + 1e-6
    assert frac.cash >= -1e-9
    lots = pd.Series(1.0, index=kw["prices"].index)
    lots.iloc[0] = 10.0
    board = whole_share_portfolio(**{**kw, "capital": 50_000.0}, lot_size=lots)
    assert board.shares.iloc[0] % 10 == 0
    with pytest.raises(ValueError, match="multiples of lot_size"):
        whole_share_portfolio(**{**kw, "current_shares": pd.Series({kw["prices"].index[0]: 3.0})}, lot_size=lots)
    with pytest.raises(ValueError, match="lot_size must be positive"):
        whole_share_portfolio(**kw, lot_size=0.0)


def test_holdings_outside_the_target_are_sold_and_an_overdrawn_account_is_brought_back():
    names = ["a", "b", "c", "old"]
    prices = pd.Series([50.0, 80.0, 120.0, 60.0], index=names)
    target = pd.Series([0.4, 0.3, 0.3], index=names[:3])
    cov = pd.DataFrame(0.03 * np.eye(4) + 0.01, index=names, columns=names)
    held = pd.Series({"old": 20.0, "a": 30.0})                    # worth 2,700 in an account of 2,000
    res = whole_share_portfolio(target, prices, 2000.0, covariance=cov, current_shares=held)
    assert res.shares["old"] == 0
    assert res.cash >= 0.0
    assert set(res.shares.index) == set(names)
    assert res.comparison.loc["whole_share_portfolio", "feasible"]


def test_rounding_rules():
    prices = pd.Series({"a": 30.0, "b": 70.0, "c": 110.0})
    target = pd.Series({"a": 0.35, "b": 0.35, "c": 0.30})
    floor = round_to_whole_shares(target, prices, 1000.0, method="floor")
    assert floor.to_dict() == {"a": 11, "b": 5, "c": 2}
    nearest = round_to_whole_shares(target, prices, 1000.0, method="nearest")
    assert nearest.to_dict() == {"a": 12, "b": 5, "c": 3}       # 1,040: more than the account has
    greedy = round_to_whole_shares(target, prices, 1000.0, method="greedy")
    assert float((greedy * prices).sum()) <= 1000.0
    assert (greedy >= floor).all() and greedy.sum() > floor.sum()
    with pytest.raises(ValueError, match="method must be"):
        round_to_whole_shares(target, prices, 1000.0, method="up")
    res = whole_share_portfolio(target, prices, 1000.0)
    assert not res.comparison.loc["nearest", "feasible"]
    assert res.comparison.loc["floor", "feasible"] and res.comparison.loc["greedy", "feasible"]
    assert list(res.comparison.index) == ["floor", "nearest", "greedy", "whole_share_portfolio"]


def test_search_options_and_repeatability():
    kw = _case(21, 14, with_costs=True, with_holdings=True)
    first = whole_share_portfolio(**kw)
    again = whole_share_portfolio(**kw)
    pd.testing.assert_series_equal(first.shares, again.shares)
    fast = whole_share_portfolio(**kw, thorough=False, starts=("floor",))
    assert first.objective <= fast.objective * (1.0 + 1e-12)
    with pytest.raises(ValueError, match="starts must be"):
        whole_share_portfolio(**kw, starts=("best",))
    with pytest.raises(ValueError, match="starts must be"):
        whole_share_portfolio(**kw, starts=())


def test_input_checks():
    prices = pd.Series({"a": 30.0, "b": 70.0})
    target = pd.Series({"a": 0.5, "b": 0.5})
    cov = pd.DataFrame([[0.04, 0.01], [0.01, 0.09]], index=["a", "b"], columns=["a", "b"])
    with pytest.raises(TypeError):
        whole_share_portfolio(target.to_numpy(), prices, 1000.0)
    with pytest.raises(ValueError, match="capital"):
        whole_share_portfolio(target, prices, 0.0)
    with pytest.raises(ValueError, match="negative weights"):
        whole_share_portfolio(pd.Series({"a": 1.2, "b": -0.2}), prices, 1000.0)
    with pytest.raises(ValueError, match="short positions"):
        whole_share_portfolio(target, prices, 1000.0, current_shares=pd.Series({"a": -1.0}))
    with pytest.raises(ValueError, match="No positive price"):
        whole_share_portfolio(target, pd.Series({"a": 30.0, "b": np.nan}), 1000.0)
    with pytest.raises(ValueError, match="No positive price"):
        whole_share_portfolio(pd.Series({"a": 0.5, "z": 0.5}), prices, 1000.0)
    with pytest.raises(KeyError, match="covariance has no row"):
        whole_share_portfolio(target, prices, 1000.0, covariance=cov.loc[["a"], ["a"]])
    with pytest.raises(ValueError, match="non-positive variance"):
        whole_share_portfolio(target, prices, 1000.0, covariance=cov * 0.0)
    with pytest.raises(ValueError, match="missing or infinite"):
        whole_share_portfolio(target, prices, 1000.0, covariance=cov.where(cov < 0.05))
    with pytest.raises(TypeError, match="covariance must be"):
        whole_share_portfolio(target, prices, 1000.0, covariance=cov.to_numpy())
    with pytest.raises(ValueError, match="Nothing to allocate"):
        whole_share_portfolio(pd.Series({"a": 0.0}), prices, 1000.0)
    with pytest.raises(ValueError, match="unique"):
        whole_share_portfolio(pd.Series([0.5, 0.5], index=["a", "a"]), prices, 1000.0)
    # weights of zero and missing weights are left out, a price nobody needs may be missing
    res = whole_share_portfolio(pd.Series({"a": 1.0, "b": 0.0, "c": np.nan}), pd.Series({"a": 30.0, "c": np.nan}), 1000.0)
    assert list(res.shares.index) == ["a"] and res.shares["a"] == 33


def test_account_too_small_for_any_share_holds_cash():
    prices = pd.Series({"a": 300.0, "b": 700.0})
    res = whole_share_portfolio(pd.Series({"a": 0.5, "b": 0.5}), prices, 200.0)
    assert (res.shares == 0).all() and res.cash == pytest.approx(200.0)
    assert res.tracking_error > 0.0
