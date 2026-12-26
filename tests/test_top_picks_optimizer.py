"""
Tests of the replacement rule for short lists (thresholds, limit, costs that differ by stock), of the planning table and of the
optimizer that applies the rule.
"""

import copy
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from factorlab.backtesting.engine import BacktestEngine
from factorlab.core.base_transform import BaseTransform
from factorlab.portfolio.optimization import EqualWeighted, TopPicksOptimizer, ic_per_bar, plan_top_picks, replacement_band
from factorlab.portfolio.optimization import top_picks
from factorlab.research import PlantedSignals
from factorlab.strategy.strategy import Strategy

DATES = pd.bdate_range("2024-01-01", periods=3)
LOG2 = float(np.log(2.0))


class Risk:
    """A fixed factor structure with the interface of FactorRiskModel."""

    ann_factor = 252

    def __init__(self, n, k, seed):
        rng = np.random.default_rng(seed)
        self.names = [f"S{i:03d}" for i in range(n)]
        factors = [f"f{j}" for j in range(k)]
        vol = np.r_[0.010, np.full(k - 1, 0.004)]
        self.B = pd.DataFrame(np.column_stack([np.ones(n), rng.standard_normal((n, k - 1))]), self.names, factors)
        self.F = pd.DataFrame((0.2 + 0.8 * np.eye(k)) * np.outer(vol, vol), factors, factors)
        self.d = pd.Series(rng.uniform(0.01, 0.03, n) ** 2, self.names)

    def factor_structure(self, date, assets=None, on_missing="raise"):
        assets = self.names if assets is None else list(assets)
        return self.B.loc[assets], self.F, self.d[assets]

    @property
    def cov(self):
        b = self.B.to_numpy()
        return b @ self.F.to_numpy() @ b.T + np.diag(self.d)


def _unit(share, cost, between_looks=1e-6):
    """Time in units of the memory of the scores (a million bars), returns in units of the payoff."""
    return replacement_band(share * 1e4, 1e4, cost, 1.0, LOG2 * 1e6, 1e6, between_looks * 1e6)


# ------------------------------------------------------------------------------------------------------ the thresholds
@pytest.mark.parametrize("a, b", [(-1.5, 2.0), (0.3, 2.4), (-6.0, 1.0)])
def test_passage_times_match_plain_integrals(a, b):
    down = quad(lambda u: np.exp(0.5 * u * u) * norm.sf(u), a, b)[0] * np.sqrt(2 * np.pi)
    up = quad(lambda u: np.exp(0.5 * u * u) * norm.cdf(u), a, b)[0] * np.sqrt(2 * np.pi)
    assert top_picks._time_down(a, b) == pytest.approx(down, rel=1e-8)
    assert top_picks._time_up(a, b) == pytest.approx(up, rel=1e-8)


@pytest.mark.parametrize("share", [0.01, 0.05, 0.2])
@pytest.mark.parametrize("cost", [0.01, 0.3, 2.0])
def test_band_earns_more_than_any_other_band_with_the_same_number_of_names(share, cost):
    band = _unit(share, cost)

    def net(width):
        a = top_picks._lower(width, share)
        cycles = 1.0 / (top_picks._time_down(a, a + width) + top_picks._time_up(a, a + width)) / share
        return (width - cost) * cycles

    width = band.enter - band.leave
    assert band.net == pytest.approx(net(width), rel=1e-5)        # watched all the time
    assert band.advantage == pytest.approx(width)
    others = [net(width * f) for f in (0.5, 0.8, 0.97, 1.03, 1.25, 2.0)]
    assert max(others) < band.net
    assert net(width * 0.999) == pytest.approx(band.net, rel=1e-5)        # the top of the curve is flat
    assert band.net == pytest.approx(band.gross - band.cost) and band.holding_period * band.replacements == pytest.approx(1.0)
    assert band.enter_rank == pytest.approx(norm.sf(band.enter)) and band.leave_rank == pytest.approx(norm.sf(band.leave))


def test_band_without_costs_holds_the_best_and_with_huge_costs_replaces_nothing():
    free = replacement_band(10, 500, 0.0, 0.04, 63)
    assert free.enter == free.leave == pytest.approx(norm.isf(0.02)) and free.advantage == 0.0
    bar = LOG2 / 63
    assert free.net == pytest.approx(0.04 * bar / (1 - np.exp(-bar)) * norm.pdf(norm.isf(0.02)) / 0.02)
    nearly = replacement_band(10, 500, 1e-7, 0.04, 63)
    assert nearly.net == pytest.approx(free.net, rel=0.01) and nearly.advantage < 0.002
    dear = replacement_band(10, 500, 0.5, 0.01, 21)
    assert dear.replacements == dear.gross == dear.cost == dear.net == 0.0 and np.isinf(dear.holding_period) and dear.advantage > 0.05


def test_band_depends_on_the_cost_ratio_only_and_moves_the_right_way():
    one, two = replacement_band(10, 800, 0.004, 0.02, 63), replacement_band(10, 800, 0.008, 0.04, 63)
    assert one.enter == pytest.approx(two.enter) and one.leave == pytest.approx(two.leave) and two.net == pytest.approx(2 * one.net)
    faster = replacement_band(10, 800, 0.004, 0.02, 21)
    dearer = replacement_band(10, 800, 0.012, 0.02, 63)
    assert faster.leave == pytest.approx(dearer.leave, abs=0.15) and faster.cost_ratio == pytest.approx(dearer.cost_ratio, rel=0.02)
    assert dearer.advantage > one.advantage and dearer.net < one.net and dearer.leave_rank > one.leave_rank and dearer.replacements < one.replacements
    assert 3 ** (1 / 3) * 0.9 < dearer.advantage / one.advantage < 3 ** (1 / 3) * 1.2
    assert list(one.to_series().index)[:4] == ["enter", "leave", "enter_rank", "leave_rank"]


def _simulate(costs, n_names, hurdle, seed=0, dt=0.02, steps=1200, paths=6):
    """
    A list looked at every ``dt``, held by the rule 'replace when the gain is above the hurdle of the stock bought'.

    Net return in units of the payoff. A score of ``x`` earns ``x (1 - exp(-dt))`` until the next look.
    """
    rng, m = np.random.default_rng(seed), len(costs)
    keep = np.exp(-dt)
    x = rng.standard_normal((paths, m))
    held, row = np.zeros((paths, m), bool), np.arange(paths)
    held[row[:, None], np.argsort(-x, 1)[:, :n_names]] = True
    earned = paid = 0.0
    burn = steps // 6
    for t in range(steps):
        for _ in range(n_names):
            j, over = np.where(held, x, np.inf).argmin(1), np.where(held, -np.inf, x - hurdle)
            i = over.argmax(1)
            go = over[row, i] > x[row, j]
            if not go.any():
                break
            held[row[go], j[go]], held[row[go], i[go]] = False, True
            paid += float((0.5 * (costs[i] + costs[j]) * go).sum()) * (t >= burn)
        earned += float((x * held).sum()) * (1.0 - keep) * (t >= burn)
        x = keep * x + np.sqrt(1 - keep * keep) * rng.standard_normal((paths, m))
    return (earned - paid) / paths / n_names / ((steps - burn) * dt)


@pytest.mark.parametrize("cost", [0.1, 1.0])
def test_simple_rule_comes_close_to_the_limit_and_stays_below_it(cost):
    m, n = 400, 10
    band = _unit(n / m, cost, 0.02)
    net = _simulate(np.full(m, cost), n, np.full(m, band.advantage))
    assert 0.88 * band.net < net < 1.01 * band.net
    assert net > _simulate(np.full(m, cost), n, np.full(m, 0.3 * band.advantage)) + 0.02
    assert net > _simulate(np.full(m, cost), n, np.full(m, 2.5 * band.advantage)) + 0.02


@pytest.mark.parametrize("cost, between", [(0.3, 0.4), (1.0, 0.7), (2.0, 0.7)])
def test_rare_looks_need_the_lower_hurdle(cost, between):
    m, n = 400, 10
    rare, watched = _unit(n / m, cost, between), _unit(n / m, cost)
    assert rare.net == watched.net and rare.advantage < 0.85 * watched.advantage
    assert watched.advantage - rare.advantage == pytest.approx(2 * 0.5826 * np.sqrt(1 - np.exp(-2 * between)), rel=1e-2)
    assert rare.enter + rare.leave == pytest.approx(watched.enter + watched.leave)

    def earns(hurdle):
        return _simulate(np.full(m, cost), n, np.full(m, hurdle), dt=between, steps=260, paths=30)

    best = max(earns(watched.advantage * f) for f in (0.2, 0.35, 0.5, 0.65, 0.8, 1.0))
    assert earns(rare.advantage) > best - 0.015 and earns(rare.advantage) > earns(watched.advantage) + 0.05
    assert earns(rare.advantage) < watched.net


def test_net_is_a_limit_also_for_scores_that_last_a_few_bars():
    """The payoff of a score is measured over a bar in which it fades already; the limit has to allow for that."""
    m, n, half_life = 400, 10, 2.0
    band = replacement_band(n, m, 0.3 / (LOG2 / half_life), 1.0, half_life, 1.0)        # a bar is the unit of time
    keep = 0.5 ** (1 / half_life)
    bar = LOG2 / half_life
    nets = [_simulate(np.full(m, 0.3 * (1 - keep) / bar), n, np.full(m, h), dt=bar, steps=400, paths=20) for h in (0.3, 0.6, 0.9, 1.2)]
    # _simulate counts (1 - keep) x a bar and time in units of the memory; here a bar earns x
    assert 0.6 * band.net < max(nets) * bar / (1 - keep) < band.net


def test_hurdle_of_the_stock_bought_beats_one_hurdle_when_costs_differ():
    m, n = 400, 10
    costs = np.repeat([0.2, 1.0], m // 2)
    own = np.array([_unit(n / m, c, 0.02).advantage for c in costs])
    single = np.full(m, _unit(n / m, 0.6, 0.02).advantage)
    assert _simulate(costs, n, own) > _simulate(costs, n, single) + 0.1


@pytest.mark.parametrize("bad", [
    {"n_names": 0}, {"n_names": 300}, {"round_trip_cost": -0.01}, {"round_trip_cost": np.nan}, {"payoff": 0.0}, {"half_life": 0}, {"ann_factor": np.inf}, {"look_every": 0},
])
def test_band_refuses_impossible_inputs(bad):
    with pytest.raises(ValueError):
        replacement_band(**{"n_names": 10, "n_assets": 500, "round_trip_cost": 0.005, "payoff": 0.03, "half_life": 63, **bad})


# ------------------------------------------------------------------------------------------------------ the plan
def test_ic_per_bar_adds_up_to_the_ic_over_the_horizon():
    per_bar = ic_per_bar(0.03, 21, 63)
    r = 0.5 ** (1 / 63)
    assert per_bar * sum(r ** k for k in range(21)) / np.sqrt(21) == pytest.approx(0.03)
    assert ic_per_bar(0.03, 1, 63) == pytest.approx(0.03)
    with pytest.raises(ValueError):
        ic_per_bar(0.03, 0, 63)


def test_plan_agrees_with_the_band_and_with_itself():
    plan = plan_top_picks(500, 0.02, 63, 0.28, 25_000, 3.4, 0.002, names=(5, 10, 40), ic_volatility=0.03, ic_error=0.01, common_tracking_error=0.05)
    row = plan.loc[10]
    assert row["round_trip_cost"] == pytest.approx(2 * (0.002 + 3.4 / 2500))
    payoff = ic_per_bar(0.02, 21, 63) * 0.28 * np.sqrt(252)
    band = replacement_band(10, 500, row["round_trip_cost"], payoff, 63)
    assert row["net"] == pytest.approx(band.net) and row["leave_rank"] == pytest.approx(band.leave_rank)
    assert row["orders_per_year"] == pytest.approx(20 * band.replacements)
    assert (plan["growth"] - (plan["net"] - 0.5 * plan["tracking_error"] ** 2)).abs().max() < 1e-12
    assert plan["tracking_error"].is_monotonic_decreasing and (plan["tracking_error"] > 0.05).all()
    odds = plan[["beats_1y", "beats_3y", "beats_5y"]]
    assert ((odds > 0.0) & (odds < 1.0)).all().all() and (odds["beats_1y"] < odds["beats_5y"]).all()
    for k in plan.index:        # at the break-even skill the list only keeps up
        at = plan_top_picks(500, plan.loc[k, "break_even_ic"], 63, 0.28, 25_000, 3.4, 0.002, names=(k,), ic_volatility=0.03, common_tracking_error=0.05)
        assert at.loc[k, "growth"] == pytest.approx(0.0, abs=1e-5) and at.loc[k, "beats_5y"] == pytest.approx(0.5, abs=1e-3)


def test_plan_row_by_hand():
    row = plan_top_picks(500, 0.02, 63, 0.28, 25_000, 3.4, 0.002, names=(10,), ic_volatility=0.03, ic_error=0.01, common_tracking_error=0.05, years=(2,), look_every=5).loc[10]
    payoff = ic_per_bar(0.02, 21, 63) * 0.28 * np.sqrt(252)
    band = replacement_band(10, 500, 2 * (0.002 + 3.4 / 2500), payoff, 63, look_every=5)
    assert row["leave_rank"] == band.leave_rank and row["holding_months"] == pytest.approx(12 * band.holding_period)
    te = np.sqrt(0.28 ** 2 / 10 + (0.28 * band.gross / payoff * 0.03) ** 2 + 0.05 ** 2)
    assert row["tracking_error"] == pytest.approx(te)
    doubt = band.gross / 0.02 * 0.01
    odds = norm.cdf(2 * (band.net - te ** 2 / 2) / np.sqrt(2 * te ** 2 + 4 * doubt ** 2))
    assert row["beats_2y"] == pytest.approx(odds)


def test_plan_leaves_out_lists_that_are_too_long_and_says_when_no_skill_would_do():
    kwargs = dict(ic=0.02, half_life=63, volatility=0.28, capital=25_000)
    with pytest.warns(RuntimeWarning, match=r"\[30, 40\]"):
        plan = plan_top_picks(50, **kwargs)
    assert list(plan.index) == [5, 10, 15, 20]
    with pytest.raises(ValueError, match="less than half"):
        plan_top_picks(50, names=(25,), **kwargs)
    assert np.isinf(plan_top_picks(500, names=(10,), order_fee=1e6, **kwargs).loc[10, "break_even_ic"])


def test_plan_doubt_about_the_skill_pulls_the_odds_to_one_half():
    kwargs = dict(n_assets=500, ic=0.02, half_life=63, volatility=0.28, capital=25_000, order_fee=3.4, cost_rate=0.002, names=(10,))
    sure, unsure = plan_top_picks(**kwargs), plan_top_picks(**kwargs, ic_error=0.02)
    assert sure.loc[10, "net"] == unsure.loc[10, "net"] and 0.5 < unsure.loc[10, "beats_5y"] < sure.loc[10, "beats_5y"]
    for bad in ({"capital": 0}, {"ic": 0.0}, {"order_fee": -1}, {"ic_error": -0.1}, {"common_tracking_error": np.inf}):
        with pytest.raises(ValueError):
            plan_top_picks(**{**kwargs, **bad})


# ------------------------------------------------------------------------------------------------------ the optimizer
def _market(n=60, seed=0):
    rng = np.random.default_rng(seed + 50)
    risk = Risk(n, 3, seed)
    return SimpleNamespace(risk=risk, names=risk.names, score=pd.Series(rng.standard_normal(n), risk.names), window=pd.DataFrame(0.0, DATES, risk.names),
                           cap=pd.Series(np.exp(rng.standard_normal(n)), risk.names))


def _picks(m, prev=None, score=None, **kwargs):
    kwargs = {"n_names": 5, "risk_model": m.risk, "ic": 0.01, **kwargs}
    opt = TopPicksOptimizer(**kwargs)
    return opt, opt.fit(m.window).transform(m.score if score is None else score, prev)


def _utility(m, w, bench, lam, ic=0.01):
    cov = m.risk.cov * 252
    alpha = ic * np.sqrt(np.diag(m.risk.cov)) * m.score.to_numpy() * 252
    x = w.reindex(m.names).fillna(0.0).to_numpy()
    return float(alpha @ x - lam * (x - bench) @ cov @ (x - bench))


def test_first_list_is_equal_weighted_and_without_risk_aversion_the_best_forecasts():
    m = _market()
    opt, w = _picks(m, risk_aversion=0.0)
    best = (m.score * np.sqrt(np.diag(m.risk.cov))).nlargest(5).index
    assert set(w[w > 0].index) == set(best) and w[w > 0].tolist() == pytest.approx([0.2] * 5)
    assert set(opt.diagnostics_["bought"]) == set(best) and opt.diagnostics_["sold"] == [] and opt.diagnostics_["turnover"] == pytest.approx(0.5)
    _, part = _picks(m, risk_aversion=0.0, budget=0.8)
    assert part.sum() == pytest.approx(0.8) and part[part > 0].tolist() == pytest.approx([0.16] * 5)


def test_swaps_are_worth_what_they_say_and_never_less_than_the_hurdle():
    m, lam = _market(), 1.0
    bench = np.full(len(m.names), 1 / len(m.names))
    prev = pd.Series(0.0, m.names)
    prev.iloc[:5] = 0.2
    opt, w = _picks(m, prev, risk_aversion=lam, advantage=0.10)
    swaps = opt.diagnostics_["swaps"]
    assert swaps and all(s["gain"] > 0.10 == s["advantage"] for s in swaps)
    path = prev.copy()
    for s in swaps:
        after = path.copy()
        after[s["sold"]], after[s["bought"]] = 0.0, 0.2
        assert _utility(m, after, bench, lam) - _utility(m, path, bench, lam) == pytest.approx(0.2 * s["gain"], abs=1e-12)
        path = after
    pd.testing.assert_series_equal(path, w, check_names=False)
    held = w.index[w > 0]        # no swap above the hurdle is left
    base = _utility(m, w, bench, lam)
    for j in held:
        for i in w.index[w == 0]:
            other = w.copy()
            other[j], other[i] = 0.0, 0.2
            assert _utility(m, other, bench, lam) - base <= 0.2 * 0.10 + 1e-12


def test_weights_drift_and_only_a_pick_above_the_limit_is_cut():
    m = _market()
    _, first = _picks(m)
    drifted = first.copy()
    names = list(first.index[first > 0])
    drifted[names] = [0.17, 0.23, 0.19, 0.21, 0.20]
    opt, w = _picks(m, drifted, advantage=10.0)
    pd.testing.assert_series_equal(w, drifted, check_names=False)
    assert opt.diagnostics_["turnover"] == 0.0 and opt.diagnostics_["swaps"] == [] and opt.diagnostics_["trimmed"] == []
    drifted[names] = [0.34, 0.16, 0.17, 0.16, 0.17]
    opt, w = _picks(m, drifted, advantage=10.0)
    assert w[names[0]] == pytest.approx(0.2) and opt.diagnostics_["trimmed"] == [names[0]]
    assert 0.96 <= w.sum() <= 1.0 and w.max() <= 0.2 + 1e-9        # what the cut frees brings the small picks back to an equal share


def test_the_best_pick_is_cut_like_any_other():
    m = _market()
    _, first = _picks(m, risk_aversion=0.0)
    value = m.score * np.sqrt(np.diag(m.risk.cov))
    grown = first.where(first == 0.0, 0.165)
    grown[value.idxmax()] = 0.34
    opt, w = _picks(m, grown, risk_aversion=0.0, advantage=10.0)
    assert w[value.idxmax()] == pytest.approx(0.2) and opt.diagnostics_["trimmed"] == [value.idxmax()] and w.max() <= 0.2 + 1e-9


def test_new_money_restores_equal_places():
    m = _market()
    _, twenty = _picks(m, n_names=20, risk_aversion=0.0)
    _, w = _picks(m, twenty, risk_aversion=0.0, advantage=10.0)
    assert w[w > 0].tolist() == pytest.approx([0.2] * 5)
    _, five = _picks(m, risk_aversion=0.0)
    _, w = _picks(m, five / 2, risk_aversion=0.0, advantage=10.0)
    pd.testing.assert_series_equal(w, five, check_names=False)


def test_list_above_the_budget_is_scaled_down():
    m = _market()
    _, first = _picks(m, risk_aversion=0.0)
    opt, w = _picks(m, first, risk_aversion=0.0, advantage=10.0, budget=0.8)
    assert w[w > 0].tolist() == pytest.approx([0.16] * 5) and opt.diagnostics_["scaled"] and opt.diagnostics_["cash"] == pytest.approx(0.0)
    opt, w = _picks(m, first * 0.83, risk_aversion=0.0, advantage=10.0, budget=0.8)        # drifted a little above it: left alone
    pd.testing.assert_series_equal(w, first * 0.83, check_names=False)
    assert not opt.diagnostics_["scaled"]


def test_default_hurdle_is_the_band_of_the_day_and_a_higher_cost_trades_less():
    m = _market()
    prev = pd.Series(0.0, m.names)
    prev.iloc[:5] = 0.2
    cheap, w0 = _picks(m, prev, round_trip_cost=0.0)
    dear, w1 = _picks(m, prev, round_trip_cost=0.05)
    alpha = 0.01 * np.sqrt(np.diag(m.risk.cov)) * m.score * 252
    band = replacement_band(5, 60, 0.05, float(np.std(alpha)), 63)
    assert dear.diagnostics_["advantage"] == pytest.approx(band.advantage) and dear.diagnostics_["band"] == band
    assert cheap.diagnostics_["advantage"] == 0.0 and len(dear.diagnostics_["swaps"]) < len(cheap.diagnostics_["swaps"])


def test_costs_by_stock_keep_the_list_away_from_what_is_dear_to_trade():
    m = _market(seed=3)
    cost = pd.Series(np.where(np.arange(60) % 2 == 0, 0.002, 0.04), m.names)
    opt, w = _picks(m, round_trip_cost=cost, risk_aversion=0.0)
    _, same = _picks(m, round_trip_cost=float(cost.median()), risk_aversion=0.0)
    assert (cost[w[w > 0].index] == 0.002).sum() > (cost[same[same > 0].index] == 0.002).sum()
    prev = same
    opt, _ = _picks(m, prev, -m.score, round_trip_cost=cost, risk_aversion=0.0)
    alpha = 0.01 * np.sqrt(np.diag(m.risk.cov)) * m.score * 252
    for s in opt.diagnostics_["swaps"]:
        assert s["advantage"] == pytest.approx(replacement_band(5, 60, cost[s["bought"]], float(np.std(alpha)), 63).advantage)
    wide = pd.DataFrame([cost, cost * 2], index=[DATES[0], DATES[2]])
    late, _ = _picks(m, round_trip_cost=wide)
    early, _ = _picks(m, round_trip_cost=cost * 2)
    assert late.diagnostics_["advantage"] == pytest.approx(early.diagnostics_["advantage"])
    many = pd.Series(np.linspace(0.001, 0.05, 60), m.names)        # many different costs: read off a curve
    a = np.array([replacement_band(5, 60, c, 0.4, 63).advantage for c in many])
    opt = TopPicksOptimizer(5, round_trip_cost=many, ann_factor=252)
    opt.fit(m.window)
    score = pd.Series(np.r_[np.full(30, 0.4), np.full(30, -0.4)], m.names).to_numpy()
    b = opt._hurdle(score, np.ones(60, bool), m.names, DATES[-1])[0]
    assert np.abs(b / a - 1).max() < 0.002


def test_unknown_costs_warn_or_fail():
    m = _market()
    cost = pd.Series(0.004, m.names)
    cost.iloc[3], cost.iloc[4] = np.nan, 0.02
    with pytest.warns(RuntimeWarning, match="take the highest one"):
        opt, _ = _picks(m, round_trip_cost=cost)
    assert opt._round_trips(m.names[:5], DATES[-1]).tolist() == [0.004, 0.004, 0.004, 0.02, 0.02]
    with pytest.raises(ValueError, match="knows none"):
        _picks(m, round_trip_cost=pd.Series(0.004, ["other"]))
    with pytest.raises(ValueError, match=">= 0"):
        _picks(m, round_trip_cost=pd.Series(-0.004, m.names))


def test_group_limit_holds_for_purchases():
    m = _market()
    labels = np.where(m.score.rank(ascending=False) <= 12, "hot", np.where(np.arange(60) % 2 == 0, "even", "odd"))
    groups = pd.Series(labels, m.names)
    kwargs = dict(risk_aversion=0.0, groups=groups, max_group_weight=0.4)
    _, free = _picks(m, risk_aversion=0.0)
    _, w = _picks(m, **kwargs)
    assert free.groupby(groups).sum()["hot"] > 0.4 and w.groupby(groups).sum().max() <= 0.4 + 1e-9 and w.sum() == pytest.approx(1.0)
    prev = pd.Series(0.0, m.names)
    prev[list(groups.index[groups == "even"][:2]) + list(groups.index[groups == "odd"][:3])] = 0.2
    _, w = _picks(m, prev, advantage=0.0, **kwargs)
    assert w.groupby(groups).sum()["hot"] == pytest.approx(0.4)
    hot = m.score[groups == "hot"].sort_values().index
    prev = pd.Series(0.0, m.names)
    prev[list(hot[:3])] = 0.2        # grown above the limit with prices: left alone, and a swap inside the group would not mend it
    prev[groups.index[groups == "even"][:2]] = 0.2
    _, w = _picks(m, prev, advantage=10.0, **kwargs)
    pd.testing.assert_series_equal(w, prev, check_names=False)
    with pytest.warns(RuntimeWarning, match="without a group"):
        _picks(m, risk_aversion=0.0, groups=groups.drop("S000"), max_group_weight=0.4)


def test_missing_scores_do_not_sell_and_cannot_be_bought():
    m = _market()
    _, first = _picks(m, risk_aversion=0.0)
    names = list(first.index[first > 0])
    score = m.score.copy()
    score[names[0]] = np.nan
    unheld = m.score.drop(names).idxmax()
    score[unheld] = np.nan
    opt, w = _picks(m, first, score, risk_aversion=0.0, advantage=5.0)
    pd.testing.assert_series_equal(w, first, check_names=False)
    empty, w = _picks(m, None, score, risk_aversion=0.0)
    assert w[names[0]] == w[unheld] == 0.0 and (w > 0).sum() == 5


def _stock_market(n=400, seed=0):
    """As many stocks as an index has, with volatilities and an information coefficient as in the guide."""
    m = _market(n, seed)
    m.risk.B[:], m.risk.F[:] = 0.0, np.eye(3) * 1e-12
    m.risk.d[:] = 0.28 ** 2 / 252
    return m, dict(n_names=10, ic=ic_per_bar(0.02, 21, 63), half_life=63, round_trip_cost=0.006, look_every=5)


def test_pick_whose_score_is_missing_for_a_while_is_judged_by_its_last_one():
    m, kwargs = _stock_market()
    opt = TopPicksOptimizer(risk_model=m.risk, **kwargs)

    def look(day, score, prev):
        window = pd.DataFrame(0.0, pd.bdate_range("2023-01-02", periods=day + 2)[-20:], m.names)
        return opt.fit(window).transform(score, prev)

    first = look(100, m.score, None)
    picks = list(first.index[first > 0])
    gap = m.score.where(~m.score.index.isin(picks))
    gap[gap.nlargest(3).index] = 3.0
    assert m.score[picks].min() > 1.8                # an average stock would be far below the best one outside
    pd.testing.assert_series_equal(look(101, gap, first), first, check_names=False)
    assert opt.diagnostics_["without_score"] == picks and opt.diagnostics_["swaps"] == []
    value = 0.28 / np.sqrt(252) * kwargs["ic"] * 252 * (m.score - m.score.mean())
    assert opt.diagnostics_["expected_return"] == pytest.approx(0.5 ** (1 / 63) * float(value @ first), rel=0.02)
    # the last score fades: in the end others are better by more than the hurdle
    later = first
    for day in range(110, 700, 10):
        later = look(day, gap, later)
        if opt.diagnostics_["swaps"]:
            break
    assert 130 < day < 400 and 0 < len(opt.diagnostics_["swaps"])
    # a new backtest starts without memories; a pick that was never seen with a score is kept
    pd.testing.assert_series_equal(look(50, gap, first), first, check_names=False)
    assert opt._seen.keys() == set(gap.dropna().index)


@pytest.mark.parametrize("dates", [
    pd.bdate_range("2024-01-01", periods=40), pd.date_range("2024-01-01", periods=40, freq="h"), pd.RangeIndex(40),
    pd.date_range("2024-01-01", periods=40, tz="America/New_York"),
], ids=["days", "hours", "numbers", "time zone"])
def test_remembered_scores_fade_by_bars_whatever_the_dates_are(dates):
    m = _market()
    alpha = pd.Series(np.zeros(60), m.names)
    pick, others = m.names[0], m.names[1:]
    alpha[pick] = 0.01
    alpha[others[:30]], alpha[others[30:]] = 1e-5, -1e-5            # an average near zero
    held = pd.Series(0.0, m.names)
    held[pick] = 1.0
    frame = pd.DataFrame(0.0, dates, m.names)
    for gap in (3, 6, 12, 23):
        opt = TopPicksOptimizer(1, risk_model=SimpleNamespace(factor_structure=lambda d, a, on_missing="drop": m.risk.factor_structure("2024-01-01", a)),
                                half_life=6, risk_aversion=0.0, advantage=10.0, ann_factor=252)
        opt.fit(frame.iloc[:1]).transform(alpha, held)
        full = opt.diagnostics_["expected_return"]
        opt.fit(frame.iloc[: gap + 1]).transform(alpha.where(alpha.index != pick), held)
        assert opt.diagnostics_["expected_return"] / full == pytest.approx(0.5 ** (gap / 6), abs=0.02)


def test_memory_of_scores_stays_with_its_own_optimizer():
    m = _market()
    one = TopPicksOptimizer(5, risk_model=m.risk, half_life=2)
    two = copy.copy(one)
    held = one.fit(m.window).transform(0.0002 * m.score)
    assert not two._seen
    # what the first one has seen since does not reach a shallow copy: it has never seen these picks with a score
    two.fit(m.window).transform((-0.0002 * m.score).where(held == 0), held)
    assert not two.diagnostics_["swaps"]
    # dates with and without a time zone may follow each other
    aware = m.window.set_axis(m.window.index.tz_localize("Europe/Rome") + pd.Timedelta(days=30))
    risk = one.risk_model
    one.risk_model = SimpleNamespace(factor_structure=lambda d, a, on_missing="drop": risk.factor_structure(m.window.index[-1], a))
    assert one.fit(aware).transform(0.0002 * m.score, held).sum() == pytest.approx(1.0)


def test_a_day_on_which_one_market_is_closed_uses_the_whole_universe_for_the_hurdle():
    m, kwargs = _stock_market()
    opt = TopPicksOptimizer(risk_model=m.risk, **kwargs)
    first = opt.fit(m.window).transform(m.score, None)
    before = opt.diagnostics_["advantage"]
    half = m.score.where(np.arange(400) < 200)
    opt.hold_fixed(first[half.isna()])
    w = opt.transform(half, first)
    pd.testing.assert_series_equal(w, first, check_names=False)
    assert opt.diagnostics_["advantage"] == pytest.approx(before, rel=1e-9)


def test_picks_do_not_take_turns_when_money_is_left_over():
    """A pick topped up to one and a half places looks worse than another stock at one place, which is topped up in its turn."""
    rounds = 0
    for seed in range(60):
        m = _market(seed=seed)
        held = m.score.nlargest(8).index[2:5]
        prev = pd.Series(0.0, m.names)
        prev[held] = [0.1, 1 / 3, 1 / 3]
        opt = TopPicksOptimizer(3, ic=0.005, risk_model=m.risk, risk_aversion=3.0, advantage=0.0)
        opt.fit(m.window)
        opt.hold_fixed(prev[held[:1]])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            w = opt.transform(m.score, prev)
        rounds += len(opt.diagnostics_["swaps"])
        assert w.sum() > 0.93
    assert rounds > 10


def test_equal_scores_replace_nothing():
    m = _market()
    prev = pd.Series(0.0, m.names)
    prev.iloc[:5] = 0.2
    opt, w = _picks(m, prev, pd.Series(1.0, m.names), ic=None)
    pd.testing.assert_series_equal(w, prev, check_names=False)
    assert opt.diagnostics_["band"] is None and np.isinf(opt.diagnostics_["advantage"])


def test_pick_without_a_risk_forecast_is_sold_with_a_warning():
    m = _market()

    class Partial(Risk):
        def factor_structure(self, date, assets=None, on_missing="raise"):
            return super().factor_structure(date, [a for a in assets if a != "S000"], on_missing)

    risk = Partial(60, 3, 0)
    prev = pd.Series(0.0, m.names)
    prev.iloc[:5] = 0.2
    with pytest.warns(RuntimeWarning, match="S000"):
        opt, w = _picks(m, prev, risk_model=risk, advantage=10.0)
    assert w.get("S000", 0.0) == 0.0 and (w > 0).sum() == 5 and w.sum() == pytest.approx(1.0)
    assert "S000" in opt.diagnostics_["sold"] and len(opt.diagnostics_["bought"]) == 1 and opt.diagnostics_["turnover"] == pytest.approx(0.2)


def test_shorter_list_sells_the_worst_and_empty_places_are_filled():
    m = _market()
    lam = 1.0
    _, ten = _picks(m, n_names=10, risk_aversion=lam)
    opt, w = _picks(m, ten, risk_aversion=lam, advantage=10.0)
    path, bench, cov = ten.copy(), np.full(60, 1 / 60), m.risk.cov * 252
    while (path > 0).sum() > 5:         # each time the one whose sale costs the least utility
        path[max(path.index[path > 0], key=lambda a: _utility(m, path.where(path.index != a, 0.0), bench, lam))] = 0.0
    assert set(w[w > 0].index) == set(path[path > 0].index) and len(opt.diagnostics_["sold"]) == 5
    value = m.score * np.sqrt(np.diag(m.risk.cov))
    three = ten.where(ten.index.isin(list(ten[ten > 0].index[:3])), 0.0) * 2
    _, w = _picks(m, three, risk_aversion=0.0, advantage=10.0)
    assert (w > 0).sum() == 5 and w.sum() == pytest.approx(1.0) and w.max() <= 0.2 + 1e-9
    assert set(w[w > 0].index) >= set(three[three > 0].index) and value.drop(list(three[three > 0].index)).idxmax() in w[w > 0].index


def test_benchmark_changes_the_list_and_total_risk_leans_to_low_beta():
    m = _market(n=80, seed=1)
    m.risk.B.iloc[:, 0] = np.linspace(0.4, 1.6, 80)
    m.score = pd.Series(np.random.default_rng(0).standard_normal(80), m.names)
    beta = m.risk.B.iloc[:, 0]
    _, active = _picks(m, risk_aversion=3.0, benchmark="equal", n_names=8)
    _, total = _picks(m, risk_aversion=3.0, benchmark=None, n_names=8)
    assert beta @ total < beta @ active - 0.1
    _, cap = _picks(m, risk_aversion=3.0, benchmark=m.cap.reindex(m.names).fillna(1.0), n_names=8)
    assert not cap.equals(active)


def test_hurdle_follows_the_half_life_the_looks_and_the_stocks_that_have_a_score():
    m = _market()
    score = m.score.copy()
    score.iloc[40:] = np.nan
    alpha = (0.01 * np.sqrt(np.diag(m.risk.cov)) * m.score * 252).iloc[:40]
    opt, _ = _picks(m, None, score, half_life=21, look_every=5, round_trip_cost=0.02)
    assert opt.diagnostics_["advantage"] == pytest.approx(replacement_band(5, 40, 0.02, float(np.std(alpha)), 21, 252, 5).advantage)


def test_swap_that_adds_most_money_comes_first_and_places_are_made_equal():
    m = _market()
    order = m.score.sort_values().index
    m.risk.F[:] = 0.0
    m.risk.d[:] = 0.02 ** 2                    # nothing but the scores tells the stocks apart
    prev = pd.Series(0.0, m.names)
    prev[list(order[:2])], prev[list(order[30:33])] = [0.10, 0.27], [0.21, 0.21, 0.21]
    opt, w = _picks(m, prev, risk_aversion=0.0, advantage=0.12)
    first = opt.diagnostics_["swaps"][0]
    assert first["sold"] == order[1] and first["bought"] == order[-1]        # the larger position, though the other has the worse score
    assert w[order[-1]] == pytest.approx(0.2) and w[order[-2]] == pytest.approx(0.17, abs=1e-9)        # 0.27 is cut to a place, 0.10 gets what that frees
    assert w.sum() == pytest.approx(1.0)


def test_only_what_is_traded_in_the_end_is_reported():
    swaps = []
    TopPicksOptimizer._record_swap(swaps, "A", "B", 0.1, 0.05)
    TopPicksOptimizer._record_swap(swaps, "B", "C", 0.2, 0.06)
    assert swaps == [{"sold": "A", "bought": "C", "gain": pytest.approx(0.3), "advantage": 0.06}]
    TopPicksOptimizer._record_swap(swaps, "D", "A", 0.1, 0.07)
    assert swaps == [{"sold": "D", "bought": "C", "gain": pytest.approx(0.4), "advantage": 0.06}]
    TopPicksOptimizer._record_swap(swaps, "C", "D", 0.1, 0.07)
    assert swaps == []


@pytest.mark.parametrize("seed", range(6))
def test_no_swap_above_the_hurdle_is_left_undone(seed):
    m = _market(seed=seed)
    prev = pd.Series(0.0, m.names)
    prev.iloc[seed:seed + 3] = 1 / 3
    opt, w = _picks(m, prev, n_names=3, risk_aversion=6.0, advantage=0.0)
    again, same = _picks(m, w, n_names=3, risk_aversion=6.0, advantage=0.0)
    pd.testing.assert_series_equal(w, same)
    assert again.diagnostics_["swaps"] == [] and {s["bought"] for s in opt.diagnostics_["swaps"]} == set(opt.diagnostics_["bought"])


def test_group_limit_counts_what_a_swap_frees_and_binds_left_over_money():
    m = _market()
    groups = pd.Series(np.where(np.arange(60) < 20, "a", np.where(np.arange(60) < 40, "b", "c")), m.names)
    value = m.score * np.sqrt(np.diag(m.risk.cov))
    in_a = value[groups == "a"].sort_values().index
    prev = pd.Series(0.0, m.names)
    prev[list(in_a[:2])] = 1 / 6               # every group is full
    for g in ("b", "c"):
        prev[list(value[groups == g].nlargest(2).index)] = 1 / 6
    _, w = _picks(m, prev, n_names=6, risk_aversion=0.0, groups=groups, max_group_weight=1 / 3, advantage=0.01)
    assert set(w[(w > 0) & (groups == "a")].index) == set(in_a[-2:])           # replaced inside the group
    # a group with room for what is sold but not for a whole place
    small = pd.Series(0.0, m.names)
    small[list(in_a[:2])], small[value[groups == "b"].idxmax()] = 0.13, 1 / 6
    small[list(value[groups == "c"].nlargest(2).index)] = 0.13
    _, w = _picks(m, small, n_names=6, risk_aversion=0.0, groups=groups, max_group_weight=0.27, advantage=0.01)
    assert set(w[(w > 0) & (groups == "a")].index) == set(in_a[-2:]) and w.groupby(groups).sum().max() <= 0.27 + 1e-9
    kwargs = dict(risk_aversion=0.0, groups=groups, max_group_weight=0.4)
    prev = pd.Series(0.0, m.names)
    prev[list(in_a[-2:])], prev[list(value[groups == "c"].nlargest(3).index)] = 0.2, 0.05
    _, w = _picks(m, prev, advantage=10.0, max_weight=0.4, **kwargs)
    assert w[groups == "a"].sum() == pytest.approx(0.4) and w[groups == "c"].sum() <= 0.4 + 1e-9
    # stocks without a group share one
    with pytest.warns(RuntimeWarning, match="without a group"):
        _, w = _picks(m, risk_aversion=0.0, groups=groups[groups != "a"], max_group_weight=0.2)
    assert w[groups == "a"].sum() == pytest.approx(0.2)


def test_several_groupings_each_with_its_limit():
    m = _market()
    sector = pd.Series(np.arange(60) % 6, m.names).map("s{}".format)
    country = pd.Series(np.arange(60) // 15, m.names).map("c{}".format)
    m.score[sector == "s0"] += 2.0
    m.score[country == "c0"] += 2.0
    free = _picks(m, n_names=10, risk_aversion=0.0)[1]
    assert free.groupby(sector).sum().max() > 0.45 and free.groupby(country).sum().max() > 0.45
    for limit, tops in ((0.4, (0.4, 0.4)), ({"sector": 0.3, "country": 0.5}, (0.3, 0.5)), ({"sector": 0.2}, (0.2, 1.0))):
        _, w = _picks(m, n_names=10, risk_aversion=0.0, groups={"sector": sector, "country": dict(country)}, max_group_weight=limit)
        assert w.sum() == pytest.approx(1.0)
        assert w.groupby(sector).sum().max() <= tops[0] + 1e-9 and w.groupby(country).sum().max() <= tops[1] + 1e-9
    # fixed picks count in each of them, also when they are not among the assets
    opt = TopPicksOptimizer(10, risk_model=m.risk, ic=0.01, risk_aversion=0.0, groups={"sector": sector, "country": country}, max_group_weight=0.3)
    away = [a for a in m.names if sector[a] == "s0" and country[a] == "c0"][:3]
    rest = [a for a in m.names if a not in away]
    opt.fit(m.window[rest])
    opt.hold_fixed(pd.Series(0.1, away))
    w = opt.transform(m.score[rest], None)
    assert w[sector[rest] == "s0"].sum() == 0.0 and w[country[rest] == "c0"].sum() == 0.0 and (w > 0).sum() == 7
    for bad in ({"industry": 0.3}, {"sector": 0.05}):
        with pytest.raises(ValueError, match="max_group_weight"):
            TopPicksOptimizer(10, groups={"sector": sector, "country": country}, max_group_weight=bad)
    with pytest.raises(ValueError, match="by name"):
        TopPicksOptimizer(10, groups=sector, max_group_weight={"s0": 0.3})
    with pytest.raises(ValueError, match="knows none of the assets"):
        _picks(m, groups=pd.Series("x", ["elsewhere"]), max_group_weight=0.3)


def test_group_limit_is_read_at_each_call():
    m = _market()
    sectors = pd.Series(np.where(np.arange(60) < 30, "a", "b"), m.names)
    opt = TopPicksOptimizer(5, risk_model=m.risk, risk_aversion=0.0, ic=0.01, groups=sectors, max_group_weight=0.6)
    score = m.score + np.where(sectors == "a", 5.0, 0.0)
    assert opt.fit(m.window).transform(score).groupby(sectors).sum()["a"] == pytest.approx(0.6)
    opt.max_group_weight = 0.4
    assert opt.fit(m.window).transform(score).groupby(sectors).sum()["a"] == pytest.approx(0.4)
    opt.max_group_weight = 0.1
    with pytest.raises(ValueError, match="less than one place"):
        opt.fit(m.window).transform(score)


@pytest.mark.parametrize("grouped", [False, True])
def test_places_that_a_replacement_frees_are_filled_and_swaps_name_owned_stocks(grouped):
    again = 0
    for seed in range(120):
        rng = np.random.default_rng(seed)
        m = _market(seed=seed)
        held = pd.Series(0.0, m.names)
        held.iloc[rng.permutation(60)[:4]] = 0.2 + 0.05 * rng.standard_normal(4)
        limits = {"groups": pd.Series(rng.integers(0, 4, 60), m.names), "max_group_weight": 0.4} if grouped else {}
        opt = TopPicksOptimizer(5, risk_model=m.risk, risk_aversion=3.0, ic=0.02, round_trip_cost=0.0, **limits)
        w = opt.fit(m.window).transform(m.score, held)
        d = opt.diagnostics_
        assert {s["sold"] for s in d["swaps"]} <= set(d["sold"]) and {s["bought"] for s in d["swaps"]} <= set(d["bought"])
        again += opt.transform(m.score, w).sub(w).abs().sum() > 1e-9
    assert again <= 2


def test_left_over_money_avoids_a_pick_without_a_score():
    m = _market()
    _, first = _picks(m, risk_aversion=0.0)
    names = list(first.index[first > 0])
    score = m.score.copy()
    score[names[1]] = np.nan
    _, w = _picks(m, first / 2, score, risk_aversion=0.0, advantage=10.0)
    assert w[names[1]] == pytest.approx(0.1) and w.sum() == pytest.approx(1.0) and w.max() <= 0.3 + 1e-9


def test_missing_score_means_average_also_when_the_signals_are_not_centred():
    m = _market()
    signals = 0.002 + 0.0002 * m.score
    _, first = _picks(m, None, signals, ic=None)
    signals[first.idxmax()] = np.nan
    opt, w = _picks(m, first, signals, ic=None, round_trip_cost=0.02)
    pd.testing.assert_series_equal(w, first, check_names=False)
    known = signals.dropna()
    assert opt.diagnostics_["expected_return"] == pytest.approx(252 * float((known - known.mean()) @ w[known.index]))
    # the same optimizer remembers the score: it fades towards the average of its day, and not towards zero
    opt = TopPicksOptimizer(5, risk_model=m.risk, half_life=3, round_trip_cost=0.02)
    everything = 0.002 + 0.0002 * m.score
    opt.fit(m.window.iloc[:1]).transform(everything, first)
    opt.fit(m.window).transform(everything.where(everything.index != first.idxmax()), first)
    faded = everything - everything.mean()
    faded[first.idxmax()] *= 0.5 ** (2 / 3)               # two bars in the returns
    assert opt.diagnostics_["expected_return"] == pytest.approx(252 * float((faded - faded.mean()) @ first), rel=1e-6)


def test_few_scores_on_a_day_replace_nothing():
    m = _market()
    _, first = _picks(m, risk_aversion=0.0)
    score = (-m.score).where(np.arange(60) < 9)
    with pytest.warns(RuntimeWarning, match="half or more of the 9 stocks"):
        opt, w = _picks(m, first, score, risk_aversion=0.0)
    pd.testing.assert_series_equal(w, first, check_names=False)
    with pytest.warns(RuntimeWarning, match="half or more of the 9 stocks"):
        _, w = _picks(m, None, score, risk_aversion=0.0)
    assert (w > 0).sum() == 5


def test_diagnostics_by_hand():
    m = _market()
    cap = m.cap.drop(m.names[:3])
    cap["elsewhere"] = cap.sum()
    opt, w = _picks(m, benchmark=cap)
    bench = (cap.reindex(m.names).fillna(0.0) / cap.reindex(m.names).sum()).to_numpy()
    cov, x = m.risk.cov * 252, w.to_numpy()
    d = opt.diagnostics_
    assert d["tracking_error"] == pytest.approx(np.sqrt((x - bench) @ cov @ (x - bench))) and d["predicted_vol"] == pytest.approx(np.sqrt(x @ cov @ x))
    alpha = 0.01 * np.sqrt(np.diag(m.risk.cov)) * m.score.to_numpy() * 252
    assert d["expected_return"] == pytest.approx((alpha - alpha.mean()) @ x) and d["benchmark_coverage"] == pytest.approx(0.5)
    with pytest.warns(RuntimeWarning, match="of the benchmark"):
        _picks(m, benchmark=pd.Series([1.0, 9.0], [m.names[0], "elsewhere"]))


def test_picks_that_cannot_be_traded_keep_their_places():
    m = _market()
    _, first = _picks(m, risk_aversion=0.0)
    names = list(first.index[first > 0])
    closed = first[names[:2]]
    open_ = [a for a in m.names if a not in names[:2]]
    groups = pd.Series(np.where(np.arange(60) % 3 == 0, "x", np.where(np.arange(60) % 3 == 1, "y", "z")), m.names)
    for kwargs in ({}, {"groups": groups, "max_group_weight": 0.8}):
        opt = TopPicksOptimizer(5, risk_model=m.risk, ic=0.01, risk_aversion=0.0, **kwargs)
        opt.fit(m.window[open_])
        opt.hold_fixed(closed)
        w = opt.transform(m.score[open_], first[open_])
        pd.testing.assert_series_equal(w, first[open_], check_names=False)
        assert opt.diagnostics_["n_names"] == 5 and set(opt.diagnostics_["fixed"]) == set(names[:2]) and opt.diagnostics_["cash"] == pytest.approx(0.0)
    opt.fit(m.window[open_])        # said once, valid once
    assert (opt.transform(m.score[open_], first[open_]) > 0).sum() == 5
    # with a risk forecast they are among the assets and are neither sold, nor cut, nor added to
    opt = TopPicksOptimizer(5, risk_model=m.risk, ic=0.01, risk_aversion=0.0, advantage=0.0)
    opt.fit(m.window)
    opt.hold_fixed(pd.Series({names[0]: 0.45}))
    w = opt.transform(-m.score, first.where(first.index != names[0], 0.45) * 0.99)
    assert w[names[0]] == 0.45 and (w > 0).sum() == 5 and w.sum() <= 1.0 + 1e-9
    # their group counts
    opt = TopPicksOptimizer(5, risk_model=m.risk, ic=0.01, risk_aversion=0.0, groups=groups, max_group_weight=0.4)
    away = [a for a in m.names if groups[a] == "x"][:2]
    rest = [a for a in m.names if a not in away]
    opt.fit(m.window[rest])
    opt.hold_fixed(pd.Series(0.2, away))
    w = opt.transform(m.score[rest], None)
    assert w[groups[rest] == "x"].sum() == 0.0 and (w > 0).sum() == 3


def test_year_has_252_bars_without_a_risk_model():
    assert TopPicksOptimizer(5).ann_factor == 252 and TopPicksOptimizer(5, ann_factor=365).ann_factor == 365


@pytest.mark.parametrize("bad, error", [
    ({"n_names": 0}, ValueError), ({"n_names": 2.5}, ValueError), ({"n_names": True}, ValueError), ({"half_life": 0.0}, ValueError),
    ({"round_trip_cost": -0.1}, ValueError), ({"advantage": -1.0}, ValueError), ({"risk_aversion": -1.0}, ValueError), ({"max_weight": 0.1}, ValueError), ({"groups": {"S000": "a"}}, ValueError),
    ({"max_group_weight": 0.5}, ValueError), ({"groups": {"S000": "a"}, "max_group_weight": 0.1}, ValueError), ({"max_names": 5}, TypeError),
    ({"tracking_error": 0.05}, TypeError), ({"budget": 0.0}, ValueError), ({"look_every": 0}, ValueError),
])
def test_constructor_refuses(bad, error):
    with pytest.raises(error):
        TopPicksOptimizer(**{"n_names": 5, **bad})


def test_solve_refuses_missing_signals_and_short_positions_and_warns_of_a_list_as_long_as_the_universe():
    m = _market()
    with pytest.raises(ValueError, match="signals"):
        TopPicksOptimizer(5, risk_model=m.risk).fit(m.window).transform(None)
    short = pd.Series(0.0, m.names)
    short.iloc[0] = -0.1
    with pytest.raises(ValueError, match="long-only"):
        _picks(m, short)
    with pytest.warns(RuntimeWarning, match="Pass advantage"):          # held, and nothing is replaced
        _, w = _picks(m, n_names=30)
    assert (w > 0).sum() == 30
    _, w = _picks(m, n_names=30, advantage=0.01)
    assert (w > 0).sum() == 30
    opt, _ = _picks(m)
    with pytest.raises(ValueError, match="attribution"):
        opt.attribution()
    with pytest.raises(ValueError, match="plan_top_picks"):
        opt.names_frontier(m.score)


def test_works_without_a_risk_model_and_copies():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2024-01-01", periods=120)
    returns = pd.DataFrame(rng.normal(0, 0.02, (120, 40)), dates, [f"A{i}" for i in range(40)])
    score = pd.Series(rng.standard_normal(40), returns.columns)
    opt = TopPicksOptimizer(5, ic=0.02)
    w = opt.fit(returns).transform(score, None)
    twin = copy.deepcopy(opt)
    pd.testing.assert_series_equal(twin.fit(returns).transform(score, None), w)
    assert (w > 0).sum() == 5 and w.sum() == pytest.approx(1.0)


class PassThrough(BaseTransform):
    is_stateful = False

    def __init__(self):
        super().__init__(name="PassThrough")

    def fit(self, X, y=None):
        self._is_fitted = True
        return self

    def transform(self, X):
        return X


@pytest.mark.parametrize("gap", ["none", "score", "price", "price and score"])
def test_backtest_does_not_trade_because_data_are_missing(gap):
    """Constant scores: nothing should ever trade, also when an exchange is closed or a score is missing for a day."""
    rng = np.random.default_rng(0)
    dates, names = pd.bdate_range("2022-01-03", periods=100), [f"A{i:02d}" for i in range(40)]
    returns = pd.DataFrame(rng.normal(0, 0.01, (100, 40)), dates, names)
    signal = pd.DataFrame(np.tile(rng.standard_normal(40), (100, 1)), dates, names)
    close = 100 * (1 + returns).cumprod()
    best = list(signal.iloc[0].nlargest(10).index[:5])
    for frame in {"none": [], "score": [signal], "price": [close, returns], "price and score": [close, returns, signal]}[gap]:
        frame.loc[dates[80], best] = np.nan
    panel = pd.DataFrame({k: v.stack(future_stack=True) for k, v in (("close", close), ("ret", returns), ("signal", signal))})
    panel.index.names = ["date", "asset_id"]
    opt = TopPicksOptimizer(10, ic=0.02, round_trip_cost=0.006, risk_aversion=0.0, window_size=60)
    engine = BacktestEngine(Strategy(name="x", data_pipeline=PassThrough(), optimizer=opt, rebal_freq=1), panel, verbose=False, ann_factor=252)
    res = engine.run_backtest()
    later = res["weights"].loc[dates[70]:]
    assert ((later > 1e-9).sum(axis=1) == 10).all() and later.sum(axis=1).max() <= 1.0 + 1e-9
    assert res["turnover"].loc[dates[70]:].abs().max() < 1e-9 and len(res["rebalance_failures"]) == 0


class Recorder(EqualWeighted):
    """Holds the first ten assets with a signal and writes down what the engine tells it."""

    def __init__(self, told=True):
        super().__init__()
        self.window_size, self.calls = 10, {}
        if told:
            self.hold_fixed = lambda weights: setattr(self, "fixed", weights)

    def transform(self, signals=None, current_weights=None):
        self.calls[self.seen] = SimpleNamespace(signals=signals.copy(), weights=current_weights.copy(), fixed=getattr(self, "fixed", None))
        w = pd.Series(0.0, signals.index)
        w[[a for a in signals.index if a in {f"A{i:02d}" for i in range(10)} and np.isfinite(signals[a])]] = 0.1
        return w

    def fit(self, returns, **kwargs):
        self.seen, self._is_fitted = returns.index[-1], True
        assert list(returns.columns) == list(returns.columns.unique())
        return self


@pytest.mark.parametrize("fill", ["close", "next_open"])
def test_engine_shows_the_whole_market_and_names_what_cannot_be_traded(fill):
    rng = np.random.default_rng(0)
    dates, names = pd.bdate_range("2022-01-03", periods=60), [f"A{i:02d}" for i in range(20)]
    close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.01, (60, 20)), axis=0), dates, names)
    opens = close * 1.001
    signal = pd.DataFrame(1.0, dates, names)
    for frame in (close, opens):
        frame.loc[dates[40], ["A00", "A01", "A15"]] = np.nan          # closed for a day; their signals are still there
        frame.loc[dates[20]:, "A16"] = np.nan                         # gone long ago
    signal.loc[dates[40], ["A02", "A17"]] = np.nan                    # open, without a signal
    universe = pd.DataFrame(True, dates, names)
    universe.loc[dates[40]:, ["A03", "A18"]] = False                  # no longer in the universe
    panel = pd.DataFrame({k: v.stack(future_stack=True) for k, v in (("close", close), ("open", opens), ("signal", signal), ("in_universe", universe))})
    panel.index.names = ["date", "asset_id"]

    def run(told):
        opt = Recorder(told)
        engine = BacktestEngine(Strategy(name="x", data_pipeline=DailyReturns(), optimizer=opt, rebal_freq=1), panel, verbose=False, ann_factor=252, fill=fill,
                                tradable_col="in_universe")
        return opt.calls, engine.run_backtest()

    calls, res = run(True)
    ordinary, day = calls[dates[38]], calls[dates[40]]
    assert set(ordinary.signals.index) == set(names) - {"A16"} and ordinary.signals.notna().all()
    assert set(day.signals.index) == set(names) - {"A16", "A17", "A03", "A18"}
    assert set(day.signals.index[day.signals.isna()]) == {"A00", "A01", "A15", "A02"}
    assert set(day.fixed.index) == {"A00", "A01"} and (day.fixed == day.weights[["A00", "A01"]]).all() and day.fixed.min() > 0.09
    assert len(ordinary.fixed) == 0
    after = res["target_weights"].loc[dates[41]]
    assert after["A03"] == after["A02"] == 0.0 and after[["A00", "A01"]].min() > 0.09 and after[["A04", "A09"]].tolist() == [0.1, 0.1]        # not scaled
    # an optimizer that does not ask for it sees what can be traded only
    calls, res = run(False)
    assert set(calls[dates[40]].signals.index) == set(names) - {"A00", "A01", "A15", "A16", "A17", "A02", "A03", "A18"} and calls[dates[40]].signals.notna().all()


@pytest.mark.parametrize("rows", ["there", "missing"])
def test_engine_knows_the_universe_of_a_closed_exchange(rows):
    """The list is the same whether a closed exchange has empty rows in the panel or none at all."""
    rng = np.random.default_rng(1)
    dates, names = pd.bdate_range("2022-01-03", periods=60), [f"A{i:02d}" for i in range(24)]
    close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.01, (60, 24)), axis=0), dates, names)
    signal = pd.DataFrame(1.0, dates, names)
    signal["A20"] = np.nan                                             # never had a signal
    universe = pd.DataFrame(True, dates, names)
    universe[["A21", "A22"]] = False                                   # never in the universe
    universe.loc[dates[38]:, "A00"] = False                            # left it two days before the holiday
    eastern = ["A00", "A01", "A02", "A18", "A19", "A20", "A21", "A22"]
    close.loc[dates[40], eastern] = np.nan
    signal.loc[dates[40], eastern] = np.nan
    panel = pd.DataFrame({k: v.stack(future_stack=True) for k, v in (("close", close), ("open", close), ("signal", signal), ("in_universe", universe))})
    panel.index.names = ["date", "asset_id"]
    if rows == "missing":
        panel = panel.drop(index=[(dates[40], a) for a in eastern])

    opt = Recorder()
    engine = BacktestEngine(Strategy(name="x", data_pipeline=DailyReturns(), optimizer=opt, rebal_freq=1), panel, verbose=False, ann_factor=252,
                            tradable_col="in_universe")
    engine.run_backtest()
    outside = {"A20", "A21", "A22"}
    assert set(opt.calls[dates[37]].signals.index) == set(names) - outside
    day = opt.calls[dates[40]]
    assert set(day.signals.index) == set(names) - outside - {"A00"} and set(day.fixed.index) == {"A01", "A02"}

    # filled at the next open, looked at every fifth bar: the pick that left is sold at the first chance, although its last price is missing
    opt = Recorder()
    opt.window_size = 11
    res = BacktestEngine(Strategy(name="x", data_pipeline=DailyReturns(), optimizer=opt, rebal_freq=5), panel, verbose=False, ann_factor=252, fill="next_open",
                         tradable_col="in_universe").run_backtest()
    assert res["weights"].loc[dates[40], "A00"] > 0.05 and res["weights"].loc[dates[41], "A00"] == 0.0 and res["weights"].loc[dates[41], "A01"] > 0.05


def test_backtest_starts_with_few_scores_or_none():
    rng = np.random.default_rng(2)
    dates, names = pd.bdate_range("2022-01-03", periods=90), [f"S{i:03d}" for i in range(60)]
    close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.01, (90, 60)), axis=0), dates, names)
    close.loc[dates[45], names[30:]] = np.nan                         # closed before there is any score
    signal = pd.DataFrame(np.tile(rng.standard_normal(60), (90, 1)), dates, names).where(close.notna())
    signal.iloc[:50] = np.nan
    signal.iloc[50:70, 8:] = np.nan                                   # then eight scores
    panel = pd.DataFrame({k: v.stack(future_stack=True) for k, v in (("close", close), ("signal", signal))})
    panel.index.names = ["date", "asset_id"]
    opt = TopPicksOptimizer(5, risk_model=Risk(60, 3, 0), benchmark=pd.Series(1.0, names[:30]), ic=0.02, window_size=40)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = BacktestEngine(Strategy(name="x", data_pipeline=DailyReturns(), optimizer=opt, rebal_freq=1), panel, verbose=False, ann_factor=252).run_backtest()
    assert len(res["rebalance_failures"]) == 0
    picks = (res["target_weights"] > 1e-9).sum(axis=1)
    assert (picks.loc[: dates[50]].iloc[40:] == 0).all() and (picks.loc[dates[51]:] == 5).all()


class DailyReturns(PassThrough):
    """Returns computed in the pipeline: missing on a closed day and on the day after."""

    def transform(self, X):
        X["ret"] = X["close"].unstack().pct_change(fill_method=None).stack(future_stack=True).reindex(X.index)
        return X


@pytest.mark.parametrize("risk_aversion", [0.0, 2.0])
@pytest.mark.parametrize("engine_kwargs", [{}, {"signal_lag": 1}, {"fill": "next_open"}])
def test_backtest_with_two_exchanges_does_not_trade_because_one_of_them_is_closed(risk_aversion, engine_kwargs):
    """Constant scores and stocks of different beta: a holiday changes nothing, neither on the day nor on the day after."""
    rng = np.random.default_rng(1)
    dates, names = pd.bdate_range("2022-01-03", periods=110), [f"A{i:03d}" for i in range(120)]
    beta, second = 1 + 0.4 * rng.standard_normal(120), np.arange(120) >= 70
    moves = rng.normal(0, 0.01, (110, 1)) * beta + rng.normal(0, 0.006, (110, 1)) * second + rng.normal(0, 0.018, (110, 120))
    close = pd.DataFrame(100 * np.cumprod(1 + moves, axis=0), dates, names)
    signal = pd.DataFrame(np.tile(rng.standard_normal(120), (110, 1)), dates, names)

    def run(closed):
        c, s = close.copy(), signal.copy()
        for k, who in closed:
            c.iloc[k, who], s.iloc[k, who] = np.nan, np.nan
        panel = pd.DataFrame({"close": c.stack(future_stack=True), "open": c.stack(future_stack=True), "signal": s.stack(future_stack=True)})
        panel.index.names = ["date", "asset_id"]
        opt = TopPicksOptimizer(10, ic=0.02, half_life=126, round_trip_cost=0.003, risk_aversion=risk_aversion, window_size=60)
        engine = BacktestEngine(Strategy(name="x", data_pipeline=DailyReturns(), optimizer=opt, rebal_freq=1), panel, verbose=False, ann_factor=252, **engine_kwargs)
        return engine.run_backtest()

    plain, holidays = run([]), run([(75, second), (84, ~second), (85, ~second), (95, second)])
    assert len(holidays["rebalance_failures"]) == 0
    assert (holidays["weights"].loc[dates[70]:] > 1e-9).equals(plain["weights"].loc[dates[70]:] > 1e-9)
    if risk_aversion == 0.0:
        assert holidays["turnover"].loc[dates[70]:].abs().max() < 1e-9


def test_backtest_keeps_the_number_of_names_and_the_hurdle_saves_most_orders():
    rng = np.random.default_rng(0)
    dates, names = pd.bdate_range("2022-01-03", periods=420), [f"A{i:02d}" for i in range(80)]
    returns = pd.DataFrame(rng.normal(0, 0.02, (420, 80)), dates, names)
    signals = PlantedSignals(returns, half_life=40, horizon=21, window=60)
    score = signals.scores(0.3).loc[dates[60]:]
    panel = pd.DataFrame({"ret": returns.loc[dates[60]:].stack(), "signal": score.stack()})
    panel["close"] = (100 * (1 + returns.loc[dates[60]:]).cumprod()).stack()
    panel.index.names = ["date", "asset_id"]

    def run(**kwargs):
        opt = TopPicksOptimizer(5, half_life=40, ic=ic_per_bar(0.3, 21, 40), round_trip_cost=0.01, risk_aversion=0.5, window_size=60, **kwargs)
        engine = BacktestEngine(Strategy(name="x", data_pipeline=PassThrough(), optimizer=opt, rebal_freq=5), panel, verbose=False, ann_factor=252)
        res = engine.run_backtest()
        assert len(res["rebalance_failures"]) == 0
        held = res["weights"] > 1e-9
        first = int(np.argmax(held.any(axis=1).to_numpy()))
        assert (held.iloc[first:].sum(axis=1) == 5).all()
        return int((held.iloc[first:].astype(int).diff().abs()).sum().sum()), res["returns"].iloc[first:]

    orders, returns_patient = run()
    many, _ = run(advantage=0.0)
    assert 10 < orders < 0.5 * many
    assert returns_patient.mean() * 252 > 0.3        # so much skill shows within a year and a half
