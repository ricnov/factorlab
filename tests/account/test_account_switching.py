"""The gain that a switch has to bring: how it follows from costs and forecasts, how long forecasts last, and the account that uses it."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from account_worlds import market_world

from factorlab.portfolio.account import (
    Holdings,
    PaperAccount,
    SwitchRule,
    account_html,
    account_inputs,
    decide,
    fineco_fees,
    forecast_half_life,
    pick_table,
    plan_day,
    simulate_account,
)
from factorlab.portfolio.account.picks import CORE_HURDLE, index_rules
from factorlab.portfolio.account.report import _kept_words, _switch_words
from factorlab.portfolio.optimization.top_picks import replacement_band

FEES = fineco_fees("under30")
RULES = {
    "style": "picks", "max_stocks": 10, "max_stock_weight": 0.11, "min_stock_share": 0.9, "risk_aversion": 0.1, "hurdle": "auto", "cash_buffer": 0.01,
    "max_sector_weight": 0.3, "max_market_weight": 0.7, "max_fund_share": 0.3, "polish": False,
}
RULE = SwitchRule(places=10, candidates=580, place=2500.0, spread=0.005)


@pytest.fixture(scope="module")
def world():
    return market_world(seed=3, days=420, ic=0.03)


# -- the rule
def test_the_gain_is_the_replacement_band_carried_over_the_holding_period():
    left = 0.5 ** (1 / 63)
    bars = (1 - left**126) / (1 - left)
    cost = np.array([0.0027, 0.0092, 0.02])
    want = [replacement_band(10, 580, c, 0.005 / bars, 63.0, 1.0, 5.0).advantage * bars for c in cost]
    np.testing.assert_allclose(RULE.gain(cost), want, rtol=0.04)


def test_the_gain_grows_with_the_cost_but_less_than_in_proportion():
    cost = np.geomspace(0.0005, 0.02, 30)
    gain = RULE.gain(cost)
    assert (np.diff(gain) > 0.0).all() and (np.diff(gain / cost) < 1e-12).all()
    assert (gain >= cost).all()
    assert RULE.gain(0.0) == 0.0


@pytest.mark.parametrize("change", [{"spread": 0.01}, {"half_life": 30.0}, {"look_every": 1.0}])
def test_forecasts_far_apart_or_soon_gone_and_frequent_looks_ask_for_more(change):
    assert replace(RULE, **change).gain(0.003) > RULE.gain(0.003) * 1.01


def test_forecasts_that_keep_half_have_to_promise_twice_what_the_same_rule_wants_to_come_true():
    half = replace(RULE, trust=0.5)
    np.testing.assert_allclose(half.gain([0.003, 0.01]) * 0.5, replace(RULE, spread=RULE.spread * 0.5).gain([0.003, 0.01]))
    assert (half.gain([0.003, 0.01]) > RULE.gain([0.003, 0.01])).all()
    assert half.gain(0.2) == pytest.approx(0.4)          # at least the cost has to come true


def test_a_cost_beyond_the_table_and_the_least_gain():
    assert RULE.gain(0.5) == pytest.approx(0.5) and replace(RULE, trust=0.5).gain(0.5) == pytest.approx(1.0)
    assert 0.0 < RULE.gain(1e-6) < RULE.gain(1e-4)


def test_without_forecasts_or_with_places_for_all_nothing_is_replaced():
    assert np.isinf(replace(RULE, spread=0.0).gain([0.001, 0.01])).all()
    assert np.isinf(replace(RULE, candidates=20).gain(0.001))


@pytest.mark.parametrize("change", [{"places": 0}, {"half_life": np.nan}, {"spread": -0.1}, {"trust": 0.0}, {"trust": 1.5}, {"look_every": 0.0}, {"place": np.inf}])
def test_wrong_numbers_are_refused(change):
    with pytest.raises(ValueError):
        replace(RULE, **change)
    with pytest.raises(ValueError):
        RULE.gain(-0.01)


# -- how long the forecasts last
@pytest.mark.parametrize("half_life", [25.0, 63.0, 160.0])
def test_the_half_life_of_the_forecasts_is_found(world, half_life):
    rng, m, keep = np.random.default_rng(1), world.markets[0], 0.5 ** (1 / half_life)
    markets = []
    for m in world.markets:
        z = np.zeros(m.close.shape)
        z[0] = rng.standard_normal(z.shape[1])
        for t in range(1, len(z)):
            z[t] = keep * z[t - 1] + np.sqrt(1 - keep**2) * rng.standard_normal(z.shape[1])
        score = pd.DataFrame(z * 0.01, m.close.index, m.close.columns)
        markets.append(replace(m, alpha=lambda day, s=score: s.loc[:day].iloc[-1]))
    found = forecast_half_life(replace(world, markets=markets), world.calendar()[-1])
    assert 0.6 * half_life < found < 1.6 * half_life


def test_the_half_life_knows_nothing_of_the_future_and_has_a_default(world):
    day = world.calendar()[300]
    asked = []

    def spy(m):
        return replace(m, alpha=lambda d, a=m.alpha: asked.append(pd.Timestamp(d)) or a(d))

    forecast_half_life(replace(world, markets=[spy(m) for m in world.markets]), day)
    assert asked and max(asked) <= day
    assert forecast_half_life(world, world.calendar()[40]) == pytest.approx(63.0)
    with pytest.raises(ValueError):
        forecast_half_life(world, day, lag=50, step=21)


def test_one_day_without_forecasts_does_not_erase_the_others(world):
    day = world.calendar()[-1]
    found = forecast_half_life(world, day)
    position = len(world.calendar()) - 1
    grid = world.calendar()[position - position % 21]
    broken = [replace(m, alpha=lambda d, a=m.alpha: a(d) * (pd.Timestamp(d) != grid)) for m in world.markets]
    assert 0.6 * found < forecast_half_life(replace(world, markets=broken), day) < 1.6 * found
    assert forecast_half_life(world, day) != 63.0 and forecast_half_life(replace(world, markets=broken), day) != 63.0


def test_shares_outside_the_index_do_not_count(world):
    day = world.calendar()[-1]
    rng = np.random.default_rng(5)
    markets = []
    for m in world.markets:
        out = m.close.columns[:20]
        noise = pd.DataFrame(rng.standard_normal((len(m.close), 20)) * 0.05, m.close.index, out)
        member = m.member.copy()
        member[out] = False
        markets.append((replace(m, member=member), replace(m, member=member, alpha=lambda d, a=m.alpha, x=noise: a(d).add(x.loc[:d].iloc[-1], fill_value=0.0))))
    plain, noisy = (forecast_half_life(replace(world, markets=[pair[k] for pair in markets]), day) for k in (0, 1))
    assert noisy == pytest.approx(plain)


def test_new_forecasts_of_a_market_are_not_mixed_with_old_ones(world):
    day, m = world.calendar()[-1], replace(world.markets[0])
    before = forecast_half_life(replace(world, markets=[m]), day)
    rng = np.random.default_rng(2)
    noise = pd.DataFrame(rng.standard_normal(m.close.shape), m.close.index, m.close.columns)
    m.alpha = lambda d: noise.loc[:d].iloc[-1]
    assert forecast_half_life(replace(world, markets=[m]), day) < 0.8 * before


# -- the account
def test_the_account_uses_the_rule_and_says_what_it_asks_for(world):
    day = world.calendar()[-1]
    inputs = account_inputs(world, day, style="picks")
    plan = decide(inputs.assets, inputs, FEES, 25_000.0, {}, 126.0, half_life=40.0, look_every=5.0, trust=0.7, **RULES)
    said = plan.summary["switch"]
    ideas = pick_table(inputs, FEES, plan.summary["place_size"])
    open_to = ideas[ideas["can_buy"]]
    assert said["half_life"] == 40.0 and said["trust"] == 0.7 and said["candidates"] == len(open_to)
    assert said["spread"] == pytest.approx(float((open_to["forecast"] - open_to["dividend_tax"]).std(ddof=0)))
    rule = SwitchRule(10, len(open_to), plan.summary["place_size"], said["spread"], 40.0, 126.0, 5.0, 0.7)
    for g in said["groups"]:
        assert g["gain"] == pytest.approx(float(rule.gain(g["cost"])))
    assert plan.summary["pick_share"] >= 0.85            # a new account is filled whatever the rule asks for a switch
    assert decide(inputs.assets, inputs, FEES, 25_000.0, {}, 126.0, **{**RULES, "hurdle": 3.0}).summary["switch"] == {}
    with pytest.raises(ValueError):
        decide(inputs.assets, inputs, FEES, 25_000.0, {}, 126.0, **{**RULES, "hurdle": "sometimes"})


def test_what_is_held_gives_way_only_to_a_gain_of_the_rule(world):
    day = world.calendar()[-1]
    inputs = account_inputs(world, day, style="picks")
    first = decide(inputs.assets, inputs, FEES, 25_000.0, {}, 126.0, **RULES)
    held = {str(t): float(n) for t, n in first.shares.items() if n > 0}
    assert decide(inputs.assets, inputs, FEES, first.cash, held, 126.0, **RULES).orders.empty
    # one share outside gets a forecast ahead of the worst pick by a part of what is asked for, or by more
    ideas = pick_table(inputs, FEES, 2500.0)
    shares = ideas[(ideas["kind"] == "share") & ideas["can_buy"]]
    new = [t for t in shares.index if t not in held and shares.at[t, "market"] == "eurozone"][0]
    worst = min((t for t in held if not inputs.assets.at[t, "is_fund"]), key=lambda t: ideas.at[t, "forecast"] - ideas.at[t, "dividend_tax"])
    said = first.summary["switch"]
    gain = float(SwitchRule(10, said["candidates"], 2500.0, said["spread"], said["half_life"], 126.0, 5.0, said["trust"]).gain(ideas.at[new, "cost"]))
    done = {}
    for part in (0.75, 1.25):
        table = inputs.assets.copy()
        table.loc[new, "alpha"] = ideas.at[worst, "forecast"] - ideas.at[worst, "dividend_tax"] + ideas.at[new, "dividend_tax"] + part * gain
        changed = replace(inputs, assets=table)
        done[part] = new in decide(table, changed, FEES, 260.0, held, 126.0, **{**RULES, "max_sector_weight": None, "max_market_weight": None}).orders.index
    assert done == {0.75: False, 1.25: True}


def test_where_the_rule_has_nothing_to_work_with_an_order_earns_its_costs_three_times(world):
    day = world.calendar()[-1]
    inputs = account_inputs(world, day, style="picks")
    alike = replace(inputs, assets=inputs.assets.assign(alpha=0.0, drag=0.0))
    many = {**RULES, "max_stocks": 60, "max_stock_weight": 1.1 / 60}
    for given, rules, cash in ((inputs, many, 60_000.0), (alike, RULES, 25_000.0), (inputs, {**RULES, "style": "core"}, 25_000.0)):
        rules = {k: v for k, v in rules.items() if rules["style"] == "picks" or not k.startswith("max_")}
        auto, three = (decide(given.assets, given, FEES, cash, {}, 126.0, **{**rules, "hurdle": h}) for h in ("auto", 3.0))
        assert auto.shares.equals(three.shares) and auto.summary["hurdle"] == 3.0 and not auto.summary.get("switch")


def test_the_index_account_keeps_a_number(world):
    assert index_rules(RULES)["hurdle"] == CORE_HURDLE
    assert index_rules({**RULES, "hurdle": 2.0})["hurdle"] == 2.0


def test_the_simulation_measures_the_half_life_of_each_day_and_takes_its_own_step(world):
    seen = []
    result = simulate_account(world, FEES, 25_000.0, world.calendar()[-60], step=20, on_plan=lambda d, p: seen.append(p.summary["switch"]), **RULES)
    assert len(seen) == 3 and all(s["look_every"] == 20.0 for s in seen)
    assert [s["half_life"] for s in seen] == [forecast_half_life(world, d) for d in result.plans.index]
    assert result.settings["hurdle"] == "auto" and "half_life" not in result.settings
    fixed = simulate_account(world, FEES, 25_000.0, world.calendar()[-60], step=20, half_life=30.0, on_plan=lambda d, p: seen.append(p.summary["switch"]), **RULES)
    assert [s["half_life"] for s in seen[3:]] == [30.0] * 3 and len(fixed.plans) == 3


def test_the_page_says_what_an_exchange_has_to_bring(world):
    def page(**changes):
        day = plan_day(world, FEES, Holdings(pd.Series(dtype=float), pd.Series(dtype=float)), capital=25_000.0, alternative_shares=(), **{**RULES, **changes})
        return day, account_html(day.plan, day.inputs, day.sheet, day.ideas, FEES, {"us": "2025-08-01", "eurozone": "2025-08-01"}, world.mix, day.status, listed=day.listed)

    day, html = page()
    rule = day.plan.summary["switch"]
    asked = {(g["market"], g["kind"]): g["gain"] for g in rule["groups"]}
    assert f"{asked['us', 'share'] * 100:.1f}% for a US share" in html and f"{asked['eurozone', 'share'] * 100:.1f}% for a euro-area share" in html
    assert asked["us", "share"] > asked["eurozone", "share"]                 # euros have to be changed for dollars
    assert "plans with 60% of what they promise" in html and " None times" not in html
    assert rule["half_life"] == pytest.approx(forecast_half_life(world, day.date))
    assert "earns the cost of the switch 3 times" in page(hurdle=3.0)[1]
    for s, words, kept in (
        (day.plan.summary, "is forecast to bring enough more", "No pick on the list is far enough ahead"), ({"hurdle": 3.0, "switch": {}}, "3 times", "3 times"),
        ({"hurdle": None}, "far enough ahead", "far enough ahead"),
    ):
        assert words in _switch_words(s) and kept in _kept_words(s)


def test_the_paper_account_follows_the_rule(world):
    paper = PaperAccount(25_000.0, {})
    days = world.calendar()[-7:]
    for d in days:
        paper.advance(world, FEES, d, 126.0, "all", **RULES)
    assert len(paper.account.shares) >= 8 and paper.scorecard()["orders"] <= 14          # bought once, and hardly touched since
