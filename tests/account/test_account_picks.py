"""Top picks: the view on sectors, the ranking, the list, the account that holds it, and what such lists earned before."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from account_worlds import market_world

from factorlab.portfolio.account import (
    UCITS_FUNDS,
    AccountInputs,
    Holdings,
    account_html,
    account_inputs,
    decide,
    fineco_fees,
    fund_basis,
    group_returns,
    look_through,
    market_forecast,
    pick_table,
    picks_record,
    plan_day,
    reasons,
    sector_view,
    top_list,
)
from factorlab.portfolio.account.inputs import dividend_costs
from factorlab.portfolio.account.picks import _plain_score, chance_ahead, index_rules
from factorlab.portfolio.account.report import _record_text

FEES = fineco_fees("band4")
RULES = {
    "style": "picks", "max_stocks": 10, "max_stock_weight": 0.11, "min_stock_share": 0.9, "risk_aversion": 0.1, "hurdle": 3.0, "cash_buffer": 0.01,
    "max_sector_weight": 0.3, "max_market_weight": 0.7, "max_fund_share": 0.3, "polish": False,
}
NEVER = pd.Timestamp("2099-01-01")


@pytest.fixture(scope="module")
def world():
    return market_world(seed=3, days=420, ic=0.03)


@pytest.fixture(scope="module")
def last(world):
    return world.markets[0].close.index[-1]


@pytest.fixture(scope="module")
def inputs(world, last):
    return account_inputs(world, last, style="picks")


def orders_for(inputs, cash=25_000.0, known=None, **changes):
    return decide(inputs.assets, inputs, FEES, cash, known or {}, 126.0, **{**RULES, **changes})


# -- sectors
def sectors(days=300, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2024-01-02", periods=days)
    return pd.DataFrame(rng.standard_normal((days, 8)) * 0.01, index, [f"S{i}" for i in range(8)]), pd.Series(0.0, index)


def test_a_sector_view_is_small_symmetric_and_knows_nothing_of_the_future():
    groups, market = sectors()
    groups["S0"] += 0.004
    day = groups.index[-20]
    view = sector_view(groups, market, day)
    assert view["view"].idxmax() == "S0"
    assert view["view"].abs().max() <= 2 * 0.0025 + 1e-12
    changed = groups.copy()
    changed.loc[changed.index > day] = 0.5
    pd.testing.assert_frame_equal(view, sector_view(changed, market, day))
    # The last month does not count: it tends to turn around
    recent = groups.copy()
    recent.iloc[groups.index.get_loc(day) - 20 : groups.index.get_loc(day) + 1, 3] += 0.05
    pd.testing.assert_series_equal(view["score"], sector_view(recent, market, day)["score"])


def test_a_sector_without_a_year_of_returns_has_no_view():
    groups, market = sectors(days=200)
    assert (sector_view(groups, market, groups.index[-1])["view"] == 0.0).all()
    groups, market = sectors()
    groups.iloc[:150, 2] = np.nan
    view = sector_view(groups, market, groups.index[-1])
    assert view.at["S2", "view"] == 0.0 and view["view"].abs().max() > 0.0


def test_group_returns_weigh_with_the_day_before_and_need_three_members():
    index = pd.bdate_range("2026-01-05", periods=3)
    ret = pd.DataFrame({"A": [0.0, 0.10, 0.0], "B": [0.0, 0.0, 0.0], "C": [0.0, 0.0, 0.0], "D": [0.0, 0.3, 0.3]}, index)
    size = pd.DataFrame({"A": [3.0, 99.0, 1.0], "B": [1.0, 1.0, 1.0], "C": [1.0, 1.0, 1.0], "D": [1.0, 1.0, 1.0]}, index)
    out = group_returns(ret, size, size > 0, {"A": "X", "B": "X", "C": "X", "D": ""})
    assert list(out.columns) == ["X"]
    assert out["X"].iloc[1] == pytest.approx(0.10 * 3 / 5)
    member = (size > 0).assign(C=False)
    assert group_returns(ret, size, member, {"A": "X", "B": "X", "C": "X"})["X"].isna().all()


def test_the_view_tops_up_what_the_shares_say_already(world, last):
    m = world.markets[0]
    plain = market_forecast(m, last, "picks")
    assert float((plain["bench"] * plain["alpha"]).sum()) == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(plain["alpha"], plain["sector"] + plain["share"], atol=1e-12)
    label = pd.Series({t: m.sectors[t] for t in plain.index})
    said = plain["sector"].groupby(label).first()
    # A view equal to what the averages say adds nothing, one that they do not contain enters in full
    same = market_forecast(replace(m, sector_view=lambda day: said), last, "picks")
    np.testing.assert_allclose(same["alpha"], plain["alpha"], atol=1e-9)
    flat = replace(m, alpha=lambda day: pd.Series(0.0, index=m.close.columns), sector_view=lambda day: said * 0 + np.linspace(-0.004, 0.004, len(said)))
    new = market_forecast(flat, last, "picks")
    spread = new["sector"].groupby(label).first()
    assert float(spread.max() - spread.min()) == pytest.approx(0.008)
    assert market_forecast(flat, last, "core")["alpha"].abs().max() == 0.0


# -- funds
def test_a_fund_that_closes_before_new_york_is_not_taken_for_a_bad_proxy():
    rng = np.random.default_rng(0)
    index = pd.bdate_range("2024-01-02", periods=600)
    early, late = rng.standard_normal((2, 600)) * [[0.009], [0.009]]         # the two halves of a day
    market = pd.Series(early + late, index)
    own_early, own_late = rng.standard_normal((2, 600)) * [[0.004], [0.004]]
    shares = pd.Series(market.to_numpy() + own_early + own_late, index)
    seen = lambda a, b: pd.Series(a + np.r_[0.0, b[:-1]], index)             # noqa: E731  what a fund closing at midday shows
    core, fund = seen(early, late), seen(early + own_early, late + own_late)
    alone = fund_basis(fund, shares, horizon=5)
    beside = fund_basis(fund, shares, core, market)
    assert alone > 0.06 and beside < 0.03
    # Real differences stay visible, and a missing close loses nothing
    noisy = fund + rng.standard_normal(600) * 0.12 / np.sqrt(252)
    assert fund_basis(noisy, shares, core, market) == pytest.approx(0.12, rel=0.35)
    gap = fund.copy()
    gap.iloc[-30] += gap.iloc[-31]
    gap.iloc[-31] = np.nan
    assert fund_basis(gap, shares, core, market) < 0.03
    assert np.isnan(fund_basis(fund.iloc[:40], shares.iloc[:40]))


def test_a_capped_sector_fund_and_shares_outside_its_index():
    w = pd.Series({"AMZN": 50.0, "TSLA": 30.0, "HD": 10.0, "MCD": 6.0, "LOW": 4.0, "NKE": 4.0, "TJX": 4.0, "SPCX": 40.0})
    table = {t: "ConsDisc" for t in w.index}
    inside = look_through(UCITS_FUNDS["QDVK.DE"], w.drop("SPCX"), table)
    assert inside.sum() == pytest.approx(1.0)
    assert inside["AMZN"] == pytest.approx(0.35) and inside["TSLA"] == pytest.approx(0.20)
    assert inside["HD"] / inside["LOW"] == pytest.approx(2.5)
    two_classes = pd.Series({"META": 30.0, "GOOGL": 30.0, "GOOG": 28.0, "NFLX": 5.0, "DIS": 4.0, "T": 4.0, "VZ": 4.0, "TMUS": 4.0, "CMCSA": 3.0})
    inside = look_through(UCITS_FUNDS["ZPDK.DE"], two_classes, {t: "CommSvcs" for t in two_classes.index})
    assert inside["GOOGL"] + inside["GOOG"] == pytest.approx(0.25) and inside["META"] == pytest.approx(0.20)
    few = look_through(UCITS_FUNDS["QDVK.DE"], w[["AMZN", "TSLA"]], table)
    assert few["AMZN"] == pytest.approx(50 / 80)


def test_only_members_of_the_followed_index_make_up_the_market(world, last):
    m = world.markets[0]
    outside = "XOM"
    inner = replace(m, index_members=lambda day: [t for t in m.close.columns if t != outside])
    told = market_forecast(inner, last)
    assert told.at[outside, "bench"] == 0.0 and bool(told.at[outside, "member"]) and told["bench"].sum() == pytest.approx(1.0)
    # It can be bought, but the fund on its sector does not hold it, so what it promises says nothing about the fund
    only = pd.Series(0.0, index=m.close.columns)
    only[outside] = 0.1
    out = account_inputs(replace(world, markets=[replace(inner, alpha=lambda day: only), world.markets[1]]), last, style="picks").assets
    assert bool(out.at[outside, "can_buy"]) and out.at[outside, "alpha"] == pytest.approx(0.1)
    assert out.at["QDVF.DE", "alpha"] == pytest.approx(0.0, abs=1e-12)
    both = account_inputs(replace(world, markets=[replace(m, alpha=lambda day: only), world.markets[1]]), last, style="picks").assets
    assert both.at["QDVF.DE", "alpha"] > 0.005


# -- the ranking and the list
def test_the_ranking_is_what_is_left_after_costs(inputs):
    ranking = pick_table(inputs, FEES, 2500.0)
    np.testing.assert_allclose(ranking["net"], ranking["forecast"] - ranking["cost"] - ranking["dividend_tax"], atol=1e-12)
    np.testing.assert_allclose(ranking["forecast"], ranking["market_part"] + ranking["sector_part"] + ranking["own_part"], atol=1e-9)
    assert ranking["net"].is_monotonic_decreasing
    broad = [t for t, f in UCITS_FUNDS.items() if f.rule == "all"]
    assert not set(broad) & set(ranking.index) and {"QDVE.DE", "XNAS.MI", "CSMIB.MI"} <= set(ranking.index)
    dollar, euro = ranking[(ranking["currency"] == "USD")], ranking[(ranking["currency"] == "EUR") & (ranking["kind"] == "ETF")]
    assert dollar["cost"].min() > euro["cost"].max()          # changing euros into dollars and back is the larger part
    assert ranking["chance"].between(0.0, 1.0).all() and not {"vol", "index_vol"} & set(ranking.columns)


def test_a_share_that_swings_more_than_its_index_ends_below_it_more_often():
    assert float(chance_ahead(0.0, 0.3, 0.2, 0.2, 0.5)) == pytest.approx(0.5)
    calm, wild, better = chance_ahead([0.0, 0.0, 0.05], 0.4, [0.15, 0.45, 0.45], 0.2, 0.5)
    assert calm > 0.5 > wild and better > wild and np.isnan(float(chance_ahead(0.01, 0.0, 0.2, 0.2, 0.5)))
    # against simulated half-years: index 20%, share 45% a year with beta 1, expected to earn 1% more
    rng, years = np.random.default_rng(1), 0.5
    index, own = 0.2 * np.sqrt(years) * rng.standard_normal(400_000), np.sqrt((0.45**2 - 0.2**2) * years) * rng.standard_normal(400_000)
    share = 1.01 * np.exp(index + own - 0.5 * 0.45**2 * years)
    fund = np.exp(index - 0.5 * 0.2**2 * years)
    assert float(chance_ahead(0.01, np.sqrt(0.45**2 - 0.2**2), 0.45, 0.2, years)) == pytest.approx(float((share > fund).mean()), abs=0.005)


def test_the_list_respects_its_limits_and_says_who_was_left_out():
    ranking = pd.DataFrame(
        {
            "sector": ["Tech", "Tech", "Tech", "Energy", "Energy", "", "", "Banks"], "market": ["us"] * 5 + ["eurozone"] * 3,
            "kind": ["share", "ETF", "share", "share", "ETF", "ETF", "share", "share"], "can_buy": [True, True, True, False, True, True, True, True],
        },
        index=list("ABCDEFGH"),
    )
    why = {}
    assert top_list(ranking, 5, max_per_sector=2, max_per_market=3, max_funds=2, left_out=why) == ["A", "B", "E", "G", "H"]
    assert "sector" in why["C"] and "ETFs" in why["F"] and "D" not in why
    assert top_list(ranking, 3) == ["A", "B", "C"]
    assert top_list(ranking, 8, max_per_market=2) == ["A", "B", "F", "G"]
    # a limit of zero keeps the first of a group out, before any of it could be counted
    why = {}
    assert top_list(ranking, 3, max_funds=0, left_out=why) == ["A", "C", "G"]
    assert why == {"B": "the limits allow no ETF", "E": "the limits allow no ETF", "F": "the limits allow no ETF"}


def test_a_new_account_buys_only_from_the_list_and_keeps_every_limit(inputs):
    plan = orders_for(inputs)
    s, held = plan.summary, plan.positions[plan.positions["shares"] > 0]
    assert set(held.index) <= set(s["listed"]) and len(s["listed"]) == 10 == len(set(s["listed"]))
    assert s["pick_share"] >= 0.9 and s["cash_after"] >= 0.0 and s["min_share_met"]
    assert held["weight"].max() <= 0.11 + 1e-9 and len(held) <= 10
    assert (held["shares"] == held["shares"].round()).all()
    for name, g in s["groups"].items():
        assert g["weight"] <= g["limit"] + 1e-9, name
    assert not any(UCITS_FUNDS[t].rule == "all" for t in held.index if t in UCITS_FUNDS)
    ranking = pick_table(inputs, FEES, 2500.0)
    for t in s["left_out"]:
        assert t not in s["listed"] and ranking.index.get_loc(t) < max(ranking.index.get_loc(x) for x in s["listed"])


def test_the_limits_are_never_wider_than_what_was_asked_for(inputs):
    tight = orders_for(inputs, max_sector_weight=0.25, max_fund_share=0.0)
    listed = inputs.assets.loc[tight.summary["listed"]]
    assert not listed["is_fund"].any() and listed["sector"].value_counts().max() <= 2
    held = tight.positions[tight.positions["shares"] > 0]
    assert not held["is_fund"].any() and tight.summary["groups"]
    for name, g in tight.summary["groups"].items():
        assert g["weight"] <= g["limit"] + 1e-9 and (g["limit"] <= 0.25 + 1e-9 or name.startswith("market")), name
    # one pick may be larger, and its sector, market and the ETFs still hold no more than before
    usual, large = (orders_for(inputs, max_stock_weight=w).summary["groups"] for w in (0.11, 0.2))
    assert {k: v["limit"] for k, v in large.items()} == pytest.approx({k: v["limit"] for k, v in usual.items()})


def test_no_etf_at_all_even_when_one_leads_the_ranking(inputs):
    table = inputs.assets.copy()
    best = pick_table(inputs, FEES, 2500.0)
    fund = best.index[(best["kind"] == "ETF") & best["can_buy"]][0]
    table.loc[fund, "alpha"] = 0.2
    led = AccountInputs(**{**vars(inputs), "assets": table})
    assert fund in decide(table, led, FEES, 25_000.0, {}, 126.0, **RULES).summary["listed"]
    none = decide(table, led, FEES, 25_000.0, {}, 126.0, **{**RULES, "max_fund_share": 0.0}).summary
    assert none["left_out"][fund] == "the limits allow no ETF" and none["min_share_met"] and len(none["listed"]) == 10
    assert not table.loc[none["listed"], "is_fund"].any()


@pytest.mark.parametrize("cash", [2_500.0, 4_500.0, 25_000.0])
def test_the_reason_for_leaving_a_share_out_counts_the_list_that_is_shown(inputs, cash):
    s = orders_for(inputs, cash=cash, max_sector_weight=0.2, max_market_weight=0.4).summary
    a = inputs.assets.loc[s["listed"]]
    counts = {
        "of its sector": lambda t: int((a["sector"] == inputs.assets.at[t, "sector"]).sum()),
        "of its market": lambda t: int((a["market"] == inputs.assets.at[t, "market"]).sum()), "ETFs": lambda t: int(a["is_fund"].sum()),
    }
    told = 0
    for t, why in s["left_out"].items():
        for what, count in counts.items():
            if why.endswith(f"{what} are on the list already"):
                told += 1
                assert int(why.split()[0]) == count(t), (t, why)
    assert told


def test_the_tax_on_a_fund_that_makes_room_is_not_asked_for_as_picks(inputs):
    """Moving an index fund with a large gain into picks: the tax leaves the account, and only names of the list are bought."""
    a = inputs.assets
    fund = a.index[a["is_fund"] & ~a["tactical"] & (a["market"] == "us")][0]
    price, table = float(a.at[fund, "price"]), a.copy()
    held = float(np.floor(24_700.0 / price))
    table.loc[fund, "avg_cost"] = 0.4 * price                                         # the tax is about 15% of the account
    plan = decide(table, AccountInputs(**{**vars(inputs), "assets": table}), FEES, 300.0, {fund: held}, 126.0, **RULES)
    tax = 0.26 * 0.6 * held * price / plan.summary["capital"]
    assert 0.12 < tax < 0.16 and plan.summary["min_share_met"]
    assert plan.summary["pick_share"] >= 0.9 * (1.0 - tax) - 1e-9 and plan.summary["pick_share"] < 0.9
    ranking = pick_table(inputs, FEES, 2500.0)
    rules = {k: v for k, v in RULES.items() if k.startswith("max_")}
    first = top_list(ranking, 20, 3, 7, 3)
    assert rules and {t for t in plan.shares.index if t != fund} <= set(first)


def test_the_index_account_for_comparison_stays_the_index():
    core = {"style": "core", "risk_aversion": 0.0, "hurdle": 3.0}
    assert index_rules(core)["risk_aversion"] == 1.0 and index_rules({**core, "risk_aversion": 5.0})["risk_aversion"] == 5.0
    assert "risk_aversion" not in index_rules(RULES)


def test_a_pick_stays_until_a_better_one_pays_for_the_switch(inputs):
    first = orders_for(inputs)
    held = {t: float(n) for t, n in first.shares.items() if n > 0}
    cash = float(first.summary["cash_after"])
    again = orders_for(inputs, cash=cash, known=held)
    assert not len(again.orders)
    worst = min(held, key=lambda t: float(inputs.assets.at[t, "alpha"]))
    poor = inputs.assets.copy()
    poor.loc[worst, "alpha"] -= 0.002                         # a little worse: not worth two fees
    assert worst in {t for t, n in decide(poor, AccountInputs(**{**vars(inputs), "assets": poor}), FEES, cash, held, 126.0, **RULES).shares.items() if n > 0}
    poor.loc[worst, "alpha"] -= 0.15
    plan = decide(poor, AccountInputs(**{**vars(inputs), "assets": poor}), FEES, cash, held, 126.0, **RULES)
    assert not float(plan.shares.get(worst, 0.0)) and plan.summary["pick_share"] >= 0.9


def test_a_pick_is_exchanged_for_its_forecast_and_not_to_come_closer_to_the_index(inputs):
    risky = inputs.assets.copy()
    swing = pd.Series(np.sqrt(np.diag(inputs.risk.covariance)), index=inputs.risk.covariance.index).reindex(risky.index)
    risky["alpha"] = np.where(risky["tactical"].astype(bool), 0.1 * swing, 0.0)              # the shares that swing most
    first = decide(risky, AccountInputs(**{**vars(inputs), "assets": risky}), FEES, 25_000.0, {}, 126.0, **RULES)
    held = {t: float(n) for t, n in first.shares.items() if n > 0}
    flat = inputs.assets.copy()
    flat["alpha"] = np.where(flat["tactical"].astype(bool), 0.02 + flat["drag"] * inputs.info["years"], 0.0)     # now all are equally good
    now, cash = AccountInputs(**{**vars(inputs), "assets": flat}), float(first.summary["cash_after"])
    assert not len(decide(flat, now, FEES, cash, held, 126.0, **RULES).orders)
    near = decide(flat, now, FEES, cash, held, 126.0, **{**RULES, "risk_aversion": 5.0})
    assert len(near.orders) and near.summary["te_after"] < near.summary["te_before"]           # what the charge for distance does


def test_the_wildest_shares_and_former_members_are_not_bought(world, last):
    m = world.markets[1]
    wild, gone = "SAP.DE", "SIE.DE"
    member = m.member.copy()
    member.loc[member.index[-5:], gone] = False
    score = m.alpha(last) * 0.0
    score[[wild, gone]] = 0.5
    cov = m.covariance(last).copy()
    cov.loc[wild] *= 3.0
    cov[wild] *= 3.0
    data = replace(world, markets=[world.markets[0], replace(m, member=member, alpha=lambda day: score, covariance=lambda day: cov)])
    out = account_inputs(data, last, style="picks")
    assert wild in out.info["wild"] and not bool(out.assets.at[wild, "can_buy"])
    assert gone not in out.assets.index
    plan = orders_for(out)
    assert wild not in plan.summary["listed"] and "swings" in plan.summary["left_out"][wild]
    kept = account_inputs(data, last, keep=[gone], style="picks")
    assert not bool(kept.assets.at[gone, "can_buy"])
    assert bool(account_inputs(data, last).assets.at[wild, "can_buy"])        # an account of index funds has other limits


def test_a_new_listing_is_not_bought_before_it_has_half_a_year_of_prices(world, last):
    m, new = world.markets[1], "SAP.DE"
    score = m.alpha(last) * 0.0
    score[new] = 0.5
    ret = m.ret.copy()
    ret.loc[ret.index[:-119], new] = np.nan
    data = replace(world, markets=[world.markets[0], replace(m, ret=ret, alpha=lambda day: score)])
    out = account_inputs(data, last, style="picks")
    assert out.info["young"] == [new] and not bool(out.assets.at[new, "can_buy"]) and not bool(account_inputs(data, last).assets.at[new, "can_buy"])
    assert orders_for(out).summary["left_out"][new] == "listed for less than half a year"
    ret.loc[ret.index[-120], new] = 0.0
    assert not account_inputs(data, last, style="picks").info["young"]


def test_the_page_prices_the_ranking_as_the_orders_are_made(world):
    empty = Holdings(pd.Series(dtype=float), pd.Series(dtype=float))
    for capital in (2_000.0, 200_000.0):
        day = plan_day(world, FEES, empty, capital=capital, alternative_shares=(), **RULES)
        assert float(day.ideas["value"].median()) == pytest.approx(capital / 10, rel=0.25) and day.own is None
        ranks = [day.ideas.index.get_loc(t) for t in day.listed]
        assert ranks == sorted(ranks)
    other = plan_day(world, FEES, empty, capital=200_000.0, ticket=1_000.0, alternative_shares=(), **RULES)
    assert other.listed == day.listed and float(other.own["value"].median()) == pytest.approx(1_000.0, rel=0.2)
    pd.testing.assert_series_equal(other.ideas["net"], day.ideas["net"])


def test_what_a_small_account_buys_is_on_its_list(world):
    day = plan_day(world, FEES, Holdings(pd.Series(dtype=float), pd.Series(dtype=float)), capital=1_500.0, alternative_shares=(), **RULES)
    bought = set(day.sheet.index)
    assert bought and bought <= set(day.listed) and len(day.listed) == 10
    order = {t: i for i, t in enumerate(day.ideas.index)}
    last = max(order[t] for t in day.listed)
    left = day.plan.summary["left_out"]
    assert {t for t in day.ideas.index[:last] if t not in day.listed} == set(left) and all(left.values())


def test_a_small_account_is_told_when_the_places_cannot_be_filled(world):
    day = plan_day(world, FEES, Holdings(pd.Series(dtype=float), pd.Series(dtype=float)), capital=250.0, alternative_shares=(), **RULES)
    assert not day.plan.summary["min_share_met"] and any("limits do not allow" in w for w in day.warnings)
    assert float(day.plan.summary["cash_after"]) >= 0.0


def test_reasons_in_words():
    detail = pd.DataFrame(
        {"theme:momentum": [2.0, 0.1], "theme:low_risk": [-1.0, 0.0], "theme:quality": [0.7, np.nan], "models_for": [6.0, 3.0], "models": [8.0, 8.0]}, index=["A", "B"]
    )
    out = reasons(detail, ["A", "B", "C"])
    assert out["A"] == "momentum, quality; against: low and risk (6 of 8 models)"
    assert out["B"].startswith("no group of factors stands out") and out["C"] == ""


# -- the record
def test_past_lists_earn_a_planted_skill_and_chance_earns_nothing(world):
    skilled = market_world(seed=11, days=900, ic=0.06)
    record = picks_record(skilled, FEES, ticket=2500.0)
    s = record["summary"]
    assert s["finished"] > 5 and s["gross"] > 0.02 and s["gross"] > s["longer"] > s["average"] - 0.01
    assert s["cost"] == pytest.approx(record["table"]["cost"].dropna().mean(), rel=0.2) and 0.001 < s["cost"] < 0.02
    rng = np.random.default_rng(0)
    luck = [
        picks_record(skilled, FEES, ticket=2500.0, score=lambda a: pd.Series(rng.permutation(a.to_numpy()), a.index), longer=20)["summary"]["gross"] for _ in range(3)
    ]
    assert np.mean(luck) - s["average"] < (s["gross"] - s["average"]) / 2
    assert {len(x) for x in record["lists"].values()} == {10}
    # the means, the t statistic and the plain lists come from one series
    daily = record["daily"]
    assert s["net"] == pytest.approx(daily["net"].mean() * 126) and s["gross"] - s["cost"] == pytest.approx(s["net"]) and s["net_ann"] == pytest.approx(2 * s["net"])
    assert set(s["plain"]) == {"momentum", "beta"} and s["plain"]["beta"] == pytest.approx(daily["beta"].mean() * 126)
    assert s["net"] > max(s["plain"].values()) - 0.02
    with pytest.raises(ValueError, match="plain"):
        picks_record(skilled, FEES, plain=("size",))
    assert not picks_record(world, FEES, step=84, max_sector_weight=0.0)["lists"]        # limits that allow no share leave no record


def test_a_holiday_of_one_market_does_not_give_its_places_to_the_other(world):
    base = picks_record(world, FEES, ticket=2500.0, step=42)
    day = base["daily"].index[60]
    markets = list(world.markets)
    m = markets[1]
    ret, index = m.ret.copy(), m.index_ret.copy()
    ret.loc[day] = np.nan
    jump = markets[0].ret.copy()
    jump.loc[day] += 0.10                               # every US share gains 10% more than its index that day
    closed = replace(world, markets=[replace(markets[0], ret=jump), replace(m, ret=ret)])
    for x, y in zip(closed.markets, (markets[0].index_ret, index)):
        x.index_ret = y
    other = picks_record(closed, FEES, ticket=2500.0, step=42)
    running = [x for d, x in other["lists"].items() if d < day - pd.Timedelta(days=5)][-3:]
    share = np.mean([np.mean([t in set(markets[0].close.columns) for t in x]) for x in running])
    assert other["daily"].at[day, "gross"] == pytest.approx(0.10 * share, abs=0.02)


def test_past_lists_pay_the_dividend_tax_as_todays_does(world):
    m = world.markets[1]
    rich = [str(t) for t in m.close.columns[:25]]
    ret = m.ret.copy()
    pays = ret.index[::63]
    ret.loc[pays, rich] += 0.02                         # 8% a year in dividends that the close does not show
    heavy = replace(world, markets=[world.markets[0], replace(m, ret=ret)])
    day = heavy.calendar()[-3]
    px = heavy.markets[1].close.loc[day]
    bench = pd.Series(1.0 / len(px), index=px.index)
    yields, index_yield, drag = dividend_costs(heavy.markets[1], day, px, bench, heavy.core_fund("eurozone"))
    assert yields[rich].min() > 0.05 and index_yield == pytest.approx(float(yields.mean())) and drag[rich].min() > 0.01
    assets = account_inputs(heavy, day, style="picks").assets
    assert float(assets.at[rich[0], "drag"]) == pytest.approx(float(drag[rich[0]]), abs=2e-3)

    def count(data):
        lists = picks_record(data, FEES, ticket=2500.0, step=21)["lists"]
        return sum(t in rich for d, x in lists.items() if d > data.calendar()[300] for t in x)
    assert count(heavy) < count(world)


def test_the_plain_lists_are_the_winners_and_the_shares_that_move_most(world):
    ret = world.markets[0].ret
    index = world.markets[0].index_ret
    momentum, beta = _plain_score("momentum", ret, index).iloc[-1], _plain_score("beta", ret, index).iloc[-1]
    expected = np.log1p(ret.fillna(0.0)).iloc[-252:-21].sum()
    pd.testing.assert_series_equal(momentum, expected, check_names=False, atol=1e-9)
    window = ret.iloc[-252:]
    assert beta.iloc[0] == pytest.approx(np.cov(window.iloc[:, 0], index.iloc[-252:], bias=True)[0, 1] / index.iloc[-252:].var(ddof=0), rel=1e-6)


def test_the_record_says_which_lists_know_who_did_well():
    base = {
        "start": pd.Timestamp("2023-01-02"), "years": 4.0, "names": 10, "longer_names": 50, "finished": 40, "gross": 0.03, "cost": 0.005, "ahead": 0.6, "worst": -0.1,
        "best": 0.3, "longer": 0.01, "average": 0.0, "t_stat": 1.2, "years_to_prove": 9.0, "plain": {"momentum": 0.04, "beta": 0.01}, "fixed_lists": ["eurozone"],
    }
    text = _record_text({"summary": base, "us": {**base, "gross": 0.01, "t_stat": 0.2}}, 6.0)
    assert "The euro-area shares are the index members of today" in text and "For US shares the members of each past day are known" in text
    assert "+4.0%" in text and "still have to show" in text and "about 9 years" in text
    text = _record_text({"summary": {**base, "fixed_lists": ["us", "eurozone"], "gross": 0.06}}, 6.0)
    assert "The US and euro-area shares are the index members of today" in text and "each past day are known" not in text and "better than both" in text
    text = _record_text({"summary": {**base, "fixed_lists": [], "t_stat": -2.5, "gross": -0.05}}, 6.0)
    assert "worse than chance" in text and "luck" not in text and "years to tell" not in text and "members of today" not in text


def test_a_past_list_does_not_change_when_the_future_does(world):
    record = picks_record(world, FEES, ticket=2500.0, step=42)
    days = sorted(record["lists"])
    cut = days[1]
    markets = []
    for m in world.markets:
        later = m.close.index > cut
        close, ret, size = m.close.copy(), m.ret.copy(), m.size.copy()
        close.loc[later] *= 1.7
        ret.loc[later] = 0.01
        size.loc[later] *= np.linspace(0.1, 9.0, size.shape[1])
        markets.append(replace(m, close=close, ret=ret, size=size))
    other = picks_record(replace(world, markets=markets), FEES, ticket=2500.0, step=42)
    for d in days:
        if d <= cut:
            assert record["lists"][d] == other["lists"][d]


# -- the page
def test_the_page_opens_with_the_list_and_says_what_it_is_worth(world, last):
    day = plan_day(
        world, FEES, Holdings(pd.Series(dtype=float), pd.Series(dtype=float)), capital=25_000.0, alternative_shares=(),
        alternative_fees={"With the Multicurrency service": FEES.with_multicurrency()}, **RULES,
    )
    day.notes.append("<b>a note</b>")
    record = picks_record(world, FEES, ticket=2500.0, step=42)
    record["us"] = record["summary"]
    views = pd.DataFrame({"Market": "US", "past": [0.1, np.nan], "score": 0.0, "view": [0.002, 0.0]}, index=pd.Index(["Tech", "Energy"], name="sector"))
    why = pd.Series({t: "momentum <script>" for t in day.listed})
    html = account_html(
        day.plan, day.inputs, day.sheet, day.ideas, FEES, {"us": "2026-01-01", "eurozone": "2026-01-01"}, world.mix, day.status, alternatives=day.alternatives,
        listed=day.listed, why=why, record=record, views=views, cash_rate=0.02, title="Top picks",
    )
    order = [html.index(x) for x in ("<h2>Top picks", "should beat the index fund", "What such lists earned", "<h2>Orders", "<h2>Checks", "<h2>Sectors")]
    assert order == sorted(order)
    assert "Treynor and Black" in html and "With the Multicurrency service" in html and "Technology" in html
    assert "<script>" not in html and "&lt;b&gt;a note" in html
    assert "nan" not in html.split("<style>")[0] + html.split("</style>")[1].split("data:image")[0].replace("finance", "").replace("Finance", "").replace("Finan", "")
    for t in day.listed:
        assert f"<th>{t}</th>" in html
