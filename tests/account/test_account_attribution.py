"""Where the result of an account comes from: exact sums, known answers, closed markets, the ledgers that keep the facts."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from account_worlds import factor_world, market_world

from factorlab.portfolio.account import (
    AccountBook,
    PaperAccount,
    attribute_account,
    attribute_lists,
    fineco_fees,
    index_rules,
    index_weights,
    look_through,
    pair_days,
    picks_record,
    simulate_account,
)
from factorlab.portfolio.account.report import _sources_section, to_json
from factorlab.visualization.report import HtmlReport

FEES = fineco_fees("under30")
RULES = {"style": "picks", "max_stocks": 8, "min_stock_share": 0.6, "max_stock_weight": 0.12, "hurdle": 1.0, "polish": False}


@pytest.fixture(scope="module")
def world():
    return factor_world(seed=4, days=420, names=80, ic=0.15, expense=0.002)


@pytest.fixture(scope="module")
def accounts(world):
    data, _ = world
    begin = data.calendar()[300]
    account = simulate_account(data, FEES, 20_000.0, begin, step=10, **RULES)
    reference = simulate_account(data, FEES, 20_000.0, begin, step=10, stocks=False, funds="core", **index_rules(RULES))
    return account, reference


@pytest.fixture(scope="module")
def divided(world, accounts):
    return attribute_account(pair_days(accounts[0].days, accounts[1].days), world[0])


# -- what the account keeps of each day
def test_the_gains_of_the_holdings_less_what_was_paid_make_the_value(accounts):
    for sim in accounts:
        value = sim.history["value"].to_numpy()
        assert [r["date"] for r in sim.days] == [d.strftime("%Y-%m-%d") for d in sim.history.index]
        for k, r in enumerate(sim.days):
            assert r["before"] == pytest.approx(value[k - 1] if k else 20_000.0, abs=1e-9)
            assert r["before"] + sum(g for _, g in r["held"].values()) - r["costs"] - r["taxes"] == pytest.approx(value[k], abs=1e-4)
    h = accounts[0].history
    assert h["dividends"].sum() > 0.0 and h["dividend_tax"].sum() > 0.0 and h["gains_tax"].sum() > 0.0 and "held" not in h.columns


# -- exact sums
def test_the_parts_add_up_on_every_day_and_over_time(accounts, divided):
    a, b = (s.history["value"] for s in accounts)
    np.testing.assert_allclose(divided.parts.sum(axis=1).iloc[1:], (a.pct_change() - b.pct_change()).iloc[1:], atol=1e-8)
    np.testing.assert_allclose(divided.cumulative().sum(axis=1), (a - b) / 20_000.0, atol=1e-7)
    np.testing.assert_allclose(divided.curves().drop(columns="Difference").sum(axis=1), divided.curves()["Difference"], atol=1e-12)
    np.testing.assert_allclose(divided.shares.sum(axis=1), divided.parts["picks"], atol=1e-14)
    inside = divided.parts[["industries", "countries", "styles"]].sum(axis=1)
    np.testing.assert_allclose(divided.factors.sum(axis=1), inside, atol=1e-14)
    t = divided.table()
    assert t["total"].drop("difference").sum() == pytest.approx(t.at["difference", "total"], abs=1e-6)
    assert "not_divided" not in t.index and np.isnan(t.at["costs", "t_stat"]) and np.isfinite(t.at["picks", "t_stat"])


def test_costs_and_taxes_are_those_of_the_book(accounts, divided):
    account, reference = accounts
    for part, columns in (("costs", ["commission", "fx_cost", "tax", "spread"]), ("taxes", ["gains_tax", "dividend_tax", "stamp"])):
        paid = [s.history[columns].sum(axis=1) / s.history["value"].shift(1).fillna(20_000.0) for s in (account, reference)]
        np.testing.assert_allclose(divided.parts[part], paid[1] - paid[0], atol=1e-12)


# -- known answers
def test_the_own_return_is_the_true_one_within_the_error_it_states(world, accounts):
    data, truth = world
    days = pair_days(accounts[0].days, accounts[1].days)
    out = attribute_account(days, data)
    seen = out.weights.reindex(columns=truth.columns).fillna(0.0)
    true = (seen * truth.reindex(seen.index)).sum(axis=1)
    on = true != 0.0
    assert np.corrcoef(true[on], out.parts["picks"][on])[0, 1] > 0.95
    assert abs(float((out.parts["picks"] - true).sum())) < 0.25 * float(true.sum())       # the forecasts know the own returns here
    assert out.table().at["picks", "total"] > 0.0
    # the whole own return, funds included, misses the truth by what the error says
    weights = []
    for r in days:
        w = pd.Series(0.0, truth.columns)
        for side, sign in ((r["account"], 1.0), (r["reference"], -1.0)):
            for t, (v, _) in side["held"].items():
                if t in w.index:
                    w[t] += sign * v / side["before"]
                elif t in data.funds:
                    m = data.markets[0 if data.funds[t].market == "us" else 1]
                    before = m.ret.index[m.ret.index.get_loc(pd.Timestamp(r["date"])) - 1]
                    inside = look_through(data.funds[t], index_weights(m, before), m.sectors, m.countries)
                    w[inside.index] += sign * v / side["before"] * inside
        weights.append(w)
    whole = (pd.DataFrame(weights, index=out.parts.index) * truth.reindex(out.parts.index)).sum(axis=1)
    z = ((out.parts["picks"] + out.parts["rest_of_index"] - whole) / out.split_error)[out.split_error > 0.0]
    assert len(z) > 100 and 0.8 < float(np.sqrt((z**2).mean())) < 1.2


def test_a_sector_fund_is_a_bet_on_its_industry_and_not_a_choice_of_shares():
    data, _ = factor_world(seed=2, days=330, expense=0.0)
    days = data.calendar()[-80:]
    prices = data.fund_close
    rows = []
    for old, d in zip(days[:-1], days[1:]):
        gain = {t: float(prices.at[d, t] / prices.at[old, t] - 1.0) for t in prices.columns}
        rows.append(
            {
                "date": str(d.date()),
                "account": {"before": 1.0, "held": {"SECT.MI": [0.6, 0.6 * gain["SECT.MI"]], "CSSX5E.MI": [0.4, 0.4 * gain["CSSX5E.MI"]]}, "costs": 0.0, "taxes": 0.0},
                "reference": {"before": 1.0, "held": {"VUAA.MI": [0.6, 0.6 * gain["VUAA.MI"]], "CSSX5E.MI": [0.4, 0.4 * gain["CSSX5E.MI"]]}, "costs": 0.0, "taxes": 0.0},
            }
        )
    out = attribute_account(rows, data)
    move = out.parts.std()
    assert move["industries"] > 2.0 * move["rest_of_index"] and (out.parts[["picks", "costs", "taxes"]] == 0.0).all().all()
    assert out.parts[["funds", "not_divided"]].abs().max().max() < 1e-12 and out.parts["currency"].abs().max() < 1e-4      # the funds hold what they say
    assert out.factor_table().index[0][0] == "industry" and out.shares.empty and out.share_table().empty


def test_an_account_of_the_core_funds_differs_by_nothing_and_fund_costs_have_their_own_part(world, accounts):
    data, _ = world
    same = attribute_account(pair_days(accounts[1].days, accounts[1].days), data)
    assert same.parts.abs().max().max() == 0.0 and list(same.table().index) == ["difference"]
    # money in the fund against money in cash: the fund's costs are a part of their own
    d = data.calendar()[-50:]
    px = data.fund_close["CSSX5E.MI"]
    rows = [
        {
            "date": str(b.date()), "account": {"before": 100.0, "held": {"CSSX5E.MI": [100.0, 100.0 * float(px[b] / px[a] - 1.0)]}, "costs": 0.0, "taxes": 0.0},
            "reference": {"before": 100.0, "held": {}, "costs": 0.0, "taxes": 0.0},
        }
        for a, b in zip(d[:-1], d[1:])
    ]
    out = attribute_account(rows, data)
    np.testing.assert_allclose(out.parts["funds"], -0.002 / 252.0, atol=1e-12)
    assert abs(out.parts["markets"].sum()) > 5.0 * abs(out.parts["styles"].sum()) and np.isnan(out.table()["t_stat"]).all()


# -- what the model does not know
def test_closed_markets_and_days_without_a_model_are_carried_and_given_back(world, accounts):
    data, _ = world
    days = pair_days(accounts[0].days, accounts[1].days)
    out = attribute_account(days, data)
    skipped = pd.Timestamp(days[60]["date"])
    before, after = (pd.Timestamp(days[k]["date"]) for k in (59, 61))
    # The last closes of a day on which only some exchanges were open are booked, but the panel has no bar for it later
    markets = []
    for m in data.markets:
        kept = m.ret.drop(skipped)
        kept.loc[after] = (1.0 + m.ret.loc[skipped]) * (1.0 + m.ret.loc[after]) - 1.0
        markets.append(replace(m, ret=kept, close=m.close.drop(skipped), size=m.size.drop(skipped), member=m.member.drop(skipped), factor_day=None))
    late = attribute_account(days, replace(data, markets=markets))
    np.testing.assert_allclose(late.parts.sum(axis=1), out.parts.sum(axis=1), atol=1e-12)
    booked = late.parts.at[skipped, "not_divided"] + late.parts.at[skipped, "funds"]
    assert booked == pytest.approx(late.parts.loc[skipped].sum() - late.parts.loc[skipped, ["costs", "taxes"]].sum(), abs=1e-12) and abs(booked) > 0.0
    # with no model at all the returns in the shares stay undivided, and the currency does not
    assert late.parts[["markets", "industries", "styles", "picks"]].abs().max().max() == 0.0 and late.parts["currency"].abs().max() > 0.0
    assert out.parts.loc[[before, after], "not_divided"].abs().max() < 1e-7


def test_a_share_that_is_gone_from_the_data_is_not_divided(world, accounts):
    data, _ = world
    held = max(accounts[0].days[-1]["held"].items(), key=lambda kv: kv[1][0] if kv[0] not in data.funds else 0.0)[0]
    us = 0 if held in data.markets[0].ret.columns else 1
    m = data.markets[us]
    less = replace(m, **{k: getattr(m, k).drop(columns=held) for k in ("close", "ret", "size", "member")})
    days = pair_days(accounts[0].days, accounts[1].days)
    out = attribute_account(days, replace(data, markets=[less if k == us else x for k, x in enumerate(data.markets)]))
    assert out.parts["not_divided"].abs().max() > 1e-5 and held not in out.shares.columns
    np.testing.assert_allclose(out.parts.sum(axis=1), attribute_account(days, data).parts.sum(axis=1), atol=1e-12)


# -- the lists of the past
def test_the_parts_of_the_lists_are_their_result_after_costs(world):
    data, truth = world
    record = picks_record(data, FEES, top=6, ticket=2_000.0, holding_days=63.0, start=data.calendar()[260])
    out = attribute_lists(record, data)
    np.testing.assert_allclose(out.parts.sum(axis=1), record["daily"]["net"], atol=1e-14)
    np.testing.assert_allclose(record["weights"].sum(axis=1), 1.0, atol=1e-12)
    assert out.returns is None and out.parts["currency"].abs().max() == 0.0 and out.cumulative()["costs"].iloc[-1] == pytest.approx(out.parts["costs"].sum())
    true = (record["weights"] * truth.reindex(index=record["weights"].index, columns=record["weights"].columns)).sum(axis=1)
    assert np.corrcoef(true, out.parts["picks"])[0, 1] > 0.95
    assert "0 to" not in out.describe("The lists", "their indices") and "The lists from" in out.describe("The lists", "their indices")
    # The tax on dividends is part of the costs of a list and has a line of its own here
    dear = {**record, "dividend_tax": pd.Series(1e-5, record["daily"].index)}
    np.testing.assert_allclose(attribute_lists(dear, data).parts["taxes"], -1e-5, atol=1e-18)
    np.testing.assert_allclose(attribute_lists(dear, data).parts["costs"], out.parts["costs"] + out.parts["taxes"] + 1e-5, atol=1e-16)


def test_a_share_counts_as_chosen_only_as_far_as_it_weighs_more_than_in_the_index(world):
    data, _ = world
    m, days = data.markets[1], data.calendar()[-40:]

    def lists(weights):
        gross = pd.Series([float((weights.loc[d] * m.ret.loc[d]).sum() - m.index_ret_weights(d) @ m.ret.loc[d]) for d in days], days)
        record = {"daily": pd.DataFrame({"gross": gross, "net": gross}), "weights": weights, "dividend_tax": pd.Series(0.0, days)}
        return attribute_lists(record, data)

    index = pd.DataFrame([m.index_ret_weights(d) for d in days], days).reindex(columns=m.ret.columns).fillna(0.0)
    assert lists(index).parts.abs().max().max() < 1e-12                          # all shares, each as in the index: nothing was chosen
    largest = list(index.iloc[0].nlargest(6).index)
    few = pd.DataFrame(0.0, days, m.ret.columns)
    few[largest] = 1.0 / 6.0
    out = lists(few)
    own = pd.DataFrame([m.ret.loc[d] - m.factor_day(d).exposures.reindex(m.ret.columns) @ m.factor_day(d).returns for d in days], days)
    np.testing.assert_allclose(out.parts["picks"], ((few - index)[largest] * own[largest]).sum(axis=1), atol=1e-12)
    np.testing.assert_allclose(out.parts["rest_of_index"], -(index.drop(columns=largest) * own.drop(columns=largest)).sum(axis=1), atol=1e-12)
    np.testing.assert_allclose(out.shares.sum(axis=1), out.parts["picks"], atol=1e-15)


def test_a_little_of_a_share_does_not_make_a_choice_of_the_fund_that_holds_it():
    data, _ = factor_world(seed=2, days=330, expense=0.0)
    days = data.calendar()[-30:]
    m, px = data.markets[0], data.fund_close
    held = look_through(data.funds["SECT.MI"], index_weights(m, days[0]), m.sectors, m.countries, None).idxmax()

    def divided_with(part):
        rows = []
        for old, d in zip(days[:-1], days[1:]):
            gain = {t: float(px.at[d, t] / px.at[old, t] - 1.0) for t in px.columns}
            share = float((1.0 + m.ret.at[d, held]) * data.fx.at[old, "USD"] / data.fx.at[d, "USD"] - 1.0)
            account = {"SECT.MI": [0.5, 0.5 * gain["SECT.MI"]], "CSSX5E.MI": [0.5 - part, (0.5 - part) * gain["CSSX5E.MI"]], held: [part, part * share]}
            rows.append(
                {
                    "date": str(d.date()), "account": {"before": 1.0, "held": account, "costs": 0.0, "taxes": 0.0},
                    "reference": {"before": 1.0, "held": {"VUAA.MI": [0.5, 0.5 * gain["VUAA.MI"]], "CSSX5E.MI": [0.5, 0.5 * gain["CSSX5E.MI"]]}, "costs": 0.0, "taxes": 0.0},
                }
            )
        return attribute_account(rows, data).parts

    without, little = divided_with(0.0), divided_with(0.001)
    assert little["picks"].abs().max() < 1e-4 and (little["rest_of_index"] - without["rest_of_index"]).abs().max() < 1e-4
    assert without["rest_of_index"].abs().max() > 5e-4


# -- the paper account
def test_the_paper_account_keeps_the_facts_and_an_older_ledger_goes_on(world, tmp_path):
    data, _ = world
    days = data.calendar()[-8:]
    paper = PaperAccount(20_000.0, {"style": "picks"})
    path = tmp_path / "paper.json"
    for k, d in enumerate(days):
        paper.advance(data, FEES, d, 126.0, "all", **RULES)
        raw = json.loads(to_json(paper.to_dict()))
        if k == 3:                                          # as a ledger looks that was written before the facts were kept
            raw["history"] = [{x: v for x, v in h.items() if x != "facts"} for h in raw["history"]]
            for book in ("account", "reference"):
                raw[book].pop("worth")
        path.write_text(json.dumps(raw))
        paper = PaperAccount.load(path, 20_000.0, {"style": "picks"})
    assert len(paper.history) == 8 and len(paper.paired_days()) == 4
    out = attribute_account(paper.paired_days(), data)
    h = pd.DataFrame(paper.history).set_index("date")
    gap = (h["value"].pct_change() - h["reference"].pct_change()).iloc[-4:]
    np.testing.assert_allclose(out.parts.sum(axis=1), gap, atol=1e-7)


# -- the page
def test_the_section_shows_every_record_and_reads_what_was_stored(divided, accounts):
    stored = json.loads(to_json({"summary": divided.summary(), "text": divided.describe("The rules", "the core funds")}))
    page = HtmlReport("t")
    _sources_section(
        page,
        [
            {"name": "Your account", "summary": {"days": 0}, "text": "It starts today."},
            {"name": "Paper account", "summary": divided.summary(), "text": divided.describe(), "factors": divided.factor_table(), "shares": divided.share_table()},
            {"name": "Simulation", **stored},
        ],
    )
    html = page.to_html()
    assert html.count("Paper account, %") == 1 and "Simulation, %" in html and "It starts today." in html and "Your account, %" not in html
    assert "Choice of the shares" in html and "one by one" in html and "nan" not in html.lower().replace("finance", "")
    only = HtmlReport("t")
    _sources_section(only, [{"name": "Your account", "summary": {"days": 0}, "text": "It starts today."}])
    assert "<table" not in only.to_html() and "It starts today." in only.to_html()


def test_an_account_without_a_day_has_an_empty_table(world):
    out = attribute_account([], world[0])
    assert out.summary() == {"days": 0} and "no day yet" in out.describe()
    assert list(out.table().index) == ["difference"] and out.table().loc["difference", ["total", "a_year"]].tolist() == [0.0, 0.0]


def test_a_book_without_facts_gives_the_same_account_as_before():
    data = market_world(seed=3, days=330)
    book = AccountBook.from_dict({**AccountBook(5_000.0).to_dict(), "worth": None})
    assert book.worth == {} and book.cash == 5_000.0
    out = attribute_account(pair_days(*(simulate_account(data, FEES, 5_000.0, data.calendar()[300], step=10, stocks=False, funds="core", **index_rules(RULES)).days,) * 2), data)
    assert out.parts.abs().max().max() == 0.0
