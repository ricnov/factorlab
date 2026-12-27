"""The real account from one holdings file to the next, against an account that is kept by hand."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from account_worlds import factor_world

from factorlab.portfolio.account import AccountDiary, Holdings, attribute_account, fineco_fees, last_started_session
from factorlab.portfolio.account.report import to_json

FEES = fineco_fees("under30")
US, EU, OTHER = "U0003", "E0005.DE", "E0011.DE"


@pytest.fixture(scope="module")
def world():
    return factor_world(seed=4, days=330, names=40)[0]


def file_of(shares, cash, cost=None, dollars=0.0):
    money = {"EUR": float(cash), **({"USD": float(dollars)} if dollars else {})}
    return Holdings(pd.Series(shares, dtype=float), pd.Series(cost or {}, dtype=float), money)


def seen(data, day, us_day=None, without=()):
    """What the providers have on the evening of ``day``: the US only up to ``us_day``, nothing at all for ``without``."""
    markets = []
    for m in data.markets:
        end = us_day if m.key == "us" and us_day is not None else day
        parts = {k: getattr(m, k).loc[:end].drop(columns=list(without), errors="ignore") for k in ("close", "ret", "size", "member", "half_spread")}
        markets.append(replace(m, **parts))
    funds = {k: getattr(data, k).loc[:day].drop(columns=list(without), errors="ignore") for k in ("fund_close", "fund_ret")}
    return replace(data, markets=markets, fx=data.fx.loc[:day], **funds)


def restated(data, ticker, ratio):
    """The provider's data after a split: every past close divided by ``ratio``."""
    return replace(data, markets=[replace(m, close=m.close.assign(**{ticker: m.close[ticker] / ratio})) if ticker in m.close.columns else m for m in data.markets])


def stored(diary):
    """The diary as the next run finds it on the disk."""
    raw, out = json.loads(to_json(diary.to_dict())), AccountDiary()
    out._restore(raw)
    out.history, out._before, out.waiting = raw["history"], raw["before"], raw["waiting"]
    return out


class Bank:
    """The account as the bank has it. Money is paid in before the orders of a day, on other days in the evening like what is taken out."""

    def __init__(self, data, cash, shares=None):
        self.data, self.cash, self.shares = data, float(cash), dict(shares or {})
        self.growth, self.flows, self.costs, self.last = {}, {}, {}, None

    def price(self, t, day):
        for m in self.data.markets:
            if t in m.close.columns:
                return float(m.close.at[day, t]) / (float(self.data.fx.at[day, "USD"]) if m.currency == "USD" else 1.0)
        return float(self.data.fund_close.at[day, t])

    def value(self, day):
        return self.cash + sum(n * self.price(t, day) for t, n in self.shares.items())

    def day(self, day, orders=None, flow=0.0):
        """One trading day with ``orders`` (ticker -> shares) filled at the close."""
        first = flow if orders and flow > 0.0 else 0.0
        before = (self.value(self.last) if self.last is not None else np.nan) + first
        self.cash += first
        spent = 0.0
        for t, n in (orders or {}).items():
            fund, us = t in self.data.fund_close.columns, "." not in t
            v, rate = abs(n) * self.price(t, day), float(self.data.fx.at[day, "USD"]) if us else 1.0
            half = self.data.fund_half_spread if fund else 0.0004
            cost = FEES.commission(t, v, spot=rate, is_etf=fund, buy=n > 0) + v * half + (v * FEES.fx_rate("USD", rate, buy=n > 0) if us else 0.0)
            self.cash -= n * self.price(t, day) + cost
            self.shares[t] = self.shares.get(t, 0.0) + n
            spent += cost
        self.shares = {t: n for t, n in self.shares.items() if n > 0.0}
        self.growth[day], self.flows[day], self.costs[day] = self.value(day) / before - 1.0, flow, spent
        self.cash += flow - first
        self.last = day
        return self.file()

    def file(self):
        return file_of(self.shares, self.cash, {t: 1e6 for t in self.shares})          # bought far higher: a sale is not taxed


def returns_of(diary):
    """Day -> return of the account by the diary."""
    out = {}
    for x in diary.paired_days():
        a = x["account"]
        out[pd.Timestamp(x["date"])] = (sum(g for _, g in a["held"].values()) - a["costs"] - a["taxes"]) / a["before"]
    return out


def run(diary, data, file, days, k, hours):
    """The runs of day ``k``. At 23 both markets have closed, at 19 only the euro area, at 16 neither."""
    for hour in hours:
        d = days[k]
        day, us_day = {23: (d, d), 19: (d, days[k - 1]), 16: (days[k - 1], days[k - 1])}[hour]
        diary.advance(seen(data, day, us_day), FEES, file, day, (), d)
        diary = stored(diary)
    return diary


PLAN = {
    1: ({EU: 60, US: 8}, 0.0), 3: ({OTHER: 90}, 4_000.0), 5: ({EU: -60}, -1_500.0), 6: ({US: -3}, 0.0), 7: ({}, 900.0),
    8: ({"VUAA.MI": 20, OTHER: -10}, 2_500.0), 9: ({}, -300.0),
}


# -- the clock
@pytest.mark.parametrize("hours", [(23,), (19,), (19, 23), (16, 23), (16, 19)])
def test_the_hour_of_the_run_changes_nothing(world, hours):
    """An order is booked on its own day at whatever hour the file is read, and paying in or out is no gain."""
    days = world.calendar()[-13:]
    bank = Bank(world, 6_000.0, {"CSSX5E.MI": 20})
    diary = AccountDiary()
    for k in range(1, len(days)):
        orders, flow = PLAN.get(k - 1, ({}, 0.0))
        diary = run(diary, world, bank.day(days[k], orders, flow), days, k, hours)
    assert len(diary.history) == len(days) - (1 if 23 in hours else 2) and len(diary.waiting) == (0 if 23 in hours else 1)
    got, by_day = returns_of(diary), {pd.Timestamp(h["date"]): h for h in diary.history}
    for k, d in enumerate(days[2 : 1 + len(diary.history)], start=2):
        assert got[d] == pytest.approx(bank.growth[d], abs=2e-5), d                    # the stamp duty that the bank takes once a year
        assert by_day[d]["orders"] == len(PLAN.get(k - 1, ({}, 0.0))[0]) and by_day[d]["flow"] == pytest.approx(bank.flows[d], abs=0.2)
        assert by_day[d]["facts"]["account"]["costs"] == pytest.approx(bank.costs[d], abs=1e-6)
    out = attribute_account(diary.paired_days(), world)
    np.testing.assert_allclose(out.parts.sum(axis=1), out.returns["account"] - out.returns["reference"], atol=1e-7)
    assert len(out.parts) == len(diary.history) - 1


def test_a_file_belongs_to_the_last_day_that_has_begun():
    def on(text):
        return max(last_started_session(m, pd.Timestamp(text, tz="Europe/Rome")) for m in ("us", "eurozone")).strftime("%Y-%m-%d")

    assert on("2026-12-22 08:30") == "2026-12-21" and on("2026-12-22 09:00") == "2026-12-22" and on("2026-12-22 23:30") == "2026-12-22"
    assert on("2026-12-25 12:00") == "2026-12-24" and on("2026-12-27 12:00") == "2026-12-24"        # Christmas, a Sunday
    assert on("2026-12-26 20:00") == "2026-12-24" and on("2026-11-26 12:00") == "2026-11-26"        # New York is closed, Milan is not
    assert last_started_session("us", pd.Timestamp("2026-12-22 15:29", tz="Europe/Rome")) == pd.Timestamp("2026-12-21")
    assert last_started_session("us", pd.Timestamp("2026-12-22 15:30", tz="Europe/Rome")) == pd.Timestamp("2026-12-22")


def test_a_second_run_on_one_day_replaces_the_first_and_an_earlier_day_changes_nothing(world):
    d = world.calendar()[-6:]
    diary = AccountDiary()
    diary.advance(world, FEES, file_of({EU: 10}, 100.0), d[0])
    assert diary.advance(world, FEES, file_of({EU: 12}, 100.0), d[0]) and len(diary.history) == 1 and diary.book.shares == {EU: 12.0}
    diary.advance(world, FEES, file_of({EU: 12}, 100.0), d[2])
    held = to_json(diary.to_dict())
    assert not diary.advance(world, FEES, file_of({EU: 99}, 5.0), d[1]) and to_json(diary.to_dict()) == held
    diary = stored(diary)
    assert diary.advance(world, FEES, file_of({EU: 15}, 0.0), d[2])
    assert len(diary.history) == 3 and diary.history[1]["orders"] == 1 and diary.book.shares == {EU: 15.0}
    once = AccountDiary()
    for file, day in ((file_of({EU: 12}, 100.0), d[0]), (file_of({EU: 15}, 0.0), d[2])):
        once.advance(world, FEES, file, day)
    assert to_json(once.history) == to_json(diary.history)
    assert not AccountDiary().advance(world, FEES, Holdings(pd.Series(dtype=float), pd.Series(dtype=float), {}), d[2])


# -- money paid in and out
@pytest.mark.parametrize("cash", [1_000.0, 0.0])
def test_money_paid_in_between_two_runs_is_no_gain(world, cash):
    """1,000 euro at the first run, 20,000 paid in and invested the next day, the next run two weeks later."""
    days = world.calendar()[-11:]
    bank, diary = Bank(world, cash), AccountDiary()
    diary.advance(world, FEES, bank.day(days[0]), days[0])
    bank.day(days[1], {"VUAA.MI": 120, EU: 200}, 20_000.0)
    for d in days[2:]:
        bank.day(d)
    diary = stored(diary)
    diary.advance(world, FEES, bank.file(), days[-1])
    got = returns_of(diary)
    assert [h["orders"] for h in diary.history] == [0, 2] + [0] * 9 and diary.history[1]["flow"] == pytest.approx(20_000.0, abs=2.5)
    np.testing.assert_allclose([got[d] for d in days[1:]], [bank.growth[d] for d in days[1:]], atol=5e-5)
    assert len(attribute_account(diary.paired_days(), world).parts) == 10


# -- prices that do not come
@pytest.mark.parametrize("gone", [EU, US, "SECT.MI"])
def test_a_download_that_fails_for_one_evening_is_no_sale(world, gone):
    days = world.calendar()[-7:]
    file = file_of({EU: 40, US: 10, "SECT.MI": 20}, 500.0)
    whole, gap = AccountDiary(), AccountDiary()
    for k, d in enumerate(days):
        whole.advance(seen(world, d), FEES, file, d)
        gap.advance(seen(world, d, without=(gone,) if k in (3, 4) else ()), FEES, file, d)
        gap = stored(gap)
        assert gap.left_out == [] and gone in gap.book.shares
    assert sum(h["orders"] for h in gap.history) == 0 and max(abs(h["flow"]) for h in gap.history) < 0.2
    assert gap.history[-1]["value"] == pytest.approx(whole.history[-1]["value"], abs=1e-4)
    assert np.prod([1.0 + r for r in returns_of(gap).values()]) == pytest.approx(np.prod([1.0 + r for r in returns_of(whole).values()]), abs=1e-6)


def test_an_order_waits_for_a_close_that_comes_a_day_late(world):
    days = world.calendar()[-6:]
    bank, diary = Bank(world, 5_000.0, {"VUAA.MI": 20}), AccountDiary()
    diary.advance(seen(world, days[0]), FEES, bank.day(days[0]), days[0])
    file = bank.day(days[1], {EU: 50})
    late = seen(world, days[1])
    m = late.markets[1]
    late = replace(late, markets=[late.markets[0], replace(m, close=m.close.assign(**{EU: m.close[EU].where(m.close.index < days[1])}))])
    assert diary.advance(late, FEES, file, days[1]) and len(diary.history) == 1 and len(diary.waiting) == 1
    diary = stored(diary)
    diary.advance(seen(world, days[2]), FEES, bank.day(days[2]), days[2])
    assert [h["orders"] for h in diary.history] == [0, 1, 0] and diary.waiting == []
    got = returns_of(diary)
    np.testing.assert_allclose([got[d] for d in days[1:3]], [bank.growth[d] for d in days[1:3]], atol=2e-5)


def test_a_share_that_left_the_exchange_is_sold_once_and_only_when_the_file_says_so(world):
    """A take-over: no price from the third day on. The bank pays the last price, takes the tax and no fee."""
    days = world.calendar()[-20:]
    m = world.markets[1]
    data = replace(world, markets=[world.markets[0], replace(m, close=m.close.assign(**{EU: m.close[EU].where(m.close.index < days[2])}))])
    last = float(m.close.at[days[1], EU])
    file = file_of({EU: 50, "VUAA.MI": 20}, 300.0, {EU: last / 2.0, "VUAA.MI": 90.0})
    diary = AccountDiary()
    for d in days[:15]:
        diary.advance(data, FEES, file, d)
        diary = stored(diary)
    assert EU in diary.book.shares and sum(x["account"]["taxes"] for x in diary.paired_days()) < 1.0 and max(abs(h["flow"]) for h in diary.history) < 0.1
    tax = 0.26 * 50 * last / 2.0
    paid = file_of({"VUAA.MI": 20}, 300.0 + 50 * last - tax, {"VUAA.MI": 90.0})
    for d in days[15:]:
        diary.advance(data, FEES, paid, d)
    after = diary.paired_days()[14:]
    assert sum(x["account"]["taxes"] for x in after) == pytest.approx(tax, abs=0.2) and sum(x["account"]["costs"] for x in after) == 0.0
    assert sum(h["orders"] for h in diary.history) == 0 and max(abs(h["flow"]) for h in diary.history) < 0.1


def test_what_never_had_a_price_is_left_out_and_dollars_move_with_their_rate(world):
    d = world.calendar()[-6:]
    diary = AccountDiary()
    for day in d:
        diary.advance(world, FEES, file_of({EU: 10, "NOPE.L": 7}, 50.0, dollars=10_000.0), day)
    assert diary.left_out == ["NOPE.L"] and set(diary.book.shares) == {EU}
    gained = sum(x["account"]["held"]["cash:USD"][1] for x in diary.paired_days())
    assert gained == pytest.approx(10_000.0 / world.fx.at[d[-1], "USD"] - 10_000.0 / world.fx.at[d[0], "USD"], abs=1e-3)
    assert max(abs(h["flow"]) for h in diary.history) < 0.1
    out = attribute_account(diary.paired_days(), world)
    assert out.parts["currency"].abs().max() > 1e-4 and out.parts["not_divided"].abs().max() < 1e-9


# -- splits
def test_the_diary_waits_for_a_split(world):
    d = world.calendar()[-6:]
    diary = AccountDiary()
    diary.advance(world, FEES, file_of({US: 10}, 50.0), d[0])
    split = restated(world, US, 4.0)
    before = to_json(diary.history)
    diary.advance(split, FEES, file_of({US: 10}, 50.0), d[1])
    assert to_json(diary.history) == before and diary.waiting == []
    diary = stored(diary)
    assert diary.advance(split, FEES, file_of({US: 40}, 50.0), d[2])
    plain = AccountDiary()
    for day in (d[0], d[2]):
        plain.advance(world, FEES, file_of({US: 10}, 50.0), day)
    np.testing.assert_allclose([h["value"] for h in diary.history], [h["value"] for h in plain.history], rtol=1e-9)
    assert [h["orders"] for h in diary.history] == [0, 0, 0]
    # A spin-off restates the old prices too, but the number of shares was right
    spun, m = AccountDiary(), world.markets[0]
    spun.advance(world, FEES, file_of({US: 10}, 50.0), d[0])
    assert spun.advance(split, FEES, file_of({US: 10}, 50.0), d[2], [US.lower()])
    value, gain = spun.paired_days()[0]["account"]["held"][US]
    moved = float(m.close.at[d[1], US] / m.close.at[d[0], US]) * float(world.fx.at[d[0], "USD"] / world.fx.at[d[1], "USD"])
    assert gain / value == pytest.approx(moved - 1.0, abs=1e-6)


@pytest.mark.parametrize("had, has, ratio", [(19, 20, 1.1), (10, 11, 1.1), (30, 45, 1.5), (7, 70, 10.0), (33, 11, 1.0 / 3.0)])
def test_a_split_is_no_order_also_after_the_diary_was_stored(world, had, has, ratio):
    """Free shares are small splits, and the bank pays the fraction of a share in cash."""
    d = world.calendar()[-4:]
    data = restated(world, US, ratio)
    share = float(data.markets[0].close.at[d[0], US] / data.fx.at[d[0], "USD"])
    diary = AccountDiary()
    diary.advance(world, FEES, file_of({US: had}, 50.0), d[0])
    diary = stored(diary)
    diary.advance(data, FEES, file_of({US: has}, 50.0 + (had * ratio - has) * share), d[1])
    day = diary.history[1]
    assert day["orders"] == 0 and abs(day["flow"]) < 0.1 and day["facts"]["account"]["costs"] == 0.0 and diary.book.shares == {US: float(has)}
    assert day["facts"]["account"]["before"] == pytest.approx(diary.history[0]["value"], abs=1e-4)


def test_a_file_read_before_a_split_counts_in_the_new_shares(world):
    """Read at 19:00 with the old number and an order of the day; before the next run the share is split five for one."""
    days = world.calendar()[-5:]
    diary = AccountDiary()
    diary.advance(seen(world, days[0]), FEES, file_of({US: 10}, 2_000.0), days[0])
    file = file_of({US: 14, "U0007": 6}, 1_000.0)
    diary.advance(seen(world, days[1], days[0]), FEES, file, days[1], (), days[1])
    assert len(diary.waiting) == 1
    diary = stored(diary)
    after = restated(restated(world, US, 5.0), "U0007", 2.0)
    diary.advance(seen(after, days[2], days[1]), FEES, file_of({US: 70, "U0007": 12}, 1_000.0), days[2], (), days[2])
    assert len(diary.history) == 2 and diary.history[1]["orders"] == 2 and diary.book.shares == {US: 70.0, "U0007": 12.0}
    diary.advance(seen(after, days[2]), FEES, file_of({US: 70, "U0007": 12}, 1_000.0), days[2], (), days[2])
    assert [h["orders"] for h in diary.history] == [0, 2, 0] and diary.waiting == []
