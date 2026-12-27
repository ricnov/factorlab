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
    return AccountDiary.from_dict(json.loads(to_json(diary.to_dict())))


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


# -- splits and the hour of the run
def follow(world, days, file, hours=(23,), split=None, checked=lambda k, turn: (), out=(), without=lambda k: ()):
    """
    The diary after runs on each of ``days``. ``file(k, turn)`` is the holdings file of a run and ``split`` (ticker, ratio, k):
    until its exchange has closed on day k the data have the old prices. New York's prices stand still on the days ``out``.
    """
    diary, us_seen = AccountDiary(), None
    for k in range(1, len(days)):
        for turn, hour in enumerate(hours):
            day, us_day = days[k], days[k] if hour == 23 else days[k - 1]
            us_seen = us_seen if k in out else us_day
            data = seen(world, day, us_seen, without(k))
            if split is not None and (us_seen if "." not in split[0] else day) < days[split[2]]:
                data = restated(data, split[0], 1.0 / split[1])
            diary.advance(data, FEES, file(k, turn), day, checked(k, turn), days[k])
            diary = stored(diary)
    return diary


def assert_same(diary, right, flow=0.3):
    """The same orders and returns on every day that both have, up to what the stamp duty makes."""
    got, want = returns_of(diary), returns_of(right)
    assert len(diary.history) >= len(right.history) - 1 and diary.passed_over is None
    for h, r in zip(diary.history, right.history):
        assert (h["date"], h["orders"]) == (r["date"], r["orders"]) and abs(h["flow"] - r["flow"]) < flow, (h["date"], h["flow"], r["flow"])
    for d in got:
        assert got[d] == pytest.approx(want[d], abs=1e-5), d


def holding(world, days, t, n, cost=0.5, cash=3_000.0):
    """Holdings files with ``n`` of a share, bought for ``cost`` times its last price (of a new share), and 15 of a fund."""
    price = Bank(world, 0.0).price(t, days[0])
    return lambda number, paid=1.0, money=0.0: file_of(
        {t: number, "VUAA.MI": 15} if number else {"VUAA.MI": 15}, cash + money, {t: paid * cost * price, "VUAA.MI": 90.0}
    )


@pytest.mark.parametrize("ticker, hours, late", [(EU, (19,), 1), (EU, (23,), 2), (EU, (19, 23), 1), (US, (19,), 2), (US, (19,), 3), (US, (23,), 1)])
def test_a_file_corrected_days_after_a_split_is_no_sale_at_any_hour(world, ticker, hours, late):
    """20 shares, split two for one on day 5; the file has 20 for ``late`` more days. The page says so until it is corrected."""
    days, split = world.calendar()[-12:], (ticker, 2.0, 5)
    file = holding(world, days, ticker, 40)
    right = follow(world, days, lambda k, turn: file(20, 2.0) if k < 5 else file(40), split=split)
    wrong = lambda k, turn: file(20, 2.0) if k < 5 + late else file(40)
    assert_same(follow(world, days, wrong, hours, split), right)
    held_up = follow(world, days, lambda k, turn: file(20, 2.0), hours, split)
    assert held_up.passed_over == {"day": days[-1 if 23 in hours else -2].strftime("%Y-%m-%d"), "shares": [ticker]} and len(held_up.history) <= 5
    assert sum(h["orders"] for h in held_up.history) == 0


@pytest.mark.parametrize("ticker, hours, named", [
    (EU, (19,), {(5, 0)}), (EU, (19, 19), {(5, 1)}), (US, (19, 19), {(6, 1)}), (US, (19,), {(8, 0)}),       # before New York has closed
    (US, (23, 23), {(5, 0)}), (EU, (19, 23), {(5, 0)}),                                                     # a second run without the option
])
def test_a_spin_off_that_was_confirmed_once_is_no_order(world, ticker, hours, named):
    """The old prices fall by a fifth on day 5, the 20 shares stay. ``named``: the runs with ``shares_checked``."""
    days, split = world.calendar()[-12:], (ticker, 1.25, 5)
    file = holding(world, days, ticker, 20)
    diary = follow(world, days, lambda k, turn: file(20), hours, split, lambda k, turn: (ticker.lower(),) if (k, turn) in named else ())
    right = follow(world, days, lambda k, turn: file(20))                                                   # as if nothing had been split off
    assert sum(h["orders"] for h in diary.history) == 0 and len(diary.history) >= len(right.history) - 1 and diary.book.shares[ticker] == 20.0
    assert max(abs(h["flow"]) for h in diary.history) < 0.3 and diary.passed_over is None and diary.moved == {}
    got, want = returns_of(diary), returns_of(right)
    for d in (x for x in got if x > days[8]):                                                               # before, the share was worth more
        assert got[d] == pytest.approx(want[d], abs=1e-5), d


def test_a_split_confirmed_by_mistake_and_corrected_the_same_evening_counts(world):
    days, split = world.calendar()[-10:], (EU, 2.0, 5)
    file = holding(world, days, EU, 40)
    right = follow(world, days, lambda k, turn: file(20, 2.0) if k < 5 else file(40), split=split)
    files = lambda k, turn: file(20, 2.0) if (k, turn) < (5, 1) else file(40)
    assert_same(follow(world, days, files, (23, 23), split, lambda k, turn: (EU,) if (k, turn) == (5, 0) else ()), right)
    # the option for a file that is right already changes nothing
    assert_same(follow(world, days, lambda k, turn: file(20, 2.0) if k < 5 else file(40), (19,), split, lambda k, turn: (EU,) if k == 5 else ()), right)


@pytest.mark.parametrize("hours", [(23,), (19,)])
def test_files_that_waited_over_a_split_count_once(world, hours):
    """New York's prices stand still from day 4 to 6, a share is split on day 5 and the file is right all the time."""
    days, split = world.calendar()[-12:], (US, 2.0, 5)
    file = holding(world, days, US, 40)
    right = follow(world, days, lambda k, turn: file(20, 2.0) if k < 5 else file(40), split=split)
    assert_same(follow(world, days, lambda k, turn: file(20, 2.0) if k < 5 else file(40), hours, split, out=(4, 5, 6)), right)


@pytest.mark.parametrize("ticker, had, ratio, has", [(EU, 8, 1.1, 8), (US, 19, 1.05, 19), (EU, 7, 0.1, 0), (US, 33, 0.1, 3)])
@pytest.mark.parametrize("hours", [(23,), (19,)])
def test_the_fraction_of_a_share_after_a_split_is_paid_in_cash(world, ticker, had, ratio, has, hours):
    """Eight shares and one free for ten: the number stays, and the file is right. A reverse split can take the last share."""
    days, split = world.calendar()[-10:], (ticker, ratio, 5)
    file, bank = holding(world, days, ticker, 0), Bank(world, 0.0)
    money = (had * ratio - has) * bank.price(ticker, days[4])
    diary = follow(world, days, lambda k, turn: file(had, ratio) if k < 5 else file(has, 1.0, money), hours, split)
    assert len(diary.history) >= len(days) - 2 and sum(h["orders"] for h in diary.history) == 0 and diary.passed_over is None
    assert sum(x["account"]["costs"] for x in diary.paired_days()) == 0.0 and max(abs(h["flow"]) for h in diary.history) < 0.1
    assert diary.book.shares.get(ticker, 0.0) == has


@pytest.mark.parametrize("order", [10, -14, -26, -40, 5])
def test_an_order_on_the_day_of_a_split_read_before_the_close(world, order):
    """The bank has the new number from the morning on, the prices only in the evening."""
    days, split = world.calendar()[-10:], (US, 2.0, 5)
    held = 0 if order == 10 else 40
    file, value = holding(world, days, US, 40, 1.0), Bank(world, 0.0).price(US, days[5])
    files = lambda k, turn: file(held / 2, 2.0) if k < 5 else file(held + order, 1.0, -order * value)
    right = follow(world, days, files, split=split)
    assert [h["orders"] for h in right.history] == [0, 0, 0, 0, 1, 0, 0, 0, 0]
    assert_same(follow(world, days, files, (19,), split), right, flow=1.0)


@pytest.mark.parametrize("ticker, ratio, held, order", [
    (US, 2.0, 40, -20), (US, 2.0, 40, 20), (US, 2.0, 40, 60), (US, 3.0, 60, -40), (US, 1.5, 30, 15), (US, 1.1, 110, 22), (US, 2.0, 0, 20), (EU, 2.0, 40, -20), (EU, 1.1, 110, 22),
])
def test_an_order_on_the_day_before_a_split_read_before_the_close(world, ticker, ratio, held, order):
    """``held`` and ``order`` in new shares. The file of that day waits and is read after the split: half sold looks like nothing, a purchase like a sale."""
    days, split, price = world.calendar()[-10:], (ticker, ratio, 5), Bank(world, 0.0).price(ticker, world.calendar()[-6])
    file, now = holding(world, days, ticker, held, 1.0), Bank(world, 0.0).price(ticker, days[0])
    after = held + order
    paid = 1.0 if order < 0 else (held * now + order * price) / after / now                 # the average cost of a new share after the order
    files = lambda k, turn: file(held / ratio, ratio) if k < 4 else file(after / (ratio if k == 4 else 1.0), paid * (ratio if k == 4 else 1.0), -order * price)
    right = follow(world, days, files, split=split)
    assert [h["orders"] for h in right.history] == [0, 0, 0, 1, 0, 0, 0, 0, 0]
    # the run of day 4 is too early for one market, the next one is late in the evening of the split day
    diary = AccountDiary()
    for k in range(1, 10):
        early = k == 4
        day, us_day = (days[k - 1] if early and ticker == EU else days[k]), days[k - 1] if early else days[k]
        data = seen(world, day, us_day)
        diary.advance(restated(data, ticker, 1.0 / ratio) if k < 5 else data, FEES, files(k, 0), day, (), days[k])
        diary = stored(diary)
    assert_same(diary, right, flow=1.0)


@pytest.mark.parametrize("ratio, held, order", [(1.1, 110, -20), (1.05, 105, -60), (1.1, 0, 50), (2.0, 40, 1), (2.0, 40, -1), (1.1, 11, 1)])
def test_an_order_on_the_day_of_free_shares_and_an_order_for_one_share(world, ratio, held, order):
    days, split = world.calendar()[-10:], (US, ratio, 5)
    file, value, now = holding(world, days, US, held, 1.0), Bank(world, 0.0).price(US, days[5]), Bank(world, 0.0).price(US, days[0])
    paid = 1.0 if order < 0 else (held * now + order * value) / (held + order) / now
    files = lambda k, turn: file(held / ratio, ratio) if k < 5 else file(held + order, paid, -order * value)
    right = follow(world, days, files, split=split)
    assert [h["orders"] for h in right.history] == [0, 0, 0, 0, 1, 0, 0, 0, 0]
    assert_same(follow(world, days, files, (19,), split), right, flow=1.0)


@pytest.mark.parametrize("ticker, ratio, had, has", [(US, 2.0, 20, 40), (EU, 1.1, 40, 44), (EU, 0.1, 40, 4)])
def test_the_number_after_a_split_can_be_in_the_file_before_the_prices_show_it(world, ticker, ratio, had, has):
    """Runs at 23:00, and one at 8:00 on the morning of the split with the new number: it belongs to the day before."""
    days, split = world.calendar()[-10:], (ticker, ratio, 5)
    file = holding(world, days, ticker, has)
    files = lambda k: file(had, ratio) if k < 5 else file(has)
    right, diary = follow(world, days, lambda k, turn: files(k), split=split), AccountDiary()
    for k in range(1, 10):
        data = seen(world, days[k])
        diary.advance(restated(data, ticker, 1.0 / ratio) if k < 5 else data, FEES, files(k), days[k], (), days[k])
        diary = stored(diary)
        if k == 4:
            diary.advance(restated(data, ticker, 1.0 / ratio), FEES, files(5), days[k], (), days[k])
            diary = stored(diary)
            assert len(diary.waiting) == 1 and len(diary.history) == 3
    assert_same(diary, right)


@pytest.mark.parametrize("order", [-1, 1, -10, 10])
def test_an_order_is_not_taken_for_a_split_that_the_prices_do_not_show_yet(world, order):
    days, price = world.calendar()[-6:], Bank(world, 0.0).price
    was, now = price(US, days[0]), price(US, days[3])
    paid = was if order < 0 else (20 * was + order * now) / (20 + order)
    diary = AccountDiary()
    for k in range(1, 6):
        file = file_of({US: 20 if k < 4 else 20 + order}, 3_000.0 - (order * now if k > 3 else 0.0), {US: was if k < 4 else paid})
        diary.advance(seen(world, days[k]), FEES, file, days[k], (), days[k])
        diary = stored(diary)
        assert not diary.waiting and diary.last == f"{days[k]:%Y-%m-%d}"
    assert sum(h["orders"] for h in diary.history) == 1


def test_the_first_run_can_be_on_the_day_of_a_split(world):
    days = world.calendar()[-8:]
    file = holding(world, days, US, 40)(40)
    right, diary = AccountDiary(), AccountDiary()
    for k in range(1, 8):
        before = seen(world, days[k], days[k - 1])
        diary.advance(restated(before, US, 0.5) if k == 1 else before, FEES, file, days[k], (), days[k])
        diary = stored(diary)
        right.advance(seen(world, days[k]), FEES, file, days[k], (), days[k])
    assert [h["date"] for h in diary.history] == [h["date"] for h in right.history[1:-1]] and diary.passed_over is None
    np.testing.assert_allclose([h["value"] for h in diary.history], [h["value"] for h in right.history[1:-1]], atol=0.2)


def test_the_cost_of_a_fraction_leaves_with_it(world):
    """29 shares, one new for ten old: two are left and are sold later, by a file without an average cost."""
    days, split, bank = world.calendar()[-10:], (US, 0.1, 5), Bank(world, 0.0)
    first, last = bank.price(US, days[4]), bank.price(US, days[8])
    cost = 0.5 * first
    files = lambda k, turn: file_of({US: 29} if k < 5 else ({US: 2} if k < 8 else {}), 3_000.0, {US: 0.1 * cost} if k == 1 else {})
    diary = follow(world, days, files, split=split)
    sale = max((x["account"] for x in diary.paired_days()), key=lambda x: x["taxes"])
    assert sale["costs"] > 3.0 and sale["taxes"] == pytest.approx(0.26 * (2 * (last - cost) - sale["costs"]), abs=0.05)


# -- closes that come late
@pytest.mark.parametrize("bought", [OTHER, "U0007", "SECT.MI"])
@pytest.mark.parametrize("since", [4, 1])
def test_a_new_share_whose_download_failed_is_waited_for(world, bought, since):
    """Bought on day ``since``, or held at the first run, and without a column on that evening and the next."""
    days = world.calendar()[-10:]
    listed = replace(world, markets=[replace(m, expected=tuple(m.close.columns)) for m in world.markets])
    file = lambda k, turn: file_of({"VUAA.MI": 15, **({bought: 30} if k >= since else {})}, 9_000.0 - (30 * Bank(world, 0.0).price(bought, days[since]) if k >= since else 0.0))
    gap = follow(listed, days, file, without=lambda k: (bought,) if k in (since, since + 1) else ())
    assert_same(gap, follow(listed, days, file), flow=1.0)
    assert gap.left_out == [] and gap.waiting == [] and len(gap.history) == 9
    never = follow(listed, days, file, without=lambda k: (bought,))
    assert never.left_out == [bought] and never.waiting == [] and len(never.history) == 9


@pytest.mark.parametrize("k_late", [1, 4])
def test_the_dividend_of_a_day_whose_close_came_late_is_counted(world, k_late):
    """The share falls by a dividend of 5% on a day whose close is only there on the next evening."""
    days, m = world.calendar()[-8:], world.markets[1]
    ex = days[k_late]
    ret = m.ret.assign(**{EU: m.ret[EU] + 0.05 * (m.ret.index == ex)})
    paying = replace(world, markets=[world.markets[0], replace(m, ret=ret)])
    late = replace(world, markets=[world.markets[0], replace(m, ret=ret, close=m.close.assign(**{EU: m.close[EU].where(m.close.index != ex)}))])
    dividend = float(paying.markets[1].dividends.at[ex, EU])
    assert dividend == pytest.approx(0.05 * float(m.close.at[days[k_late - 1], EU]), rel=0.2)
    whole, gap = AccountDiary(), AccountDiary()
    for k, d in enumerate(days):
        if k >= min(1, k_late - 1):
            file = file_of({EU: 80, "VUAA.MI": 15}, 500.0)
            whole.advance(seen(paying, d), FEES, file, d)
            gap.advance(seen(late if k == k_late else paying, d), FEES, file, d)
            gap = stored(gap)
    end = [np.prod([1.0 + r for r in returns_of(x).values()]) for x in (gap, whole)]
    assert end[0] == pytest.approx(end[1], abs=2e-4) and len(gap.history) == len(whole.history)
