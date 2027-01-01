"""
What the real account has earned, from the holdings file of each run.

The holdings file says what the account holds today, not how it got there. :class:`AccountDiary` compares the file with the
one of the run before: a share that was not there has been bought, one that is gone has been sold. Between two runs it
moves the account forward day by day with the same class that carries the simulation and the paper account, so dividends,
taxes and the value of every evening are counted by the same rules. The reference is the same money in the core index
funds, in the mix of the account's settings, without the costs of buying them.

What the file cannot say is assumed, and the report says so:

* An order was filled at the close of the first trading day after the file before, with the fees of the price list. For
  somebody who runs the report every evening this is the day of the order. The limit price that was paid is not known.
* Money that the orders, dividends and taxes do not explain was paid in or out. It changes the size of the account and
  not its return: what was paid in is there before the first of the orders, what was taken out leaves after the last. A
  dividend that the bank credits weeks after the share fell by it is counted on the day of the fall.
* Holdings that never had a price in the researched markets and funds are left out, with the money that went into them. One
  whose price is missing today keeps the last one. It leaves the account when it leaves the file.

A file belongs to the last trading day that had begun when it was read. It counts once every market has closed on that day:
an order seen at seven in the evening in Rome would otherwise be booked at the close of the day before in New York.

After a share split the bank and the prices do not change on the same evening. A file read before the split was in the prices
is counted in the new shares, and one that still has the old number afterwards is passed over until it is corrected: it would
look like the sale of half the shares.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.portfolio.account.broker import BrokerFees
from factorlab.portfolio.account.daily import _last_closes, _new_days, _splits_since
from factorlab.portfolio.account.holdings import Holdings, shares_after_split
from factorlab.portfolio.account.inputs import AccountData
from factorlab.portfolio.account.simulation import ANN, AccountBook, AccountPrices, day_facts
from factorlab.portfolio.account.taxes import STAMP_DUTY

__all__ = ["AccountDiary"]

#: Days for which a file waits when a share that was traded has no closing price of that day yet.
_PATIENCE = 4


def _still(has: float, had: float, ratio: float) -> bool:
    """Whether ``has`` shares are rather the ``had`` of before, less or more an order, than what a split has made of them."""
    return has <= 0.0 or had <= 0.0 or abs(np.log(has / had)) <= abs(np.log(has / (had * ratio)))


def _value(book: AccountBook) -> float:
    return float(book.cash + sum(book.worth.values()))


def _settle(book: AccountBook, orders: Sequence[Mapping[str, Any]], prices: AccountPrices, day: pd.Timestamp) -> float:
    """
    Orders for which no closing price came, such as the end of a share that left the exchange: at the last price and without
    fees. Returns the tax on the gain.
    """
    book.pending = []
    last, tax = prices.px.loc[day], 0.0
    for o in orders:
        t, n = o["ticker"], max(float(o["shares"]), -book.shares.get(o["ticker"], 0.0))
        price = float(last[t]) if t in last.index and pd.notna(last[t]) else book.marks.get(t, (0.0, ""))[0]
        if n < 0.0:
            due = book.costs.sell(t, -n, -n * price, day.year, bool(prices.is_fund.get(t, False)))
            book.cash -= due
            tax += due
        else:
            book.costs.buy(t, n, n * price)
        book.cash -= n * price
        book.shares[t] = book.shares.get(t, 0.0) + n
        book.worth[t] = book.shares[t] * price
        if t not in book.marks:
            book.marks[t] = (price, day.strftime("%Y-%m-%d"))
        if book.shares[t] <= 1e-9:
            for table in (book.shares, book.worth, book.marks):
                table.pop(t, None)
    return tax


class AccountDiary:
    """
    The value and the gains of the real account on each trading day since the first run with a holdings file.

    ``history`` has one row per day: ``date``, ``value`` in the evening, ``flow`` (money paid in, negative when taken out; also
    shares that came or went without a price), ``orders`` found and ``facts``, what every holding of the account and of the
    reference gained. ``waiting`` holds the files read before their day was over. ``passed_over`` has the day of the last file
    and the ``shares`` for which it still showed the number from before a split; it is None once a later file could be used.
    """

    VERSION = 1

    def __init__(self) -> None:
        self.book: Optional[AccountBook] = None
        self.history: List[Dict[str, Any]] = []
        self.last: Optional[str] = None
        self.prices: Dict[str, float] = {}
        self.dates: Dict[str, str] = {}
        self.left_out: List[str] = []
        self.waiting: List[Dict[str, Any]] = []             # files read before every market had closed on their day
        self.passed_over: Optional[Dict[str, Any]] = None
        self.moved: Dict[str, List[float]] = {}             # splits counted for an earlier file: the number it had, and the ratio
        self.confirmed: Dict[str, Any] = {}                 # the shares that a run of ``day`` named as checked, and their number
        self._before: Optional[Dict[str, Any]] = None       # the diary before the last run, for a second run on one day

    @classmethod
    def load(cls, path: Union[str, Path]) -> "AccountDiary":
        """Read the diary at ``path``, or open a new one."""
        source = Path(path)
        if not source.exists():
            return cls()
        raw = json.loads(source.read_text(encoding="utf-8"))
        if raw.get("version") != cls.VERSION:
            raise ValueError(f"{source} was written by another version of the account diary.")
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AccountDiary":
        """The diary that :meth:`to_dict` has written."""
        out = cls()
        out._restore(raw)
        out.history, out.waiting = list(raw["history"]), list(raw["waiting"])
        out.passed_over, out.confirmed, out._before = raw["passed_over"], dict(raw["confirmed"]), raw["before"]
        return out

    def _state(self) -> Dict[str, Any]:
        return {
            "book": None if self.book is None else self.book.to_dict(), "last": self.last, "prices": dict(self.prices), "dates": dict(self.dates),
            "left_out": list(self.left_out), "moved": {t: list(v) for t, v in self.moved.items()}, "days": len(self.history),
        }

    def _restore(self, raw: Mapping[str, Any]) -> None:
        self.book = None if raw["book"] is None else AccountBook.from_dict(raw["book"])
        self.last, self.prices, self.dates = raw["last"], dict(raw["prices"]), dict(raw["dates"])
        self.left_out, self.moved = list(raw["left_out"]), {t: list(v) for t, v in raw["moved"].items()}
        self.history = self.history[: int(raw["days"])]

    def to_dict(self) -> Dict[str, Any]:
        """Plain data for a JSON file."""
        return {
            "version": self.VERSION, **self._state(), "history": self.history, "waiting": self.waiting, "passed_over": self.passed_over,
            "confirmed": self.confirmed, "before": self._before,
        }

    def paired_days(self) -> List[Dict[str, Any]]:
        """The gains of each day for :func:`~factorlab.portfolio.account.attribution.attribute_account`."""
        return [{"date": h["date"], **h["facts"]} for h in self.history if "facts" in h]

    def advance(
        self, data: AccountData, fees: BrokerFees, holdings: Holdings, day: Any, shares_checked: Sequence[str] = (), read_on: Any = None
    ) -> bool:
        """
        Move the account to the day of the holdings file and find out what was traded. Returns whether anything was written.

        ``day`` is the day of the newest prices and ``read_on`` the last day on which the file can hold an order
        (:func:`~factorlab.portfolio.account.sessions.last_started_session`; default: the newest day that every market has
        closed). A file read before New York has closed waits in the diary and counts at the next run. A later file of the same
        day replaces the earlier one, so a correction counts. A file that does not show a share split yet is passed over
        (``passed_over``); ``shares_checked`` names the shares whose number is right although their old prices have changed. That
        holds for the later files of the same day too, unless one of them has the number after the split.
        """
        newest = _new_days(data, day, None)
        if (holdings.empty and not holdings.cash) or not len(newest):
            return False
        end = pd.Timestamp(newest[-1])
        of = end if read_on is None else pd.Timestamp(read_on).normalize()
        if self.last is not None and of < pd.Timestamp(self.last):
            return False
        if self.last is not None and of == pd.Timestamp(self.last):
            if self._before is None:
                return False
            self._restore(self._before)
        file = self._file(data, holdings, of, day, shares_checked)
        self._confirm(data, file)
        self.waiting = [w for w in self.waiting if w["day"] < file["day"]] + [file]
        while self.waiting and pd.Timestamp(self.waiting[0]["day"]) <= end and self._take(data, fees, self.waiting[0], end):
            self.waiting.pop(0)
        return True

    @staticmethod
    def _file(data: AccountData, holdings: Holdings, of: pd.Timestamp, day: Any, shares_checked: Sequence[str]) -> Dict[str, Any]:
        """A holdings file as plain data, with the closes seen when it was read."""
        shares = {str(t): float(n) for t, n in holdings.shares.items() if float(n) > 0.0}
        prices, dates = _last_closes(data, sorted(shares), day)
        return {
            "day": of.strftime("%Y-%m-%d"), "shares": shares, "cash": {str(c).upper(): float(v) for c, v in holdings.cash.items()},
            "avg_cost": {str(t): float(v) for t, v in holdings.avg_cost.items() if np.isfinite(float(v))}, "prices": prices, "dates": dates,
            "checked": sorted({str(t).upper() for t in shares_checked}),
        }

    def _confirm(self, data: AccountData, file: Dict[str, Any]) -> None:
        """Take over what an earlier run of the same day has confirmed: its file is replaced by this one."""
        shares = file["shares"]
        if self.confirmed.get("day") == file["day"]:
            splits = {} if self.last is None else _splits_since(self.prices, self.dates, self.last, data)
            for t, n in self.confirmed["shares"].items():
                ratio = splits.get(t, self.moved[t][1] if t in self.moved else 1.0)
                if _still(float(shares.get(t, 0.0)), float(n), float(ratio)):
                    file["checked"] = sorted({*file["checked"], t})
        self.confirmed = {"day": file["day"], "shares": {t: float(shares.get(t, 0.0)) for t in file["checked"]}}

    def _take(self, data: AccountData, fees: BrokerFees, file: Mapping[str, Any], end: pd.Timestamp) -> bool:
        """Move the account to the day of ``file``. False when it has to wait for a price."""
        calendar = data.calendar()
        days = calendar[calendar <= pd.Timestamp(file["day"])]
        days = days[-1:] if self.last is None else days[days > pd.Timestamp(self.last)]
        if not len(days):
            return True
        before, last = self._state(), pd.Timestamp(days[-1])
        if (end - last).days < _PATIENCE and (self._price_is_missing(data, file, last) or self._split_is_ahead(data, file)):
            return False
        if self.book is None and _splits_since(file["prices"], file["dates"], file["day"], data):
            return True                                 # nothing says which number it has: the account starts with the next file
        file, moved = self._restated(data, file)
        if self.book is None:
            prices = AccountPrices(data, days)
            self.book = self._as_in(file, data, prices, last, None)
            self.history.append({"date": last.strftime("%Y-%m-%d"), "value": _value(self.book), "flow": 0.0, "orders": 0})
        else:
            old = self._split(data, file, moved)
            if old:
                self._restore(before)
                self.passed_over = {"day": file["day"], "shares": old}
                return True
            prices = AccountPrices(data, self.book.days_to_see(data, days).union([pd.Timestamp(self.last)]))
            orders = self._orders(data, file["shares"], prices, last)
            if (end - last).days < _PATIENCE and self._close_is_late(data, orders, prices, days):
                self._restore(before)
                return False
            self._walk(data, fees, file, prices, days, orders)
        self.left_out = sorted(set(file["shares"]) - set(self.book.shares))
        self._before, self.last, self.passed_over = before, last.strftime("%Y-%m-%d"), None
        self.moved.update(moved)
        closes, dates = _last_closes(data, sorted(self.book.shares), last)
        # a holding that is missing from today's download keeps the price it was last seen at
        self.prices = {**{t: p for t, p in self.prices.items() if t in self.book.shares}, **closes}
        self.dates = {**{t: d for t, d in self.dates.items() if t in self.book.shares}, **dates}
        return True

    def _restated(self, data: AccountData, file: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
        """
        The file in the shares of today: a split between the reading of the file and now is counted, unless the file had it
        already. Also returns the shares for which that was done, with the number in the file and the ratio. The fraction of a
        share is still there on that day; the next file does not have it any more.
        """
        shares, paid = dict(file["shares"]), dict(file["avg_cost"])
        moved: Dict[str, List[float]] = {}
        for t, ratio in _splits_since(file["prices"], file["dates"], file["day"], data).items():
            if t not in shares or t in file["checked"] or self._has_new_shares(data, file, t, ratio):
                continue
            n = shares[t]
            whole = shares_after_split(n, ratio)
            if whole == n and file["dates"][t] < file["day"]:       # the number says nothing, and the bank may have paid the fraction already
                continue
            shares[t], moved[t] = whole if abs(n * ratio - whole) < 0.02 else n * ratio, [n, ratio]
            if t in paid:
                paid[t] /= ratio
        return {**file, "shares": shares, "avg_cost": paid}, moved

    def _has_new_shares(self, data: AccountData, file: Mapping[str, Any], t: str, ratio: float) -> bool:
        """
        Whether a file read before the split was in the prices has the number after it: the bank has it from the morning on.

        The average cost says it best: it falls with the split, and a purchase moves it by a known amount. When it is missing, or is
        the one from before because only the number was corrected, the number decides, and that is wrong after a large sale on that day.
        """
        book, n, paid = self.book, float(file["shares"][t]), file["avg_cost"].get(t)
        held = t in book.shares
        since = _splits_since(self.prices, self.dates, self.last, data).get(t, 1.0) if held else 1.0
        should, cost = (book.shares[t] * since, float(book.costs.average_cost(t) or 0.0) / since) if held else (0.0, 0.0)       # in new shares
        price = self._price(data, t, file["day"])       # of one new share

        def off(shares: float, average: float) -> float:
            kept = min(shares, should)
            return abs(np.log(average * shares / (kept * cost + (shares - kept) * price)))

        if paid and price > 0.0 and (cost > 0.0 or not held) and not (held and abs(paid / (cost * ratio) - 1.0) < 0.005):
            return bool(off(n, paid) <= off(n * ratio, paid / ratio))
        return held and bool(abs(np.log(n / should)) <= abs(np.log(n * ratio / should)))

    @staticmethod
    def _price(data: AccountData, t: str, day: Any) -> float:
        """The last close of a share or fund up to ``day`` in the account's currency, by the data of today."""
        price = _last_closes(data, [t], day)[0].get(t, float("nan"))
        home = next((m.currency.upper() for m in data.markets if t in m.close.columns and t not in data.fund_close.columns), data.currency.upper())
        return price if home == data.currency.upper() else price / float(data.fx[home].loc[: pd.Timestamp(day)].dropna().iloc[-1])

    def _price_is_missing(self, data: AccountData, file: Mapping[str, Any], day: pd.Timestamp) -> bool:
        """Whether the file has a new share of the researched markets or a fund without any price: its download may have failed."""
        known = {*data.funds, *data.fund_close.columns, *(t for m in data.markets for t in (*m.expected, *m.close.columns))}
        new = [t for t in file["shares"] if t in known and t not in self.left_out and (self.book is None or t not in self.book.shares)]
        return len(_last_closes(data, new, day)[0]) < len(new)

    def _split_is_ahead(self, data: AccountData, file: Mapping[str, Any]) -> bool:
        """
        Whether a number has changed as in a split, at the same total cost, and the prices do not show one yet. On the morning of the
        split the bank is ahead of them; an order would have changed the total cost.
        """
        if self.book is None:
            return False
        shown = {*file["checked"], *self.moved, *_splits_since(self.prices, self.dates, self.last, data)}
        for t, had in self.book.shares.items():
            n, paid, cost = float(file["shares"].get(t, 0.0)), file["avg_cost"].get(t), float(self.book.costs.average_cost(t) or 0.0)
            if t in shown or not paid or n <= 0.0 or cost <= 0.0 or abs(n / had - 1.0) < 0.02:
                continue
            should, rounded = had * cost / paid, max(1e-3, 0.006 / paid)        # the bank shows the average cost in cents
            if abs(should / had - 1.0) > 0.02 and n <= should * (1.0 + rounded) and should < n + 1.0 + rounded * n:
                return True
        return False

    def _as_in(
        self, file: Mapping[str, Any], data: AccountData, prices: AccountPrices, day: pd.Timestamp, old: Optional[AccountBook]
    ) -> AccountBook:
        """
        The account as the file has it at the closes of ``day``. ``old`` is the account that was moved there: what it knows about
        purchase costs, earlier losses and the price of a holding that is missing from the data is kept.
        """
        book, last, date = AccountBook(0.0), prices.px.loc[day], day.strftime("%Y-%m-%d")
        seen = _last_closes(data, [t for t in file["shares"] if old is None or t not in old.marks], day)[1]
        for t, n in file["shares"].items():
            mark = old.marks.get(t) if old is not None else None
            price = float(last[t]) if t in last.index and pd.notna(last[t]) else (mark[0] if mark is not None else float("nan"))
            if not np.isfinite(price):
                continue
            paid = file["avg_cost"].get(t) or (old.costs.average_cost(t) if old is not None else 0.0) or price
            book.shares[t], book.worth[t] = float(n), float(n) * price
            book.costs.buy(t, float(n), float(n) * paid)
            book.marks[t] = (price, mark[1] if mark is not None else seen.get(t, date))
        for c, amount in file["cash"].items():
            if c == data.currency.upper():
                book.cash += float(amount)
            elif c in data.fx.columns:                  # in its own currency, so that a move of the exchange rate is a gain
                book.pockets[c] = float(amount)
                book.worth[f"cash:{c}"] = float(amount) / float(data.fx[c].loc[:day].dropna().iloc[-1])
        if old is not None:
            book.costs.losses = [list(x) for x in old.costs.losses]
        return book

    def _split(self, data: AccountData, file: Mapping[str, Any], moved: Mapping[str, Any]) -> List[str]:
        """
        Count the share splits since the last file, all but the ``moved`` ones for which this one was restated. Returns the
        shares whose number in it is still the old one.
        """
        book, now, checked, old = self.book, file["shares"], set(file["checked"]), []
        for t, (n, ratio) in [(t, v) for t, v in self.moved.items() if t not in moved]:
            has = float(now.get(t, 0.0))
            if t in checked and t in book.shares and _still(has, n, ratio):         # it was no split: take it back
                book.costs.split(t, n / book.shares[t])
                book.shares[t], book.worth[t] = n, n * book.marks[t][0]
            elif abs(has - n) < 1e-9 and shares_after_split(n, ratio) != n:
                old.append(t)
                continue
            elif t in book.shares:
                self._pay_fraction(t, n, ratio, has)
            self.moved.pop(t)
        for t, ratio in _splits_since(self.prices, self.dates, self.last, data).items():
            if t not in book.shares:
                continue
            had, has = book.shares[t], float(now.get(t, 0.0))
            if t in checked and _still(has, had, ratio):        # a spin-off: the old price was restated, the number of shares was not
                book.worth[t] = book.worth.get(t, 0.0) / ratio
                book.marks[t] = (book.marks[t][0] / ratio, book.marks[t][1])
                continue
            if t not in moved and abs(has - had) < 1e-9 and shares_after_split(had, ratio) != had:
                old.append(t)
                continue
            book.split(t, ratio)
            if t not in moved:
                self._pay_fraction(t, had, ratio, has)
        return sorted(old)

    def _pay_fraction(self, t: str, had: float, ratio: float, has: float) -> None:
        """After a split of ``had`` shares the bank pays the fraction of a share in cash. ``has`` is the number in the file."""
        book, exact, whole = self.book, self.book.shares[t], shares_after_split(had, ratio)
        if abs(exact - round(exact)) > 0.02 and abs(exact - has) < 1.0:
            whole = has                                 # some companies round up
        money = (exact - whole) * book.marks[t][0]
        book.cash += money
        book.worth[t] = book.worth.get(t, 0.0) - money
        book.costs.split(t, whole / exact)
        book.costs.cost[t] *= whole / exact
        book.shares[t] = whole
        if whole <= 0.0:
            for table in (book.shares, book.worth, book.marks):
                table.pop(t)

    def _orders(self, data: AccountData, now: Mapping[str, float], prices: AccountPrices, day: pd.Timestamp) -> List[Dict[str, Any]]:
        """The orders that lead from the shares of the last file to those of this one, for all that has a price."""
        home = {str(t): m for m in reversed(list(data.markets)) for t in m.close.columns}
        last = prices.px.loc[day]
        out = []
        for t in sorted({*now, *self.book.shares}):
            had, has = float(self.book.shares.get(t, 0.0)), float(now.get(t, 0.0))
            known = t in self.book.shares or (t in last.index and pd.notna(last[t]))
            if not known or abs(has - had) <= 1e-6 * max(1.0, has, had):
                continue
            m = None if t in data.fund_close.columns else home.get(t)
            spread = m.half_spread[t].dropna() if m is not None and m.half_spread is not None and t in m.half_spread.columns else []
            out.append(
                {
                    "ticker": t, "shares": has - had, "date": pd.Timestamp(self.last), "currency": (data.currency if m is None else m.currency).upper(),
                    "half_spread": float(data.fund_half_spread) if m is None else (float(spread.iloc[-1]) if len(spread) else 0.0005), "made": True,
                }
            )
        return out

    def _close_is_late(self, data: AccountData, orders: Sequence[Mapping[str, Any]], prices: AccountPrices, days: pd.DatetimeIndex) -> bool:
        """Whether a share that was traded has no close on any of ``days`` although it had one shortly before: it may still come."""
        last = pd.Timestamp(days[-1])
        for t in (o["ticker"] for o in orders):
            if t in prices.traded.columns and prices.traded[t].reindex(days).notna().any():
                continue
            seen = [_last_closes(data, [t], last)[1].get(t), self.book.marks[t][1] if t in self.book.marks else None]
            if any(x is not None and (last - pd.Timestamp(x)).days <= 5 for x in seen):
                return True
        return False

    def _walk(
        self, data: AccountData, fees: BrokerFees, file: Mapping[str, Any], prices: AccountPrices, days: pd.DatetimeIndex, orders: List[Dict[str, Any]]
    ) -> None:
        """
        From the last file to this one, with the orders that the two imply.

        A first walk shows how much money the orders and dividends do not explain. In the second it is there when it was
        needed: money paid in before the first order is filled, money taken out after the last one.
        """
        trial = copy.deepcopy(self.book)
        rows = self._steps(trial, data, fees, prices, days, orders)
        flow = _value(self._as_in(file, data, prices, days[-1], trial)) - float(rows[-1][0]["value"])
        filled = [d for d, (_, done) in zip(days, rows) if done]
        when = None if not filled else (filled[0] if flow > 0.0 else filled[-1])
        if when is None:
            self.book = trial
        else:
            rows = self._steps(self.book, data, fees, prices, days, orders, flow, when)
        reference = self._reference(data, prices)
        for d, (row, done) in zip(days, rows):
            self.history.append(
                {
                    "date": d.strftime("%Y-%m-%d"), "value": float(row["value"]), "flow": flow if d == when else 0.0, "orders": len(done),
                    "facts": {"account": day_facts(row), "reference": reference(d)},
                }
            )
        self.book = self._as_in(file, data, prices, days[-1], self.book)
        end = self.history[-1]
        end.update(value=_value(self.book), flow=float(end["flow"]) + _value(self.book) - float(end["value"]))

    @staticmethod
    def _steps(
        book: AccountBook, data: AccountData, fees: BrokerFees, prices: AccountPrices, days: pd.DatetimeIndex, orders: Sequence[Mapping[str, Any]],
        flow: float = 0.0, when: Optional[pd.Timestamp] = None,
    ) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
        """Every day of the walk, with ``flow`` paid in at the start of the day ``when`` or taken out at its end."""
        book.pending = [dict(o) for o in orders]
        rows = []
        for d in days:
            if d == when and flow > 0.0:
                book.cash += flow
            row, done = book.step(d, prices, data, fees, pay_out=False)
            if d == days[-1]:
                tax = _settle(book, [o for o in orders if o["ticker"] not in {x["ticker"] for _, trades in [*rows, (row, done)] for x in trades}], prices, d)
                row["gains_tax"] += tax
                row["value"] -= tax
            if d == when and flow <= 0.0:
                book.cash += flow
                row["value"] += flow
            rows.append((row, done))
        return rows

    @staticmethod
    def _reference(data: AccountData, prices: AccountPrices) -> Any:
        """The facts of each day of one euro in the core funds of the markets, in the mix of the settings."""
        total = float(sum(float(data.mix.get(m.key, 0.0)) for m in data.markets))
        part = {str(data.core[m.key]): float(data.mix.get(m.key, 0.0)) / total for m in data.markets}

        def facts(day: pd.Timestamp) -> Dict[str, Any]:
            at = int(prices.px.index.get_loc(day))
            held, tax = {}, float(STAMP_DUTY) / ANN
            for t, w in part.items():
                old, new = float(prices.px[t].iloc[at - 1]), float(prices.px[t].iloc[at])
                paid = float(prices.dividends[t].iloc[at])
                known = np.isfinite(old) and np.isfinite(new) and old > 0.0
                held[t] = [w, w * ((new + paid) / old - 1.0) if known else 0.0]
                tax += w * paid / old * (1.0 - prices.kept[t]) if known else 0.0
            return {"before": 1.0, "held": held, "costs": 0.0, "taxes": tax}

        return facts
