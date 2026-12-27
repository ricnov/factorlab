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
from factorlab.portfolio.account.holdings import Holdings
from factorlab.portfolio.account.inputs import AccountData
from factorlab.portfolio.account.simulation import ANN, AccountBook, AccountPrices, day_facts
from factorlab.portfolio.account.taxes import STAMP_DUTY

__all__ = ["AccountDiary"]

#: Days for which a file waits when a share that was traded has no closing price of that day yet.
_PATIENCE = 4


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
    reference gained. ``waiting`` holds the files read before their day was over.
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
        self._before: Optional[Dict[str, Any]] = None       # the diary before the last run, for a second run on one day

    @classmethod
    def load(cls, path: Union[str, Path]) -> "AccountDiary":
        """Read the diary at ``path``, or open a new one."""
        source = Path(path)
        out = cls()
        if source.exists():
            raw = json.loads(source.read_text(encoding="utf-8"))
            if raw.get("version") != cls.VERSION:
                raise ValueError(f"{source} was written by another version of the account diary.")
            out._restore(raw)
            out.history, out._before, out.waiting = list(raw["history"]), raw.get("before"), list(raw["waiting"])
        return out

    def _state(self) -> Dict[str, Any]:
        return {
            "book": None if self.book is None else self.book.to_dict(), "last": self.last, "prices": dict(self.prices), "dates": dict(self.dates),
            "left_out": list(self.left_out), "days": len(self.history),
        }

    def _restore(self, raw: Mapping[str, Any]) -> None:
        self.book = None if raw["book"] is None else AccountBook.from_dict(raw["book"])
        self.last, self.prices, self.dates = raw["last"], dict(raw["prices"]), dict(raw["dates"])
        self.left_out = list(raw["left_out"])
        self.history = self.history[: int(raw["days"])]

    def to_dict(self) -> Dict[str, Any]:
        """Plain data for a JSON file."""
        return {"version": self.VERSION, **self._state(), "history": self.history, "waiting": self.waiting, "before": self._before}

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
        day replaces the earlier one, so a correction counts. A file that does not show a share split yet is passed over;
        ``shares_checked`` names the shares whose number is right although their old prices have changed.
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

    def _take(self, data: AccountData, fees: BrokerFees, file: Mapping[str, Any], end: pd.Timestamp) -> bool:
        """Move the account to the day of ``file``. False when it has to wait for a price."""
        calendar = data.calendar()
        days = calendar[calendar <= pd.Timestamp(file["day"])]
        days = days[-1:] if self.last is None else days[days > pd.Timestamp(self.last)]
        if not len(days):
            return True
        before, last = self._state(), pd.Timestamp(days[-1])
        file = self._restated(data, file)
        prices = AccountPrices(data, days if self.last is None else days.union([pd.Timestamp(self.last)]))
        if self.book is None:
            self.book = self._as_in(file, data, prices, last, None)
            self.history.append({"date": last.strftime("%Y-%m-%d"), "value": _value(self.book), "flow": 0.0, "orders": 0})
        else:
            if not self._split(data, file["shares"], set(file["checked"])):
                self._restore(before)
                return True
            orders = self._orders(data, file["shares"], prices, last)
            if (end - last).days < _PATIENCE and self._close_is_late(data, orders, prices, days):
                self._restore(before)
                return False
            self._walk(data, fees, file, prices, days, orders)
        self.left_out = sorted(set(file["shares"]) - set(self.book.shares))
        self._before, self.last = before, last.strftime("%Y-%m-%d")
        closes, dates = _last_closes(data, sorted(self.book.shares), last)
        # a holding that is missing from today's download keeps the price it was last seen at
        self.prices = {**{t: p for t, p in self.prices.items() if t in self.book.shares}, **closes}
        self.dates = {**{t: d for t, d in self.dates.items() if t in self.book.shares}, **dates}
        return True

    def _restated(self, data: AccountData, file: Mapping[str, Any]) -> Dict[str, Any]:
        """The file in the shares of today: a split between the reading of the file and now is counted, unless the file had it already."""
        shares, paid = dict(file["shares"]), dict(file["avg_cost"])
        since = _splits_since(self.prices, self.dates, self.last, data)
        for t, ratio in _splits_since(file["prices"], file["dates"], file["day"], data).items():
            if t in file["checked"] or t not in shares:
                continue
            n = shares[t]
            if self.book is not None and t in self.book.shares:
                should = self.book.shares[t] * since.get(t, ratio)
                if abs(np.log(n / should)) <= abs(np.log(n * ratio / should)):
                    continue
            shares[t] = float(np.floor(n * ratio + 1e-6)) if n == np.floor(n) else n * ratio
            if t in paid:
                paid[t] = paid[t] / ratio
        return {**file, "shares": shares, "avg_cost": paid}

    def _as_in(
        self, file: Mapping[str, Any], data: AccountData, prices: AccountPrices, day: pd.Timestamp, old: Optional[AccountBook]
    ) -> AccountBook:
        """
        The account as the file has it at the closes of ``day``. ``old`` is the account that was moved there: what it knows about
        purchase costs, earlier losses and the price of a holding that is missing from the data is kept.
        """
        book, last, date = AccountBook(0.0), prices.px.loc[day], day.strftime("%Y-%m-%d")
        for t, n in file["shares"].items():
            mark = old.marks.get(t) if old is not None else None
            price = float(last[t]) if t in last.index and pd.notna(last[t]) else (mark[0] if mark is not None else float("nan"))
            if not np.isfinite(price):
                continue
            paid = file["avg_cost"].get(t) or (old.costs.average_cost(t) if old is not None else 0.0) or price
            book.shares[t], book.worth[t] = float(n), float(n) * price
            book.costs.buy(t, float(n), float(n) * paid)
            book.marks[t] = (price, mark[1] if mark is not None else date)
        for c, amount in file["cash"].items():
            if c == data.currency.upper():
                book.cash += float(amount)
            elif c in data.fx.columns:                  # in its own currency, so that a move of the exchange rate is a gain
                book.pockets[c] = float(amount)
                book.worth[f"cash:{c}"] = float(amount) / float(data.fx[c].loc[:day].dropna().iloc[-1])
        if old is not None:
            book.costs.losses = [list(x) for x in old.costs.losses]
        return book

    def _split(self, data: AccountData, now: Mapping[str, float], checked: set) -> bool:
        """Count the share splits since the last file. False when this one still has the old number of a split share."""
        for t, ratio in _splits_since(self.prices, self.dates, self.last, data).items():
            if t not in self.book.shares:
                continue
            if t in checked:                            # a spin-off: the old price was restated, the number of shares was not
                self.book.worth[t] = self.book.worth.get(t, 0.0) / ratio
                self.book.marks[t] = (self.book.marks[t][0] / ratio, self.book.marks[t][1])
                continue
            count = float(now.get(t, 0.0))
            if abs(count - self.book.shares[t]) < 1e-9:
                return False
            self.book.split(t, ratio)
            part = self.book.shares[t] - count
            if count > 0.0 and abs(part) < 1.0:         # the bank pays the fraction of a share in cash
                money = part * self.book.marks[t][0]
                self.book.cash += money
                self.book.worth[t] = self.book.worth.get(t, 0.0) - money
                self.book.costs.split(t, count / self.book.shares[t])
                self.book.shares[t] = count
        return True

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
