"""
What the real account has earned, from the holdings file of each run.

The holdings file says what the account holds today, not how it got there. :class:`AccountDiary` compares the file with the
one of the run before: a share that was not there has been bought, one that is gone has been sold. Between two runs it
moves the account forward day by day with the same class that carries the simulation and the paper account, so dividends,
taxes and the value of every evening are counted by the same rules. The reference is the same money in the core index
funds, in the mix of the account's settings, without the costs of buying them.

What the file cannot say is assumed, and the report says so:

* An order was filled at the close of the first trading day after the run before, with the fees of the price list. For
  somebody who runs the report every evening this is the day of the order. The limit price that was paid is not known.
* Money that the orders, dividends and taxes do not explain was paid in or out. It changes the size of the account and
  not its return. A dividend that the bank credits weeks after the share fell by it is counted on the day of the fall.
* Holdings without a price in the researched markets and funds are left out, with the money that went into them.
"""
from __future__ import annotations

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


class AccountDiary:
    """
    The value and the gains of the real account on each trading day since the first run with a holdings file.

    ``history`` has one row per day: ``date``, ``value``, ``flow`` (money paid in, negative when taken out; also shares
    that came or went without a price), ``orders`` found and ``facts``, what every holding of the account and of the
    reference gained.
    """

    VERSION = 1

    def __init__(self) -> None:
        self.book: Optional[AccountBook] = None
        self.history: List[Dict[str, Any]] = []
        self.last: Optional[str] = None
        self.prices: Dict[str, float] = {}
        self.dates: Dict[str, str] = {}
        self.left_out: List[str] = []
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
            out.history, out._before = list(raw["history"]), raw.get("before")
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
        return {"version": self.VERSION, **self._state(), "history": self.history, "before": self._before}

    def paired_days(self) -> List[Dict[str, Any]]:
        """The gains of each day for :func:`~factorlab.portfolio.account.attribution.attribute_account`."""
        return [{"date": h["date"], **h["facts"]} for h in self.history if "facts" in h]

    def advance(self, data: AccountData, fees: BrokerFees, holdings: Holdings, day: Any, shares_checked: Sequence[str] = ()) -> bool:
        """
        Move the account to ``day`` and find out what was traded since the run before. Returns whether anything was written.

        A second run on the same day replaces the first, so a holdings file corrected in the evening counts. Nothing
        happens for an earlier day, for an empty file, and while the file does not show a share split yet;
        ``shares_checked`` names the shares whose number is right although their old prices have changed.
        """
        if holdings.empty and not holdings.cash:
            return False
        newest = _new_days(data, day, None)
        if self.last is not None and self._before is not None and len(newest) and newest[-1] == pd.Timestamp(self.last):
            self._restore(self._before)
        days = _new_days(data, day, self.last)
        if not len(days):
            return False
        before = self._state()
        prices = AccountPrices(data, days if self.last is None else days.union([pd.Timestamp(self.last)]))
        now, cash, pockets = self._read(holdings, data, fees, prices, days[-1])
        if self.book is None:
            self._open(data, holdings, now, cash, pockets, prices, days[-1])
            self.history.append({"date": days[-1].strftime("%Y-%m-%d"), "value": self._value(), "flow": 0.0, "orders": 0})
        else:
            if not self._split(data, now, {str(t).upper() for t in shares_checked}):
                self._restore(before)
                return False
            self._walk(data, fees, holdings, now, cash, pockets, prices, days)
        self._before = before
        self.last = pd.Timestamp(days[-1]).strftime("%Y-%m-%d")
        self.prices, self.dates = _last_closes(data, sorted(now), days[-1])
        return True

    def _read(
        self, holdings: Holdings, data: AccountData, fees: BrokerFees, prices: AccountPrices, day: pd.Timestamp
    ) -> Tuple[Dict[str, float], float, Dict[str, float]]:
        """Shares with a price, money in the account's currency and foreign money of the holdings file."""
        last = prices.px.loc[day]
        now = {str(t): float(n) for t, n in holdings.shares.items() if float(n) > 0.0 and t in last.index and pd.notna(last[t])}
        self.left_out = sorted(str(t) for t, n in holdings.shares.items() if float(n) > 0.0 and str(t) not in now)
        cash, pockets = 0.0, {}
        for currency, amount in holdings.cash.items():
            c = str(currency).upper()
            if c == data.currency.upper():
                cash += float(amount)
            elif c in data.fx.columns:
                if fees.multicurrency:
                    pockets[c] = pockets.get(c, 0.0) + float(amount)
                else:
                    cash += float(amount) / float(data.fx[c].loc[:day].dropna().iloc[-1])
        return now, cash, pockets

    def _open(
        self, data: AccountData, holdings: Holdings, now: Mapping[str, float], cash: float, pockets: Mapping[str, float],
        prices: AccountPrices, day: pd.Timestamp,
    ) -> None:
        """The book as the file has it at the closes of ``day``; what is known about old losses is kept."""
        old = self.book
        book = AccountBook(cash)
        last = prices.px.loc[day]
        for t, n in now.items():
            paid = float(holdings.avg_cost.get(t, np.nan)) if len(holdings.avg_cost) else np.nan
            if not np.isfinite(paid):
                paid = (old.costs.average_cost(t) if old is not None else 0.0) or float(last[t])
            book.shares[t] = float(n)
            book.costs.buy(t, float(n), float(n) * paid)
            seen = old.marks.get(t) if old is not None else None
            book.marks[t] = (float(last[t]), seen[1] if seen is not None else day.strftime("%Y-%m-%d"))
            book.worth[t] = float(n) * float(last[t])
        book.pockets = dict(pockets)
        book.worth.update({f"cash:{c}": amount / float(data.fx[c].loc[:day].dropna().iloc[-1]) for c, amount in pockets.items()})
        if old is not None:
            book.costs.losses = [list(x) for x in old.costs.losses]
        self.book = book

    def _value(self) -> float:
        return float(self.book.cash + sum(self.book.worth.values()))

    def _split(self, data: AccountData, now: Mapping[str, float], checked: set) -> bool:
        """Count the share splits since the last run. False when the file still has the old number of a split share."""
        for t, ratio in _splits_since(self.prices, self.dates, self.last, data).items():
            if t not in self.book.shares:
                continue
            if t in checked:                            # a spin-off: the old price was restated, the number of shares was not
                self.book.worth[t] = self.book.worth[t] / ratio
                self.book.marks[t] = (self.book.marks[t][0] / ratio, self.book.marks[t][1])
            elif abs(now.get(t, 0.0) - self.book.shares[t]) < 1e-9:
                return False
            else:
                self.book.split(t, ratio)
        return True

    def _walk(
        self, data: AccountData, fees: BrokerFees, holdings: Holdings, now: Mapping[str, float], cash: float, pockets: Mapping[str, float],
        prices: AccountPrices, days: pd.DatetimeIndex,
    ) -> None:
        """From the last run to this one: the orders that the two files imply, then the file as it is."""
        self.book.pending = self._orders(data, now)
        reference = self._reference(data, prices)
        for d in days:
            row, done = self.book.step(d, prices, data, fees)
            self.history.append(
                {
                    "date": d.strftime("%Y-%m-%d"), "value": float(row["value"]), "flow": 0.0, "orders": len(done),
                    "facts": {"account": day_facts(row), "reference": reference(d)},
                }
            )
        self._open(data, holdings, now, cash, pockets, prices, days[-1])
        self.history[-1].update(value=self._value(), flow=self._value() - float(self.history[-1]["value"]))

    def _orders(self, data: AccountData, now: Mapping[str, float]) -> List[Dict[str, Any]]:
        """The orders that lead from the shares of the last run to those of the file."""
        home = {str(t): m for m in reversed(list(data.markets)) for t in m.close.columns}
        out = []
        for t in sorted({*now, *self.book.shares}):
            n = float(now.get(t, 0.0)) - float(self.book.shares.get(t, 0.0))
            if abs(n) < 1e-9:
                continue
            m = None if t in data.fund_close.columns else home.get(t)
            spread = m.half_spread[t].dropna() if m is not None and m.half_spread is not None and t in m.half_spread.columns else []
            out.append(
                {
                    "ticker": t, "shares": n, "date": pd.Timestamp(self.last), "currency": (data.currency if m is None else m.currency).upper(),
                    "half_spread": float(data.fund_half_spread) if m is None else (float(spread.iloc[-1]) if len(spread) else 0.0005), "made": True,
                }
            )
        return out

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
