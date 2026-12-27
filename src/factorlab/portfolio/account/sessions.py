"""
When the exchanges trade and which prices they accept: enough to tell a fresh price from an old one and to write a
limit price the exchange will not reject.

The holidays are rules (New York Stock Exchange; the days on which Paris, Frankfurt, Milan, Amsterdam and Madrid are all
closed), not an official calendar: an extraordinary closure is not in them and makes a price look one day too old.
"""
from __future__ import annotations

import math
from typing import Any, List, Mapping, Optional, Set, Tuple

import pandas as pd

from factorlab.data.sources.synthetic import _easter

__all__ = ["exchange_holidays", "last_completed_session", "last_started_session", "complete_through", "sessions_between", "price_tick", "limit_price"]

#: Market -> time zone and the time after which the closing prices of the day are final.
_CLOSE = {"us": ("America/New_York", 16, 15), "eurozone": ("Europe/Rome", 17, 50)}
#: The same for the time from which orders are filled.
_OPEN = {"us": ("America/New_York", 9, 30), "eurozone": ("Europe/Rome", 9, 0)}


def _nth(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=month, day=1)
    day = first + pd.Timedelta(days=(weekday - first.dayofweek) % 7 + 7 * (n - 1))
    return day


def _observed(day: pd.Timestamp) -> pd.Timestamp:
    if day.dayofweek == 5:
        return day - pd.Timedelta(days=1)
    return day + pd.Timedelta(days=1) if day.dayofweek == 6 else day


def exchange_holidays(market: str, year: int) -> Set[pd.Timestamp]:
    """Full-day closures of a market in a year (``us``, or ``eurozone`` for days on which all its exchanges close)."""
    y = int(year)
    good_friday = _easter(y) - pd.Timedelta(days=2)
    if str(market).startswith("us"):
        last_monday_of_may = pd.Timestamp(year=y, month=5, day=31)
        last_monday_of_may -= pd.Timedelta(days=last_monday_of_may.dayofweek)
        days = [
            _nth(y, 1, 0, 3), _nth(y, 2, 0, 3), good_friday, last_monday_of_may,
            _observed(pd.Timestamp(year=y, month=6, day=19)), _observed(pd.Timestamp(year=y, month=7, day=4)),
            _nth(y, 9, 0, 1), _nth(y, 11, 3, 4), _observed(pd.Timestamp(year=y, month=12, day=25)),
        ]
        new_year = pd.Timestamp(year=y, month=1, day=1)
        if new_year.dayofweek != 5:          # a New Year's Day on a Saturday is not made up for
            days.append(_observed(new_year))
        return set(days)
    return {
        pd.Timestamp(year=y, month=1, day=1), good_friday, _easter(y) + pd.Timedelta(days=1),
        pd.Timestamp(year=y, month=5, day=1), pd.Timestamp(year=y, month=12, day=25), pd.Timestamp(year=y, month=12, day=26),
    }


def _is_session(market: str, day: pd.Timestamp) -> bool:
    return day.dayofweek < 5 and day not in exchange_holidays(market, day.year)


def last_completed_session(market: str, now: Optional[Any] = None) -> pd.Timestamp:
    """The latest trading day of ``market`` whose closing prices are final at ``now`` (default: the clock)."""
    return _last_session(market, now, _CLOSE)


def last_started_session(market: str, now: Optional[Any] = None) -> pd.Timestamp:
    """The latest trading day of ``market`` that has opened by ``now``: the last day on which an order can have been filled."""
    return _last_session(market, now, _OPEN)


def _last_session(market: str, now: Optional[Any], times: Mapping[str, Tuple[str, int, int]]) -> pd.Timestamp:
    zone, hour, minute = times["us" if str(market).startswith("us") else "eurozone"]
    t = pd.Timestamp.now(tz=zone) if now is None else pd.Timestamp(now)
    t = t.tz_localize(zone) if t.tzinfo is None else t.tz_convert(zone)
    day = pd.Timestamp(year=t.year, month=t.month, day=t.day)
    if (t.hour, t.minute) < (hour, minute):
        day -= pd.Timedelta(days=1)
    while not _is_session(market, day):
        day -= pd.Timedelta(days=1)
    return day


def complete_through(market: str, latest: Any) -> pd.Timestamp:
    """Last calendar day with nothing missing when ``latest`` is the newest close of ``market``: the eve of its next session."""
    day = pd.Timestamp(latest).normalize() + pd.Timedelta(days=1)
    while not _is_session(market, day):
        day += pd.Timedelta(days=1)
    return day - pd.Timedelta(days=1)


def sessions_between(market: str, first: Any, last: Any) -> int:
    """Trading days after ``first`` up to and including ``last`` (0 when ``last`` is not later)."""
    a, b = pd.Timestamp(first).normalize(), pd.Timestamp(last).normalize()
    return sum(_is_session(market, d) for d in pd.date_range(a + pd.Timedelta(days=1), b)) if b > a else 0


# Price from which the step applies -> a step that is a whole multiple of the tick sizes of the three most liquid
# bands of the EU table (Delegated Regulation 2017/588), so that it is accepted whichever of them a share is in.
_EU_STEPS: List[Tuple[float, float]] = [
    (0.0, 0.0001), (0.1, 0.0002), (0.2, 0.0005), (0.5, 0.001), (1.0, 0.001), (2.0, 0.002), (5.0, 0.01), (10.0, 0.01),
    (20.0, 0.02), (50.0, 0.1), (100.0, 0.1), (200.0, 0.2), (500.0, 1.0), (1000.0, 1.0), (2000.0, 2.0), (5000.0, 10.0),
]


def price_tick(price: float, us: bool = False) -> float:
    """Price step for a limit order: one cent in the US, a step valid in the liquid EU tick bands elsewhere."""
    if us:
        return 0.01 if float(price) >= 1.0 else 0.0001
    step = _EU_STEPS[0][1]
    for low, value in _EU_STEPS:
        if float(price) >= low:
            step = value
    return step


def limit_price(close: float, buy: bool, buffer: float = 0.01, us: bool = False) -> float:
    """
    Limit for an order from the last close: ``buffer`` above it for a purchase, below it for a sale.

    Rounded to the price step, away from the close, so the limit is never tighter than asked for.
    """
    raw = float(close) * (1.0 + float(buffer)) if buy else float(close) * (1.0 - float(buffer))
    tick = price_tick(raw, us=us)
    steps = raw / tick
    n = math.ceil(steps - 1e-9) if buy else math.floor(steps + 1e-9)
    return round(max(n, 1) * tick, 6)
