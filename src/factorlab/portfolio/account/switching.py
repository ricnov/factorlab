"""
When a pick gives way to a better one: what a switch has to bring, for each share by what it costs to trade.

An order that pays for itself is not yet a good order. The forecasts move on, and whoever follows them at the first small
gain pays the next fees before the last ones are earned; whoever waits too long holds yesterday's picks. How long to wait
follows from four numbers of the day: what the switch costs, how far the forecasts of the candidates lie apart, how
long a forecast lasts, and how many places there are for how many candidates
(:func:`~factorlab.portfolio.optimization.top_picks.replacement_band` has the calculation). A share that is dear to trade
needs a larger gain than a cheap one, but not in proportion: the gain grows with a power of the cost between a third and a
half. The gain that counts is that of the share to be **bought**.

Weak forecasts lie close together, so the same rule then says to keep what is there: when no candidate can promise the
gain that is needed, nothing is traded, and that is the right answer.

Forecasts promise more than they keep, so the rule plans with a part of them (``trust``). A rule that believes them in full
trades too much as soon as they are worse than that, and gains little when they are not.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from factorlab.portfolio.account.inputs import AccountData, MarketData, market_forecast
from factorlab.portfolio.optimization.top_picks import replacement_band

__all__ = ["DEFAULT_HALF_LIFE", "DEFAULT_TRUST", "SwitchRule", "forecast_half_life"]

#: Trading days after which half of a forecast is left, while the data are too short to measure it.
DEFAULT_HALF_LIFE = 63.0

#: Part of the forecasts that the account plans with when it decides on a switch.
DEFAULT_TRUST = 0.6


@dataclass(frozen=True)
class SwitchRule:
    """
    The gain over the holding period that a switch into a share has to bring.

    Parameters
    ----------
    places, candidates : int
        Picks in the account and assets that could be one.
    place : float
        Money in one place, in the account's currency: sets what the fixed fees weigh.
    spread : float
        Standard deviation of the expected returns of the candidates over the holding period.
    half_life : float
        Trading days after which half of a forecast is left (:func:`forecast_half_life`).
    holding_days : float
        Trading days of the expected returns.
    look_every : float
        Trading days between two looks at the account. The rarer the looks, the smaller the gain that is enough.
    trust : float
        The part of what the forecasts promise that is expected to come true, above 0 and at most 1. The gain is still
        measured in forecasts: with half of them expected to come true, twice the costs have to be promised at least.
    """

    places: int
    candidates: int
    place: float
    spread: float
    half_life: float = DEFAULT_HALF_LIFE
    holding_days: float = 126.0
    look_every: float = 5.0
    trust: float = 1.0

    def __post_init__(self) -> None:
        for name in ("places", "candidates", "place", "half_life", "holding_days", "look_every"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and > 0, got {value!r}.")
        if not (math.isfinite(float(self.spread)) and float(self.spread) >= 0.0):
            raise ValueError(f"spread must be finite and >= 0, got {self.spread!r}.")
        if not 0.0 < float(self.trust) <= 1.0:
            raise ValueError(f"trust must be above 0 and at most 1, got {self.trust!r}.")

    def gain(self, cost: Any) -> np.ndarray:
        """
        Forecast over the holding period by which a purchase has to be ahead of the pick it replaces.

        ``cost`` is what buying it and selling it again costs, as a share of its value. What is expected to come true of
        the gain is never below the cost. Without forecasts that tell the candidates apart, or with places for half of them, it is infinite: nothing is replaced.
        """
        c = np.asarray(cost, dtype=float)
        if not (np.isfinite(c).all() and (c >= 0.0).all()):
            raise ValueError("cost must be finite and >= 0.")
        if not float(self.spread) > 0.0 or 2 * int(self.places) >= int(self.candidates):
            return np.full(c.shape, np.inf)
        costs, gains = _gain_table(self)
        inside = np.exp(np.interp(np.log(np.clip(c, costs[0], costs[-1])), np.log(costs), np.log(gains)))
        return np.where(c < costs[0], inside * c / costs[0], np.maximum(inside, c / float(self.trust)))


@lru_cache(maxsize=32)
def _gain_table(rule: SwitchRule) -> Tuple[np.ndarray, np.ndarray]:
    """Costs and the gains they need. Between them the gain is close to a power of the cost, so few are enough."""
    left = 0.5 ** (1.0 / float(rule.half_life))
    bars = (1.0 - left ** float(rule.holding_days)) / (1.0 - left)          # a forecast that fades is worth so many of its first days
    payoff = float(rule.trust) * float(rule.spread) / bars
    costs = np.geomspace(1e-4, 0.3, 28)
    gains = np.array([
        max(replacement_band(rule.places, rule.candidates, float(c), payoff, rule.half_life, 1.0, rule.look_every).advantage * bars, float(c)) for c in costs
    ])
    return costs, gains / float(rule.trust)


def _past_forecasts(m: MarketData, day: pd.Timestamp, style: str) -> pd.Series:
    """The forecasts of one market on a past day; kept, because every later day asks for the same ones again."""
    kept: Dict[Any, pd.Series] = m.__dict__.setdefault("_past_forecasts", {})
    key = (pd.Timestamp(day), style)
    if key not in kept:
        try:
            told = market_forecast(m, key[0], style)
            kept[key] = told["alpha"][told["member"].to_numpy(dtype=bool)]
        except ValueError:                                                 # no index on that day
            kept[key] = pd.Series(dtype=float)
    return kept[key]


def forecast_half_life(
    data: AccountData, day: Any, style: str = "picks", lag: int = 63, step: int = 21, samples: int = 12, default: float = DEFAULT_HALF_LIFE,
    bounds: Any = (15.0, 504.0),
) -> float:
    """
    Trading days after which half of a forecast is left, measured until ``day``.

    The forecasts of every ``step``-th day are correlated across the shares with those of ``lag`` trading days earlier, for
    the last ``samples`` such days of each market. With a mean correlation ``rho`` the half-life is ``-lag / log2(rho)``. The lag is
    about the time a pick stays: day-to-day changes would count noise that is gone within a week as a loss of the forecast.
    ``default`` counts as much as four of the correlations, so that a short history does not decide on its own; every result lies
    within ``bounds``.
    """
    lag, step = int(lag), int(step)
    if lag < 1 or step < 1 or lag % step:
        raise ValueError("lag must be a multiple of step.")
    found: List[float] = []
    for m in data.markets:
        bars = m.close.index
        now = int(bars.searchsorted(pd.Timestamp(day), side="right")) - 1
        last = now - now % step                                             # the same days whenever one asks: they are computed once
        mine = []
        for p in range(last, lag - 1, -step):
            if len(mine) == int(samples):
                break
            pair = pd.concat([_past_forecasts(m, bars[p], style), _past_forecasts(m, bars[p - lag], style)], axis=1, join="inner").dropna()
            if len(pair) < 10 or not float(pair.std().min()) > 0.0:
                break                                                       # before the first forecasts
            mine.append(float(pair.corr().iloc[0, 1]))
        found += mine
    prior = 0.5 ** (lag / float(default))
    rho = (sum(found) + 4.0 * prior) / (len(found) + 4.0)
    low, high = (0.5 ** (lag / float(b)) for b in bounds)
    return float(-lag / math.log2(min(max(rho, low), high)))
