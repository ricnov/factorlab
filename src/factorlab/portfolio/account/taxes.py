"""
Taxes of a private investor who lives in Italy, on shares and funds held long at an Italian bank.

Four taxes matter for what to buy and how often to trade:

* **Purchase tax** on shares of large Italian, French and Spanish companies (:class:`PurchaseTaxes`). It follows the
  registered office of the company, not the exchange, is charged on purchases only and spares funds.
* **Dividend tax** (:func:`dividend_tax`): the country of the company withholds its part first, then Italy takes
  26% of what is left. No credit for the foreign part reaches an investor taxed by the bank, so 1 euro of a US
  dividend leaves 0.63, of a German one 0.54.
* **Tax on gains**, 26% on the realised gain over the average cost, commissions included (:class:`GainsTax`). The
  bank keeps the account of losses: a loss on shares or funds reduces the tax on later gains **on shares** for four
  years, but not on gains of funds, which the law counts as income from capital.
* **Stamp duty**, 0.2% a year of the value held.

An accumulating fund pays the foreign withholding inside the fund (15% on US dividends for an Irish fund) and nothing
more until it is sold. A share held instead of the fund therefore costs its owner the difference every year:
:func:`dividend_drag` computes it, and the account optimizer charges it to every share.

Rates are of December 2026. This is a cost model for simulations, not tax advice. Sources: PwC Worldwide Tax
Summaries for the withholding rates of non-resident individuals (read December 2026); for Italy law 197/2022 and
decree 461/1997 (gains and dividends), law 199/2025 (purchase tax 0.2% from January 2026).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pandas as pd

__all__ = [
    "PURCHASE_TAX_SCHEDULE",
    "DIVIDEND_WITHHOLDING",
    "ITALIAN_RATE",
    "STAMP_DUTY",
    "PurchaseTaxes",
    "dividend_tax",
    "dividend_drag",
    "GainsTax",
]

#: Country of the registered office -> (first day, rate) in time order.
#: The Italian rate of 2027 is in the budget bill the Chamber passed on 22 December 2026; it becomes law with the
#: final vote of the Senate, expected before the end of the year.
PURCHASE_TAX_SCHEDULE: Mapping[str, Tuple[Tuple[str, float], ...]] = MappingProxyType(
    {
        "Italy": (("2013-03-01", 0.0012), ("2014-01-01", 0.0010), ("2026-01-01", 0.0020), ("2027-01-01", 0.0040)),
        "France": (("2012-08-01", 0.0020), ("2017-01-01", 0.0030), ("2025-04-01", 0.0040)),
        "Spain": (("2021-01-16", 0.0020),),
    }
)

#: Tax withheld on dividends by the company's country, for an individual abroad who files no form with that country.
#: United States: 15% with the W-8BEN form the bank collects. France: 12.8% is the rate of an individual who proves
#: residence, 25% is what a bank without that proof is charged. Germany: 25% plus the solidarity surcharge.
DIVIDEND_WITHHOLDING: Mapping[str, float] = MappingProxyType(
    {
        "Italy": 0.0,
        "United States": 0.15,
        "Germany": 0.26375,
        "France": 0.25,
        "Netherlands": 0.15,
        "Spain": 0.19,
        "Belgium": 0.30,
        "Finland": 0.35,
        "Portugal": 0.25,
        "Austria": 0.275,
        "Ireland": 0.25,
        "Luxembourg": 0.15,
        "Canada": 0.25,
        "United Kingdom": 0.0,
        "Switzerland": 0.35,
    }
)
#: Withholding assumed for a country that is not in the table.
DEFAULT_WITHHOLDING = 0.25
#: Italian tax on dividends and gains of a private investor.
ITALIAN_RATE = 0.26
#: Italian stamp duty, a year, on the value of the securities held.
STAMP_DUTY = 0.002


@dataclass(frozen=True)
class PurchaseTaxes:
    """
    The tax on buying a share, on a given day.

    Parameters
    ----------
    country : mapping
        Ticker -> country of the registered office, for the shares that are taxed (large companies only).
    schedule : mapping
        Country -> ``((first day, rate), ...)``; default :data:`PURCHASE_TAX_SCHEDULE`.
    """

    country: Mapping[str, str] = field(default_factory=dict)
    schedule: Mapping[str, Tuple[Tuple[str, float], ...]] = PURCHASE_TAX_SCHEDULE

    @classmethod
    def of_market(cls, market: Any, **kwargs: Any) -> "PurchaseTaxes":
        """The taxed shares of an :class:`~factorlab.data.markets.EquityMarket` (its ``transaction_tax`` table)."""
        suffix = {"MI": "Italy", "PA": "France", "MC": "Spain"}
        out = {}
        for t, rate in dict(getattr(market, "transaction_tax", {}) or {}).items():
            country = suffix.get(str(t).rsplit(".", 1)[-1].upper()) if "." in str(t) else None
            if country and float(rate) > 0.0:
                out[str(t)] = country
        return cls(country=out, **kwargs)

    def rate(self, ticker: str, on: Any) -> float:
        """Rate on a purchase of ``ticker`` executed on day ``on`` (0 when none applies)."""
        country = self.country.get(str(ticker))
        if country is None:
            return 0.0
        day = pd.Timestamp(on).normalize()
        out = 0.0
        for first, value in self.schedule.get(country, ()):
            if day >= pd.Timestamp(first):
                out = float(value)
        return out

    def next_change(self, on: Any, within_days: int = 45) -> List[Tuple[str, pd.Timestamp, float, float]]:
        """Rate changes in the ``within_days`` days after ``on``: ``(country, first day, old rate, new rate)``."""
        day = pd.Timestamp(on).normalize()
        out = []
        for country in sorted(set(self.country.values())):
            steps = self.schedule.get(country, ())
            for i, (first, value) in enumerate(steps):
                start = pd.Timestamp(first)
                if day < start <= day + pd.Timedelta(days=int(within_days)):
                    out.append((country, start, float(steps[i - 1][1]) if i else 0.0, float(value)))
        return out


def dividend_tax(country: str, withholding: Optional[Mapping[str, float]] = None, italian_rate: float = ITALIAN_RATE) -> float:
    """Share of a gross dividend lost to tax: what the company's country withholds, then Italy on the rest."""
    table = DIVIDEND_WITHHOLDING if withholding is None else withholding
    w = float(table.get(str(country), DEFAULT_WITHHOLDING))
    return 1.0 - (1.0 - w) * (1.0 - float(italian_rate))


def dividend_drag(
    dividend_yield: float,
    country: str,
    fund_yield: float = 0.0,
    fund_withholding: float = 0.0,
    fund_expense: float = 0.0,
    withholding: Optional[Mapping[str, float]] = None,
    italian_rate: float = ITALIAN_RATE,
) -> float:
    """
    What holding a share instead of an accumulating index fund costs a year in taxes and saves in fund expenses.

    ``dividend_yield * dividend_tax(country) - fund_yield * fund_withholding - fund_expense``; negative for a share
    without dividends, which saves the fund's own costs.
    """
    own = max(float(dividend_yield), 0.0) * dividend_tax(country, withholding=withholding, italian_rate=italian_rate)
    return own - max(float(fund_yield), 0.0) * float(fund_withholding) - float(fund_expense)


@dataclass
class GainsTax:
    """
    Tax on realised gains as an Italian bank withholds it (``regime amministrato``), on average cost.

    :meth:`buy` and :meth:`sell` take the money paid and received with commissions, purchase tax and currency costs
    already included, as the bank counts them. Losses are kept with the year they arose and used first in, first out.
    """

    rate: float = ITALIAN_RATE
    carry_years: int = 4
    shares: Dict[str, float] = field(default_factory=dict)
    cost: Dict[str, float] = field(default_factory=dict)
    losses: List[List[float]] = field(default_factory=list)

    def buy(self, ticker: str, shares: float, paid: float) -> None:
        """Add ``shares`` bought for ``paid`` in total."""
        if float(shares) <= 0.0:
            return
        self.shares[ticker] = self.shares.get(ticker, 0.0) + float(shares)
        self.cost[ticker] = self.cost.get(ticker, 0.0) + float(paid)

    def average_cost(self, ticker: str) -> float:
        """Average cost of a share held (0 when none is held)."""
        n = self.shares.get(ticker, 0.0)
        return self.cost.get(ticker, 0.0) / n if n > 0.0 else 0.0

    def available_losses(self, year: int) -> float:
        """Losses that can still be used in ``year``."""
        return float(sum(v for y, v in self.losses if int(year) - int(y) <= int(self.carry_years)))

    def sell(self, ticker: str, shares: float, received: float, year: int, is_fund: bool = False) -> float:
        """Record a sale and return the tax withheld (0 on a loss)."""
        held = self.shares.get(ticker, 0.0)
        n = min(float(shares), held)
        if n <= 0.0:
            return 0.0
        basis = self.cost[ticker] * (n / held)
        gain = float(received) * (n / float(shares)) - basis
        self.shares[ticker] = held - n
        self.cost[ticker] = self.cost[ticker] - basis
        if self.shares[ticker] <= 1e-9:
            self.shares.pop(ticker, None)
            self.cost.pop(ticker, None)
        if gain <= 0.0:
            if gain < 0.0:
                self.losses.append([int(year), -gain])
            return 0.0
        if not is_fund:
            for row in self.losses:
                if int(year) - int(row[0]) > int(self.carry_years) or gain <= 0.0:
                    continue
                used = min(row[1], gain)
                row[1] -= used
                gain -= used
        self.losses = [r for r in self.losses if r[1] > 1e-9 and int(year) - int(r[0]) <= int(self.carry_years)]
        return float(self.rate) * gain

    def split(self, ticker: str, ratio: float) -> None:
        """A share split: ``ratio`` new shares for each old one, at the same total cost."""
        if ticker in self.shares:
            self.shares[ticker] *= float(ratio)

    def to_dict(self) -> Dict[str, Any]:
        """Plain data for a JSON file."""
        return {
            "rate": self.rate, "carry_years": self.carry_years, "shares": dict(self.shares), "cost": dict(self.cost),
            "losses": [list(r) for r in self.losses],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GainsTax":
        return cls(
            rate=float(data["rate"]), carry_years=int(data["carry_years"]),
            shares={str(k): float(v) for k, v in data["shares"].items()}, cost={str(k): float(v) for k, v in data["cost"].items()},
            losses=[[int(y), float(v)] for y, v in data["losses"]],
        )
