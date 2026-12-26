"""
What a broker charges for one order: commission with its minimum and maximum, and the currency conversion.

The cost of a small private account is decided by numbers a proportional cost model does not have: a flat fee or
a minimum per order, a maximum, a different fee for each exchange, and the spread the bank takes when a share is
quoted in another currency than the account. :class:`BrokerFees` holds one price list and computes them per
order, in the currency of the account.

One broker is shipped, FinecoBank (Italy), with the price lists of its accounts (:data:`FINECO_PLANS`):

=================  ==============================================================================================
plan               commission per order
=================  ==============================================================================================
``standard``       current account, up to 100 euro of commissions a month: 19 euro (Italy, Xetra, Euronext and
                   every ETF), 12.95 dollars (US)
``band2``          current account, 100 to 1,500 euro a month, and the first weeks of a new account: 9.95 euro,
                   12.95 euro on Euronext, 9.95 dollars
``band3``          current account, 1,500 to 2,500 euro a month: 6.95 euro, 9.95 on Euronext, 8.95 dollars
``band4``          current account, above 2,500 euro a month: 2.95 euro, 9.95 on Euronext, 3.95 dollars
``under30``        every holder under 30 years: 2.95 euro, 9.95 on Euronext, 3.95 dollars
``trading``        Conto Trading: 0.19% of the value, minimum 2.95 and maximum 19 euro (Italy, Xetra, US, ETFs),
                   minimum 9.95 on the other euro-area exchanges
=================  ==============================================================================================

On every plan a trade in dollars converts at the market rate worsened by 0.0033 dollars per euro, on the purchase
and again on the sale (0.31% each way with the euro at 1.0675). Sources: the bank's information sheet "Conto
Fineco", version 1/2026 of 11 February 2026 (commissions of the current accounts, exchange differentials, no custody
fee), and for the Conto Trading the sheet of 2 November 2026 as reported by amicobot.it and justetf.com. Prices
change: compare the first order with the cost preview of the bank's order ticket.

With the Multicurrency service of the current accounts (``multicurrency=True``) the dollars of a sale stay in the
account as dollars and pay for the next purchase, so only the net amount that moves between euros and dollars is
converted; the Conto Trading does not have it.

The purchase taxes of France, Italy and Spain are not the broker's: see :mod:`factorlab.portfolio.account.taxes`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional

import numpy as np

__all__ = ["OrderFee", "BrokerFees", "FINECO_PLANS", "fineco_fees", "fee_group_of"]

#: Yahoo suffix -> fee group of a share. No suffix is a US listing.
_SHARE_GROUPS: Mapping[str, str] = MappingProxyType(
    {
        "": "us",
        "MI": "italy",
        "DE": "xetra",
        "PA": "euronext",
        "AS": "euronext",
        "LS": "euronext",
        "BR": "other_eu",
        "MC": "other_eu",
        "HE": "other_eu",
        "VI": "phone",
        "IR": "phone",
    }
)


def fee_group_of(ticker: str, is_etf: bool = False) -> str:
    """
    Fee group of a Yahoo ticker: ``us``, ``italy``, ``xetra``, ``euronext``, ``other_eu``, ``phone`` or ``etf``.

    ``etf`` is for funds listed in euro; a share on an exchange that is not in the table counts as ``phone``
    (orders the bank takes by telephone, at a higher minimum).
    """
    name = str(ticker)
    suffix = name.rsplit(".", 1)[-1].upper() if "." in name else ""
    if is_etf and suffix:
        return "etf"
    return _SHARE_GROUPS.get(suffix, "phone")


@dataclass(frozen=True)
class OrderFee:
    """
    Commission of one order: ``rate`` of its value, at least ``minimum`` and at most ``maximum``.

    A flat fee is ``OrderFee(minimum=19.0)``. ``currency`` is the currency the three numbers are in; the value
    passed to :meth:`amount` is in the same currency.
    """

    rate: float = 0.0
    minimum: float = 0.0
    maximum: Optional[float] = None
    currency: str = "EUR"

    def __post_init__(self) -> None:
        for name in ("rate", "minimum"):
            v = float(getattr(self, name))
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {v!r}.")
        if self.maximum is not None and (not math.isfinite(float(self.maximum)) or float(self.maximum) < float(self.minimum)):
            raise ValueError("maximum must be finite and not below the minimum.")

    def amount(self, value: Any) -> Any:
        """Commission of orders of these values (scalar or array); an order of zero costs nothing."""
        v = np.abs(np.asarray(value, dtype=float))
        fee = np.maximum(v * float(self.rate), float(self.minimum))
        if self.maximum is not None:
            fee = np.minimum(fee, float(self.maximum))
        fee = np.where(v > 0.0, fee, 0.0)
        return float(fee) if fee.ndim == 0 else fee


@dataclass(frozen=True)
class BrokerFees:
    """
    The price list of one account.

    Parameters
    ----------
    key, name : str
        Short key and the name printed in reports.
    currency : str
        Currency of the account.
    fees : mapping
        Fee group (:func:`fee_group_of`) -> :class:`OrderFee`.
    fx_points : mapping
        Currency -> what the bank adds to or takes from the exchange rate, in units of that currency per unit of
        the account's currency (0.0033 for the dollar).
    fx_other : float
        Rate charged on a currency that is not in ``fx_points``.
    free_etf_buys : frozenset of str
        ETFs whose purchase is free of commission (a promotion list, renewed by the bank); the sale is charged.
    multicurrency : bool
        True when the account keeps foreign money: a sale leaves its proceeds in the currency of the share, a purchase
        uses them first, and the bank's rate is paid only on the net amount converted. False converts every order.
    source, as_of : str
        Where the numbers come from and their date.
    """

    key: str
    name: str
    fees: Mapping[str, OrderFee]
    currency: str = "EUR"
    fx_points: Mapping[str, float] = field(default_factory=dict)
    fx_other: float = 0.0045
    free_etf_buys: frozenset = frozenset()
    multicurrency: bool = False
    source: str = ""
    as_of: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "fees", MappingProxyType(dict(self.fees)))
        object.__setattr__(self, "fx_points", MappingProxyType({str(k).upper(): float(v) for k, v in dict(self.fx_points).items()}))
        object.__setattr__(self, "free_etf_buys", frozenset(str(t).upper() for t in self.free_etf_buys))
        if not self.fees:
            raise ValueError("fees must have at least one fee group.")

    def with_free_etfs(self, tickers: Any) -> "BrokerFees":
        """The same price list with these ETFs free of commission on the purchase."""
        return replace(self, free_etf_buys=frozenset(str(t).strip().upper() for t in (tickers or ()) if str(t).strip()))

    def with_multicurrency(self) -> "BrokerFees":
        """The same price list for an account that keeps foreign currency (see ``multicurrency``)."""
        if self.key == "trading":
            raise ValueError("The Conto Trading has no Multicurrency service.")
        return replace(self, multicurrency=True)

    def fee_for(self, ticker: str, is_etf: bool = False, buy: bool = True) -> OrderFee:
        """The :class:`OrderFee` that applies to an order in ``ticker``."""
        if is_etf and buy and str(ticker).upper() in self.free_etf_buys:
            return OrderFee(currency=self.currency)
        group = fee_group_of(ticker, is_etf)
        if group in self.fees:
            return self.fees[group]
        if "phone" in self.fees:
            return self.fees["phone"]
        raise KeyError(f"{self.name} has no fee for {ticker} (group {group!r}).")

    def fx_rate(self, currency: str, spot: float = 1.0, buy: bool = True) -> float:
        """
        Cost of converting between the account and ``currency``, as a share of the value traded.

        ``spot`` is units of ``currency`` per unit of the account's currency. A purchase of ``X`` dollars takes
        ``X / (spot - points)`` euros instead of ``X / spot``; a sale returns ``X / (spot + points)``.
        """
        ccy = str(currency).upper()
        if ccy == str(self.currency).upper():
            return 0.0
        s = float(spot)
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError(f"spot must be finite and > 0, got {spot!r}.")
        if ccy not in self.fx_points:
            return float(self.fx_other)
        pts = float(self.fx_points[ccy])
        if pts >= s:
            raise ValueError(f"The differential of {pts} cannot be larger than the rate {s}.")
        return s / (s - pts) - 1.0 if buy else 1.0 - s / (s + pts)

    def commission(self, ticker: str, value: Any, spot: float = 1.0, is_etf: bool = False, buy: bool = True) -> Any:
        """
        Commission in the account's currency for orders worth ``value`` (also in the account's currency).

        ``spot`` converts a fee quoted in another currency (12.95 dollars) and is units of the fee's currency per
        unit of the account's.
        """
        fee = self.fee_for(ticker, is_etf=is_etf, buy=buy)
        if fee.currency.upper() == str(self.currency).upper():
            return fee.amount(value)
        s = float(spot)
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError(f"spot must be finite and > 0, got {spot!r}.")
        return fee.amount(np.asarray(value, dtype=float) * s) / s

    def describe(self) -> Dict[str, Any]:
        """JSON-friendly summary for reports."""
        return {
            "key": self.key,
            "name": self.name,
            "currency": self.currency,
            "source": self.source,
            "as_of": self.as_of,
            "fees": {
                g: {"rate": f.rate, "minimum": f.minimum, "maximum": f.maximum, "currency": f.currency}
                for g, f in self.fees.items()
            },
            "fx_points": dict(self.fx_points),
            "free_etf_buys": sorted(self.free_etf_buys),
            "multicurrency": bool(self.multicurrency),
        }


_FX_POINTS = {"USD": 0.0033, "GBP": 0.0025, "CHF": 0.0043}
_SHEET = "FinecoBank information sheet 'Conto Fineco', version 1/2026"
_SHEET_DATE = "2026-02-11"
# Spain, Finland, Belgium: 0.19% with these limits on every plan. Vienna and Dublin are telephone orders.
_OTHER_EU = OrderFee(rate=0.0019, minimum=9.95, maximum=19.0)
_PHONE = OrderFee(rate=0.0019, minimum=24.95)


def _current_account(key: str, name: str, euro: float, euronext: float, dollars: float) -> BrokerFees:
    flat = OrderFee(minimum=euro)
    return BrokerFees(
        key=key,
        name=name,
        fees={
            "italy": flat,
            "xetra": flat,
            "etf": flat,
            "euronext": OrderFee(minimum=euronext),
            "other_eu": _OTHER_EU,
            "us": OrderFee(minimum=dollars, currency="USD"),
            "phone": _PHONE,
        },
        fx_points=_FX_POINTS,
        source=_SHEET,
        as_of=_SHEET_DATE,
    )


_PERCENT = OrderFee(rate=0.0019, minimum=2.95, maximum=19.0)

#: Price lists of FinecoBank by plan (see the module documentation).
FINECO_PLANS: Mapping[str, BrokerFees] = MappingProxyType(
    {
        "standard": _current_account("standard", "Fineco current account, standard fees", 19.0, 19.0, 12.95),
        "band2": _current_account("band2", "Fineco current account, 9.95 euro band", 9.95, 12.95, 9.95),
        "band3": _current_account("band3", "Fineco current account, 6.95 euro band", 6.95, 9.95, 8.95),
        "band4": _current_account("band4", "Fineco current account, 2.95 euro band", 2.95, 9.95, 3.95),
        "under30": _current_account("under30", "Fineco, all holders under 30", 2.95, 9.95, 3.95),
        "trading": BrokerFees(
            key="trading",
            name="Fineco Conto Trading",
            fees={
                "italy": _PERCENT,
                "xetra": _PERCENT,
                "etf": _PERCENT,
                "us": _PERCENT,
                "euronext": _OTHER_EU,
                "other_eu": _OTHER_EU,
                "phone": _PHONE,
            },
            fx_points=_FX_POINTS,
            source="FinecoBank sheet of the Conto Trading, version 7/2026, as reported by amicobot.it and justetf.com",
            as_of="2026-11-02",
        ),
    }
)


def fineco_fees(plan: str = "standard", free_etf_buys: Any = ()) -> BrokerFees:
    """The price list of a Fineco account by plan name (``standard``, ``band2`` to ``band4``, ``under30``, ``trading``)."""
    key = str(plan).strip().lower()
    if key not in FINECO_PLANS:
        raise ValueError(f"Unknown Fineco plan {plan!r}; choose one of {tuple(FINECO_PLANS)}.")
    fees = FINECO_PLANS[key]
    return fees.with_free_etfs(free_etf_buys) if free_etf_buys else fees
