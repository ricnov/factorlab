"""
Index funds a European investor can buy in euro, and which shares of the researched universe each one holds.

An investor in the EU cannot buy US funds such as SPY: their providers publish no key information document in the
EU, so brokers refuse the order. The same indices exist as UCITS funds listed in Milan, on Xetra and on Euronext.
:data:`UCITS_FUNDS` lists one accumulating fund per index: two market funds (S&P 500, EURO STOXX 50) that form the
core of an account, and funds on parts of those markets (Nasdaq-100, US sectors, euro-area countries, banks).

A fund is looked through to the shares it holds. The weights are not the provider's: they are the market values of
the researched shares that fit the fund's rule, up to the largest weight its index allows, which is close for a US
sector fund and rough for a country fund whose index holds many smaller companies. :func:`fund_basis` measures the
difference on past returns, and the risk model adds it to the fund's own risk, so a rough proxy is treated as the risk
that it is.

Tickers, names, currency of quotation and expense ratios as shown by Yahoo Finance on 26 December 2026.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = ["IndexFund", "UCITS_FUNDS", "CORE_FUNDS", "look_through", "fund_basis", "fund_table"]


@dataclass(frozen=True)
class IndexFund:
    """
    One index fund.

    Parameters
    ----------
    ticker, name : str
        Yahoo ticker and name.
    market : str
        Market whose shares it holds: ``us`` or ``eurozone``.
    rule : str
        ``all``, ``nasdaq100``, ``sector:<label>`` (:mod:`factorlab.data.markets` labels), ``country:<name>`` or
        ``list:<ticker>,<ticker>``.
    expense : float
        Ongoing charges a year.
    dividend_leak : float
        Share of the index dividends lost to withholding tax inside the fund.
    core : bool
        Whether it can stand for its whole market.
    distributing : bool
        Whether it pays its dividends out. The owner is then taxed on them every year.
    cap : (float, float), optional
        Largest weight its index gives to the biggest company and to every other one.
    """

    ticker: str
    name: str
    market: str
    rule: str
    expense: float
    dividend_leak: float
    core: bool = False
    distributing: bool = False
    cap: Optional[Tuple[float, float]] = None


def _us(
    ticker: str, name: str, rule: str, expense: float = 0.0015, core: bool = False, leak: float = 0.15, cap: Optional[Tuple[float, float]] = None
) -> IndexFund:
    return IndexFund(ticker, name, "us", rule, expense, leak, core, cap=cap)


def _ez(ticker: str, name: str, rule: str, expense: float, core: bool = False, leak: float = 0.10) -> IndexFund:
    return IndexFund(ticker, name, "eurozone", rule, expense, leak, core)


_BANKS = "list:BBVA.MC,SAN.MC,BNP.PA,DBK.DE,INGA.AS,ISP.MI,NDA-FI.HE,UCG.MI"

#: The sector indices of the S&P 500 behind these funds are of the "Capped 35/20" kind
_CAPPED = (0.35, 0.20)

_FUNDS: Tuple[IndexFund, ...] = (
    _us("VUAA.MI", "Vanguard S&P 500 UCITS ETF Acc", "all", 0.0007, core=True),
    # A swap fund receives US dividends without withholding
    _us("XSPX.MI", "Xtrackers S&P 500 Swap UCITS ETF 1C", "all", 0.0015, core=True, leak=0.0),
    _us("CSSPX.MI", "iShares Core S&P 500 UCITS ETF Acc", "all", 0.0007, core=True),
    _us("XNAS.MI", "Xtrackers NASDAQ 100 UCITS ETF 1C", "nasdaq100", 0.0020),
    _us("QDVE.DE", "iShares S&P 500 Information Technology UCITS ETF Acc", "sector:Tech", cap=_CAPPED),
    _us("QDVG.DE", "iShares S&P 500 Health Care UCITS ETF Acc", "sector:HealthCare", cap=_CAPPED),
    _us("QDVH.DE", "iShares S&P 500 Financials UCITS ETF Acc", "sector:Financials", cap=_CAPPED),
    _us("QDVF.DE", "iShares S&P 500 Energy UCITS ETF Acc", "sector:Energy", cap=_CAPPED),
    _us("QDVK.DE", "iShares S&P 500 Consumer Discretionary UCITS ETF Acc", "sector:ConsDisc", cap=_CAPPED),
    _us("2B7D.DE", "iShares S&P 500 Consumer Staples UCITS ETF Acc", "sector:ConsStaples", cap=_CAPPED),
    _us("2B7C.DE", "iShares S&P 500 Industrials UCITS ETF Acc", "sector:Industrials", cap=_CAPPED),
    _us("2B7B.DE", "iShares S&P 500 Materials UCITS ETF Acc", "sector:Materials", cap=_CAPPED),
    _us("2B7A.DE", "iShares S&P 500 Utilities UCITS ETF Acc", "sector:Utilities", cap=_CAPPED),
    _us("ZPDK.DE", "SPDR S&P U.S. Communication Services Select Sector UCITS ETF", "sector:CommSvcs", cap=(0.25, 0.20)),
    _ez("CSSX5E.MI", "iShares Core EURO STOXX 50 UCITS ETF Acc", "all", 0.0010, core=True),
    _ez("C50.MI", "Amundi Core EURO STOXX 50 UCITS ETF Acc", "all", 0.0009, core=True),
    _ez("XESC.DE", "Xtrackers Euro Stoxx 50 UCITS ETF 1C", "all", 0.0009, core=True),
    _ez("DBXD.DE", "Xtrackers DAX UCITS ETF 1C", "country:Germany", 0.0009),
    _ez("CACC.PA", "Amundi CAC 40 UCITS ETF Acc", "country:France", 0.0025),
    _ez("CSMIB.MI", "iShares FTSE MIB UCITS ETF Acc", "country:Italy", 0.0033),
    IndexFund("LYXIB.MC", "Amundi IBEX 35 UCITS ETF Dist", "eurozone", "country:Spain", 0.0030, 0.10, distributing=True),
    _ez("BNKE.PA", "Amundi Euro Stoxx Banks UCITS ETF Acc", _BANKS, 0.0030),
)

#: Ticker -> :class:`IndexFund`.
UCITS_FUNDS: Mapping[str, IndexFund] = MappingProxyType({f.ticker: f for f in _FUNDS})
#: Market -> the fund used for its core unless another is asked for.
CORE_FUNDS: Mapping[str, str] = MappingProxyType({"us": "VUAA.MI", "eurozone": "CSSX5E.MI"})


#: Second share class -> first: a cap counts them as one company.
_SAME_COMPANY = {"GOOG": "GOOGL", "FOX": "FOXA", "NWS": "NWSA"}


def _capped(weights: pd.Series, first: float, others: float) -> pd.Series:
    """Weights with at most ``first`` in the biggest company and ``others`` in the rest, which take up the excess."""
    company = pd.Series([_SAME_COMPANY.get(str(t), str(t)) for t in weights.index], index=weights.index)
    size = weights.groupby(company).sum().sort_values(ascending=False)
    limit = pd.Series(float(others), index=size.index)
    limit.iloc[0] = float(first)
    out, fixed = size / size.sum(), pd.Series(False, index=size.index)
    if float(limit.sum()) < 1.0:
        return weights / weights.sum()                  # too few companies for these limits
    while bool((out > limit + 1e-12).any()):
        fixed |= out > limit + 1e-12
        out[fixed] = limit[fixed]
        free = ~fixed
        if not bool(free.any()):
            break
        out[free] = size[free] / size[free].sum() * (1.0 - float(out[fixed].sum()))
    return weights * company.map(out / size).astype(float)


def look_through(
    fund: IndexFund,
    weights: pd.Series,
    sectors: Optional[Mapping[str, str]] = None,
    countries: Optional[Mapping[str, str]] = None,
    nasdaq100: Optional[Iterable[str]] = None,
) -> pd.Series:
    """
    Weights of the shares in a fund, from the market weights of its universe and the fund's rule.

    Returns an empty series when no share of the universe fits the rule.
    """
    w = pd.to_numeric(weights, errors="coerce").astype(float)
    w = w[np.isfinite(w) & (w > 0.0)]
    kind, _, value = str(fund.rule).partition(":")
    if kind == "all":
        keep = pd.Series(True, index=w.index)
    elif kind == "nasdaq100":
        members = {str(t) for t in (nasdaq100 or ())}
        keep = pd.Series([str(t) in members for t in w.index], index=w.index)
    elif kind in ("sector", "country"):
        table = dict((sectors if kind == "sector" else countries) or {})
        keep = pd.Series([str(table.get(t, "")) == value for t in w.index], index=w.index)
    elif kind == "list":
        members = {t.strip() for t in value.split(",") if t.strip()}
        keep = pd.Series([str(t) in members for t in w.index], index=w.index)
    else:
        raise ValueError(f"Unknown rule {fund.rule!r} of the fund {fund.ticker}.")
    out = w[keep.to_numpy(dtype=bool)] if len(w) else w
    total = float(out.sum())
    if not total > 0.0:
        return out.iloc[0:0]
    return _capped(out, *fund.cap) if fund.cap is not None else out / total


def fund_basis(
    fund_returns: pd.Series,
    proxy_returns: pd.Series,
    core_returns: Optional[pd.Series] = None,
    core_proxy: Optional[pd.Series] = None,
    window: int = 252,
    horizon: int = 21,
    min_obs: int = 60,
    ann_factor: float = 252.0,
) -> float:
    """
    Annual volatility of a fund's return minus the return of the shares it is looked through to.

    All series are daily returns in the same currency, missing on the days without a close. A fund on US shares closes
    hours before New York, so over one day it differs from its own shares by far more than it ever does over months.
    Two things take that out: sums over ``horizon`` days, and ``core_returns`` with ``core_proxy``, the fund of the
    whole market that trades at the same hours and its shares, against which both sides are measured. ``nan`` with
    fewer than ``min_obs`` common days.
    """
    both = pd.concat([fund_returns.rename("f"), proxy_returns.rename("p")], axis=1).sort_index()
    seen = both["f"].notna()
    ahead = both["f"].fillna(0.0).cumsum() - both["p"].fillna(0.0).cumsum()
    if core_returns is not None and core_proxy is not None:
        core = pd.concat([core_returns.rename("f"), core_proxy.rename("p")], axis=1).reindex(both.index)
        seen &= core["f"].notna()
        ahead -= core["f"].fillna(0.0).cumsum() - core["p"].fillna(0.0).cumsum()
    ahead = ahead[seen].tail(int(window) + 1)           # sums first, then the days with a close: a gap loses nothing
    if len(ahead) <= int(min_obs):
        return float("nan")
    return float(ahead.diff(int(horizon)).std(ddof=1) * np.sqrt(float(ann_factor) / float(horizon)))


def fund_table(tickers: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """The known funds as a table (all of them, or the ones named)."""
    names = list(UCITS_FUNDS) if tickers is None else [str(t) for t in tickers]
    rows: Dict[str, Dict[str, Any]] = {}
    for t in names:
        if t not in UCITS_FUNDS:
            raise KeyError(f"Unknown fund {t!r}; known: {sorted(UCITS_FUNDS)}.")
        f = UCITS_FUNDS[t]
        rows[t] = {"name": f.name, "market": f.market, "rule": f.rule, "expense": f.expense, "core": f.core}
    return pd.DataFrame(rows).T
