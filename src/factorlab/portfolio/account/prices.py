"""
Prices of the funds and exchange rates of the account, live from Yahoo Finance or built from simulated markets.
"""
from __future__ import annotations

import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from factorlab.portfolio.account.funds import UCITS_FUNDS, IndexFund, look_through
from factorlab.portfolio.account.inputs import MarketData

__all__ = ["fetch_closes", "fetch_account_prices", "simulated_account_prices", "drop_bad_prints"]


def drop_bad_prints(close: pd.DataFrame, jump: float = 0.12, back: float = 0.04) -> pd.DataFrame:
    """
    Remove single wrong closes: a price that jumps by more than ``jump`` and is back within ``back`` the next day.

    Thinly traded listings of an index fund show such prints now and then; an index does not do that.
    """
    out = close.copy()
    for c in out.columns:
        s = out[c].dropna()
        if len(s) < 3:
            continue
        r = np.log(s / s.shift(1))
        n = np.log(s.shift(-1) / s.shift(1))
        bad = (r.abs() > float(jump)) & (n.abs() < float(back)) & (np.sign(r) != np.sign(np.log(s.shift(-1) / s)))
        out.loc[bad[bad].index, c] = np.nan
    return out


def fetch_closes(
    source: Any, tickers: Sequence[str], start: Any, end: Any, attempts: int = 3, pause: float = 2.0
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Closes without dividends and with them (``Close``, ``Adj Close``) of ``tickers`` until the day before ``end``.

    ``source`` is the ``yfinance`` module. Tickers that come back empty are asked for again, one by one, before they
    are given up: an empty answer from Yahoo is more often a refused request than a dead ticker.
    """
    wanted = list(dict.fromkeys(map(str, tickers)))
    close: Dict[str, pd.Series] = {}
    total: Dict[str, pd.Series] = {}
    missing = list(wanted)
    for attempt in range(max(int(attempts), 1)):
        if not missing:
            break
        if attempt:
            time.sleep(float(pause) * attempt)
        groups: List[List[str]] = [missing] if attempt == 0 else [[t] for t in missing]
        for group in groups:
            try:
                raw = source.download(
                    group, start=str(pd.Timestamp(start).date()), end=str(pd.Timestamp(end).date()), auto_adjust=False,
                    progress=False, group_by="column",
                )
            except Exception:  # a refused request is tried again; what stays missing is reported by the caller
                continue
            if raw is None or len(raw) == 0:
                continue
            for t in group:
                try:
                    c = raw["Close"][t] if isinstance(raw.columns, pd.MultiIndex) else raw["Close"]
                    a = raw["Adj Close"][t] if isinstance(raw.columns, pd.MultiIndex) else raw["Adj Close"]
                except KeyError:
                    continue
                c = pd.to_numeric(c, errors="coerce")
                if int(c.notna().sum()) > 0:
                    close[t], total[t] = c, pd.to_numeric(a, errors="coerce")
        missing = [t for t in wanted if t not in close]
    if not close:
        return pd.DataFrame(), pd.DataFrame()
    frames = []
    for d in (close, total):
        f = pd.DataFrame(d)
        index = pd.DatetimeIndex(f.index)
        f.index = (index.tz_localize(None) if index.tz is not None else index).normalize()
        frames.append(f[~f.index.duplicated(keep="last")].sort_index())
    return frames[0], frames[1]


def fetch_account_prices(
    source: Any,
    start: Any,
    as_of: Any,
    currencies: Iterable[str] = ("USD",),
    home: str = "EUR",
    funds: Optional[Mapping[str, IndexFund]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Closes and total returns of the funds, and exchange rates, until ``as_of``.

    Returns ``(fund_close, fund_ret, fx, missing)``. ``fx`` has one column per currency with its units per unit of
    ``home``.
    """
    end = pd.Timestamp(as_of).normalize() + pd.Timedelta(days=1)
    tickers = list(funds or UCITS_FUNDS)
    pairs = {c: f"{home}{c}=X" for c in currencies if c != home}
    raw, adjusted = fetch_closes(source, tickers, start, end)
    rate, _ = fetch_closes(source, list(pairs.values()), start, end)
    missing = [t for t in tickers if t not in raw.columns] + [p for p in pairs.values() if p not in rate.columns]
    fund_close = drop_bad_prints(raw)
    fund_ret = adjusted.where(fund_close.notna()).ffill(limit=5).pct_change(fill_method=None).where(fund_close.notna())
    fx = pd.DataFrame({c: rate[p] for c, p in pairs.items() if p in rate.columns})
    if len(fx):
        fx = drop_bad_prints(fx, jump=0.04, back=0.015).dropna(how="all")
    return fund_close, fund_ret, fx, missing


def simulated_account_prices(
    markets: Sequence[MarketData],
    seed: int = 7,
    funds: Optional[Mapping[str, IndexFund]] = None,
    spot: float = 1.08,
    fx_vol: float = 0.0045,
    noise: float = 0.0004,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Funds and exchange rates to go with simulated markets: each fund returns what the shares it holds return.

    The weights inside a fund are those of the latest day; the exchange rate is a random walk.
    """
    days = markets[0].close.index
    for m in markets[1:]:
        days = days.union(m.close.index)
    rng = np.random.default_rng(int(seed))
    fx = pd.DataFrame(index=days)
    for m in markets:
        if m.currency.upper() != "EUR":
            fx[m.currency.upper()] = float(spot) * np.exp(np.cumsum(rng.standard_normal(len(days)) * float(fx_vol)))
    closes, rets = {}, {}
    for ticker, fund in (funds or UCITS_FUNDS).items():
        m = next((x for x in markets if x.key == fund.market), None)
        if m is None:
            continue
        w = m.size.where(m.member.astype(bool)).iloc[-1].dropna()
        inside = look_through(fund, w / w.sum(), m.sectors, m.countries, m.nasdaq100(days[-1]) if m.nasdaq100 else None)
        if inside.empty:
            continue
        r = (m.ret.reindex(columns=inside.index).fillna(0.0) @ inside).reindex(days).fillna(0.0)
        if m.currency.upper() != "EUR":
            q = fx[m.currency.upper()]
            r = (1.0 + r) * (q.shift(1) / q).fillna(1.0) - 1.0
        r = r + rng.standard_normal(len(days)) * float(noise)
        r.iloc[0] = 0.0
        closes[ticker] = 100.0 * (1.0 + r).cumprod()
        rets[ticker] = r
    return pd.DataFrame(closes, index=days), pd.DataFrame(rets, index=days), fx
