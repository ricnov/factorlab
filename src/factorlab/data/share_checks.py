"""
Share counts that cannot be right: filings give them in the wrong unit, for one class only, or stop giving them.

A market value is a price times a share count, and one wrong count in a filing is enough to make a middling company
the largest of an index: Packaging Corporation of America filed its count a thousand times too high in three of the
last four years, and was then a quarter of a value-weighted index of 500 companies until the next report. The checks
here compare every new count with the count before it and with the average count of the income statement, and use
nothing that was filed later.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = ["SHARES_PER_RECEIPT", "shares_per_receipt", "plausible_counts", "repair_market_caps"]

#: Ticker -> ((ordinary shares in one US-listed depositary receipt, last day of that ratio or None), ...). The filings
#: count ordinary shares, the exchange quotes receipts. A foreign company that joins an index with receipts for more or
#: less than one share needs an entry, or its market value is wrong by that factor.
SHARES_PER_RECEIPT: Mapping[str, Tuple[Tuple[float, Optional[str]], ...]] = MappingProxyType(
    {
        "PDD": ((4.0, None),),
        "JD": ((2.0, None),),
        "NTES": ((5.0, None),),
        "BIDU": ((0.1, "2021-02-28"), (8.0, None)),
    }
)


def shares_per_receipt(index: pd.MultiIndex, table: Optional[Mapping[str, Sequence[Tuple[float, Optional[str]]]]] = None) -> pd.Series:
    """Ordinary shares behind one quoted security on each ``(date, ticker)`` row; 1 for everything not in the table."""
    table = SHARES_PER_RECEIPT if table is None else table
    out = pd.Series(1.0, index=index)
    tickers = index.get_level_values(1).astype(str)
    dates = pd.DatetimeIndex(index.get_level_values(0))
    for ticker, steps in table.items():
        mine = np.asarray(tickers == ticker)
        open_rows = mine.copy()
        for ratio, until in steps:
            rows = open_rows if until is None else open_rows & np.asarray(dates <= pd.Timestamp(until))
            out[rows] = float(ratio)
            open_rows &= ~rows
    return out


def _near(a: float, b: float, limit: float) -> bool:
    return a > 0.0 and b > 0.0 and 1.0 / limit <= a / b <= limit


def plausible_counts(
    counts: pd.Series,
    other: Optional[pd.Series] = None,
    splits: Sequence[Tuple[pd.Timestamp, float]] = (),
    limit: float = 5.0,
    patience: int = 300,
    keep: int = 500,
) -> Tuple[pd.Series, pd.Series]:
    """
    Check the share counts of one company as they were filed, one day after another.

    Parameters
    ----------
    counts : pd.Series
        Date -> number of shares on **one split basis**, for example market value over split-adjusted price. It moves
        only when a report brings a new number.
    other : pd.Series, optional
        A second reading of the same quantity, such as the average count of the income statement.
    splits : sequence of (date, ratio)
        Share splits of the company. A count that jumps by exactly such a ratio within half a year of the split was
        filed on the new basis already and has been multiplied a second time.
    limit : float
        A new count more than ``limit`` times larger or smaller than the last good one is not believed unless
        ``other`` agrees with it.
    patience : int
        Trading days after which a count that keeps being filed is believed anyway.
    keep : int
        Trading days for which the last good count stands in when the filings stop giving one.

    Returns
    -------
    (pd.Series, pd.Series)
        The counts to use, and what was done on each day: ``""``, ``"corrected"`` or ``"carried"``.
    """
    c = counts.to_numpy(dtype=float).copy()
    c[~(np.isfinite(c) & (c > 0.0))] = np.nan
    w = np.full(len(c), np.nan) if other is None else other.reindex(counts.index).to_numpy(dtype=float).copy()
    w[~(np.isfinite(w) & (w > 0.0))] = np.nan
    days = pd.DatetimeIndex(counts.index)
    out, done = c.copy(), np.full(len(c), "", dtype=object)
    if not len(c):
        return counts.astype(float), pd.Series(done, index=counts.index)
    same = np.isclose(c[1:], c[:-1], rtol=1e-6, atol=0.0) | (np.isnan(c[1:]) & np.isnan(c[:-1]))
    starts = np.flatnonzero(np.r_[True, ~same])
    good: Optional[float] = None
    good_at, doubted = -1, -1
    second = np.nan
    for a, b in zip(starts, np.r_[starts[1:], len(c)]):
        recent = w[max(a - 130, 0) : a + 1]
        recent = recent[np.isfinite(recent)]
        second = float(recent[-1]) if len(recent) else np.nan
        if np.isnan(c[a]):
            if good is not None:
                end = min(b, good_at + 1 + int(keep))
                out[a:end], done[a:end] = good, "carried"
            continue
        value = float(c[a])
        echo = good is not None and any(
            days[a] - pd.Timedelta(days=185) <= pd.Timestamp(when) <= days[a]
            and abs(np.log(float(ratio))) > np.log(1.25) and abs(np.log(value / good / float(ratio))) < np.log(1.15)
            for when, ratio in splits
        )
        if echo:
            fine = False
        elif good is None:
            fine = not np.isfinite(second) or _near(value, second, limit)
        else:
            fine = _near(value, good, limit) or _near(value, second, limit)
        if not fine and doubted >= 0 and a - doubted > int(patience):
            fine = True
        if fine:
            good, good_at, doubted = value, b - 1, -1
            continue
        doubted = a if doubted < 0 else doubted
        use = second if np.isfinite(second) and not echo and (good is None or _near(second, good, limit)) else good
        if use is None:
            good, good_at = value, b - 1
            continue
        stop = min(b, max(doubted, 0) + int(patience) + 1)
        out[a:stop], done[a:stop] = use, "corrected"
        if good is None:
            good = use
        good_at = b - 1
    return pd.Series(out, index=counts.index), pd.Series(done, index=counts.index)


def repair_market_caps(
    panel: pd.DataFrame,
    price: pd.Series,
    other_cap: Optional[pd.Series] = None,
    split_events: Optional[pd.DataFrame] = None,
    cap_col: str = "mkt_cap",
    limit: float = 5.0,
    smallest: float = 5e7,
) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Market values without the share counts that cannot be right.

    ``price`` is the price on the basis of the share counts, so that ``panel[cap_col] / price`` is a number of shares
    that only a new report changes. ``other_cap`` is the market value from a second share count. ``split_events`` has
    ``date``, ``ticker`` and ``ratio``. A market value below ``smallest`` is no measure for later counts: the shell a
    merger is prepared in reports 100 shares. Returns the market values and one row per company that was touched: ``what``
    (``corrected`` or ``carried``), the first and the last day, and the largest factor between the value before and
    after.
    """
    cap = pd.to_numeric(panel[cap_col], errors="coerce").astype(float)
    basis = price.reindex(panel.index).astype(float)
    basis = basis.where(basis > 0.0)
    counts = (cap / basis).where(cap >= float(smallest))
    second = None
    if other_cap is not None:
        other = pd.to_numeric(other_cap, errors="coerce").reindex(panel.index)
        second = (other / basis).where(other >= float(smallest))
    events: Dict[str, List[Tuple[pd.Timestamp, float]]] = {}
    if split_events is not None and len(split_events):
        for day, ticker, ratio in split_events[["date", "ticker", "ratio"]].itertuples(index=False):
            events.setdefault(str(ticker), []).append((pd.Timestamp(day), float(ratio)))
    out = cap.copy()
    rows = []
    for ticker, mine in counts.groupby(level=1, sort=False):
        days = mine.index.get_level_values(0)
        s = pd.Series(mine.to_numpy(), index=days)
        o = None if second is None else pd.Series(second.loc[mine.index].to_numpy(), index=days)
        fixed, done = plausible_counts(s, o, events.get(str(ticker), ()), limit=limit)
        touched = (done != "").to_numpy()
        if not touched.any():
            continue
        out.loc[mine.index[touched]] = (fixed.to_numpy() * basis.loc[mine.index].to_numpy())[touched]
        for what in ("corrected", "carried"):
            hit = (done == what).to_numpy()
            if hit.any():
                factor = np.nanmax(np.abs(np.log((s / fixed).to_numpy()[hit]))) if what == "corrected" else 0.0
                rows.append({"ticker": str(ticker), "what": what, "first": days[hit][0], "last": days[hit][-1], "factor": float(np.exp(factor))})
    return out.rename(cap_col), pd.DataFrame(rows, columns=["ticker", "what", "first", "last", "factor"])
