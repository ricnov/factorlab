"""
Helpers shared by the price sources that serve raw (as traded) daily bars.

Yahoo hands over prices already restated for splits. Tiingo and Massive hand
over the bar as it traded plus the corporate actions, and the functions here
put those on the conventions of :data:`factorlab.data.sources.yahoo.PRICE_COLUMNS`
so that panels from the three sources can be stacked.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from factorlab.data.sources._meta import SharedList
from factorlab.data.sources.yahoo import PRICE_COLUMNS, _empty_panel, split_event_table
from factorlab.data.universe.point_in_time import PointInTimeUniverse, _ns_index

__all__ = [
    "RAW_BAR_COLUMNS",
    "clean_symbols",
    "is_cik_id",
    "split_factor_after",
    "total_return_close",
    "raw_bars_to_panel",
    "need_windows",
    "keep_needed_security",
    "set_split_events",
]

#: Columns of a raw daily frame: the bar as traded, the split ratio effective that day
#: (1.0 when none) and the cash dividend per share going ex that day (0.0 when none).
RAW_BAR_COLUMNS: List[str] = ["open", "high", "low", "close", "volume", "split_ratio", "dividend"]

Window = Tuple[pd.Timestamp, pd.Timestamp]


def clean_symbols(tickers: Iterable[Any]) -> List[str]:
    """Stripped, de-duplicated ticker strings, in the order given."""
    return list(dict.fromkeys(str(t).strip() for t in tickers if str(t).strip()))


def is_cik_id(asset_id: str) -> bool:
    """True for a bare 10-digit CIK: a company the SEC knows but that has no ticker today."""
    return asset_id.isdigit() and len(asset_id) == 10


def split_factor_after(split_ratio: pd.Series) -> pd.Series:
    """Product of the split ratios dated strictly after each row (1.0 on the last row)."""
    ratio = pd.to_numeric(split_ratio, errors="coerce").astype(float)
    ratio = ratio.where(ratio > 0.0, 1.0).fillna(1.0)
    log_ratio = np.log(ratio.to_numpy())
    return pd.Series(np.exp(log_ratio.sum() - np.cumsum(log_ratio)), index=split_ratio.index)


def total_return_close(close: pd.Series, dividends: pd.Series) -> pd.Series:
    """
    Dividend-adjusted close from a split-adjusted close and split-adjusted dividends.

    Every close before an ex-dividend date is scaled by
    ``close / (close + dividend)`` of that date, so that the return over the
    ex-date is exactly ``(close + dividend) / previous close - 1``: the
    dividend reinvested at the ex-date close, the definition CRSP and Tiingo
    use. (Yahoo scales by ``1 - dividend / previous close``; the two agree to
    about a hundredth of a basis point per dividend.) The last row is left
    equal to the close.
    """
    price = pd.to_numeric(close, errors="coerce").astype(float)
    cash = pd.to_numeric(dividends, errors="coerce").astype(float).fillna(0.0)
    usable = ((cash > 0.0) & (price > 0.0)).to_numpy()
    factor = np.where(usable, price.to_numpy() / (price.to_numpy() + cash.to_numpy()), 1.0)
    backwards = np.cumprod(factor[::-1])[::-1]  # product from each row to the end, itself included
    after = np.append(backwards[1:], 1.0)
    return price * after


def raw_bars_to_panel(frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Stack raw daily frames per ticker into a ``(date, ticker)`` panel with :data:`PRICE_COLUMNS`.

    Parameters
    ----------
    frames : mapping of ticker -> pd.DataFrame
        Each frame is indexed by date and holds :data:`RAW_BAR_COLUMNS`:
        prices and volume as traded, ``split_ratio`` (4.0 on the day a 4-for-1
        split takes effect, 1.0 otherwise) and ``dividend`` (cash per share on
        the ex-date, as paid). An optional ``adj_close`` column (adjusted for
        splits and dividends) is used as is; without it the adjustment is
        computed from the dividends.

    Returns
    -------
    pd.DataFrame
        ``open``, ``high``, ``low`` and ``close`` are restated for the splits
        in the frame (not for dividends), ``volume`` and ``dividends``
        likewise, ``splits`` holds the ratio on split days and 0.0 otherwise,
        and ``close * split_factor`` is the price that traded. A frame should
        run up to the download date, otherwise later splits are unknown and
        the split basis is that of its last row.
    """
    pieces = []
    for ticker, raw in frames.items():
        if raw is None or raw.empty:
            continue
        frame = raw.copy()
        frame.index = _ns_index(frame.index)
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        frame = frame[pd.to_numeric(frame["close"], errors="coerce").notna()]
        if frame.empty:
            continue
        if "split_ratio" in frame:
            ratio = pd.to_numeric(frame["split_ratio"], errors="coerce").astype(float)
            ratio = ratio.where(ratio > 0.0, 1.0).fillna(1.0)
        else:
            ratio = pd.Series(1.0, index=frame.index)
        after = split_factor_after(ratio)
        out = pd.DataFrame(index=frame.index)
        for column in ("open", "high", "low", "close"):
            out[column] = pd.to_numeric(frame[column], errors="coerce").astype(float) / after if column in frame else np.nan
        cash = pd.to_numeric(frame["dividend"], errors="coerce").astype(float).fillna(0.0) if "dividend" in frame else 0.0
        dividends = cash / after
        if "adj_close" in frame and pd.to_numeric(frame["adj_close"], errors="coerce").notna().any():
            out["adj_close"] = pd.to_numeric(frame["adj_close"], errors="coerce").astype(float)
        else:
            out["adj_close"] = total_return_close(out["close"], dividends)
        out["volume"] = pd.to_numeric(frame["volume"], errors="coerce").astype(float) * after if "volume" in frame else np.nan
        out["dividends"] = dividends
        out["splits"] = ratio.where(ratio != 1.0, 0.0)
        out["split_factor"] = after
        out.index = pd.MultiIndex.from_arrays([out.index, [str(ticker)] * len(out)], names=["date", "ticker"])
        pieces.append(out.reindex(columns=PRICE_COLUMNS))
    if not pieces:
        return _empty_panel()
    return pd.concat(pieces).sort_index()


def need_windows(
    ids: Iterable[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    universe: Optional[PointInTimeUniverse] = None,
) -> Dict[str, Window]:
    """
    For each id, the first and last date between ``start`` and ``end`` on which its prices are needed.

    With a point-in-time universe that is the span of the id's membership
    inside the window. Without one, with a survivor-only list, or for an id
    that was not a member inside the window, it is the whole window.
    """
    ids = [str(i) for i in ids]
    whole = {i: (start, end) for i in ids}
    if universe is None or universe.is_survivor_only:
        return whole
    table = universe.to_frame()
    table = table[table["id"].isin(set(ids))]
    lo = table["start"].fillna(start).clip(lower=start)
    # Membership intervals are half-open, so the last member day is the day before `end`.
    hi = (table["end"] - pd.Timedelta(days=1)).fillna(end).clip(upper=end)
    table = table.assign(_lo=lo, _hi=hi)
    table = table[table["_hi"] >= table["_lo"]]
    spans = table.groupby("id", sort=False).agg(lo=("_lo", "min"), hi=("_hi", "max"))
    whole.update({str(i): (row.lo, row.hi) for i, row in spans.iterrows()})
    return whole


def keep_needed_security(
    panel: pd.DataFrame,
    windows: Mapping[str, Window],
    max_gap_days: int = 45,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Drop the rows of a ticker that belong to a later holder of the same symbol.

    Exchanges hand a dead company's ticker to a new one, and a price source
    queried by ticker then returns the newcomer, or both in one series. For
    each ticker the series is cut wherever more than ``max_gap_days`` calendar
    days pass without a bar, and only the stretches that begin on or before
    the last date the ticker is needed are kept. A stretch that begins after
    that date is another security. Tickers without a window are left alone.

    Returns
    -------
    (panel, dropped)
        The cleaned panel, and the tickers that lost every row because none of
        their prices falls inside their window.
    """
    if panel.empty:
        return panel, []
    dates = _ns_index(panel.index.get_level_values(0)).to_numpy()
    tickers = panel.index.get_level_values(1).astype(str).to_numpy()
    order = np.lexsort((dates, tickers))
    d, t = dates[order], tickers[order]
    new_ticker = np.r_[True, t[1:] != t[:-1]]
    gap = np.r_[True, (d[1:] - d[:-1]) > np.timedelta64(int(max_gap_days), "D")]
    stretch = np.cumsum(new_ticker | gap)
    frame = pd.DataFrame({"ticker": t, "date": d, "stretch": stretch})
    spans = frame.groupby("stretch", sort=False).agg(ticker=("ticker", "first"), lo=("date", "min"), hi=("date", "max"))
    always = pd.Timestamp("1700-01-01"), pd.Timestamp("2200-01-01")
    need_lo = spans["ticker"].map(lambda k: windows.get(k, always)[0])
    need_hi = spans["ticker"].map(lambda k: windows.get(k, always)[1])
    # Keep a stretch that starts by the last needed date, provided the ticker has a price inside its window at all.
    inside = (spans["lo"] <= need_hi) & (spans["hi"] >= need_lo)
    has_inside = inside.groupby(spans["ticker"]).transform("any")
    keep_stretch = (spans["lo"] <= need_hi) & has_inside
    keep_sorted = keep_stretch.reindex(stretch).to_numpy()
    keep = np.empty(len(panel), dtype=bool)
    keep[order] = keep_sorted
    dropped = sorted(set(t) - set(t[keep_sorted]))
    return panel[keep], dropped


def set_split_events(panel: pd.DataFrame) -> None:
    """Store the splits seen in ``panel`` in ``attrs["split_events"]`` as ``(date, ticker, ratio)`` tuples."""
    events = split_event_table(panel)
    panel.attrs["split_events"] = SharedList(
        (d.strftime("%Y-%m-%d"), t, float(r)) for d, t, r in events.itertuples(index=False, name=None)
    )
