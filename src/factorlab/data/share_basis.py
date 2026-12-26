"""
Which entries of a split list change the number of shares, and which only the price.

A price source restates old prices for every event after which one share is worth less for a reason that is
not a loss: a share split, and a spin-off. North American listings at Yahoo Finance (and most of them at
Massive) carry both in the same "splits" column. When General Electric handed out GE Vernova on 2 April 2024
the column says 1.253, the ratio by which older prices were divided. Nobody's number of shares changed. A
share count that is multiplied by such a ratio is wrong, and so is every market value, share issuance or
turnover built on it.

An event therefore has two numbers, which CRSP also keeps apart (as the factor to adjust prices and the factor
to adjust shares outstanding):

``ratio``
    What older prices were divided by. ``split_factor`` is the product of these after each date.
``share_ratio``
    What one share became: 4 after a 4-for-1 split, 1 after a spin-off. ``share_factor`` is the product of
    these after each date.

:func:`share_split_events` settles the second number, in this order:

1. what the caller says, in a ``share_ratio`` column of the events;
2. outside North America the whole ratio, because Yahoo lists no spin-off there: the odd ratios of those
   exchanges are bonus issues (Air Liquide, 11 for 10), stock dividends and consolidations;
3. a ratio that a split has: ``n`` for 1, 1 for ``n``, or a fraction such as 3 for 2 or 4 for 5;
4. :data:`KNOWN_SHARE_RATIOS`, events checked against the company's own announcement;
5. the share counts filed before and after the event, where they fit one reading and no other (what other splits
   between the two counts did is taken out first);
6. otherwise a ratio above one is a spin-off (a spin-off can only lower the price), and a ratio below one is
   taken as it is. The second is a guess: a reverse split on the day of a spin-off is listed as ONE ratio
   (Honeywell, 29 June 2026: 0.9535 for a 1-for-2 reverse split and the spin-off of Honeywell Aerospace).

Step 5 reads a filing that comes after the event. It decides between a few terms that were announced before
the event took place and changes nothing else, but a panel that ends before that filing can read the event
differently from one that ends after it.
"""
from __future__ import annotations

import warnings
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "KNOWN_SHARE_RATIOS",
    "is_share_split",
    "lists_spin_offs",
    "share_ratio",
    "share_split_events",
    "filed_share_counts",
    "split_product_after",
    "spin_off_product_after",
    "add_share_factor",
    "share_split_table",
    "spin_off_table",
    "spin_offs_so_far",
]

#: ``(ticker, date) -> (listed ratio, what one share became)`` for listed ratios that hold more than one event or have
#: no simple form. From the companies' announcements, and in line with the share counts of their next filings. An
#: entry applies to its listed ratio alone: a source that lists the parts of the event one by one needs none.
KNOWN_SHARE_RATIOS: Dict[Tuple[str, str], Tuple[float, float]] = {
    ("LDOS", "2013-09-30"): (0.405, 1.0 / 4.0),      # 1-for-4 reverse split, spin-off of the new SAIC
    ("WTW", "2016-01-05"): (0.3775, 0.3775),         # Willis consolidated 2.6490 to 1 in the merger with Towers Watson
    ("JCI", "2016-09-06"): (0.955, 0.955),           # Tyco consolidated 0.955 to 1 in the merger with Johnson Controls
    ("HLT", "2017-01-04"): (0.4873, 1.0 / 3.0),      # 1-for-3 reverse split, spin-offs of Park and Hilton Grand Vacations
    ("DD", "2019-06-03"): (0.4725, 1.0 / 3.0),       # 1-for-3 reverse split, spin-off of Corteva
    ("HON", "2026-06-29"): (0.9535, 1.0 / 2.0),      # 1-for-2 reverse split, spin-off of Honeywell Aerospace
}

#: Suffixes of symbols whose spin-offs are listed as splits: Yahoo's Canadian exchanges, and the letters of US share
#: classes written with a dot (``BRK.B``; Yahoo itself writes a dash). US symbols have no exchange suffix.
_NORTH_AMERICA = frozenset({"TO", "V", "NE", "CN", "A", "B", "C", "K"})

_EVENT_COLUMNS = ["date", "ticker", "ratio", "share_ratio", "source"]
_WHOLE_TOLERANCE = 1.5e-3      # Alphabet's 2 for 1 of 2014 is listed as 1.998
_FRACTION_TOLERANCE = 2e-4
_KNOWN_TOLERANCE = 1e-2
_COUNT_DAYS = 200              # a share count further than this from the event says nothing about it
_COUNT_TOLERANCE = 0.05        # of its logarithm: what issues and buybacks between two filings may add


# ------------------------------------------------------------------------------------------------ one event
def is_share_split(ratio: float) -> bool:
    """
    Whether a ratio is one that a share split has.

    ``n`` for 1 and 1 for ``n`` within 0.15%, or below 3 a fraction with a denominator of at most 4 within
    0.02% (3 for 2, 5 for 4) or its reverse (2 for 3, 4 for 5). The ratios of spin-offs are quotients of two
    prices and miss these values.
    """
    ratio = float(ratio)
    if not np.isfinite(ratio) or ratio <= 0.0:
        return False
    if abs(ratio - 1.0) < 1e-12:
        return True
    whole = ratio if ratio > 1.0 else 1.0 / ratio
    if round(whole) >= 2 and abs(whole / round(whole) - 1.0) <= _WHOLE_TOLERANCE:
        return True
    return whole < 3.0 and any(
        round(whole * m) > m and abs(whole * m / round(whole * m) - 1.0) <= _FRACTION_TOLERANCE for m in (2, 3, 4)
    )


def lists_spin_offs(ticker: Any) -> bool:
    """
    Whether Yahoo lists spin-offs of this symbol as splits: true for symbols without an exchange suffix (United
    States) and for Canada. A share class may be written with a dash as at Yahoo (``BRK-B``) or a dot (``BRK.B``).
    """
    _, dot, suffix = str(ticker).rpartition(".")
    return not dot or suffix.upper() in _NORTH_AMERICA


def _settle(ratio: float, ticker: Any, date: Any) -> Tuple[float, str]:
    """Steps 2, 3, 4 and 6 of the module's list: the share ratio and what it rests on."""
    if not lists_spin_offs(ticker):
        return ratio, "exchange"
    if is_share_split(ratio):
        return ratio, "ratio"
    day = date.to_timestamp() if isinstance(date, pd.Period) else date
    known = KNOWN_SHARE_RATIOS.get((str(ticker), f"{pd.Timestamp(day):%Y-%m-%d}")) if day is not None else None
    if known is not None and abs(ratio / known[0] - 1.0) <= _KNOWN_TOLERANCE:
        return known[1], "known"
    return (1.0, "spin-off") if ratio > 1.0 else (ratio, "assumed")


def share_ratio(ratio: float, ticker: Any = "", date: Any = None) -> float:
    """
    What one share became in an event listed with ``ratio``: the ratio itself for a split, 1 for a spin-off.

    Uses the ratio, the symbol and :data:`KNOWN_SHARE_RATIOS`, no filing: the answer is the same on every day.
    """
    return _settle(float(ratio), ticker, date)[0]


def _from_counts(ratio: float, before: float, after: float) -> Optional[float]:
    """
    The share ratio that two share counts on either side of an event show, or None when they do not decide.

    The readings are: no change, the listed ratio, and a whole split next to a spin-off (1 for ``n`` or ``n``
    for 1, with the rest of the ratio above one). The nearest is taken if the counts are within 5% of it and
    at most a quarter of the way to the next one.
    """
    if not (np.isfinite(before) and np.isfinite(after) and before > 0.0 and after > 0.0):
        return None
    if ratio > 1.0:
        whole = [float(n) for n in range(2, min(int(ratio), 60) + 1)]
    else:
        whole = [1.0 / n for n in range(2, 61) if ratio * n >= 1.0]
    readings = np.array([1.0, ratio, *whole])
    distance = np.abs(np.log(after / before) - np.log(readings))
    best = int(np.argmin(distance))
    apart = np.abs(np.log(readings / readings[best]))
    apart = apart[apart > 1e-3]
    limit = min(_COUNT_TOLERANCE, 0.25 * float(apart.min())) if apart.size else _COUNT_TOLERANCE
    return float(readings[best]) if distance[best] <= limit else None


# ------------------------------------------------------------------------------------------- a list of events
def _calendar_days(dates: pd.Series) -> pd.Series:
    """Dates of any kind as ``datetime64[ns]`` without a time zone (the local calendar day is kept)."""
    if not len(dates):
        return pd.Series(dtype="datetime64[ns]")
    days = pd.to_datetime(dates, errors="coerce")
    if getattr(days.dt, "tz", None) is not None:
        days = days.dt.tz_localize(None)
    return days.dt.as_unit("ns")


def _event_frame(split_events: Any) -> pd.DataFrame:
    """
    Split events as a ``date, ticker, ratio, share_ratio, source`` frame. Accepts a frame with the first three
    columns (the others are optional) or an iterable of ``(date, ticker, ratio)`` tuples.
    """
    if isinstance(split_events, pd.DataFrame):
        absent = [c for c in _EVENT_COLUMNS[:3] if c not in split_events.columns]
        if absent and len(split_events):
            raise KeyError(f"split_events has no column(s) {absent}; it needs 'date', 'ticker' and 'ratio'.")
        frame = split_events.reindex(columns=_EVENT_COLUMNS)
    else:
        rows = [] if split_events is None else [tuple(row) for row in split_events]
        frame = pd.DataFrame([row[:4] for row in rows], columns=_EVENT_COLUMNS[: max((min(len(r), 4) for r in rows), default=4)])
        frame = frame.reindex(columns=_EVENT_COLUMNS)
    frame = frame.reset_index(drop=True)
    frame["date"] = _calendar_days(frame["date"])
    frame["ticker"] = frame["ticker"].astype(str)
    for column in ("ratio", "share_ratio"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    frame["source"] = frame["source"].astype(object)
    return frame


def _counts_of(counts: pd.DataFrame, tickers: pd.Series):
    """``(ticker, its share counts by date)`` for the tickers asked about."""
    filed = pd.DataFrame({"ticker": counts["ticker"].astype(str).to_numpy(), "date": _calendar_days(counts["date"]).to_numpy(),
                          "shares": pd.to_numeric(counts["shares"], errors="coerce").to_numpy(dtype=float)})
    filed = filed[filed["ticker"].isin(set(tickers)) & filed["date"].notna() & (filed["shares"] > 0.0)]
    return filed.groupby("ticker")


def _shown_by_counts(events: pd.DataFrame, row: int, filed: pd.DataFrame) -> Optional[float]:
    """What the last count before event ``row`` and the first one after it say about it, or None."""
    day, ticker, ratio = events.at[row, "date"], events.at[row, "ticker"], float(events.at[row, "ratio"])
    near = filed[(filed["date"] - day).abs() <= pd.Timedelta(days=_COUNT_DAYS)]
    earlier, later = near[near["date"] < day], near[near["date"] >= day]
    if not len(earlier) or not len(later):
        return None
    before, after = earlier.loc[earlier["date"].idxmax()], later.loc[later["date"].idxmin()]
    others = events[(events["ticker"] == ticker) & (events["date"] > before["date"]) & (events["date"] <= after["date"])].drop(index=row)
    if (others["source"] == "assumed").any():
        return None
    return _from_counts(ratio, float(before["shares"]) * float(others["share_ratio"].prod()), float(after["shares"]))


def share_split_events(split_events: Any, counts: Optional[pd.DataFrame] = None, warn: bool = False) -> pd.DataFrame:
    """
    Settle for each entry of a split list what one share became (see the module's text for the order).

    Parameters
    ----------
    split_events : pd.DataFrame or iterable of tuples
        ``date``, ``ticker``, ``ratio`` and optionally ``share_ratio``. A ``share_ratio`` that is given is kept.
    counts : pd.DataFrame, optional
        Share counts as filed, one row per count, with the columns ``ticker``, ``date`` (the date of the
        count, not of the filing) and ``shares``. Read only for an entry whose ratio does not settle it.
    warn : bool
        Warn about ratios below one that nothing settles.

    Returns
    -------
    pd.DataFrame
        ``date``, ``ticker``, ``ratio``, ``share_ratio`` and ``source``: ``given``, ``exchange``, ``ratio``,
        ``known``, ``counts``, ``spin-off`` (a ratio above one that is no split) or ``assumed`` (a ratio below
        one, taken as it is). Entries without a date or a positive ratio are dropped.
    """
    events = _event_frame(split_events)
    events = events[events["date"].notna() & (events["ratio"] > 0.0)].reset_index(drop=True)
    shares, sources, asked = [], [], []
    for row in events.itertuples():
        if row.share_ratio > 0.0:
            shares.append(row.share_ratio)
            sources.append(row.source if isinstance(row.source, str) else "given")
            continue
        value, source = _settle(row.ratio, row.ticker, row.date)
        shares.append(value)
        sources.append(source)
        if source in ("spin-off", "assumed"):
            asked.append(row.Index)
    events["share_ratio"] = np.asarray(shares, dtype=float)
    events["source"] = pd.Series(sources, dtype=object)
    if asked and counts is not None and len(counts):
        shown = {row: _shown_by_counts(events, row, filed) for ticker, filed in _counts_of(counts, events.loc[asked, "ticker"])
                 for row in asked if events.at[row, "ticker"] == ticker}
        for row, value in shown.items():
            if value is not None:
                events.loc[row, ["share_ratio", "source"]] = [value, "counts"]
    guessed = [f"{row.ticker} {row.date:%Y-%m-%d} ({row.ratio:.4g})" for row in events.loc[asked].itertuples()
               if row.source == "assumed"]
    if warn and guessed:
        warnings.warn(
            f"{len(guessed)} reverse split(s) could hide a spin-off on the same day: {', '.join(guessed[:10])}"
            f"{', ...' if len(guessed) > 10 else ''}. The share count is taken to change by the whole ratio, which "
            "overstates the market value until the next filing if it did not. A 'share_ratio' column in "
            "split_events settles it.",
            UserWarning, stacklevel=3,
        )
    return events


def filed_share_counts(panel: pd.DataFrame, shares_col: str = "shares_outstanding") -> Optional[pd.DataFrame]:
    """The share counts of a ``(date, ticker)`` panel with the date each refers to (``<shares_col>_period_end``)."""
    asof_col = f"{shares_col}_period_end"
    if shares_col not in panel.columns or asof_col not in panel.columns:
        return None
    counts = pd.DataFrame({
        "ticker": panel.index.get_level_values(1).astype(str),
        "date": pd.to_datetime(panel[asof_col], errors="coerce").to_numpy(),
        "shares": pd.to_numeric(panel[shares_col], errors="coerce").to_numpy(dtype=float),
    })
    # the first value known for a date: a later filing can restate an old count for a split
    return counts[counts["date"].notna() & (counts["shares"] > 0.0)].drop_duplicates(["ticker", "date"], keep="first")


# ------------------------------------------------------------------------------------------------ products
def split_product_after(split_events: Any, tickers: Iterable[Any], dates: Any, column: str = "ratio") -> np.ndarray:
    """For each ``(ticker, date)``: the product of that ticker's ``column`` over the events after the date (NaN without a date)."""
    tickers = np.asarray(tickers)
    stamps = np.asarray(dates).astype("datetime64[ns]")
    out = np.ones(len(tickers), dtype=float)
    events = _event_frame(split_events)
    if events.empty:
        return out
    events = events.dropna(subset=["date", column])
    events = events[events[column] > 0.0].sort_values(["ticker", "date"], kind="mergesort")
    positions = pd.Series(np.arange(len(tickers))).groupby(tickers).indices
    for ticker, group in events.groupby("ticker", sort=False):
        rows = positions.get(str(ticker))
        if rows is None or len(rows) == 0:
            continue
        when = group["date"].to_numpy().astype("datetime64[ns]")
        suffix = np.append(np.cumprod(group[column].to_numpy(dtype=float)[::-1])[::-1], 1.0)
        asked = stamps[rows]
        position = np.searchsorted(when, asked, side="right")
        out[rows] = np.where(np.isnat(asked), np.nan, suffix[position])
    return out


def spin_off_product_after(events: pd.DataFrame, tickers: Iterable[Any], dates: Any) -> np.ndarray:
    """
    For each ``(ticker, date)``: the product of ``ratio / share_ratio`` over the ticker's events after the date.

    A split-adjusted price times this number is the traded price restated for share splits alone, which is the
    price that belongs with a share count. Exactly one where no spin-off follows. ``events`` come from
    :func:`share_split_events`.
    """
    price_only = events[(events["ratio"] / events["share_ratio"] - 1.0).abs() > 1e-9]
    return split_product_after(price_only.assign(ratio=price_only["ratio"] / price_only["share_ratio"]), tickers, dates)


def add_share_factor(panel: pd.DataFrame, split_events: Any = None, splits_col: str = "splits") -> pd.DataFrame:
    """
    Add ``share_factor``: what one share of each date has become today through share splits.

    It equals ``split_factor`` except before a spin-off, whose ratio it leaves out. Shares counted on a date
    times the ``share_factor`` of that date are shares of today. ``split_events`` default to the panel's
    ``splits`` column, and without one to the steps of its ``split_factor``; pass the result of
    :func:`share_split_events` to use filed share counts. An event after the panel's last row counts if
    ``split_factor`` holds it. Like ``split_factor`` it is right when the panel runs up to the download date.
    """
    out = panel.copy()
    if split_events is None:
        if splits_col in panel.columns:
            listed = pd.to_numeric(panel[splits_col], errors="coerce")
        elif "split_factor" in panel.columns:
            factor = panel["split_factor"].astype(float).sort_index()
            listed = (factor.groupby(level=1).shift(1) / factor).where(lambda step: (step - 1.0).abs() > 1e-6)
        else:
            listed = pd.Series(dtype=float)
        listed = listed[listed > 0.0]
        split_events = pd.DataFrame({
            "date": listed.index.get_level_values(0) if len(listed) else pd.Series(dtype="datetime64[ns]"),
            "ticker": listed.index.get_level_values(1) if len(listed) else pd.Series(dtype=object),
            "ratio": listed.to_numpy(dtype=float),
        })
    events = share_split_events(split_events)
    tickers = panel.index.get_level_values(1).astype(str).to_numpy()
    dates = pd.DatetimeIndex(panel.index.get_level_values(0)).to_numpy()
    if "split_factor" in panel.columns:
        out["share_factor"] = panel["split_factor"].astype(float) / spin_off_product_after(events, tickers, dates)
        last = pd.Series(dates).groupby(tickers).transform("max").to_numpy()
        later = spin_off_product_after(events, tickers, last)
        if (later != 1.0).any():
            # a spin-off after the panel's last row: take back what the panel's own factor does not hold
            at_last = pd.Series(np.where(dates == last, panel["split_factor"].astype(float), np.nan)).groupby(tickers).transform("max")
            held = np.isclose(at_last, split_product_after(events, tickers, last), rtol=1e-6)
            out["share_factor"] = out["share_factor"] * np.where(held, 1.0, later)
    else:
        out["share_factor"] = split_product_after(events, tickers, dates, column="share_ratio")
    return out


# ------------------------------------------------------------------------------------ dates x tickers tables
def _table_events(splits: pd.DataFrame, warn: bool = False) -> pd.DataFrame:
    index = pd.DatetimeIndex(splits.index)
    index = index.tz_localize(None) if index.tz is not None else index
    rows = [
        (index[i], str(ticker), float(value))
        for ticker, column in ((c, pd.to_numeric(splits[c], errors="coerce").to_numpy(dtype=float)) for c in splits.columns)
        for i, value in zip(np.flatnonzero(column > 0.0), column[column > 0.0])
    ]
    return share_split_events(pd.DataFrame(rows, columns=["date", "ticker", "ratio"]), warn=warn)


def share_split_table(splits: pd.DataFrame) -> pd.DataFrame:
    """
    A ``dates x tickers`` table of split ratios (Yahoo's ``Stock Splits``) with each ratio replaced by what one
    share became. The entry of a spin-off becomes 1. By the rule alone: no filed share counts are read.
    """
    out = splits.astype(float).copy()
    values = out.to_numpy(copy=True)
    index = pd.DatetimeIndex(splits.index)
    for i, j in zip(*np.nonzero(values > 0.0)):
        values[i, j] = share_ratio(values[i, j], splits.columns[j], index[i])
    return pd.DataFrame(values, index=splits.index, columns=splits.columns)


def spin_off_table(splits: pd.DataFrame, dates: Sequence[Any], warn: bool = False) -> pd.DataFrame:
    """
    :func:`spin_off_product_after` for a ``dates x tickers`` table of split ratios, on the given dates: multiply
    Yahoo's ``Close`` by it before multiplying by a share count. ``warn`` as in :func:`share_split_events`.
    """
    events = _table_events(splits, warn=warn)
    days = pd.DatetimeIndex(dates)
    plain = days.tz_localize(None) if days.tz is not None else days
    return pd.DataFrame(
        {ticker: spin_off_product_after(events, np.full(len(days), str(ticker)), plain.to_numpy()) for ticker in splits.columns},
        index=days, columns=splits.columns, dtype=float,
    )


def spin_offs_so_far(split_factor: np.ndarray, tickers: Sequence[Any], dates: Sequence[Any],
                     share_factor: Optional[np.ndarray] = None) -> np.ndarray:
    """
    The product of ``ratio / share_ratio`` over the events up to each row, from the factor columns of a panel.

    ``split_factor`` is a ``dates x tickers`` array without gaps after a stock's first row. The product times
    ``split_factor`` is ``share_factor`` up to a constant per stock, and a row of it does not depend on later
    rows. By the rule alone: no filed share counts are read. ``share_factor``, an array of the same shape, says
    it for the stocks that have one; the rule is then left for the others (a panel joined with one of an older
    version, which has no such column).
    """
    factor = np.asarray(split_factor, dtype=float)
    step = np.ones(factor.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        step[1:] = factor[:-1] / factor[1:]
    step = np.where(np.isfinite(step) & (np.abs(step - 1.0) > 1e-6), step, 1.0)
    said = np.zeros(factor.shape[1], dtype=bool) if share_factor is None else np.isfinite(share_factor).any(axis=0)
    for row, col in zip(*np.nonzero((step != 1.0) & ~said)):
        step[row, col] /= share_ratio(step[row, col], tickers[col], dates[row])
    out = np.cumprod(np.where(np.abs(step - 1.0) > 1e-6, step, 1.0), axis=0)
    if said.any():
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, said] = np.asarray(share_factor, dtype=float)[:, said] / factor[:, said]
    return out
