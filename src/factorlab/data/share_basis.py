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
   taken as it is. Both are guesses. A split that few companies choose (6 for 5, 7 for 2) and a small stock
   dividend look like a spin-off. A reverse split on the day of a spin-off is listed as ONE ratio (Honeywell,
   29 June 2026: 0.9535 for a 1-for-2 reverse split and the spin-off of Honeywell Aerospace), which can lie above
   one when the spin-off is the larger part. And a reverse split can make good a stock dividend that is not
   listed (SL Green, January 2021 and 2022).

Step 5 reads a filing that comes after the event. It decides between a few terms that were announced before
the event took place and changes nothing else, but a panel that ends before that filing can read the event
differently from one that ends after it. The shares of a stock dividend are issued weeks after the day it is
listed on, so a count dated in between shows no change and speaks for a spin-off (Iron Mountain, September 2014,
is in the table for this reason).

Which splits a reported count holds is a question of its own. Accounts released after a split state every share
count on the new basis, those of a period that ended before the split too (SEC Staff Accounting Bulletin
Topic 4.C; ASC 260-10-55-12 for averages): Sherwin-Williams split 3 for 1 on 1 April 2021, and the count of
31 March in the report of 28 April has the new shares. The count on the cover of a filing is that of a day shortly
before it. :func:`reported_split_product` reads each by its rule and checks the reading against the report before.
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
    "listed_split_events",
    "split_table_events",
    "split_product_after",
    "reported_split_product",
    "spin_off_product_after",
    "add_share_factor",
    "share_split_table",
    "spin_off_table",
    "spin_offs_so_far",
]

#: ``(ticker, date) -> (listed ratio, what one share became)`` for listed ratios that hold more than one event or have
#: no simple form. From the companies' announcements, and in line with the share counts of their next filings. An
#: entry applies to its listed ratio alone: a source that lists the parts of the event one by one needs none. The
#: last group are special dividends paid in shares: listed as a ratio above one, or not listed and made good by a
#: reverse split of the same size, which alone is in the list and left the number of shares where it was.
KNOWN_SHARE_RATIOS: Dict[Tuple[str, str], Tuple[float, float]] = {
    ("LDOS", "2013-09-30"): (0.405, 1.0 / 4.0),      # 1-for-4 reverse split, spin-off of the new SAIC
    ("WTW", "2016-01-05"): (0.3775, 0.3775),         # Willis consolidated 2.6490 to 1 in the merger with Towers Watson
    ("JCI", "2016-09-06"): (0.955, 0.955),           # Tyco consolidated 0.955 to 1 in the merger with Johnson Controls
    ("HLT", "2017-01-04"): (0.4873, 1.0 / 3.0),      # 1-for-3 reverse split, spin-offs of Park and Hilton Grand Vacations
    ("DD", "2019-06-03"): (0.4725, 1.0 / 3.0),       # 1-for-3 reverse split, spin-off of Corteva
    ("HON", "2026-06-29"): (0.9535, 1.0 / 2.0),      # 1-for-2 reverse split, spin-off of Honeywell Aerospace
    ("IRM", "2014-09-26"): (1.082, 1.082),           # special dividend, four fifths of it in 15.75 million new shares
    ("AIV", "2020-12-01"): (0.807, 1.0),             # special dividend paid in shares, 1-for-1.23821 reverse split
    ("SLG", "2021-01-21"): (0.971, 1.0),             # special dividend paid in shares, 1-for-1.02918 reverse split
    ("SLG", "2022-01-24"): (0.970, 1.0),             # special dividend paid in shares, 1-for-1.03060 reverse split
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

    The readings are: no change, the listed ratio, and a whole split next to a spin-off (``n`` for 1 or 1 for
    ``n``, with the rest of the ratio at or above one). The nearest is taken if the counts are within 5% of it and
    at most a quarter of the way to the next one.
    """
    if not (np.isfinite(before) and np.isfinite(after) and before > 0.0 and after > 0.0):
        return None
    whole = [float(n) for n in range(2, min(int(ratio), 60) + 1)] + [1.0 / n for n in range(2, 61) if ratio * n >= 1.0]
    readings = np.array([1.0, ratio, *whole])
    distance = np.abs(np.log(after / before) - np.log(readings))
    best = int(np.argmin(distance))
    apart = np.abs(np.log(readings / readings[best]))
    apart = apart[apart > 1e-3]
    limit = min(_COUNT_TOLERANCE, 0.25 * float(apart.min())) if apart.size else _COUNT_TOLERANCE
    return float(readings[best]) if distance[best] <= limit else None


# ------------------------------------------------------------------------------------------- a list of events
def _one_day(date: Any) -> Any:
    """One date of any kind as a Timestamp without a time zone (``NaT`` when it cannot be read)."""
    stamp = pd.to_datetime(date.to_timestamp() if isinstance(date, pd.Period) else date, errors="coerce")
    if stamp is pd.NaT or stamp is None or stamp.tzinfo is None:
        return pd.NaT if stamp is None else stamp
    utc = str(stamp.tzinfo).upper() == "UTC"
    return stamp.tz_localize(None) + (pd.Timedelta(hours=12) if utc and stamp != stamp.normalize() else pd.Timedelta(0))


def calendar_days(dates: Any) -> pd.Series:
    """
    Dates of any kind (strings, stamps, periods, more than one time zone) as days: midnight, ``datetime64[ns]``, no zone.

    A stamp with a time zone keeps its local day. One in UTC with a time of day is read as the midnight of an
    exchange that was converted to UTC, as pandas does when it joins the split lists of two exchanges (New York
    04:00, Paris 22:00 of the day before), and goes to the nearest midnight.
    """
    dates = dates if isinstance(dates, pd.Series) else pd.Series(dates)
    if not len(dates):
        return pd.Series(dtype="datetime64[ns]")
    if isinstance(dates.dtype, pd.PeriodDtype):
        dates = dates.dt.to_timestamp()
    elif not pd.api.types.is_datetime64_any_dtype(dates):
        days = None
        if pd.api.types.infer_dtype(dates, skipna=True) in ("string", "date", "empty"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                try:
                    days = pd.to_datetime(dates, errors="coerce")
                except ValueError:               # text with more than one offset: pandas 3 raises, pandas 2 leaves objects
                    pass
        if days is None or not pd.api.types.is_datetime64_any_dtype(days) or (days.isna() & dates.notna()).any():
            # one by one: more than one kind, zone or format
            days = pd.Series(pd.DatetimeIndex([_one_day(date) for date in dates]), index=dates.index)
        dates = days
    days = pd.to_datetime(dates, errors="coerce")
    zone = getattr(days.dt, "tz", None)
    if zone is not None:
        days = days.dt.tz_localize(None)
        if str(zone).upper() == "UTC":
            days = days.where(days == days.dt.normalize(), days + pd.Timedelta(hours=12))
    return days.dt.normalize().dt.as_unit("ns")


def event_days(index: Any) -> pd.DatetimeIndex:
    """The dates of a split table as days without a time zone (see :func:`calendar_days`)."""
    return pd.DatetimeIndex(calendar_days(pd.Series(index)))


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
    days = calendar_days(frame["date"])
    unread = frame["date"].notna() & days.isna().to_numpy() if len(frame) else pd.Series(dtype=bool)
    if unread.any():
        raise ValueError(f"split_events has {int(unread.sum())} date(s) that cannot be read, such as {frame['date'][unread].iloc[0]!r}.")
    frame["date"] = days
    frame["ticker"] = frame["ticker"].astype(str)
    for column in ("ratio", "share_ratio"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    frame["source"] = frame["source"].astype(object)
    return frame


def _counts_of(counts: pd.DataFrame, tickers: pd.Series):
    """``(ticker, its share counts by date)`` for the tickers asked about."""
    filed = pd.DataFrame({"ticker": counts["ticker"].astype(str).to_numpy(), "date": calendar_days(counts["date"]).to_numpy(),
                          "shares": pd.to_numeric(counts["shares"], errors="coerce").to_numpy(dtype=float),
                          "restated": counts["restated"].astype(bool).to_numpy() if "restated" in counts.columns else False,
                          "known": calendar_days(counts["known"]).to_numpy() if "known" in counts.columns else pd.NaT})
    filed = filed[filed["ticker"].isin(set(tickers)) & filed["date"].notna() & (filed["shares"] > 0.0)]
    return filed.groupby("ticker")


def _shown_by_counts(events: pd.DataFrame, row: int, filed: pd.DataFrame) -> Optional[float]:
    """What the last count before event ``row`` and the first one after it say about it, or None where they do not fit."""
    day, ticker, ratio = events.at[row, "date"], events.at[row, "ticker"], float(events.at[row, "ratio"])
    near = filed[(filed["date"] - day).abs() <= pd.Timedelta(days=_COUNT_DAYS)]
    earlier, later = near[near["date"] < day], near[near["date"] >= day]
    if not len(earlier) or not len(later):
        return None
    own = events[events["ticker"] == ticker]
    after = later.loc[later["date"].idxmin()]
    until = own[(own["date"] > after["date"]) & (own["date"] <= after["known"])]

    def compared(before: pd.Series, may_hold_it: bool) -> Optional[float]:
        others = own[(own["date"] > before["date"]) & (own["date"] <= after["date"])].drop(index=row)
        held = others if may_hold_it else others[others["date"] <= before["known"]]
        if (others["source"] == "assumed").any() or (held["share_ratio"] != 1.0).any() or (until["share_ratio"] != 1.0).any():
            return None                          # what the counts hold is not known
        shown = _from_counts(ratio, float(before["shares"]) * float(others["share_ratio"].prod()), float(after["shares"]))
        if shown == 1.0:
            # a count that may have been restated for the event itself can show a change, and never that there was none
            return None if may_hold_it else shown
        # with a second event of an unsettled kind between the two counts, a change can belong to either
        return None if (others["source"] == "spin-off").any() else shown

    # a count that was public before the event cannot hold it; one of an earlier date that was published after it may
    without = np.where(earlier["known"].isna(), ~earlier["restated"], earlier["known"] < day).astype(bool)
    for counts, may_hold_it in ((earlier[without], False), (earlier[~without], True)):
        if len(counts):
            shown = compared(counts.loc[counts["date"].idxmax()], may_hold_it)
            if shown is not None:
                return shown
    return None


def share_split_events(split_events: Any, counts: Optional[pd.DataFrame] = None, warn: bool = False) -> pd.DataFrame:
    """
    Settle for each entry of a split list what one share became (see the module's text for the order).

    Parameters
    ----------
    split_events : pd.DataFrame or iterable of tuples
        ``date``, ``ticker``, ``ratio`` and optionally ``share_ratio``. A ``share_ratio`` that is given is kept.
    counts : pd.DataFrame, optional
        Share counts as filed, one row per count, with the columns ``ticker``, ``date`` (the date of the
        count, not of the filing) and ``shares``. Read only for an entry whose ratio does not settle it. The
        date a count became public goes into the optional column ``known``: a count published after the event
        may hold it already. Where that is missing, a true ``restated`` (optional too) marks a count that the
        source may have restated for later splits. After such a count a change is evidence, no change is none.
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
    if warn:
        _warn_about_guesses(
            events.loc[asked],          # not again for events that were settled before
            "The market value is too high until the next filing if a spin-off is hidden in the ratio, and too low if "
            "the reverse split made good a stock dividend. A 'share_ratio' column in split_events settles it.",
        )
    return events


def _warn_about_guesses(events: pd.DataFrame, consequence: str) -> None:
    """One warning for the reverse splits whose whole ratio is taken for the share ratio, and what that can do."""
    guessed = [f"{row.ticker} {row.date:%Y-%m-%d} ({row.ratio:.4g})" for row in events[events["source"] == "assumed"].itertuples()]
    if guessed:
        warnings.warn(
            f"{len(guessed)} reverse split(s) of an unusual size: {', '.join(guessed[:10])}"
            f"{', ...' if len(guessed) > 10 else ''}. The share count is taken to change by the whole ratio. {consequence}",
            UserWarning, stacklevel=4,
        )


def filed_share_counts(panel: pd.DataFrame, shares_col: str = "shares_outstanding",
                       fallback_shares_col: Optional[str] = "weighted_shares") -> Optional[pd.DataFrame]:
    """
    The share counts of a ``(date, ticker)`` panel, for :func:`share_split_events`.

    Each has the date it refers to (``<shares_col>_period_end``) and the date it was ``known``: its filing date
    (``<shares_col>_filed``), without that column the first row that shows it, or its own date where that is the
    first row of the ticker. ``fallback_shares_col`` is read for the tickers without any count in ``shares_col``;
    the two are never mixed for one ticker.
    """
    tickers = panel.index.get_level_values(1).astype(str)
    rows = calendar_days(panel.index.get_level_values(0)).to_numpy()
    starts = pd.Series(rows).groupby(np.asarray(tickers)).transform("min").to_numpy()

    def of(column: Optional[str]) -> Optional[pd.DataFrame]:
        if not column or column not in panel.columns or f"{column}_period_end" not in panel.columns:
            return None
        counted = calendar_days(panel[f"{column}_period_end"]).to_numpy()
        # a count that is there on a stock's first row was not seen arriving: its own date is the better guide
        known = np.where(rows > starts, rows, counted)
        if f"{column}_filed" in panel.columns:
            filed = calendar_days(panel[f"{column}_filed"]).to_numpy()
            known = np.where(np.isnat(filed), known, filed)
        counts = pd.DataFrame({"ticker": tickers, "date": counted, "row": rows, "known": known,
                               "shares": pd.to_numeric(panel[column], errors="coerce").to_numpy(dtype=float)})
        # the first value known for a date: a later filing can restate an old count for a split
        counts = counts[counts["date"].notna() & (counts["shares"] > 0.0)].sort_values("row", kind="mergesort")
        return counts.drop_duplicates(["ticker", "date"], keep="first").drop(columns="row")

    filed, stand_in = of(shares_col), of(fallback_shares_col)
    if filed is None or stand_in is None:
        return stand_in if filed is None else filed
    return pd.concat([filed, stand_in[~stand_in["ticker"].isin(set(filed["ticker"]))]], ignore_index=True)


def listed_split_events(panel: pd.DataFrame, splits_col: str = "splits") -> pd.DataFrame:
    """
    The split list of a ``(date, ticker)`` price panel as a ``date, ticker, ratio`` frame: its ``splits_col``
    column, and without one the steps of its ``split_factor``.
    """
    if splits_col in panel.columns:
        listed = pd.to_numeric(panel[splits_col], errors="coerce")
    elif "split_factor" in panel.columns:
        factor = panel["split_factor"].astype(float).sort_index()
        listed = (factor.groupby(level=1).shift(1) / factor).where(lambda step: (step - 1.0).abs() > 1e-6)
    else:
        listed = pd.Series(dtype=float)
    listed = listed[listed > 0.0]
    if not len(listed):
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "ticker": pd.Series(dtype=object), "ratio": pd.Series(dtype=float)})
    return pd.DataFrame({"date": calendar_days(pd.Series(listed.index.get_level_values(0))).to_numpy(),
                         "ticker": listed.index.get_level_values(1).astype(str), "ratio": listed.to_numpy(dtype=float)})


# ------------------------------------------------------------------------------------------------ products
def split_product_after(split_events: Any, tickers: Iterable[Any], dates: Any, column: str = "ratio") -> np.ndarray:
    """For each ``(ticker, date)``: the product of that ticker's ``column`` over the events after the date (NaN without a date)."""
    tickers = np.asarray(tickers)
    stamps = calendar_days(dates).to_numpy()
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


#: A count dated at most this many days before its filing is the one on the cover page: the shares of that very day.
_COVER_DAYS = 14
#: A report can state new shares when the split is decided and comes within this many days.
_EARLY_DAYS = 30


def reported_split_product(events: pd.DataFrame, tickers: Iterable[Any], dates: Any, shares: Any,
                           counted: Any = None, filed: Any = None) -> np.ndarray:
    """
    For each row of a panel: what its reported share count is multiplied by to be in shares of today.

    ``shares`` is the latest reported count on each ``(ticker, date)`` row, ``counted`` the date it refers to and
    ``filed`` the date it was published. The factor is the product of the share splits that the count does not hold
    yet. A count is one report's for as long as it and its dates do not change from row to row. That of the end of a
    period is read as holding every split up to the date it became known: its filing date, else the first row that
    shows it. (One that is there on a stock's first row was not seen arriving and is read by its own date.) The count
    on the cover of a filing, dated at most 14 days before it, is read by its own date. With neither kind of date every
    row is taken as a count of its own day.

    The other readings are compared with the count of the report before, and one of them is taken if it leaves less than
    half the change: that by the other of the two dates; that by the row above, for a report without a filing date that
    is first shown on the day of a split; and that by a date 30 days after the filing, because a report can state new
    shares once the split is decided (A. O. Smith, 6 May 2013, ten days before its split). A first report has nothing
    to be compared with, and a large change of the share count in the same quarter can hide which reading is right.

    Uses no count that comes later than the row. ``events`` come from :func:`share_split_events`.
    """
    if counted is None and filed is None:
        return split_product_after(events, tickers, dates, column="share_ratio")
    tickers = np.asarray(tickers).astype(str)
    missing = np.full(len(tickers), np.datetime64("NaT", "ns"))
    table = pd.DataFrame({
        "ticker": tickers, "row": calendar_days(dates).to_numpy(), "shares": np.asarray(shares, dtype=float),
        "counted": missing if counted is None else calendar_days(counted).to_numpy(),
        "filed": missing if filed is None else calendar_days(filed).to_numpy(),
    }).sort_values(["ticker", "row"], kind="mergesort")
    above = table.shift(1)
    first_row = (table["ticker"] != above["ticker"]).to_numpy()
    changed = first_row.copy()
    for column in ("shares", "counted", "filed"):
        changed |= ~((table[column] == above[column]) | (table[column].isna() & above[column].isna())).to_numpy()
    reports = table[changed].assign(above=above["row"].where(~first_row)[changed], first=first_row[changed])

    public = reports["filed"].fillna(reports["counted"].where(reports["first"])).fillna(reports["row"])
    cover = (public - reports["counted"]).between(pd.Timedelta(0), pd.Timedelta(days=_COVER_DAYS))
    known = reports["counted"].where(cover, public)
    others = [reports["counted"], public, reports["above"].where(reports["filed"].isna()), public + pd.Timedelta(days=_EARLY_DAYS)]
    factor = split_product_after(events, reports["ticker"], known, column="share_ratio")
    readings = [split_product_after(events, reports["ticker"], other, column="share_ratio") for other in others]
    names, values = reports["ticker"].to_numpy(), reports["shares"].to_numpy()
    open_reports = np.zeros(len(reports), dtype=bool)
    for reading in readings:
        open_reports |= np.isfinite(reading) & (np.abs(reading / factor - 1.0) > 1e-9)
    for ticker in np.unique(names[open_reports]):
        before = np.nan
        for at in np.flatnonzero(names == ticker):
            if not values[at] > 0.0:
                continue
            if open_reports[at] and before > 0.0:
                change = np.abs(np.log(values[at] * factor[at] / before))
                for reading in readings:
                    if np.isfinite(reading[at]) and np.abs(np.log(values[at] * reading[at] / before)) < 0.5 * change:
                        factor[at] = reading[at]
                        change = np.abs(np.log(values[at] * factor[at] / before))
            before = values[at] * factor[at]
    out = np.empty(len(tickers), dtype=float)
    out[table.index.to_numpy()] = factor[np.cumsum(changed) - 1]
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
    events = share_split_events(listed_split_events(panel, splits_col) if split_events is None else split_events)
    tickers = panel.index.get_level_values(1).astype(str).to_numpy()
    dates = calendar_days(panel.index.get_level_values(0)).to_numpy()
    if "split_factor" not in panel.columns:
        out["share_factor"] = split_product_after(events, tickers, dates, column="share_ratio")
        return out
    factor = panel["split_factor"].astype(float)
    out["share_factor"] = factor / spin_off_product_after(events, tickers, dates)
    last = pd.Series(dates).groupby(tickers).transform("max").to_numpy()
    if (spin_off_product_after(events, tickers, last) != 1.0).any():
        # events after the panel's last row: take back the spin-offs that the panel's own factor does not hold
        at_last = pd.Series(factor.to_numpy()[dates == last], index=tickers[dates == last]).groupby(level=0).last()
        end = pd.Series(last, index=tickers).groupby(level=0).last()
        not_held = {ticker: _spin_offs_not_held(group[group["date"] > end[ticker]], float(at_last[ticker]))
                    for ticker, group in events.groupby("ticker") if ticker in end.index}
        out["share_factor"] = out["share_factor"] * pd.Series(tickers).map(not_held).fillna(1.0).to_numpy()
    return out


def _spin_offs_not_held(later: pd.DataFrame, at_last: float) -> float:
    """
    The product of ``ratio / share_ratio`` over the events after a stock's last row that its ``split_factor`` there
    does not hold. A factor holds the events up to its download: the first ones whose product it equals.
    """
    later = later.sort_values("date", kind="mergesort")
    reached = np.append(1.0, np.cumprod(later["ratio"].to_numpy(dtype=float)))
    with np.errstate(invalid="ignore", divide="ignore"):
        distance = np.abs(np.log(reached / at_last))
    held = int(np.nanargmin(distance)) if np.isfinite(distance).any() else 0
    held = held if np.isfinite(distance[held]) and distance[held] <= 1e-3 else 0
    return float((later["ratio"] / later["share_ratio"]).iloc[held:].prod())


# ------------------------------------------------------------------------------------ dates x tickers tables
def split_table_events(splits: pd.DataFrame, counts: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """:func:`share_split_events` for a ``dates x tickers`` table of split ratios, with the ``row`` and ``column`` of each event."""
    index = event_days(splits.index)
    values = splits.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    columns, rows = np.nonzero((values > 0.0).T)
    dated = index[rows].notna()
    rows, columns = rows[dated], columns[dated]
    events = share_split_events(pd.DataFrame({
        "date": index[rows], "ticker": splits.columns.to_numpy()[columns], "ratio": values[rows, columns],
    }), counts=counts)
    return events.assign(row=rows, column=columns)


def share_split_table(splits: pd.DataFrame, counts: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    A ``dates x tickers`` table of split ratios (Yahoo's ``Stock Splits``) with each ratio replaced by what one
    share became. The entry of a spin-off becomes 1. ``counts`` as in :func:`share_split_events`; without them
    the rule alone decides.
    """
    values = splits.astype(float).to_numpy(copy=True)
    events = split_table_events(splits, counts)
    values[events["row"], events["column"]] = events["share_ratio"]
    return pd.DataFrame(values, index=splits.index, columns=splits.columns)


def spin_off_table(splits: pd.DataFrame, dates: Sequence[Any], warn: bool = False,
                   counts: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    :func:`spin_off_product_after` for a ``dates x tickers`` table of split ratios, on the given dates: multiply
    Yahoo's ``Close`` by it before multiplying by a share count. ``counts`` as in :func:`share_split_events`;
    ``warn`` about reverse splits that nothing settles.
    """
    events = split_table_events(splits, counts)
    if warn:
        _warn_about_guesses(
            events,
            "If a spin-off is hidden in the ratio, or the reverse split made good a stock dividend, market values around "
            "that date are wrong. An entry in factorlab.data.share_basis.KNOWN_SHARE_RATIOS settles it.",
        )
    days = pd.DatetimeIndex(dates)
    plain = calendar_days(days).to_numpy()
    return pd.DataFrame(
        {ticker: spin_off_product_after(events, np.full(len(days), str(ticker)), plain) for ticker in splits.columns},
        index=days, columns=splits.columns, dtype=float,
    )


def _carried(values: np.ndarray) -> np.ndarray:
    """Each column's last finite value carried forward."""
    rows = np.arange(values.shape[0])[:, None]
    last = np.maximum.accumulate(np.where(np.isfinite(values), rows, -1), axis=0)
    return np.where(last >= 0, np.take_along_axis(values, np.clip(last, 0, None), axis=0), np.nan)


def spin_offs_so_far(split_factor: np.ndarray, tickers: Sequence[Any], dates: Sequence[Any],
                     share_factor: Optional[np.ndarray] = None) -> np.ndarray:
    """
    The product of ``ratio / share_ratio`` over the events up to each row, from the factor columns of a panel.

    ``split_factor`` is a ``dates x tickers`` array, NaN where a stock has no row. The product times
    ``split_factor`` is ``share_factor`` up to a constant per stock, and a row of it does not depend on later
    rows. ``share_factor``, an array of the same shape, says for each step what the shares did. Where it is
    missing next to a ``split_factor``, on either side of a step, the rule decides without filed share counts:
    a panel joined with stocks or rows of an older version, which has no such column.
    """
    listed = np.asarray(split_factor, dtype=float)
    listed = np.where(listed > 0.0, listed, np.nan)
    factor = _carried(listed)
    step, shares = np.ones(factor.shape), np.full(factor.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        step[1:] = factor[:-1] / factor[1:]
        if share_factor is not None:
            said = np.asarray(share_factor, dtype=float)
            said = np.where(said > 0.0, said, np.where(np.isfinite(listed), -1.0, np.nan))   # -1: a row that lacks it
            said = _carried(said)
            said = np.where(said > 0.0, said, np.nan)
            shares[1:] = said[:-1] / said[1:]
    known = np.isfinite(shares) & np.isfinite(step)
    step = np.where(np.isfinite(step), step, 1.0)
    for row, col in zip(*np.nonzero(~known & (np.abs(step - 1.0) > 1e-6))):
        step[row, col] /= share_ratio(step[row, col], tickers[col], dates[row])
    step = np.where(known, step / np.where(known, shares, 1.0), step)
    return np.cumprod(np.where(np.abs(step - 1.0) > 1e-6, step, 1.0), axis=0)
