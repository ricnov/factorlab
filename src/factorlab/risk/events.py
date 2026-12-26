"""
Scheduled events for the specific risk of a factor model.

The day a company's results come out is known in advance, and on that day its
specific risk is a multiple of an ordinary day's. A model that knows the calendar
can say so the day before: :class:`~factorlab.risk.factor_model.FactorRiskModel`
takes a column with the number of bars to each asset's next scheduled event
(``event_col``). The two functions here build that column from what a data
source gives, the times of the releases:

    times = releases.set_index("ticker")["accepted"]          # one row per release
    days = reaction_dates(times, sessions=panel.index.levels[0])
    panel["bars_to_earnings"] = bars_to_next_event(panel.index, days)

They know nothing about earnings: any event with a date known in advance and a
price reaction of its own will do.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

__all__ = ["reaction_dates", "bars_to_next_event"]


def _dates(values: Any) -> pd.DatetimeIndex:
    """Timestamps without a time zone, at the date they have where they are: midnight in Rome is not the day before."""
    stamps = pd.DatetimeIndex(pd.to_datetime(pd.Index(values)))
    return stamps if stamps.tz is None else stamps.tz_localize(None)


def _next_business_day(days: np.ndarray, after_close: np.ndarray) -> np.ndarray:
    """The day itself for a business day before the close, else the first business day after it."""
    d = days.astype("datetime64[D]")
    same = np.is_busday(d) & ~after_close
    later = np.where(np.is_busday(d), np.busday_offset(d, 1, roll="backward"), np.busday_offset(d, 0, roll="forward"))
    return np.where(same, d, later)


def reaction_dates(times: Any, sessions: Optional[Any] = None, close: str = "16:00") -> pd.Series:
    """
    The trading day whose return holds the market's reaction to each release.

    A release before the close of a trading day moves that day's close-to-close
    return; a release at or after the close, or on a day without trading, moves
    the return of the next trading day. About half of the earnings releases of
    US companies come out after the close, so the day of the release and the day
    of the reaction differ for half of them.

    Parameters
    ----------
    times : series or array of timestamps
        When each release became public, in the local time of the exchange,
        without a time zone (convert first when the source gives UTC). For
        ``bars_to_next_event`` index it by asset.
    sessions : sequence of dates, optional
        The trading days, for example the dates of the panel (a time zone is
        dropped, the date stays). A release after the last of them is placed on
        a business day (Monday to Friday; public holidays are not known).
        Default: business days throughout.
    close : str
        Time of the close, ``"HH:MM"`` in the same local time.

    Returns
    -------
    pd.Series
        The reaction date of each release (midnight timestamps), with the index
        of ``times``; ``NaT`` where the time is missing.
    """
    stamps = pd.Series(times) if not isinstance(times, pd.Series) else times
    stamps = pd.to_datetime(stamps)
    if getattr(stamps.dt, "tz", None) is not None:
        raise ValueError("times must be in the local time of the exchange without a time zone: convert and drop it first.")
    try:
        hours, minutes = (int(part) for part in str(close).split(":"))
        if not (0 <= hours <= 24 and 0 <= minutes < 60):
            raise ValueError
    except ValueError:
        raise ValueError("close must be a time of day written 'HH:MM'.") from None
    known = stamps.notna().to_numpy()
    out = np.full(len(stamps), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    if known.any():
        t = stamps.to_numpy()[known].astype("datetime64[ns]")
        day = t.astype("datetime64[D]")
        after_close = (t - day.astype("datetime64[ns]")) >= np.timedelta64(60 * hours + minutes, "m")
        if sessions is None:
            react = _next_business_day(day, after_close).astype("datetime64[ns]")
        else:
            cal = _dates(sessions).normalize().unique().sort_values()
            if len(cal) == 0:
                raise ValueError("sessions is empty.")
            grid = cal.to_numpy().astype("datetime64[D]")
            pos = np.searchsorted(grid, day, side="left")
            on_session = (pos < len(grid)) & (grid[np.minimum(pos, len(grid) - 1)] == day)
            pos = np.where(on_session & after_close, pos + 1, pos)
            inside = pos < len(grid)
            react = np.empty(len(day), dtype="datetime64[ns]")
            react[inside] = grid[pos[inside]].astype("datetime64[ns]")
            if (~inside).any():
                # past the last session: business days, and never the last session itself or a day before it
                later = _next_business_day(day[~inside], after_close[~inside])
                first_open = np.busday_offset(grid[-1], 1, roll="backward")
                react[~inside] = np.maximum(later, first_open).astype("datetime64[ns]")
        out[known] = react
    return pd.Series(pd.DatetimeIndex(out), index=stamps.index, name="reaction_date")


def bars_to_next_event(index: pd.MultiIndex, events: pd.Series, max_bars: Optional[int] = None) -> pd.Series:
    """
    For every row of a panel: the number of bars from its date to the asset's next event.

    The result is the column ``FactorRiskModel(event_col=...)`` reads: 1 on the
    bar before an event bar, 2 on the bar before that, and so on; on an event
    bar it counts to the event after it. Bars are the dates of the panel. An
    event dated on a day the panel does not have counts at the next date it has;
    one dated after the last date of the panel is placed by business days from
    that date (public holidays are not known), which is how the forecast for
    the next days gets to know the releases they hold.

    The dates are taken as known in advance. That is how results are released:
    a company announces the day weeks ahead. An event that was not scheduled (a
    profit warning) should not be in ``events``, because the day before nobody
    could have marked it. Use ``max_bars`` to test what a calendar that is
    known only so far ahead is worth.

    Parameters
    ----------
    index : pd.MultiIndex
        The ``(date, asset)`` index of the panel.
    events : pd.Series
        One row per event: the event's date (the day of the price reaction,
        see :func:`reaction_dates`), indexed by asset. Dates with a time zone,
        here or in the index, count as the date they show.
    max_bars : int, optional
        Leave out an event that is more than this many bars away.

    Returns
    -------
    pd.Series
        Whole numbers of bars (as floats), ``NaN`` where an asset has no event
        ahead, indexed like the panel.
    """
    if not isinstance(index, pd.MultiIndex) or index.nlevels != 2:
        raise TypeError("index must be the (date, asset) MultiIndex of a panel.")
    if not isinstance(events, pd.Series):
        raise TypeError("events must be a Series of event dates indexed by asset.")
    if max_bars is not None and int(max_bars) < 1:
        raise ValueError("max_bars must be >= 1.")
    row_dates = _dates(index.get_level_values(0))
    grid = pd.DatetimeIndex(row_dates.unique()).sort_values()
    row_bar = grid.get_indexer(row_dates)
    codes, names = pd.factorize(index.get_level_values(1), sort=False)
    out = np.full(len(index), np.nan)

    when = _dates(events)
    asset = pd.Index(names).get_indexer(events.index)
    keep = (asset >= 0) & when.notna()
    if keep.any() and len(grid):
        day = when.to_numpy()[keep].astype("datetime64[D]")
        asset = asset[keep]
        days = grid.to_numpy().astype("datetime64[D]")
        bar = np.searchsorted(days, day, side="left").astype(np.int64)
        beyond = day > days[-1]
        if beyond.any():
            # business days from the last date: an event on a weekend counts at the Monday after it
            bar[beyond] = (len(days) - 1) + np.maximum(np.busday_count(days[-1], day[beyond]), 1).astype(np.int64)
        order = np.lexsort((bar, asset))
        asset, bar = asset[order], bar[order]
        starts = np.searchsorted(asset, np.arange(len(names) + 1), side="left")
        rows_by_asset = np.argsort(codes, kind="stable")
        row_starts = np.searchsorted(codes[rows_by_asset], np.arange(len(names) + 1), side="left")
        for a in range(len(names)):
            own = bar[starts[a]:starts[a + 1]]
            if len(own) == 0:
                continue
            rows = rows_by_asset[row_starts[a]:row_starts[a + 1]]
            at = row_bar[rows]
            nxt = np.searchsorted(own, at, side="right")
            found = nxt < len(own)
            out[rows[found]] = own[nxt[found]] - at[found]
    if max_bars is not None:
        out[out > int(max_bars)] = np.nan
    return pd.Series(out, index=index, name="bars_to_event")
