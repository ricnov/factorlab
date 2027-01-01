"""
Equity factors from dated company events: earnings announcements and dividends.

The earnings factors read a panel column that is 1 on the first session able to trade on an earnings release
and 0 or missing elsewhere (``earnings_announcement``). :func:`earnings_announcement_flags` builds it from the
8-K filings the SEC lists for every company (:meth:`factorlab.data.sources.EdgarClient.filings`): item 2.02
is "Results of Operations", and the time EDGAR accepted the filing says whether the market could react the
same day. No analyst data is involved.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from factorlab.factors.library.equity._wide import PanelView, lagged, ratio, rolling_mean
from factorlab.factors.library.equity.price import _day_night

__all__ = [
    "reaction_sessions", "earnings_announcement_flags", "earnings_announcement_return", "earnings_reaction_intraday",
    "earnings_reaction_gap", "earnings_announcement_premium", "dividend_month",
    "post_earnings_conviction_drift", "sec_8k_catalyst_drift",
]

EARNINGS_ITEM = "2.02"

def reaction_sessions(filings: pd.DataFrame, sessions: pd.DatetimeIndex, close_hour: float = 16.0) -> np.ndarray:
    """
    Row of ``sessions`` on which the market could first react to each filing; filings outside the panel are left out.

    A filing accepted before ``close_hour`` on a trading day belongs to that day, one accepted later or on a day without
    trading to the next session. The time is ``accepted`` (US Eastern) and, where it is missing, the close of ``filed``.

    A filing made before the panel starts has no row: the market reacted to it on a session before the first one, and
    giving it the first row would mark an event there for every company with a history. The first session takes only
    a filing made after the close of the last business day before it (that evening, or the weekend). The panel's own
    calendar does not reach back, so that day is taken to be a session: where it was an exchange holiday, a filing made
    between the close before the holiday and that day's close is left out, which loses an event and never invents one.

    ``sessions`` must be sorted. Only their dates are read: a time of day or a time zone on them (a panel stamped at
    the close) is dropped, so that a filing made after the close of a session goes to the next one.

    Returns
    -------
    np.ndarray
        One row number per filing that reacts inside the panel, unsorted and with repeats.
    """
    sessions = pd.DatetimeIndex(sessions)
    if filings is None or len(filings) == 0 or len(sessions) == 0:
        return np.zeros(0, dtype=int)
    if sessions.tz is not None:
        sessions = sessions.tz_localize(None)
    sessions = sessions.normalize()
    if not sessions.is_monotonic_increasing:
        raise ValueError("sessions must be sorted in time.")
    stamp = pd.to_datetime(filings["accepted"], errors="coerce") if "accepted" in filings.columns else pd.Series(pd.NaT, index=filings.index)
    stamp = stamp.fillna(pd.to_datetime(filings["filed"], errors="coerce") + pd.Timedelta(hours=close_hour))
    stamp = stamp.dropna()
    if stamp.empty:
        return np.zeros(0, dtype=int)
    before = pd.bdate_range(end=sessions[0] - pd.Timedelta(days=1), periods=1)
    calendar = before.append(sessions)
    day = stamp.dt.normalize()
    late = (stamp - day) >= pd.Timedelta(hours=close_hour)
    position = np.where(late, calendar.searchsorted(day.to_numpy(), side="right"),
                        calendar.searchsorted(day.to_numpy(), side="left")) - len(before)
    return position[(position >= 0) & (position < len(sessions))].astype(int)


def earnings_announcement_flags(
    filings: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    close_hour: float = 16.0,
    item: str = EARNINGS_ITEM,
) -> pd.Series:
    """
    The sessions on which a company's earnings releases could first be traded.

    Parameters
    ----------
    filings : pd.DataFrame
        One company's filings with ``form``, ``items``, ``filed`` and, ideally, ``accepted`` (US Eastern
        time), as returned by ``EdgarClient.filings``.
    sessions : pd.DatetimeIndex
        Trading days, sorted.
    close_hour : float
        A release accepted at or after this hour belongs to the next session.

    Returns
    -------
    pd.Series
        Indexed by ``sessions``: 1.0 on reaction sessions, 0.0 elsewhere. A release accepted before the close
        of a trading day counts for that day (most are made before the open); one made after the close or on
        a day without trading counts for the next session.
    """
    sessions = pd.DatetimeIndex(sessions)
    flags = pd.Series(0.0, index=sessions)
    if filings is None or len(filings) == 0:
        return flags
    form = filings["form"].astype(str)
    numbers = filings["items"].fillna("").astype(str).str.split(",").map(lambda parts: {p.strip() for p in parts})
    chosen = filings[(form == "8-K") & numbers.map(lambda s: item in s)]
    if chosen.empty:
        return flags
    position = reaction_sessions(chosen, sessions, close_hour)
    flags.iloc[np.unique(position)] = 1.0
    return flags


def _events(v: PanelView, column: str) -> np.ndarray:
    flag = v.wide(column)
    return np.isfinite(flag) & (flag > 0.0)


def _carry(v: PanelView, events: np.ndarray, value: np.ndarray, known_after: int, max_age: int) -> np.ndarray:
    """Hold ``value`` measured at each event row from ``known_after`` bars later, for ``max_age`` bars or until the next event's value."""
    n_rows = v.shape[0]
    out = np.full(v.shape, np.nan)
    for j in np.flatnonzero(events.any(axis=0)):
        rows = np.flatnonzero(events[:, j])
        for k, row in enumerate(rows):
            start = row + known_after
            if start >= n_rows or not np.isfinite(value[row, j]):
                continue
            stop = min(start + max_age, n_rows)
            if k + 1 < len(rows):
                stop = min(stop, rows[k + 1] + known_after)
            out[start:stop, j] = value[row, j]
    return out


def earnings_announcement_return(v: PanelView, column: str = "earnings_announcement", max_age: int = 63) -> np.ndarray:
    """
    Return in excess of the market over the three sessions around the latest earnings release (the day
    before, the reaction day and the day after), carried for ``max_age`` bars from the day after (Chan,
    Jegadeesh and Lakonishok 1996; Brandt, Kishore, Santa-Clara and Venkatachalam 2008). The market's verdict
    on the release keeps drifting in the same direction.
    """
    abnormal = v.ret - v.market[:, None]
    after = np.full(v.shape, np.nan)
    after[:-1] = abnormal[1:]
    three = lagged(abnormal, 1) + abnormal + after
    return _carry(v, _events(v, column), three, known_after=1, max_age=max_age)


def _market_part(v: PanelView, part: np.ndarray) -> np.ndarray:
    return v.weighted_mean(np.expm1(part))[:, None]


def earnings_reaction_intraday(v: PanelView, column: str = "earnings_announcement", max_age: int = 63) -> np.ndarray:
    """
    NEW (factorlab). The open-to-close return of the reaction day in excess of the market's, carried for
    ``max_age`` bars. Most releases come out while the market is closed, so the opening price already holds
    the first reading of the news. What the stock does from the open to the close is the day's second
    opinion, formed by investors who read the release and listened to the call. The hypothesis: this part
    predicts the drift better than the opening gap does.
    """
    day, _ = _day_night(v)
    return _carry(v, _events(v, column), np.expm1(day) - _market_part(v, day), known_after=0, max_age=max_age)


def earnings_reaction_gap(v: PanelView, column: str = "earnings_announcement", max_age: int = 63) -> np.ndarray:
    """
    The overnight return into the reaction day in excess of the market's, carried for ``max_age`` bars: the
    first reading of the release, the counterpart of :func:`earnings_reaction_intraday`.
    """
    _, night = _day_night(v)
    return _carry(v, _events(v, column), np.expm1(night) - _market_part(v, night), known_after=0, max_age=max_age)


def _expected(events: np.ndarray, back: int, ahead: int) -> np.ndarray:
    """1 where an event happened between ``back - 1`` and ``back - ahead`` rows ago, so that one is due within ``ahead`` rows."""
    n_rows = events.shape[0]
    cumulative = np.concatenate([np.zeros((1,) + events.shape[1:]), np.cumsum(events, axis=0, dtype=float)])
    rows = np.arange(n_rows)
    hi = np.clip(rows - back + ahead + 1, 0, n_rows)
    lo = np.clip(rows - back + 1, 0, n_rows)
    return ((cumulative[hi] - cumulative[lo]) > 0.0).astype(float)


def earnings_announcement_premium(v: PanelView, column: str = "earnings_announcement", ahead: int = 10,
                                  year_bars: int = 252) -> np.ndarray:
    """
    1 when an earnings release is due, judged from the date of the release a year before, otherwise 0
    (Frazzini and Lamont 2007; Barber, De George, Lehavy and Trueman 2013: stocks earn a premium around their
    scheduled announcements). The flag is up for ``ahead`` sessions centred on the anniversary, because the
    date moves by a few days from year to year. Missing until a year of releases is known.
    """
    events = _events(v, column)
    back = year_bars + ahead // 2
    expected = _expected(events, back, ahead)
    seen = np.cumsum(events, axis=0) > 0
    history = lagged(seen.astype(float), back - ahead) > 0.0
    return np.where(history & v.present, expected, np.nan)


def dividend_month(v: PanelView, column: str = "dividends", ahead: int = 21, year_bars: int = 252,
                   quarter_bars: int = 63) -> np.ndarray:
    """
    1 when a dividend is expected within the next ``ahead`` sessions, because one was paid a quarter or a
    year before that window, otherwise 0 (Hartzmark and Solomon 2013: stocks earn abnormal returns in the
    months they are predicted to pay). Missing for a stock's first year in the panel.
    """
    paid = v.wide(column)
    events = np.isfinite(paid) & (paid > 0.0)
    expected = np.maximum(_expected(events, year_bars, ahead), _expected(events, quarter_bars, ahead))
    listed = lagged(v.present.astype(float), year_bars) > 0.0
    return np.where(listed & v.present, expected, np.nan)


def post_earnings_conviction_drift(
    v: PanelView, column: str = "earnings_announcement", vol_baseline: int = 63, max_age: int = 60
) -> np.ndarray:
    """
    NEW (factorlab). Multi-day post-release institutional follow-through on sessions ``t+1 .. t+3`` after an
    earnings reaction day ``t`` (completely disjoint from reaction-day ``earnings_reaction_gap`` and
    ``earnings_reaction_intraday``), carried causally from ``t+3`` (``known_after=3``) for ``max_age`` bars.
    Measures ``sum_{k=1..3} (abn_day_{t+k} * sqrt(clip(DV_{t+k} / DV_usual, 0.5, 4.0)))``. Hypothesis (after
    Brandt et al. 2008 and Garfinkel and Sokobin 2006, *JAR*): institutional committees and fundamental funds
    digest conference calls and execute multi-day accumulation on sessions ``t+1 .. t+3``; heavy-volume
    post-announcement daytime follow-through separates durable PEAD from one-day short-covering spikes.
    """
    day, _ = _day_night(v)
    abn_day = np.expm1(day) - _market_part(v, day)
    dv = np.where(v.dollar_volume > 0.0, v.dollar_volume, np.nan)
    dv_usual = rolling_mean(dv, vol_baseline, min_periods=max(vol_baseline // 2, 10), skip=4)
    rel_dv = np.clip(ratio(dv, dv_usual), 0.5, 4.0)
    weighted_day = abn_day * np.sqrt(np.where(np.isfinite(rel_dv), rel_dv, 1.0))

    n_rows = v.shape[0]
    follow = np.zeros(v.shape, dtype=float)
    cnt = np.zeros(v.shape, dtype=int)
    for k in (1, 2, 3):
        shifted = np.full(v.shape, np.nan, dtype=float)
        if n_rows > k:
            shifted[:-k] = weighted_day[k:]
        fin = np.isfinite(shifted)
        follow += np.where(fin, shifted, 0.0)
        cnt += fin.astype(int)
    follow_val = np.where(cnt >= 2, follow, np.nan)
    return _carry(v, _events(v, column), follow_val, known_after=3, max_age=max_age)


def sec_8k_catalyst_drift(
    v: PanelView,
    column: str = "sec_catalyst_8k",
    max_age: int = 42,
) -> np.ndarray:
    """
    Post-Form 8-K material corporate catalyst drift (Lerman and Livnat 2010, *Review of Accounting Studies* 15(4), "The New Form 8-K
    Disclosures"): two-session market-adjusted abnormal return ``(r_t - r_{m,t}) + (r_{t+1} - r_{m,t+1})``
    around standalone non-earnings Form 8-K filings (items 1.01, 2.01, 7.01, 8.01), visible strictly from
    ``t + 1`` (``known_after=1``) and carried for ``max_age`` bars (``sign = +1``).
    """
    abnormal = v.ret - v.market[:, None]
    after = np.full(v.shape, np.nan, dtype=float)
    if v.shape[0] > 1:
        after[:-1] = abnormal[1:]
    two_day = abnormal + after
    return _carry(v, _events(v, column), two_day, known_after=1, max_age=max_age)


