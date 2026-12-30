"""
Equity factors from short selling: how much of the trading is short sales, and how large the short positions are.

The inputs are the point-in-time columns that :func:`factorlab.data.sources.finra.finra_short_panel` adds to a
``(date, asset)`` panel:

``short_volume``, ``short_total_volume``
    Shares sold short and all shares in the trades reported to FINRA's facilities on the day (off-exchange
    trades only: the total is NOT the consolidated volume of the day).
``short_interest``, ``short_interest_settlement``
    Shares held short according to the latest FINRA report that was public on the row's date, and the
    settlement date that report refers to. The data layer delays a report until FINRA has disseminated it.

Five factors, all with a negative sign (heavy shorting is followed by low returns):

* :func:`short_volume_ratio`: short volume over total volume of the last five sessions (daily shorting flow:
  Diether, Lee and Werner 2009; Boehmer, Jones and Zhang 2008).
* :func:`abnormal_short_volume`: the same ratio measured against the stock's own past three months (new).
* :func:`short_interest_ratio`: short interest over shares outstanding (Asquith, Pathak and Ritter 2005).
* :func:`days_to_cover`: short interest over the average daily share volume (Hong, Li, Ni, Scheinkman and
  Yan 2015).
* :func:`short_interest_change`: change of the short interest ratio between the two latest reports (new).

Share splits
------------
FINRA counts shares as they traded on the day of the file or, for short interest, on the settlement date. A
panel's ``volume`` and its share count are usually restated for later splits. A ratio of two FINRA numbers of
one day needs no care; anything else does, and every function here first puts its inputs on one basis with
the panel's ``share_factor``, or its ``split_factor`` without the spin-offs (the product of all split ratios
after a date: shares as traded on a date times the factor of that date are shares of today). For short interest the factor is read on the SETTLEMENT date,
not on the row's date, because a split between the two changes the share count the position is written in.
Only ratios of factors of one stock enter, so a value on day ``t`` depends on the splits up to ``t`` alone and
a split that happens later leaves it unchanged. A panel with neither column is taken to have no splits, and one
with ``share_factor`` alone to have no spin-off ratio in its volume, because nothing in it would show one.

Spin-offs: Yahoo lists the price adjustment for a spin-off as if it were a split (General Electric, 2 April
2024: 1.253) and puts it into ``split_factor`` and into the volume, although nobody's number of shares changed.
Against the average daily volume in FINRA's reports, the panel's volume before six such dates is too large by
exactly these ratios (1.196 to 6.665). The share basis therefore leaves spin-offs out, and the panel's volume is
freed of them. The panel's ``share_factor`` says which ones they are; a panel without that column is read by the
rule of :mod:`factorlab.data.share_basis`: a ratio above one that no share split has (n for 1, or a fraction of
small numbers such as 3 for 2 and 5 for 4) is a spin-off. On the S&P 500 panel of 2018 to 2026 the rule agrees
with the split flag in FINRA's reports on 137 of 140 events.
What remains: the ratio alone cannot tell a rare share split (6 for 5, 7 for 2, a stock dividend of 5%) from a
spin-off, and it is taken for one, which misstates short interest by that ratio until the next report and the average
volume until its window has passed. A reverse split and a spin-off on one day come as one ratio; the cases known
in the S&P 500 are listed in ``KNOWN_SHARE_RATIOS``, a new one is used as it is. ``build_equity_panel`` settles
both with the share counts filed around the date, so its ``share_factor`` is better than the rule.

Each function takes a :class:`~factorlab.factors.library.equity._wide.PanelView` and returns the raw
characteristic as a ``dates x assets`` array (row ``t`` uses rows ``<= t`` only); the direction of the premium
is in the catalogue. A missing input gives NaN, never zero.

References
----------
* Diether, K., Lee, K.-H. and Werner, I. (2009), "Short-Sale Strategies and Return Predictability", Review of
  Financial Studies 22(2), 575-607.
* Boehmer, E., Jones, C. and Zhang, X. (2008), "Which Shorts Are Informed?", Journal of Finance 63(2), 491-527.
* Asquith, P., Pathak, P. and Ritter, J. (2005), "Short interest, institutional ownership, and stock returns",
  Journal of Financial Economics 78(2), 243-276.
* Hong, H., Li, W., Ni, S., Scheinkman, J. and Yan, P. (2015), "Days to Cover and Stock Returns", NBER Working
  Paper 21166.
* FINRA, Information Notice of 10 May 2019, "Understanding Short Sale Volume Data on FINRA's Website".
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from factorlab.factors.library.equity._wide import PanelView, ratio, rolling_mean, rolling_std, window_sum

__all__ = [
    "short_volume_ratio",
    "abnormal_short_volume",
    "short_interest_ratio",
    "days_to_cover",
    "short_interest_change",
]

WEEK, MONTH, QUARTER = 5, 21, 63


# ------------------------------------------------------------------------------------------------ helpers
def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}.")
    return int(value)


def _need(min_periods: Optional[int], default: int, window: int, name: str = "min_periods") -> int:
    if min_periods is None:
        return default
    need = _positive_int(min_periods, name)
    if need > window:
        raise ValueError(f"{name}={need} is larger than its window of {window} sessions.")
    return need


def _day_numbers(v: PanelView) -> np.ndarray:
    return np.asarray(v.dates.values.astype("datetime64[D]").astype("float64"))


def _short_interest_common(v: PanelView) -> np.ndarray:
    """
    Short interest in shares of the common basis: the reported shares times the split factor of the
    settlement date (the factor of the last panel row on or before it).

    NaN where the settlement date is after the row's date (a value that could not be known yet) and, in a
    panel with split factors, where it is before the stock's first row (the factor of that date is not in
    the panel). Where the panel has no settlement date, the position is taken to be in shares of the row's
    own date.
    """
    def build() -> np.ndarray:
        interest = v.optional("short_interest")
        with np.errstate(invalid="ignore"):
            interest = np.where(interest >= 0.0, interest, np.nan)
        settlement = v.optional("short_interest_settlement")
        dated = np.isfinite(settlement)
        days = _day_numbers(v)
        with np.errstate(invalid="ignore"):
            interest = np.where(dated & (settlement > days[:, None]), np.nan, interest)
        if not v.has("split_factor") and not v.has("share_factor"):
            return interest
        basis = v.share_basis
        row = np.searchsorted(days, np.where(dated, settlement, days[0]), side="right") - 1
        at_settlement = np.where(row >= 0, np.take_along_axis(basis, np.clip(row, 0, None), axis=0), np.nan)
        return interest * np.where(dated, at_settlement, basis)
    return v._memo("__short_interest_common", build)


def _shares_common(v: PanelView) -> np.ndarray:
    """
    Shares outstanding in shares of the common basis: capitalization over the traded price, times the split
    factor of the day. Without ``close_unadj`` the price column is used as it stands (a split-adjusted price
    gives the common basis directly, once spin-offs are taken out). All NaN when the panel has no capitalization.
    """
    if not v.has(v.cap_col):
        return np.full(v.shape, np.nan)
    if v.has("close_unadj"):
        return ratio(v.cap, v.wide("close_unadj")) * v.share_basis
    return ratio(v.cap, v.price) * v.spin_offs


def _flows(v: PanelView):
    """Short and total volume of the FINRA file where both are usable, else NaN, and the mask."""
    short, total = v.optional("short_volume"), v.optional("short_total_volume")
    with np.errstate(invalid="ignore"):
        usable = np.isfinite(short) & np.isfinite(total) & (total > 0.0) & (short >= 0.0)
    return np.where(usable, short, np.nan), np.where(usable, total, np.nan), usable


# ------------------------------------------------------------------------------------------------ factors
def short_volume_ratio(v: PanelView, window: int = WEEK, min_periods: Optional[int] = None) -> np.ndarray:
    """
    Share of short sales in the off-exchange volume of the last five sessions (Diether, Lee and Werner 2009;
    Boehmer, Jones and Zhang 2008): stocks that short sellers sold heavily over the past days earn less over
    the following days.

    ``sum(short_volume) / sum(short_total_volume)`` over the last ``window`` sessions, both from FINRA's
    daily file. A day counts when both numbers are known and the total is positive; at least ``min_periods``
    such days are needed (default: more than half the window). Each day's two numbers are multiplied by the
    split factor of that day, so that a split inside the window does not change the weights of the days.

    Differences from the papers: they measure all short sales of a stock (2005 exchange data in Diether, Lee
    and Werner; NYSE orders of 2000 to 2004 in Boehmer, Jones and Zhang). FINRA's file holds only the trades
    reported to its facilities (for the median S&P 500 stock 25% of the day's volume on 1 August 2018 and
    37% on 25 November 2026) and counts the short sales of market makers that fill customer buy orders, so
    the level is high for every stock: the median one-day ratio of those stocks was 0.42 and 0.50 on the two
    days. The five-session window and the pooling of the days are choices made here.
    """
    window = _positive_int(window, "window")
    need = _need(min_periods, window // 2 + 1, window)
    short, total, usable = _flows(v)
    basis = np.where(usable, v.share_basis, np.nan)
    numerator, _ = window_sum(short * basis, window)
    denominator, count = window_sum(total * basis, window)
    return np.where(count >= need, ratio(numerator, denominator), np.nan)


def abnormal_short_volume(
    v: PanelView,
    window: int = WEEK,
    baseline: int = QUARTER,
    min_periods: Optional[int] = None,
    min_baseline: Optional[int] = None,
) -> np.ndarray:
    """
    NEW (factorlab). Short-sale share of the last five sessions against the stock's own past three months.

    Hypothesis: the level of FINRA's short volume ratio says little, because it is high for every stock
    (market makers that sell short to fill customer buy orders are counted) and differs from stock to stock
    with the mix of venues. What carries information is a week in which short sellers take a larger
    share of the trading than they usually do in that stock; such weeks are followed by low returns.

    ``(ratio_5 - mean) / std``: :func:`short_volume_ratio` over the last ``window`` sessions, minus the mean
    of the DAILY ratio ``short_volume / short_total_volume`` over the ``baseline`` sessions that end just
    before that window, in units of the standard deviation of the daily ratio over the same sessions. The
    baseline does not overlap the window. It needs ``min_baseline`` days (default two thirds of it) and a
    standard deviation above zero.
    """
    window = _positive_int(window, "window")
    baseline = _positive_int(baseline, "baseline")
    if baseline < 2:
        raise ValueError(f"baseline must be at least 2 sessions to have a standard deviation, got {baseline}.")
    need = max(_need(min_baseline, max(2, (2 * baseline) // 3), baseline, "min_baseline"), 2)
    short, total, _ = _flows(v)
    daily = ratio(short, total)
    recent = short_volume_ratio(v, window=window, min_periods=min_periods)
    usual = rolling_mean(daily, baseline, need, skip=window)
    spread = rolling_std(daily, baseline, need, skip=window)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(spread > 1e-12, (recent - usual) / np.where(spread > 1e-12, spread, 1.0), np.nan)


def short_interest_ratio(v: PanelView) -> np.ndarray:
    """
    Short interest over shares outstanding (Asquith, Pathak and Ritter 2005; the "short ratio" that Hong, Li,
    Ni, Scheinkman and Yan 2015 compare days to cover with): heavily shorted stocks earn less.

    The shares held short in the latest FINRA report known on the day, over the shares outstanding on the
    day (capitalization over the traded price). The position is counted in shares of its settlement date and
    the share count in shares of the day; a split between the two dates is undone with the panel's
    ``split_factor``. NaN without a capitalization.

    Differences from the papers: they use monthly short interest from the exchanges and shares outstanding
    from CRSP; here the report is the twice-monthly FINRA file, used from the day it was public.
    """
    return ratio(_short_interest_common(v), _shares_common(v))


def days_to_cover(
    v: PanelView,
    window: int = MONTH,
    min_periods: Optional[int] = None,
    adjusted_volume: bool = True,
) -> np.ndarray:
    """
    Short interest over the average daily share volume (Hong, Li, Ni, Scheinkman and Yan 2015): the days of
    normal trading the short sellers would need to buy their positions back. A crowded short that is slow to
    leave is costly to hold, so a high value marks the stocks short sellers are most convinced about; they
    earn less.

    The shares held short in the latest FINRA report known on the day, over the mean of the panel's
    ``volume`` in the last ``window`` sessions (at least ``min_periods`` of them, default two thirds). The
    volume is the consolidated volume of the panel, not FINRA's off-exchange total. With
    ``adjusted_volume=True`` (default) the panel's volume is taken to be restated with its ``split_factor``, as
    Yahoo and the shared research panel provide it, and the short interest is restated the same way with the
    factor of its settlement date (spin-offs are taken out of both). With ``adjusted_volume=False`` the volume is taken as traded
    and each day is restated with its own factor.

    Differences from the paper: it divides the short interest ratio by the average daily turnover of the
    same month, which is this ratio with a calendar-month window; here the window is the 21 sessions that
    end on the day. FINRA's own days to cover (the ``short_days_to_cover`` column of the data layer) is not
    used: it is floored at 1.00, which hides the differences among liquid stocks.
    """
    window = _positive_int(window, "window")
    need = _need(min_periods, max(1, (2 * window) // 3), window)
    if not isinstance(adjusted_volume, (bool, np.bool_)):
        raise TypeError(f"adjusted_volume must be True or False, got {adjusted_volume!r}.")
    volume = v.optional("volume")
    volume = np.where(volume >= 0.0, volume, np.nan)
    volume = volume * (v.spin_offs if adjusted_volume else v.share_basis)
    return ratio(_short_interest_common(v), rolling_mean(volume, window, need))


def short_interest_change(v: PanelView, max_gap_days: int = 20) -> np.ndarray:
    """
    NEW (factorlab). Change of the short interest ratio between the two latest reports.

    Hypothesis: short sellers add to a position when they learn something bad, so a stock whose short
    interest rose from one report to the next earns less until the next report, whatever the level it
    started from; the level alone mixes this with stocks that are always heavily shorted for hedging.

    ``(SI_new - SI_old) / shares outstanding``: the positions of the latest report known on the day and of
    the one before it, both restated to one share basis with the ``split_factor`` of their settlement dates,
    over the shares outstanding on the day. Dividing both by the same share count keeps a buyback or an
    issue out of the change. The two reports are told apart by ``short_interest_settlement``, so the factor
    needs that column and the history of the panel: the value is NaN until a stock's second report, and
    when the two settlement dates are more than ``max_gap_days`` calendar days apart (a report is missing in
    between; consecutive settlement dates are 13 to 19 days apart).
    """
    max_gap_days = _positive_int(max_gap_days, "max_gap_days")
    settlement = v.optional("short_interest_settlement")
    position = _short_interest_common(v)
    known = np.isfinite(settlement) & np.isfinite(v.optional("short_interest"))
    rows = np.arange(v.shape[0])[:, None]
    # the last earlier row with a report, for every row
    last_known = np.maximum.accumulate(np.where(known, rows, -1), axis=0)
    before = np.vstack([np.full((1, v.shape[1]), -1), last_known[:-1]])
    settlement_before = np.where(before >= 0, np.take_along_axis(settlement, np.clip(before, 0, None), axis=0), np.nan)
    with np.errstate(invalid="ignore"):
        first_row = known & ((before < 0) | (settlement_before != settlement))    # first row that shows a report
    # every row of a report points to the row that last showed the report before it (-1: there is none)
    start = np.maximum.accumulate(np.where(first_row, rows, -1), axis=0)
    previous = np.where(start >= 0, np.take_along_axis(before, np.clip(start, 0, None), axis=0), -1)
    has_previous = known & (previous >= 0)
    safe = np.clip(previous, 0, None)
    old_position = np.where(has_previous, np.take_along_axis(position, safe, axis=0), np.nan)
    old_settlement = np.where(has_previous, np.take_along_axis(settlement, safe, axis=0), np.nan)
    with np.errstate(invalid="ignore"):
        gap = settlement - old_settlement
        consecutive = has_previous & (gap > 0.0) & (gap <= float(max_gap_days))
    return np.where(consecutive, ratio(position - old_position, _shares_common(v), positive_den=True), np.nan)


def _ftd_common(v: PanelView) -> np.ndarray:
    """
    Open SEC Fails-to-Deliver shares converted to the panel's common split basis using ``ftd_settlement``
    (never visible when ``ftd_settlement`` lies after the panel date).
    """
    def build() -> np.ndarray:
        fails = v.optional("ftd_shares")
        with np.errstate(invalid="ignore"):
            fails = np.where(fails >= 0.0, fails, np.nan)
        settlement = v.optional("ftd_settlement")
        dated = np.isfinite(settlement)
        days = _day_numbers(v)
        with np.errstate(invalid="ignore"):
            fails = np.where(dated & (settlement > days[:, None]), np.nan, fails)
        if not v.has("split_factor") and not v.has("share_factor"):
            return fails
        basis = v.share_basis
        row = np.searchsorted(days, np.where(dated, settlement, days[0]), side="right") - 1
        at_settlement = np.where(row >= 0, np.take_along_axis(basis, np.clip(row, 0, None), axis=0), np.nan)
        return fails * np.where(dated, at_settlement, basis)

    return v._memo("__ftd_common", build)


def fails_to_deliver_ratio(v: PanelView) -> np.ndarray:
    """
    Open SEC Fails-to-Deliver shares over shares outstanding on a unified split basis
    (Fotak, Raman and Yadav 2014, *JFE*; Evans, Geczy, Musto and Reed 2009, *RFS*).
    Elevated settlement fails reflect locate exhaustion and informed short-sale pressure,
    predicting negative abnormal returns (``sign = -1``).
    """
    return ratio(_ftd_common(v), _shares_common(v))


def abnormal_fails_to_deliver(
    v: PanelView,
    window: int = WEEK,
    baseline: int = QUARTER,
    min_baseline: Optional[int] = None,
) -> np.ndarray:
    """
    NEW (factorlab). Surge in open SEC Fails-to-Deliver share of shares outstanding over the last
    ``window`` sessions relative to the stock's trailing ``baseline``-session level
    (after Evans, Geczy, Musto and Reed 2009, *RFS*; Fotak, Raman and Yadav 2014, *JFE*).
    Isolates acute hard-to-borrow locate exhaustion shocks from structural ETF/market-maker fails
    (``sign = -1``).
    """
    w_len = _positive_int(window, "window")
    b_len = _positive_int(baseline, "baseline")
    need = _need(min_baseline, max(2, (2 * b_len) // 3), b_len, "min_baseline")
    ftd_r = fails_to_deliver_ratio(v)
    recent = rolling_mean(ftd_r, w_len, min_periods=max(1, w_len // 2 + 1))
    usual = rolling_mean(ftd_r, b_len, min_periods=need, skip=w_len)
    return recent - usual

