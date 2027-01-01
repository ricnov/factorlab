"""
Rebalance timing luck in FactorLab:
    src/factorlab/research/rebalance_timing.py

A strategy that rebalances every `period` bars can start on `period` different bars. The schedules
hold the same rule and differ only in the calendar, yet their track records differ, and the difference
does not average out: it is a random walk (Blitz, van der Grient & van Vliet 2010; Hoffstein, Sibears &
Faber 2019). A backtest reports one of those schedules.

What this matters for. The luck is a small part of the sampling noise of one track record: on the S&P
500, 2014 to 2026, a 20-stock momentum portfolio rebalanced every 21 days has a Sharpe ratio of 0.48
to 0.59 depending on the day (standard deviation 0.03) against a standard error of 0.26, so the usual
confidence interval is hardly changed. It is the main noise in a comparison between variants of one
strategy, whose returns are otherwise nearly the same: a difference of 0.05 in Sharpe ratio between
two parameter values, or 3 points of annual return, is inside what the calendar alone produces
(10.3% to 13.7% a year there; 7.5% to 15.6% when the portfolio is rebalanced every 63 days). A search
over variants on one calendar therefore selects on luck. In research, comparing the variants on all
calendars removes it and costs only the extra backtests.

This module measures it. It does not run backtests: give it the returns of the same strategy for every
offset, or a function that produces them.

  - `rebalance_schedules(period, n_tranches)`: the evenly spaced groups of offsets. With 20 bars and 5
    tranches: (0, 4, 8, 12, 16), (1, 5, 9, 13, 17), ...
  - `tranche_returns(returns_by_offset, offsets)`: the return of a portfolio split in equal parts at
    the start between the given schedules, each part then run on its own without transfers.
  - `timing_luck(returns_by_offset)`: per offset the annual return, volatility, Sharpe ratio, maximum
    drawdown and tracking error against the portfolio that holds all offsets; and per number of
    tranches the spread of annual return and Sharpe ratio between the possible schedules.
  - `timing_luck_sweep(run, period)`: calls `run(offset)` for every offset and passes the result on.

Use. Never choose the offset by its performance. The row "all offsets" is the portfolio of all the
schedules, that is an account split over every calendar: compare variants by that row, and log its
return when a trial goes into a `TrialRegistry`, so that the calendar is not one more thing that was
searched. It is not what one calendar earns. Its volatility and drawdown are at or below those of a
single schedule, so its Sharpe ratio is a little higher than the average schedule's: a strategy that
will run on one calendar is reported by the mean over the schedules, row 1 of `by_tranches`
(`sharpe_mean`, `ann_return_mean`). `luck_to_noise` is the dispersion of the Sharpe ratio between
offsets relative to the standard error of the Sharpe ratio; its square is roughly the variance that
belongs to the calendar relative to the variance all calendars share.

Tranches lower the luck at unchanged turnover, but they multiply the number of orders. For a small
account each order may fall under the broker's minimum commission, so the number of tranches has to be
chosen with the cost model at the size of one tranche (Zarattini & Pagani find about two tranches best
for an account of 25,000 dollars and more for larger ones, on a monthly momentum portfolio of US
stocks whose annual return differs by 3.5 points between the best and the worst calendar, 1991 to
2024). `run` can do that: it is your backtest, at whatever capital you give it.

References
----------
- Blitz, D., van der Grient, B., & van Vliet, P. (2010). Fundamental Indexation: Rebalancing
  Assumptions and Performance. Journal of Index Investing 1(2), 82-88.
- Hoffstein, C., Sibears, D., & Faber, N. (2019). Rebalance Timing Luck: The Difference between Hired
  and Fired. Journal of Index Investing 10(1), 27-36. (Only the abstract was read; volume and pages
  were not checked against the journal.)
- Zarattini, C., & Pagani, A. The Tranching Dilemma: A Cost-Aware Approach to Mitigate Rebalance
  Timing Luck in Factor Portfolios. SSRN working paper 5747964. (Read in Quantpedia's summary of
  April 2026, not in the paper; not peer reviewed.)
"""

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = [
    "rebalance_schedules",
    "tranche_returns",
    "timing_luck",
    "timing_luck_sweep",
]


_PORTFOLIO = "all offsets"


def _whole(value: Any, name: str) -> int:
    """`value` as an int, refusing 20.9 and the like instead of cutting them."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number, got {value!r}.") from None
    if number != value:
        raise ValueError(f"{name} must be a whole number, got {value!r}.")
    return number


def rebalance_schedules(period: int, n_tranches: int = 1) -> List[Tuple[int, ...]]:
    """
    Evenly spaced groups of rebalance offsets.

    `period` bars between rebalances give offsets ``0 .. period - 1``. A portfolio of `n_tranches`
    equal parts rebalances one part every ``period / n_tranches`` bars, so `n_tranches` must divide
    `period`, and there are ``period / n_tranches`` such portfolios.
    """
    period, n_tranches = _whole(period, "period"), _whole(n_tranches, "n_tranches")
    if period < 1:
        raise ValueError("period must be at least 1.")
    if n_tranches < 1 or period % n_tranches != 0:
        raise ValueError(f"n_tranches must divide period ({period}), got {n_tranches}.")
    gap = period // n_tranches
    return [tuple(start + gap * i for i in range(n_tranches)) for start in range(gap)]


def _clean(returns_by_offset: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(returns_by_offset, pd.DataFrame) or returns_by_offset.shape[1] < 1:
        raise TypeError("returns_by_offset must be a DataFrame (dates x offsets) with at least one column.")
    if returns_by_offset.columns.has_duplicates:
        raise ValueError("returns_by_offset has duplicate columns.")
    if returns_by_offset.index.has_duplicates:
        raise ValueError("returns_by_offset has repeated dates: every bar would be compounded as often as it appears.")
    out = returns_by_offset.astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="any").sort_index()
    if out.shape[0] < 2:
        raise ValueError("Fewer than two dates have a return for every offset.")
    if (out <= -1.0).any().any():
        raise ValueError("A return of -100% or less: simple per-bar returns are expected.")
    return out


def tranche_returns(returns_by_offset: pd.DataFrame, offsets: Union[Iterable[Any], Any, None] = None) -> pd.Series:
    """
    Per-bar return of a portfolio split equally, at the first date, between the schedules `offsets`.

    Each part compounds on its own and no capital moves between parts afterwards, as when each tranche
    is rebalanced only on its own day. `offsets` are column labels (one label or several, each once);
    default all columns. Only dates on which every column of `returns_by_offset` has a return are used.
    """
    mat = _clean(returns_by_offset)
    if offsets is None:
        cols = list(mat.columns)
    elif isinstance(offsets, (str, bytes)) or not isinstance(offsets, Iterable):
        cols = [offsets]                                   # one label, not its letters
    else:
        cols = list(offsets)
    missing = [c for c in cols if c not in mat.columns]
    if missing or not cols:
        raise KeyError(f"Offsets not in returns_by_offset: {missing}." if missing else "offsets is empty.")
    if len(set(cols)) != len(cols):
        raise ValueError("offsets names a schedule more than once: each part of the portfolio is one schedule.")
    wealth = (1.0 + mat[cols]).cumprod()
    total = wealth.mean(axis=1)
    out = total.pct_change()
    out.iloc[0] = float(total.iloc[0] - 1.0)
    return out.rename("tranches")


def _is_flat(r: pd.Series) -> bool:
    """No variance: the standard deviation of a constant series is rounding noise, not always zero."""
    return not float(r.std(ddof=1)) > 1e-12 * float(r.abs().max())


def _stats(r: pd.Series, ann_factor: float) -> Dict[str, float]:
    n = int(r.shape[0])
    wealth = (1.0 + r).cumprod()
    vol = float(r.std(ddof=1) * np.sqrt(ann_factor))
    mean = float(r.mean() * ann_factor)
    peak = wealth.cummax().clip(lower=1.0)                 # the capital before the first bar is a peak too
    return {
        "ann_return": float(wealth.iloc[-1] ** (ann_factor / n) - 1.0),
        "volatility": vol,
        "sharpe": np.nan if _is_flat(r) else mean / vol,
        "max_drawdown": float((wealth / peak - 1.0).min()),
        "final_wealth": float(wealth.iloc[-1]),
    }


def timing_luck(
    returns_by_offset: pd.DataFrame,
    ann_factor: float = 252,
    tranches: Optional[Sequence[int]] = None,
    period: Optional[int] = None,
) -> Dict[str, Any]:
    """
    How much the track record of one strategy depends on the rebalance calendar.

    Parameters
    ----------
    returns_by_offset : per-bar simple returns (dates x offsets) of the same strategy rebalanced with
        each offset, net of costs if costs matter. The columns are the offsets in ascending order (the
        order is checked only when the labels are integers); their number is the rebalance period
        unless `period` says otherwise. Only dates on which every offset has a return are used, so cut
        the start where some schedules have not made their first trade. The frame returned under
        `returns` has one column more, "all offsets", and is refused here: drop that column first.
    ann_factor : bars per year.
    tranches : numbers of tranches to report. Default: every divisor of the number of offsets.
    period : bars between rebalances, when the columns are only some of the offsets (evenly spaced, as
        `timing_luck_sweep` passes them for a slow backtest). Default: the number of columns.

    Returns
    -------
    dict with
      `by_offset`: DataFrame, one row per offset plus the row "all offsets" (the portfolio of all of
          them, `tranche_returns`): `ann_return` (compound), `volatility`, `sharpe`, `max_drawdown`
          (from the capital before the first bar), `final_wealth`, `tracking_error` (annual, against
          "all offsets").
      `by_tranches`: DataFrame indexed by the number of tranches: `n_schedules` (schedules measured),
          `n_possible` (schedules that exist, ``period / n``), the mean, lowest, highest and standard
          deviation of `ann_return` and `sharpe` across the schedules, their ranges, the ratio of the
          highest to the lowest final wealth, and the mean `tracking_error` against "all offsets". One
          tranche is the plain strategy; as many tranches as the period is one portfolio, with no luck
          left.
      `luck`: Series for one tranche: `sharpe_range`, `sharpe_std`, `ann_return_range`,
          `ann_return_std`, `wealth_ratio`, `tracking_error`, `sharpe_std_error` (standard error of the
          Sharpe ratio of "all offsets", with skewness, fat tails and serial correlation) and
          `luck_to_noise` = `sharpe_std` / `sharpe_std_error`.
      `returns`: the cleaned returns with the column "all offsets" added.

    With only some of the offsets, "all offsets" is the portfolio of the offsets given, so every
    tracking error is against that portfolio and is understated. A row of `by_tranches` with one
    schedule measured where several exist says nothing about the spread: its spread columns and its
    tracking error are missing values, not zeros. The same holds for `luck` with a single offset.
    """
    from factorlab.research.sharpe_statistics import sharpe_moments, sharpe_variance

    if isinstance(returns_by_offset, pd.DataFrame) and _PORTFOLIO in returns_by_offset.columns:
        raise ValueError(f'returns_by_offset has a column "{_PORTFOLIO}": that is the portfolio this function adds, '
                         "not a schedule. Drop it first.")
    mat = _clean(returns_by_offset)
    n_cols = mat.shape[1]
    if all(isinstance(c, (int, np.integer)) and not isinstance(c, bool) for c in mat.columns) and n_cols > 1:
        if not all(a < b for a, b in zip(mat.columns, mat.columns[1:])):
            raise ValueError("The columns are integer offsets out of order: give them in ascending order.")
    if mat.shape[0] < 4:
        raise ValueError(f"Only {mat.shape[0]} dates have a return for every offset; at least 4 are needed.")
    ann = float(ann_factor)
    if not np.isfinite(ann) or ann <= 0.0:
        raise ValueError("ann_factor must be positive and finite.")
    full = n_cols if period is None else _whole(period, "period")
    if full < n_cols or full % n_cols != 0:
        raise ValueError(f"period ({full}) must be a multiple of the number of offsets given ({n_cols}).")
    flat = [c for c in mat.columns if _is_flat(mat[c])]
    if flat:
        raise ValueError(f"Offsets whose returns do not vary over the common dates have no Sharpe ratio: {flat[:5]}. "
                         "A schedule that has not traded yet should be cut from the start of the sample.")
    divisors = [n for n in range(1, n_cols + 1) if n_cols % n == 0]
    counts = divisors if tranches is None else sorted({_whole(n, "tranches") for n in tranches})
    bad = [n for n in counts if n not in divisors]
    if bad:
        raise ValueError(f"tranches must divide the number of offsets ({n_cols}), got {bad}.")

    everything = tranche_returns(mat)
    rows = {}
    for col in mat.columns:
        rows[col] = {**_stats(mat[col], ann), "tracking_error": float((mat[col] - everything).std(ddof=1) * np.sqrt(ann))}
    rows[_PORTFOLIO] = {**_stats(everything, ann), "tracking_error": 0.0}
    by_offset = pd.DataFrame.from_dict(rows, orient="index")
    by_offset.index.name = "offset"

    labels = list(mat.columns)
    table = {}
    for n in counts:
        stats = []
        for schedule in rebalance_schedules(n_cols, n):
            r = tranche_returns(mat, [labels[i] for i in schedule])
            stats.append({**_stats(r, ann), "tracking_error": float((r - everything).std(ddof=1) * np.sqrt(ann))})
        frame = pd.DataFrame(stats)
        several = len(frame) > 1
        possible = full // n
        unknown = not several and possible > 1           # one schedule measured of several: the spread is not known
        alone = np.nan if unknown else 0.0
        table[n] = {
            "n_schedules": len(frame),
            "n_possible": possible,
            "ann_return_mean": float(frame["ann_return"].mean()),
            "ann_return_min": float(frame["ann_return"].min()),
            "ann_return_max": float(frame["ann_return"].max()),
            "ann_return_range": float(frame["ann_return"].max() - frame["ann_return"].min()) if several else alone,
            "ann_return_std": float(frame["ann_return"].std(ddof=1)) if several else alone,
            "sharpe_mean": float(frame["sharpe"].mean()),
            "sharpe_min": float(frame["sharpe"].min()),
            "sharpe_max": float(frame["sharpe"].max()),
            "sharpe_range": float(frame["sharpe"].max() - frame["sharpe"].min()) if several else alone,
            "sharpe_std": float(frame["sharpe"].std(ddof=1)) if several else alone,
            "wealth_ratio": np.nan if unknown else float(frame["final_wealth"].max() / frame["final_wealth"].min()),
            "tracking_error": np.nan if unknown else float(frame["tracking_error"].mean()),
        }
    by_tranches = pd.DataFrame.from_dict(table, orient="index")
    by_tranches.index.name = "n_tranches"

    single = by_offset.drop(index=_PORTFOLIO)
    several = len(single) > 1
    alone = np.nan if full > 1 else 0.0                  # one offset of several: nothing is known about the luck
    m = sharpe_moments(everything)
    se = float(np.sqrt(sharpe_variance(m["sharpe"], m["n_obs"], m["skew"], m["kurtosis"], m["autocorr"]) * ann))
    sharpe_std = float(single["sharpe"].std(ddof=1)) if several else alone
    luck = pd.Series({
        "n_offsets": n_cols,
        "period": full,
        "sharpe_range": float(single["sharpe"].max() - single["sharpe"].min()) if several else alone,
        "sharpe_std": sharpe_std,
        "ann_return_range": float(single["ann_return"].max() - single["ann_return"].min()) if several else alone,
        "ann_return_std": float(single["ann_return"].std(ddof=1)) if several else alone,
        "wealth_ratio": float(single["final_wealth"].max() / single["final_wealth"].min()) if several else (alone + 1.0),
        "tracking_error": float(single["tracking_error"].mean()) if several else alone,
        "sharpe_std_error": se,
        "luck_to_noise": sharpe_std / se if se > 0.0 else np.nan,
    }, name="timing_luck")

    out_returns = mat.copy()
    out_returns[_PORTFOLIO] = everything
    return {"by_offset": by_offset, "by_tranches": by_tranches, "luck": luck, "returns": out_returns}


def timing_luck_sweep(
    run: Callable[[int], pd.Series],
    period: int,
    offsets: Optional[Sequence[int]] = None,
    start: Any = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Run the same backtest for every rebalance offset and measure the timing luck.

    Parameters
    ----------
    run : ``run(offset)`` returns the per-bar simple returns (a Series indexed by date, each date once)
        of the strategy when its first rebalance is `offset` bars later than the base schedule.
        Everything else must be the same. For a walk-forward function with a `start` date, pass the
        date `offset` bars later; for one that rebalances every `step` rows of its input, drop the
        first `offset` rows.
    period : bars between rebalances.
    offsets : offsets to run. Default ``0 .. period - 1``. A subset (for a slow backtest) must be evenly
        spaced, for example ``range(0, 20, 4)``. The result then describes the schedules that were run:
        the spread between single schedules is measured on fewer of them, tracking errors are against
        the portfolio of the offsets run (understated), and the row of `by_tranches` with as many
        tranches as offsets run is one schedule of several, so its spread is reported as missing.
    start : first date of the comparison. Default: the first date on which every schedule has a return.
        A schedule that starts later is flat before its first trade if `run` returns zeros there, which
        would count as luck, so the common start should be after the last first trade. A date without a
        timezone is read in the timezone of the returns' dates.
    **kwargs : passed to `timing_luck` (`ann_factor`, `tranches`).
    """
    period = _whole(period, "period")
    if period < 1:
        raise ValueError("period must be at least 1.")
    chosen = list(range(period)) if offsets is None else [_whole(o, "offsets") for o in offsets]
    if not chosen or len(set(chosen)) != len(chosen) or min(chosen) < 0 or max(chosen) >= period:
        raise ValueError(f"offsets must be distinct integers in 0 .. {period - 1}.")
    if len(chosen) > 1:
        ordered = sorted(chosen)
        gaps = {b - a for a, b in zip(ordered, ordered[1:])}
        gaps.add(ordered[0] + period - ordered[-1])
        if len(gaps) != 1:
            raise ValueError("offsets must be evenly spaced over the period (for example range(0, 20, 4)).")
    series = {}
    for offset in sorted(chosen):
        r = run(offset)
        if not isinstance(r, pd.Series):
            raise TypeError(f"run({offset}) must return a pandas Series of returns, got {type(r).__name__}.")
        if r.index.has_duplicates:
            raise ValueError(f"run({offset}) returned repeated dates.")
        series[offset] = r
    mat = pd.concat(series, axis=1, sort=True)
    if start is not None:
        if isinstance(mat.index, pd.DatetimeIndex):
            stamp = pd.Timestamp(start)
            if mat.index.tz is not None and stamp.tzinfo is None:
                stamp = stamp.tz_localize(mat.index.tz)
            elif mat.index.tz is None and stamp.tzinfo is not None:
                raise ValueError("start has a timezone and the dates of the returns have none.")
            mat = mat.loc[mat.index >= stamp]
        else:
            mat = mat.loc[start:]
    return timing_luck(mat, period=period, **kwargs)
