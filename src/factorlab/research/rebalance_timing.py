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
over variants on one calendar therefore selects on luck, and the average over the calendars removes
it at no cost.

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

Use. Never choose the offset by its performance. Report a strategy by the row "all offsets" (the
average schedule), and compare variants by that row. `luck_to_noise` is the dispersion of the Sharpe
ratio between offsets relative to the standard error of the Sharpe ratio; its square is roughly the
variance that belongs to the calendar relative to the variance all calendars share. When a trial is
logged in a `TrialRegistry`, log the all-offsets return, so that the calendar is not one more thing
that was searched.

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

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "rebalance_schedules",
    "tranche_returns",
    "timing_luck",
    "timing_luck_sweep",
]


def rebalance_schedules(period: int, n_tranches: int = 1) -> List[Tuple[int, ...]]:
    """
    Evenly spaced groups of rebalance offsets.

    `period` bars between rebalances give offsets ``0 .. period - 1``. A portfolio of `n_tranches`
    equal parts rebalances one part every ``period / n_tranches`` bars, so `n_tranches` must divide
    `period`, and there are ``period / n_tranches`` such portfolios.
    """
    period, n_tranches = int(period), int(n_tranches)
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
    out = returns_by_offset.astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="any").sort_index()
    if out.shape[0] < 2:
        raise ValueError("Fewer than two dates have a return for every offset.")
    if (out <= -1.0).any().any():
        raise ValueError("A return of -100% or less: simple per-bar returns are expected.")
    return out


def tranche_returns(returns_by_offset: pd.DataFrame, offsets: Optional[Iterable[Any]] = None) -> pd.Series:
    """
    Per-bar return of a portfolio split equally, at the first date, between the schedules `offsets`.

    Each part compounds on its own and no capital moves between parts afterwards, as when each tranche
    is rebalanced only on its own day. `offsets` are column labels; default all columns. Only dates on
    which every column of `returns_by_offset` has a return are used.
    """
    mat = _clean(returns_by_offset)
    cols = list(mat.columns) if offsets is None else list(offsets)
    missing = [c for c in cols if c not in mat.columns]
    if missing or not cols:
        raise KeyError(f"Offsets not in returns_by_offset: {missing}." if missing else "offsets is empty.")
    wealth = (1.0 + mat[cols]).cumprod()
    total = wealth.mean(axis=1)
    out = total.pct_change()
    out.iloc[0] = float(total.iloc[0] - 1.0)
    return out.rename("tranches")


def _stats(r: pd.Series, ann_factor: float) -> Dict[str, float]:
    n = int(r.shape[0])
    wealth = (1.0 + r).cumprod()
    vol = float(r.std(ddof=1) * np.sqrt(ann_factor))
    mean = float(r.mean() * ann_factor)
    return {
        "ann_return": float(wealth.iloc[-1] ** (ann_factor / n) - 1.0),
        "volatility": vol,
        "sharpe": mean / vol if vol > 0.0 else np.nan,
        "max_drawdown": float((wealth / wealth.cummax() - 1.0).min()),
        "final_wealth": float(wealth.iloc[-1]),
    }


def timing_luck(
    returns_by_offset: pd.DataFrame,
    ann_factor: float = 252,
    tranches: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    How much the track record of one strategy depends on the rebalance calendar.

    Parameters
    ----------
    returns_by_offset : per-bar simple returns (dates x offsets) of the same strategy rebalanced with
        each offset, net of costs if costs matter. The columns are the offsets in order; their number
        is the rebalance period. Only dates on which every offset has a return are used, so cut the
        start where some schedules have not made their first trade.
    ann_factor : bars per year.
    tranches : numbers of tranches to report. Default: every divisor of the number of offsets.

    Returns
    -------
    dict with
      `by_offset`: DataFrame, one row per offset plus the row "all offsets" (the portfolio of all of
          them, `tranche_returns`): `ann_return` (compound), `volatility`, `sharpe`, `max_drawdown`,
          `final_wealth`, `tracking_error` (annual, against "all offsets").
      `by_tranches`: DataFrame indexed by the number of tranches: `n_schedules`, the mean, lowest,
          highest and standard deviation of `ann_return` and `sharpe` across the schedules, their
          ranges, the ratio of the highest to the lowest final wealth, and the mean `tracking_error`
          against "all offsets". One tranche is the plain strategy; as many tranches as offsets is one
          portfolio, with no luck left.
      `luck`: Series for one tranche: `sharpe_range`, `sharpe_std`, `ann_return_range`,
          `ann_return_std`, `wealth_ratio`, `tracking_error`, `sharpe_std_error` (standard error of the
          Sharpe ratio of "all offsets", with skewness, fat tails and serial correlation) and
          `luck_to_noise` = `sharpe_std` / `sharpe_std_error`.
      `returns`: the cleaned returns with the column "all offsets" added.
    """
    from factorlab.research.sharpe_statistics import sharpe_moments, sharpe_variance

    mat = _clean(returns_by_offset)
    period = mat.shape[1]
    ann = float(ann_factor)
    if ann <= 0.0:
        raise ValueError("ann_factor must be positive.")
    divisors = [n for n in range(1, period + 1) if period % n == 0]
    counts = divisors if tranches is None else sorted({int(n) for n in tranches})
    bad = [n for n in counts if n not in divisors]
    if bad:
        raise ValueError(f"tranches must divide the number of offsets ({period}), got {bad}.")

    everything = tranche_returns(mat)
    rows = {}
    for col in mat.columns:
        rows[col] = {**_stats(mat[col], ann), "tracking_error": float((mat[col] - everything).std(ddof=1) * np.sqrt(ann))}
    rows["all offsets"] = {**_stats(everything, ann), "tracking_error": 0.0}
    by_offset = pd.DataFrame.from_dict(rows, orient="index")
    by_offset.index.name = "offset"

    labels = list(mat.columns)
    table = {}
    for n in counts:
        stats = []
        for schedule in rebalance_schedules(period, n):
            r = tranche_returns(mat, [labels[i] for i in schedule])
            stats.append({**_stats(r, ann), "tracking_error": float((r - everything).std(ddof=1) * np.sqrt(ann))})
        frame = pd.DataFrame(stats)
        several = len(frame) > 1
        table[n] = {
            "n_schedules": len(frame),
            "ann_return_mean": float(frame["ann_return"].mean()),
            "ann_return_min": float(frame["ann_return"].min()),
            "ann_return_max": float(frame["ann_return"].max()),
            "ann_return_range": float(frame["ann_return"].max() - frame["ann_return"].min()),
            "ann_return_std": float(frame["ann_return"].std(ddof=1)) if several else 0.0,
            "sharpe_mean": float(frame["sharpe"].mean()),
            "sharpe_min": float(frame["sharpe"].min()),
            "sharpe_max": float(frame["sharpe"].max()),
            "sharpe_range": float(frame["sharpe"].max() - frame["sharpe"].min()),
            "sharpe_std": float(frame["sharpe"].std(ddof=1)) if several else 0.0,
            "wealth_ratio": float(frame["final_wealth"].max() / frame["final_wealth"].min()),
            "tracking_error": float(frame["tracking_error"].mean()),
        }
    by_tranches = pd.DataFrame.from_dict(table, orient="index")
    by_tranches.index.name = "n_tranches"

    single = by_offset.drop(index="all offsets")
    several = len(single) > 1
    m = sharpe_moments(everything)
    se = float(np.sqrt(sharpe_variance(m["sharpe"], m["n_obs"], m["skew"], m["kurtosis"], m["autocorr"]) * ann))
    sharpe_std = float(single["sharpe"].std(ddof=1)) if several else 0.0
    luck = pd.Series({
        "n_offsets": period,
        "sharpe_range": float(single["sharpe"].max() - single["sharpe"].min()),
        "sharpe_std": sharpe_std,
        "ann_return_range": float(single["ann_return"].max() - single["ann_return"].min()),
        "ann_return_std": float(single["ann_return"].std(ddof=1)) if several else 0.0,
        "wealth_ratio": float(single["final_wealth"].max() / single["final_wealth"].min()),
        "tracking_error": float(single["tracking_error"].mean()),
        "sharpe_std_error": se,
        "luck_to_noise": sharpe_std / se if se > 0.0 else np.nan,
    }, name="timing_luck")

    out_returns = mat.copy()
    out_returns["all offsets"] = everything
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
    run : ``run(offset)`` returns the per-bar simple returns (a Series indexed by date) of the strategy
        when its first rebalance is `offset` bars later than the base schedule. Everything else must be
        the same. For a walk-forward function with a `start` date, pass the date `offset` bars later;
        for one that rebalances every `step` rows of its input, drop the first `offset` rows.
    period : bars between rebalances.
    offsets : offsets to run. Default ``0 .. period - 1``. A subset (for a slow backtest) must be evenly
        spaced, for example ``range(0, 20, 4)``, so that the tranche table still makes sense.
    start : first date of the comparison. Default: the first date on which every schedule has a return.
        A schedule that starts later is flat before its first trade if `run` returns zeros there, which
        would count as luck, so the common start should be after the last first trade.
    **kwargs : passed to `timing_luck` (`ann_factor`, `tranches`).
    """
    period = int(period)
    if period < 1:
        raise ValueError("period must be at least 1.")
    chosen = list(range(period)) if offsets is None else [int(o) for o in offsets]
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
        series[offset] = r
    mat = pd.concat(series, axis=1, sort=True)
    if start is not None:
        mat = mat.loc[mat.index >= pd.Timestamp(start)] if isinstance(mat.index, pd.DatetimeIndex) else mat.loc[start:]
    return timing_luck(mat, **kwargs)
