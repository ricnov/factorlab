"""
What a list of shares does when rates, oil or the dollar move.

:func:`~factorlab.risk.characteristics.macro_sensitivities` gives every stock a sensitivity to use as
a style of the risk model. This module answers the question of somebody who holds a list: *if the
ten-year yield rises, what do my holdings do that the market does not?* It reads the answer from the
past returns of today's weights (:func:`backcast_returns`) with one regression
(:func:`macro_reading`), in units a person can check against the news: the return on a typical
month's move of each series, with its standard error.

A reading like this is an estimate from one year of returns, and estimates of this kind are mostly
noise for a diversified list. :func:`macro_reading` therefore also says how much of each number to
expect again and how often its direction held, from what became of 16,008 such readings of lists of
ten S&P 500 shares from 2016 to 2026 (:data:`TRUST_BY_T`).

References
----------
- Hansen, L. P., & Hodrick, R. J. (1980). Forward Exchange Rates as Optimal Predictors of Future
  Spot Rates. *Journal of Political Economy* 88(5), 829-853 (standard errors of regressions on
  overlapping returns).
- Newey, W. K., & West, K. D. (1987). A Simple, Positive Semi-Definite, Heteroskedasticity and
  Autocorrelation Consistent Covariance Matrix. *Econometrica* 55(3), 703-708.
- MacKinnon, J. G., & White, H. (1985). Some Heteroskedasticity-Consistent Covariance Matrix
  Estimators with Improved Finite Sample Properties. *Journal of Econometrics* 29(3), 305-325.
- Chen, N.-F., Roll, R., & Ross, S. A. (1986). Economic Forces and the Stock Market. *Journal of
  Business* 59(3), 383-403 (macroeconomic series as sources of common risk).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = ["MacroReading", "TRUST_BY_T", "backcast_returns", "macro_reading", "trust_of"]


def backcast_returns(weights: pd.Series, returns: pd.DataFrame, min_weight: float = 0.9) -> pd.Series:
    """
    The return today's weights would have had on every past bar.

    Parameters
    ----------
    weights : pd.Series
        Weight by asset, long only; they are scaled to add up to one. Assets that ``returns`` does not
        have count as missing on every bar.
    returns : pd.DataFrame
        Simple returns, dates in the rows and assets in the columns.
    min_weight : float
        Share of the weights that needs a return on a bar. Where less has one the bar is NaN; where
        more has one the assets without a return are left out of that bar and the rest scaled up (a
        share listed eight months ago does not cost the list its history).

    Returns
    -------
    pd.Series
        Indexed like ``returns``.
    """
    w = pd.to_numeric(pd.Series(weights), errors="coerce").dropna()
    w = w[w != 0.0]
    if w.empty:
        raise ValueError("weights has no position.")
    if (w < 0.0).any():
        raise ValueError("weights must be long only.")
    if not 0.0 < float(min_weight) <= 1.0:
        raise ValueError("min_weight must be in (0, 1].")
    w = w / float(w.sum())
    have = [a for a in w.index if a in returns.columns]
    if not have:
        return pd.Series(np.nan, index=returns.index, name="backcast")
    r = returns[have].to_numpy(dtype=float)
    wv = w.reindex(have).to_numpy(dtype=float)
    seen = np.isfinite(r)
    covered = seen @ wv
    total = np.where(seen, r, 0.0) @ wv
    out = np.where(covered >= float(min_weight) - 1e-12, total / np.where(covered > 0.0, covered, 1.0), np.nan)
    return pd.Series(out, index=returns.index, name="backcast")


#: What became of a reading in the six months after it, by the size of its t-statistic:
#: ``(|t| from, share of the reading that came back, share of the readings whose direction held)``.
#: Measured on 16,008 readings of lists of ten S&P 500 shares (thirty random lists, one list from each sector
#: and the two extremes of five styles, every month from 2016 to mid-2026), each read on one year of returns
#: against the ten-year Treasury yield, the oil price and the dollar, and scored on the six months after it.
#: Lists of twenty shares gave the same table. ``docs/macro_reading.md`` has the measurement.
TRUST_BY_T: Tuple[Tuple[float, float, float], ...] = (
    (0.0, 0.55, 0.57),
    (1.0, 0.55, 0.68),
    (2.0, 0.55, 0.77),
    (3.0, 0.55, 0.83),
    (4.0, 0.70, 0.92),
)


def trust_of(t_stat: Any, table: Sequence[Tuple[float, float, float]] = TRUST_BY_T) -> Tuple[Any, Any]:
    """
    What to expect of a reading with this t-statistic: the share of it that came back later, and how often its
    direction held (two step functions of ``|t|``; NaN for a t-statistic that is not a number).
    """
    t = np.abs(np.asarray(t_stat, dtype=float))
    edges = np.array([row[0] for row in table], dtype=float)
    at = np.clip(np.searchsorted(edges, np.where(np.isfinite(t), t, 0.0), side="right") - 1, 0, len(edges) - 1)
    out = []
    for column in (1, 2):
        values = np.where(np.isfinite(t), np.array([row[column] for row in table], dtype=float)[at], np.nan)
        out.append(float(values) if np.ndim(t_stat) == 0 else values)
    return out[0], out[1]


@dataclass
class MacroReading:
    """
    Result of :func:`macro_reading`.

    ``table`` has one row per series: ``slope`` (return per unit of the shock: per percentage point of
    a yield, per unit of log return of a price), ``std_error`` and ``t_stat`` of it, ``typical_move``
    (one standard deviation of the series over ``horizon`` bars, measured on the bars of the
    regression), ``effect`` (the return on such a move up, with the market unchanged) with
    ``effect_error``, ``trust`` (the share of such a reading that came back in the following six months,
    :data:`TRUST_BY_T`), ``expected`` (``effect * trust``) and ``direction_held`` (how often the direction of such a
    reading held).

    ``market_beta`` is the slope on the market's return (NaN without one), ``observations`` the number
    of bars in the regression (they overlap: about ``observations / return_bars`` are independent),
    ``share_explained`` the part of the variance the market leaves that the series account for, and
    ``start`` and ``end`` the first and the last bar used.
    """

    table: pd.DataFrame
    market_beta: float
    observations: int
    share_explained: float
    window: int
    return_bars: int
    horizon: int
    start: Optional[pd.Timestamp] = None
    end: Optional[pd.Timestamp] = None

    def to_dict(self) -> dict:
        """Plain numbers, for a JSON file."""
        return {
            "series": {str(k): {c: (None if not np.isfinite(v) else float(v)) for c, v in row.items()}
                       for k, row in self.table.to_dict(orient="index").items()},
            "market_beta": None if not np.isfinite(self.market_beta) else float(self.market_beta),
            "observations": int(self.observations),
            "share_explained": None if not np.isfinite(self.share_explained) else float(self.share_explained),
            "window": int(self.window), "return_bars": int(self.return_bars), "horizon": int(self.horizon),
            "start": None if self.start is None else str(pd.Timestamp(self.start).date()),
            "end": None if self.end is None else str(pd.Timestamp(self.end).date()),
        }


#: The least a residual's divisor may be in the leverage correction: a bar that decides the fit alone is not
#: blown up more than five times.
_LEAST_LEFT = 0.2


def _overlap_covariance(X: np.ndarray, e: np.ndarray, lags: int) -> np.ndarray:
    """
    Covariance of the OLS coefficients when the errors are correlated over ``lags`` bars.

    Hansen and Hodrick's estimate (every lag up to ``lags`` counted in full) is the right one for sums
    of ``lags + 1`` overlapping bars, but it can come out with a negative variance in a short sample;
    then the Newey-West estimate over twice the lags, which cannot, is used instead.
    """
    n, p = X.shape
    bread = np.linalg.pinv(X.T @ X)
    # A fitted residual is smaller than the error it stands for, the more so the more the bar weighs in the fit
    # (MacKinnon and White's HC3 divides it by one less its leverage). A bar of overlapping sums shares its data
    # with lags more bars, so it weighs lags + 1 times its own leverage. Without this the errors are a sixth too
    # small on a year of weekly sums (notes of macro_reading).
    leverage = np.einsum("ij,jk,ik->i", X, bread, X)
    g = X * (e / np.clip(1.0 - (lags + 1) * leverage, _LEAST_LEFT, None))[:, None]

    def meat(weight: Any, depth: int) -> np.ndarray:
        s = g.T @ g
        for lag in range(1, min(depth, n - 1) + 1):
            c = g[lag:].T @ g[:-lag]
            s = s + weight(lag) * (c + c.T)
        return s

    cov = bread @ meat(lambda lag: 1.0, lags) @ bread
    white = bread @ (g.T @ g) @ bread
    # a variance below the one that ignores the overlap altogether is the sign of a failed estimate
    if lags > 0 and (not np.isfinite(cov).all() or (np.diag(cov) < np.diag(white)).any()):
        depth = 2 * lags
        cov = bread @ meat(lambda lag: 1.0 - lag / (depth + 1.0), depth) @ bread
        cov = np.where(np.eye(p, dtype=bool) & (cov < white), white, cov)
    return cov


def macro_reading(
    returns: pd.Series,
    shocks: pd.DataFrame,
    market: Optional[pd.Series] = None,
    window: int = 252,
    return_bars: int = 5,
    horizon: int = 21,
    min_coverage: float = 0.5,
    as_of: Optional[Any] = None,
    trust: Optional[Sequence[Tuple[float, float, float]]] = TRUST_BY_T,
) -> MacroReading:
    """
    What a series of returns did when macroeconomic series moved, beyond what the market did.

    One regression over the last ``window`` bars of the return on the market's return and on the
    shocks, all summed over ``return_bars`` bars: the same definition as
    :func:`~factorlab.risk.characteristics.macro_sensitivities`, for one series of returns instead of
    every stock, with standard errors that know that the sums overlap.

    Parameters
    ----------
    returns : pd.Series
        Simple returns by date: a share, a fund, or the past of today's list
        (:func:`backcast_returns`).
    shocks : pd.DataFrame
        Indexed by date, one column per series, the shock of each bar
        (:func:`~factorlab.risk.characteristics.macro_shocks`): the change of a yield in percentage
        points, the log return of a price. A bar without a shock is left out, with the sums it is
        part of.
    market : pd.Series, optional
        Return of the market, or of the reference the list is measured against, to hold in the
        regression. Without it a reading mostly repeats the list's beta, because every macro series
        moves with the equity market.
    window : int
        Bars of the regression.
    return_bars : int
        Bars over which returns and shocks are summed (5: series of different markets are not quoted
        at the same hour).
    horizon : int
        Bars of the "typical move" the effects are quoted for (21: a month).
    min_coverage : float
        Share of the window's sums that must be complete.
    as_of : date-like, optional
        Last bar to use. Default: the last bar of ``returns`` that has a value.
    trust : sequence of ``(|t| from, share, direction)``, optional
        The table behind the ``trust`` and ``direction_held`` columns. None leaves ``trust`` at one and
        ``direction_held`` empty: a table measured on lists of ten shares says nothing about a single share.

    Returns
    -------
    MacroReading

    Raises
    ------
    ValueError
        When fewer than ``min_coverage`` of the window's sums are complete, or a series does not
        move.

    Notes
    -----
    The series are read together, so each effect is "with the other series unchanged". Series that
    move together (two yields) share what they have in common arbitrarily and get wide errors.

    The standard errors allow for the overlap of the sums, for changing volatility and for the few
    separate observations a year of weekly sums holds (about fifty, for five coefficients): fitted
    residuals are divided by one less ``return_bars`` times their leverage, which is MacKinnon and
    White's HC3 for bars that share their data with their neighbours. Against series that had
    nothing to do with the returns, 4.4% of the readings of lists of ten S&P 500 shares were more
    than 1.96 standard errors from zero; without the division, 8.9%.

    ``trust`` is the share of a reading that the following six months gave back, about 0.55. It is
    what the noise of one year's estimate alone implies (64% of the variance of the readings was
    real), so the sensitivities of a list changed little over six months.
    """
    if not isinstance(shocks, pd.DataFrame) or shocks.shape[1] == 0:
        raise ValueError("shocks must be a DataFrame with one column per series.")
    window, k, horizon = int(window), int(return_bars), int(horizon)
    if k < 1 or window < 4 * k or horizon < 1:
        raise ValueError("return_bars must be >= 1, window >= 4 * return_bars and horizon >= 1.")
    y = pd.to_numeric(pd.Series(returns), errors="coerce")
    y.index = pd.DatetimeIndex(y.index)
    y = y[~y.index.duplicated(keep="last")].sort_index()
    if as_of is not None:
        y = y.loc[: pd.Timestamp(as_of)]
    if not y.notna().any():
        raise ValueError("returns has no value.")
    y = y.loc[: y.last_valid_index()]
    frame = pd.DataFrame({"__y": y})
    names = [str(c) for c in shocks.columns]
    if len(set(names)) < len(names) or {"__y", "__market"} & set(names):
        raise ValueError("The columns of shocks need names of their own.")
    s = shocks.apply(pd.to_numeric, errors="coerce")
    s.index = pd.DatetimeIndex(s.index)
    s = s[~s.index.duplicated(keep="last")].reindex(frame.index)
    for name, column in zip(names, s.columns):
        frame[name] = s[column].to_numpy()
    if market is not None:
        m = pd.to_numeric(pd.Series(market), errors="coerce")
        m.index = pd.DatetimeIndex(m.index)
        frame.insert(1, "__market", m[~m.index.duplicated(keep="last")].reindex(frame.index).to_numpy())
    tail = frame.iloc[-(window + k - 1):]
    sums = tail.rolling(k, min_periods=k).sum().iloc[k - 1:] if k > 1 else tail
    complete = sums.dropna()
    n = len(complete)
    if n < max(int(np.ceil(float(min_coverage) * window)), len(frame.columns) + 2):
        raise ValueError(f"Only {n} of {window} bars have the return and every series.")
    regressors = [c for c in complete.columns if c != "__y"]
    X = np.column_stack([np.ones(n), complete[regressors].to_numpy(dtype=float)])
    spread = X[:, 1:].std(axis=0)
    flat = [regressors[i] for i in np.flatnonzero(~(spread > 0.0))]
    if flat:
        raise ValueError(f"Series that do not move in the window: {[c.replace('__', '') for c in flat]}.")
    target = complete["__y"].to_numpy(dtype=float)
    coef, *_ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ coef
    cov = _overlap_covariance(X, resid, k - 1)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    at = {c: i + 1 for i, c in enumerate(regressors)}
    rows = {}
    for name in names:
        i = at[name]
        move = float(spread[i - 1]) * np.sqrt(horizon / k)
        t_stat = coef[i] / se[i] if se[i] > 0.0 else np.nan
        share, held = (1.0, np.nan) if trust is None else trust_of(t_stat, trust)
        rows[name] = {
            "slope": coef[i], "std_error": se[i], "t_stat": t_stat, "typical_move": move,
            "effect": coef[i] * move, "effect_error": se[i] * move, "trust": share,
            "expected": coef[i] * move * share, "direction_held": held,
        }
    # what the series explain of the part the market leaves
    if market is not None:
        base = np.column_stack([np.ones(n), complete["__market"].to_numpy(dtype=float)])
        left = target - base @ np.linalg.lstsq(base, target, rcond=None)[0]
    else:
        left = target - target.mean()
    denom = float(left @ left)
    explained = 1.0 - float(resid @ resid) / denom if denom > 0.0 else np.nan
    return MacroReading(
        table=pd.DataFrame.from_dict(rows, orient="index"),
        market_beta=float(coef[at["__market"]]) if market is not None else float("nan"),
        observations=n, share_explained=explained, window=window, return_bars=k, horizon=horizon,
        start=complete.index[0], end=complete.index[-1],
    )
