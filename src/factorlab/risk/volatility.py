"""
Volatility forecasts of a single return series
==============================================

GARCH(1,1) (Bollerslev 1986) and its asymmetric extension (Glosten,
Jagannathan and Runkle 1993), estimated by Gaussian quasi maximum likelihood
with variance targeting (Engle and Mezrich 1996), and their forecasts over a
horizon of several bars.

A weighted average of past squared returns (an EWMA) has no level to return
to: after a shock it forecasts the same variance for tomorrow and for the
average day of next month. A GARCH model adds that level, the long-run
variance, and the speed at which the distance to it fades, the persistence.
The two are what a forecast over a horizon needs.

:class:`GarchVolatility` produces the forecasts out of sample: the parameters
used at a date are estimated on the returns up to an earlier date, and the
variance recursion never reads a later return.
:class:`~factorlab.risk.factor_model.FactorRiskModel` uses it for the market
factor (``market_vol="garch"``, its default for a model with a market
factor).

References
----------
Bollerslev, T. (1986). Generalized autoregressive conditional
    heteroskedasticity. Journal of Econometrics 31(3), 307-327.
Bollerslev, T. & Wooldridge, J. M. (1992). Quasi-maximum likelihood
    estimation and inference in dynamic models with time-varying covariances.
    Econometric Reviews 11(2), 143-172.
Engle, R. & Mezrich, J. (1996). GARCH for groups. Risk 9(8), 36-40.
Glosten, L., Jagannathan, R. & Runkle, D. (1993). On the relation between the
    expected value and the volatility of the nominal excess return on stocks.
    Journal of Finance 48(5), 1779-1801.
Hansen, P. R. & Lunde, A. (2005). A forecast comparison of volatility models:
    does anything beat a GARCH(1,1)? Journal of Applied Econometrics 20(7),
    873-889.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.signal import lfilter

__all__ = ["GarchParameters", "GarchVolatility", "fit_garch", "garch_variance", "garch_horizon_variance"]

_MIN_FIT_OBS = 20                                              # returns below which no likelihood is maximized
_GRID_PERSISTENCE = (0.5, 0.8, 0.9, 0.94, 0.97, 0.985, 0.995)
_GRID_NEWS = (0.03, 0.06, 0.1, 0.15, 0.25, 0.4)                # share of the persistence carried by the latest return
_GRID_ASYMMETRY = (0.0, 0.5, 1.0)                              # share of that news carried by negative returns only
_PARAMETER_COLUMNS = ["alpha", "beta", "gamma", "persistence", "long_run_variance", "n_obs"]


@dataclass(frozen=True)
class GarchParameters:
    """
    Parameters of the variance recursion

        ``s[t+1] = omega + (alpha + gamma * 1[r[t] < 0]) * r[t]**2 + beta * s[t]``

    with ``omega = long_run_variance * (1 - persistence)``. ``gamma`` is 0 in
    the symmetric model.
    """

    alpha: float
    beta: float
    gamma: float
    long_run_variance: float
    n_obs: int = 0

    @property
    def persistence(self) -> float:
        """Share of the distance to the long-run variance that is still there one bar later
        (``alpha + gamma / 2 + beta``: a negative return is taken to be as likely as a positive one)."""
        return self.alpha + 0.5 * self.gamma + self.beta

    @property
    def omega(self) -> float:
        return self.long_run_variance * (1.0 - self.persistence)

    @property
    def half_life(self) -> float:
        """Bars until half of the distance to the long-run variance has faded."""
        p = self.persistence
        if p <= 0.0:
            return 0.0
        return float(np.log(0.5) / np.log(p)) if p < 1.0 else float("inf")


def _finite(returns: Union[pd.Series, np.ndarray]) -> np.ndarray:
    r = np.asarray(returns, dtype=float).ravel()
    return r[np.isfinite(r)]


def _next_variance(r: np.ndarray, alpha: float, beta: float, gamma: float, long_run: float) -> np.ndarray:
    """The recursion as a linear filter of the squared returns, started at the long-run variance."""
    news = (alpha + gamma * (r < 0.0)) * r ** 2 if gamma else alpha * r ** 2
    x = long_run * (1.0 - alpha - 0.5 * gamma - beta) + news
    out, _ = lfilter([1.0], [1.0, -beta], x, zi=[beta * long_run])
    return out


def garch_variance(returns: Union[pd.Series, np.ndarray], params: GarchParameters) -> np.ndarray:
    """
    Variance of the next bar after each return.

    Element ``t`` is the forecast for bar ``t + 1`` made with the returns up
    to ``t``. The recursion starts from the long-run variance; missing returns
    are dropped first, so the result has one element per finite return.
    """
    return _next_variance(_finite(returns), params.alpha, params.beta, params.gamma, params.long_run_variance)


def garch_horizon_variance(
    next_variance: Union[float, np.ndarray], params: GarchParameters, horizon: int = 1
) -> Union[float, np.ndarray]:
    """
    Mean variance per bar over the next ``horizon`` bars, given the variance
    of the next bar.

    The expected variance ``k`` bars ahead is the long-run variance plus the
    present distance to it times ``persistence ** (k - 1)``; this is the mean
    of those over ``k = 1 .. horizon``. Multiply by ``horizon`` for the
    variance of the return over the whole horizon.
    """
    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be >= 1.")
    p = params.persistence
    if h == 1 or p >= 1.0:
        return next_variance
    k = (1.0 - p ** h) / (h * (1.0 - p))
    return params.long_run_variance + (np.asarray(next_variance, dtype=float) - params.long_run_variance) * k


def _unpack(x: np.ndarray, asymmetric: bool) -> Tuple[float, float, float]:
    """(persistence, news share[, asymmetry share]) -> (alpha, beta, gamma)."""
    p, u = float(x[0]), float(x[1])
    v = float(x[2]) if asymmetric else 0.0
    news = p * u                                                # alpha + gamma / 2
    return news * (1.0 - v), p * (1.0 - u), 2.0 * news * v


def fit_garch(
    returns: Union[pd.Series, np.ndarray],
    asymmetric: bool = False,
    max_persistence: float = 0.999,
    long_run_variance: Optional[float] = None,
    start: Optional[GarchParameters] = None,
) -> GarchParameters:
    """
    Gaussian quasi maximum likelihood estimate of a GARCH(1,1) model of
    zero-mean returns.

    The long-run variance is the mean squared return (variance targeting)
    unless ``long_run_variance`` is given. That leaves two numbers to
    estimate, both between 0 and 1: the persistence, and the share of it that
    comes from the latest squared return (the rest comes from the previous
    forecast). With ``asymmetric=True`` there is a third: the share of that
    news term carried by negative returns only. The likelihood is evaluated
    on a coarse grid (and at ``start``, when given), then refined from the
    two best points, so the result does not depend on a starting value.

    A normal likelihood is used whatever the distribution of the returns: the
    estimate stays consistent under fat tails (Bollerslev and Wooldridge
    1992), it is only less precise.

    Parameters
    ----------
    returns : pd.Series or array
        Returns of one series, oldest first. Missing values are dropped.
    asymmetric : bool
        Fit the model of Glosten, Jagannathan and Runkle.
    max_persistence : float
        Upper bound of the persistence (below 1: the variance must have a
        level to return to).
    long_run_variance : float, optional
        Use this long-run variance instead of the mean squared return, for
        example one measured on a longer history of an index.
    start : GarchParameters, optional
        An earlier estimate, added to the points the search starts from.
    """
    if not 0.0 < float(max_persistence) < 1.0:
        raise ValueError("max_persistence must be in (0, 1).")
    r = _finite(returns)
    if len(r) < _MIN_FIT_OBS:
        raise ValueError(f"At least {_MIN_FIT_OBS} returns are needed to fit a GARCH model.")
    r2 = r ** 2
    target = float(np.mean(r2)) if long_run_variance is None else float(long_run_variance)
    if not target > 0.0:
        raise ValueError("The long-run variance must be > 0 (the returns are all zero).")
    floor = 1e-8 * target

    def loss(x: np.ndarray) -> float:
        alpha, beta, gamma = _unpack(x, asymmetric)
        nxt = _next_variance(r, alpha, beta, gamma, target)
        s = np.maximum(np.concatenate([[target], nxt[:-1]]), floor)
        return float(np.mean(np.log(s) + r2 / s))

    bounds = [(0.0, float(max_persistence)), (1e-4, 1.0)] + ([(0.0, 1.0)] if asymmetric else [])
    grid = [
        np.array([p, u] + ([v] if asymmetric else []))
        for p in _GRID_PERSISTENCE
        if p <= max_persistence
        for u in _GRID_NEWS
        for v in (_GRID_ASYMMETRY if asymmetric else (0.0,))
    ]
    if start is not None and start.persistence > 0.0:
        news = start.alpha + 0.5 * start.gamma
        x0 = [min(start.persistence, float(max_persistence)), min(max(news / start.persistence, 1e-4), 1.0)]
        grid.append(np.array(x0 + ([0.5 * start.gamma / news if news > 0.0 else 0.0] if asymmetric else [])))
    values = np.array([loss(x) for x in grid])
    best_x, best_f = grid[int(np.argmin(values))], float(values.min())
    lower, upper = [b[0] for b in bounds], [b[1] for b in bounds]
    for i in np.argsort(values)[:2]:
        res = optimize.minimize(loss, grid[int(i)], method="L-BFGS-B", bounds=bounds)
        if np.isfinite(res.fun) and res.fun < best_f:
            best_x, best_f = np.clip(res.x, lower, upper), float(res.fun)
    alpha, beta, gamma = _unpack(best_x, asymmetric)
    return GarchParameters(alpha=alpha, beta=beta, gamma=gamma, long_run_variance=target, n_obs=len(r))


class GarchVolatility:
    """
    GARCH(1,1) variance forecasts of a return series, made out of sample.

    The parameters are estimated on the returns up to each estimation date:
    an expanding window, estimated again every ``refit_every`` bars once
    ``min_obs`` returns exist. The forecast of a date uses the latest
    estimate and the returns up to that date only, so the series of forecasts
    can be scored against what followed.

    Any object with the same two methods, ``fit(returns)`` and
    ``forecast(horizon)``, can take its place in
    :class:`~factorlab.risk.factor_model.FactorRiskModel`.

    Parameters
    ----------
    asymmetric : bool
        Fit the model of Glosten, Jagannathan and Runkle, in which a negative
        return raises the variance more than a positive one of the same size.
    min_obs : int
        Returns needed before the first estimate; earlier dates have no
        forecast. A year of daily returns is little for a likelihood: the
        persistence is then known within about 0.05.
    refit_every : int
        Bars between two estimates.
    max_persistence : float
        Upper bound of the persistence.

    Attributes
    ----------
    parameters_ : pd.DataFrame
        One row per estimation date: ``alpha``, ``beta``, ``gamma``,
        ``persistence``, ``long_run_variance`` (per bar) and ``n_obs``.
    variance_ : pd.Series
        Variance of the next bar, by the date the forecast is made.

    Notes
    -----
    The long-run variance is the mean squared return of the history so far.
    A short history that holds a crash puts it too high, and forecasts over a
    long horizon, which lean on it, are then too high for years.
    """

    def __init__(self, asymmetric: bool = False, min_obs: int = 252, refit_every: int = 21, max_persistence: float = 0.999):
        if int(min_obs) < _MIN_FIT_OBS:
            raise ValueError(f"min_obs must be >= {_MIN_FIT_OBS}.")
        if int(refit_every) < 1:
            raise ValueError("refit_every must be >= 1.")
        if not 0.0 < float(max_persistence) < 1.0:
            raise ValueError("max_persistence must be in (0, 1).")
        self.asymmetric = bool(asymmetric)
        self.min_obs = int(min_obs)
        self.refit_every = int(refit_every)
        self.max_persistence = float(max_persistence)

    def fit(self, returns: Union[pd.Series, np.ndarray]) -> "GarchVolatility":
        """
        Estimate the parameters date by date and run the variance recursion.

        ``returns`` is one return per bar, oldest first; a missing value is a
        bar without a return and is skipped.
        """
        series = returns if isinstance(returns, pd.Series) else pd.Series(np.asarray(returns, dtype=float).ravel())
        values = series.to_numpy(dtype=float)
        pos = np.flatnonzero(np.isfinite(values))               # bars with a return
        r = values[pos]
        n = len(r)
        nxt, pers, long_run = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        rows: List[dict] = []
        params: Optional[GarchParameters] = None
        t = self.min_obs - 1
        while t < n:
            params = fit_garch(r[: t + 1], self.asymmetric, self.max_persistence, start=params)
            end = min(n, t + self.refit_every)
            # the recursion restarts from the first return with the new parameters and reads no return after `end`
            path = _next_variance(r[:end], params.alpha, params.beta, params.gamma, params.long_run_variance)
            nxt[t:end] = path[t:end]
            pers[t:end], long_run[t:end] = params.persistence, params.long_run_variance
            rows.append({"date": series.index[pos[t]], "alpha": params.alpha, "beta": params.beta, "gamma": params.gamma,
                         "persistence": params.persistence, "long_run_variance": params.long_run_variance,
                         "n_obs": params.n_obs})
            t = end
        self._index = series.index
        self._pos = pos
        self._state = (nxt, pers, long_run)
        self.parameters_ = (pd.DataFrame(rows).set_index("date") if rows
                            else pd.DataFrame(columns=_PARAMETER_COLUMNS, index=pd.Index([], name="date"), dtype=float))
        self.variance_ = self.forecast(1)
        return self

    def forecast(self, horizon: int = 1) -> pd.Series:
        """
        Mean variance per bar over the next ``horizon`` bars, by the date the
        forecast is made.

        Dates before the first estimate have no forecast (``NaN``). A date
        without a return carries the forecast of the last date that had one.
        """
        if not hasattr(self, "_state"):
            raise RuntimeError("Call fit() first.")
        h = int(horizon)
        if h < 1:
            raise ValueError("horizon must be >= 1.")
        nxt, pers, long_run = self._state
        if h == 1:
            vals = nxt
        else:
            fading = pers < 1.0
            k = np.where(fading, (1.0 - pers ** h) / (h * np.where(fading, 1.0 - pers, 1.0)), 1.0)
            vals = long_run + (nxt - long_run) * k
        out = pd.Series(np.nan, index=self._index, dtype=float, name="variance")
        out.iloc[self._pos] = vals
        return out.ffill()
