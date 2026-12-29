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
Corsi, F. (2009). A simple approximate long-memory model of realized
    volatility. Journal of Financial Econometrics 7(2), 174-196.
Corsi, F. & Renò, R. (2012). Discrete-time volatility forecasting with
    persistent leverage effect and the link with continuous-time volatility
    modeling. Journal of Business & Economic Statistics 30(3), 368-380.
Engle, R. & Mezrich, J. (1996). GARCH for groups. Risk 9(8), 36-40.
Garman, M. B. & Klass, M. J. (1980). On the estimation of security price
    volatilities from historical data. Journal of Business 53(1), 67-78.
Glosten, L., Jagannathan, R. & Runkle, D. (1993). On the relation between the
    expected value and the volatility of the nominal excess return on stocks.
    Journal of Finance 48(5), 1779-1801.
Hansen, P. R. & Lunde, A. (2005). A forecast comparison of volatility models:
    does anything beat a GARCH(1,1)? Journal of Applied Econometrics 20(7),
    873-889.
Hornback, A. & Heston, S. (2026). Foundation models for quantitative finance:
    a survey of methods, applications, and open problems. SSRN 7865040.
Parkinson, M. (1980). The extreme value method for estimating the variance of
    the rate of return. Journal of Business 53(1), 61-65.
Rogers, L. C. G. & Satchell, S. E. (1991). Estimating variance from high, low
    and closing prices. Annals of Applied Probability 1(4), 504-512.
Yang, D. & Zhang, Q. (2000). Drift-independent volatility estimation based on
    high, low, open, and close prices. Journal of Business 73(3), 477-491.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.signal import lfilter

__all__ = [
    "GarchParameters",
    "GarchVolatility",
    "fit_garch",
    "garch_variance",
    "garch_horizon_variance",
    "HarParameters",
    "HarVolatility",
    "fit_har",
    "har_variance",
    "realized_variance_proxy",
    "shrunk_log_variance_forecast",
]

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


_VALID_RV_PROXIES = (
    "squared_returns",
    "parkinson",
    "garman_klass",
    "rogers_satchell",
    "gkyz",
    "yang_zhang",
)
_MIN_HAR_TRAIN = 12


def _extract_ohlc_arrays(
    ohlc: Optional[pd.DataFrame],
    open_: Optional[Union[pd.Series, np.ndarray]],
    high: Optional[Union[pd.Series, np.ndarray]],
    low: Optional[Union[pd.Series, np.ndarray]],
    close: Optional[Union[pd.Series, np.ndarray]],
) -> Tuple[Optional[pd.Index], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idx: Optional[pd.Index] = None
    if ohlc is not None:
        if not isinstance(ohlc, pd.DataFrame):
            raise TypeError("ohlc must be a pandas DataFrame containing open, high, low, close columns.")
        col_map = {str(c).strip().lower(): c for c in ohlc.columns}
        missing = [k for k in ("open", "high", "low", "close") if k not in col_map]
        if missing:
            raise ValueError(f"ohlc DataFrame is missing required columns: {missing}.")
        idx = ohlc.index
        o = ohlc[col_map["open"]].to_numpy(dtype=float)
        h = ohlc[col_map["high"]].to_numpy(dtype=float)
        l = ohlc[col_map["low"]].to_numpy(dtype=float)
        c = ohlc[col_map["close"]].to_numpy(dtype=float)
    else:
        if any(v is None for v in (open_, high, low, close)):
            raise ValueError("Provide either ohlc DataFrame or all four open_, high, low, close arrays/Series.")
        for candidate in (close, high, low, open_):
            if isinstance(candidate, pd.Series):
                idx = candidate.index
                break
        o = np.asarray(open_, dtype=float).ravel()
        h = np.asarray(high, dtype=float).ravel()
        l = np.asarray(low, dtype=float).ravel()
        c = np.asarray(close, dtype=float).ravel()
        if not (len(o) == len(h) == len(l) == len(c)):
            raise ValueError("open_, high, low, close must all have the same length.")

    valid = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    if np.any(valid):
        if np.any((o[valid] <= 0.0) | (h[valid] <= 0.0) | (l[valid] <= 0.0) | (c[valid] <= 0.0)):
            raise ValueError("OHLC prices must be strictly positive on finite rows.")
        if np.any(h[valid] + 1e-12 < l[valid]):
            raise ValueError("high must be >= low on every finite row.")
    return idx, o, h, l, c


def realized_variance_proxy(
    returns: Optional[Union[pd.Series, np.ndarray]] = None,
    *,
    ohlc: Optional[pd.DataFrame] = None,
    open_: Optional[Union[pd.Series, np.ndarray]] = None,
    high: Optional[Union[pd.Series, np.ndarray]] = None,
    low: Optional[Union[pd.Series, np.ndarray]] = None,
    close: Optional[Union[pd.Series, np.ndarray]] = None,
    method: str = "squared_returns",
    yz_window: int = 22,
) -> Union[pd.Series, np.ndarray]:
    """
    Causal per-bar realized variance proxy from returns or daily OHLC range bars.

    Supported methods:
      - ``"squared_returns"``: ``r_t ** 2`` (or ``log(C_t / C_{t-1}) ** 2`` if OHLC is given).
      - ``"parkinson"`` (1980): ``(log(H_t / L_t)) ** 2 / (4 * log 2)``.
      - ``"garman_klass"`` (1980): ``0.5 * log(H_t / L_t) ** 2 - (2 * log 2 - 1) * log(C_t / O_t) ** 2``.
      - ``"rogers_satchell"`` (1991): drift-independent range variance.
      - ``"gkyz"``: single-bar overnight jump ``log(O_t / C_{t-1}) ** 2`` plus Garman-Klass intraday range
        (preserves instantaneous 1-bar reactivity for HAR components while capturing overnight gaps).
      - ``"yang_zhang"`` (2000): minimum-variance drift-independent causal ``yz_window`` rolling estimator.
    """
    m = str(method).strip().lower()
    if m not in _VALID_RV_PROXIES:
        raise ValueError(f"method must be one of {_VALID_RV_PROXIES}, got {method!r}.")

    if m == "squared_returns":
        if returns is not None:
            if isinstance(returns, pd.Series):
                r = returns.to_numpy(dtype=float)
                out = np.where(np.isfinite(r), r ** 2, np.nan)
                return pd.Series(out, index=returns.index, name="realized_variance", dtype=float)
            r = np.asarray(returns, dtype=float).ravel()
            return np.where(np.isfinite(r), r ** 2, np.nan)
        idx, _, _, _, c = _extract_ohlc_arrays(ohlc, open_, high, low, close)
        log_c = np.where(np.isfinite(c) & (c > 0.0), np.log(c), np.nan)
        r = np.empty_like(log_c)
        r[0] = 0.0 if np.isfinite(log_c[0]) else np.nan
        r[1:] = log_c[1:] - log_c[:-1]
        rv = np.where(np.isfinite(r), r ** 2, np.nan)
        return pd.Series(rv, index=idx, name="realized_variance", dtype=float) if idx is not None else rv

    idx, o, h, l, c = _extract_ohlc_arrays(ohlc, open_, high, low, close)
    valid = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    rv = np.full(len(c), np.nan, dtype=float)
    if not np.any(valid):
        return pd.Series(rv, index=idx, name="realized_variance", dtype=float) if idx is not None else rv

    hl = np.zeros(len(c), dtype=float)
    co = np.zeros(len(c), dtype=float)
    hc = np.zeros(len(c), dtype=float)
    ho = np.zeros(len(c), dtype=float)
    lc = np.zeros(len(c), dtype=float)
    lo_arr = np.zeros(len(c), dtype=float)

    hl[valid] = np.log(np.maximum(h[valid], l[valid]) / l[valid])
    co[valid] = np.log(c[valid] / o[valid])
    hc[valid] = np.log(np.maximum(h[valid], c[valid]) / c[valid])
    ho[valid] = np.log(np.maximum(h[valid], o[valid]) / o[valid])
    lc[valid] = np.log(np.minimum(l[valid], c[valid]) / c[valid])
    lo_arr[valid] = np.log(np.minimum(l[valid], o[valid]) / o[valid])

    park = (hl ** 2) / (4.0 * np.log(2.0))
    gk = np.maximum(0.5 * (hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (co ** 2), 1e-12 * park)
    rs = np.maximum(hc * ho + lc * lo_arr, 0.0)

    # Overnight log jump log(O_t / C_{t-1}) using previous valid bar's close
    oj = np.zeros(len(c), dtype=float)
    prev_close = np.nan
    for i in range(len(c)):
        if valid[i]:
            if np.isfinite(prev_close) and prev_close > 0.0:
                oj[i] = float(np.log(o[i] / prev_close))
            prev_close = c[i]

    if m == "parkinson":
        rv[valid] = park[valid]
    elif m == "garman_klass":
        rv[valid] = gk[valid]
    elif m == "rogers_satchell":
        rv[valid] = rs[valid]
    elif m == "gkyz":
        rv[valid] = oj[valid] ** 2 + gk[valid]
    elif m == "yang_zhang":
        n_win = int(yz_window)
        if n_win < 2:
            raise ValueError("yz_window must be >= 2 for method='yang_zhang' (use 'gkyz' for single-bar).")
        k_yz = 0.34 / (1.34 + (n_win + 1.0) / (n_win - 1.0))
        v_pos = np.flatnonzero(valid)
        oj_v = oj[v_pos]
        co_v = co[v_pos]
        rs_v = rs[v_pos]
        gkyz_v = oj_v ** 2 + gk[v_pos]
        out_v = gkyz_v.copy()
        if len(v_pos) >= n_win:
            s_oj = pd.Series(oj_v).rolling(n_win, min_periods=n_win).var(ddof=1).to_numpy(dtype=float)
            s_co = pd.Series(co_v).rolling(n_win, min_periods=n_win).var(ddof=1).to_numpy(dtype=float)
            s_rs = pd.Series(rs_v).rolling(n_win, min_periods=n_win).mean().to_numpy(dtype=float)
            yz_vals = np.maximum(s_oj + k_yz * s_co + (1.0 - k_yz) * s_rs, 0.0)
            ok_yz = np.isfinite(yz_vals)
            out_v[ok_yz] = yz_vals[ok_yz]
        rv[v_pos] = out_v

    return pd.Series(rv, index=idx, name="realized_variance", dtype=float) if idx is not None else rv


@dataclass(frozen=True)
class HarParameters:
    """
    Parameters of a Corsi (2009) Heterogeneous Autoregressive (HAR-RV / Log-HAR)
    multi-horizon variance model.
    """

    intercept: float
    weights: Tuple[float, ...]
    lags: Tuple[int, ...]
    gamma: float
    long_run_variance: float
    smearing: float = 1.0
    log_space: bool = True
    horizon: int = 1
    n_obs: int = 0


def _validate_har_lags(lags: Sequence[int]) -> Tuple[int, ...]:
    cleaned = tuple(sorted({int(x) for x in lags}))
    if not cleaned or cleaned[0] < 1:
        raise ValueError("lags must be a non-empty sequence of positive integers, e.g. (1, 5, 22).")
    return cleaned


def _har_backward_means(rv: np.ndarray, lags: Tuple[int, ...]) -> np.ndarray:
    """Causal backward moving averages (n x len(lags)): row t uses rv[t - L + 1 : t + 1] only."""
    n = len(rv)
    cs = np.concatenate([[0.0], np.cumsum(rv, dtype=float)])
    out = np.full((n, len(lags)), np.nan, dtype=float)
    for j, lag in enumerate(lags):
        if n >= lag:
            out[lag - 1 :, j] = (cs[lag:] - cs[:-lag]) / float(lag)
    return out


def _har_forward_mean(rv: np.ndarray, horizon: int) -> np.ndarray:
    """Forward mean over bars t+1 .. t+horizon; NaN for t > n - 1 - horizon (prevents look-ahead)."""
    n = len(rv)
    h = int(horizon)
    out = np.full(n, np.nan, dtype=float)
    if n > h:
        cs = np.concatenate([[0.0], np.cumsum(rv, dtype=float)])
        out[: n - h] = (cs[1 + h :] - cs[1 : n - h + 1]) / float(h)
    return out


def _har_design_matrix(
    rv: np.ndarray,
    lags: Tuple[int, ...],
    log_space: bool,
    asymmetric: bool,
    returns: Optional[np.ndarray],
    long_run_var: float,
) -> np.ndarray:
    comp = _har_backward_means(rv, lags)
    floor = max(1e-8 * long_run_var, 1e-18)
    feat = np.log(np.maximum(comp, floor)) if log_space else comp
    if asymmetric:
        if returns is None or len(returns) != len(rv):
            raise ValueError("returns of matching length are required when asymmetric=True.")
        neg_r = np.minimum(returns, 0.0)
        asym_col = (neg_r / np.sqrt(max(long_run_var, floor))) if log_space else (neg_r ** 2)
        feat = np.column_stack([feat, asym_col])
    return feat


def fit_har(
    rv: Union[pd.Series, np.ndarray],
    returns: Optional[Union[pd.Series, np.ndarray]] = None,
    *,
    horizon: int = 1,
    lags: Sequence[int] = (1, 5, 22),
    log_space: bool = True,
    asymmetric: bool = False,
    ridge: float = 1e-3,
    long_run_variance: Optional[float] = None,
) -> HarParameters:
    """
    Estimate Corsi (2009) HAR-RV (``log_space=False``) or Log-HAR (``log_space=True``)
    parameters for ``horizon``-bar mean variance strictly without look-ahead.

    When fitted on a sample of ``n`` bars (indices ``0 .. n-1``), only rows
    ``s <= n - 1 - horizon`` have completed ``horizon``-step targets and enter
    estimation.
    """
    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be >= 1.")
    if float(ridge) < 0.0:
        raise ValueError("ridge must be >= 0.")
    lag_tuple = _validate_har_lags(lags)

    rv_arr = np.asarray(rv, dtype=float).ravel()
    r_arr = None if returns is None else np.asarray(returns, dtype=float).ravel()
    if r_arr is not None and len(r_arr) != len(rv_arr):
        raise ValueError("returns and rv must have the same length.")

    ok = np.isfinite(rv_arr) & (rv_arr >= 0.0)
    if r_arr is not None:
        ok &= np.isfinite(r_arr)
    rv_clean = rv_arr[ok]
    r_clean = r_arr[ok] if r_arr is not None else None

    max_lag = lag_tuple[-1]
    if len(rv_clean) < max_lag + h + _MIN_HAR_TRAIN:
        raise ValueError(
            f"At least {max_lag + h + _MIN_HAR_TRAIN} finite observations are required for lags={lag_tuple} and horizon={h}."
        )

    target_lr = float(np.mean(rv_clean)) if long_run_variance is None else float(long_run_variance)
    if not target_lr > 0.0:
        raise ValueError("The long-run variance must be > 0 (variance proxy is identically zero).")
    floor = max(1e-8 * target_lr, 1e-18)

    X_all = _har_design_matrix(rv_clean, lag_tuple, bool(log_space), bool(asymmetric), r_clean, target_lr)
    Y_fwd = _har_forward_mean(rv_clean, h)
    train_mask = np.isfinite(X_all).all(axis=1) & np.isfinite(Y_fwd)
    n_train = int(np.sum(train_mask))
    if n_train < _MIN_HAR_TRAIN:
        raise ValueError(f"Insufficient completed training targets ({n_train} < {_MIN_HAR_TRAIN}).")

    X = X_all[train_mask]
    Y_raw = np.maximum(Y_fwd[train_mask], floor)
    y = np.log(Y_raw) if log_space else Y_raw

    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    Xc = X - x_mean
    x_scale = Xc.std(axis=0)
    active = x_scale > 1e-14
    coef = np.zeros(X.shape[1], dtype=float)
    if np.any(active):
        Xs = Xc[:, active] / x_scale[active]
        p_act = Xs.shape[1]
        gram = Xs.T @ Xs + float(ridge) * float(n_train) * np.eye(p_act, dtype=float)
        rhs = Xs.T @ (y - y_mean)
        w_std = np.linalg.solve(gram, rhs)
        coef[active] = w_std / x_scale[active]
    intercept = float(y_mean - float(x_mean @ coef))

    smearing = 1.0
    if log_space:
        y_hat = np.clip(intercept + X @ coef, np.log(1e-4 * target_lr), np.log(1e3 * target_lr))
        # Exact QLIKE-optimal multiplicative calibration / Duan (1983) smearing factor
        ratio = Y_raw / np.exp(y_hat)
        smearing = float(np.clip(np.mean(ratio), 0.5, 5.0))

    n_lags = len(lag_tuple)
    lag_weights = tuple(float(v) for v in coef[:n_lags])
    gamma = float(coef[n_lags]) if asymmetric else 0.0
    return HarParameters(
        intercept=intercept,
        weights=lag_weights,
        lags=lag_tuple,
        gamma=gamma,
        long_run_variance=target_lr,
        smearing=smearing,
        log_space=bool(log_space),
        horizon=h,
        n_obs=n_train,
    )


def _predict_har_on_clean(
    rv_clean: np.ndarray,
    r_clean: Optional[np.ndarray],
    params: HarParameters,
) -> np.ndarray:
    X = _har_design_matrix(
        rv_clean,
        params.lags,
        params.log_space,
        params.gamma != 0.0 and r_clean is not None,
        r_clean,
        params.long_run_variance,
    )
    n_lags = len(params.lags)
    coef = np.array(params.weights, dtype=float)
    if X.shape[1] > n_lags:
        coef = np.append(coef, params.gamma)
    raw = params.intercept + X @ coef
    floor = max(1e-6 * params.long_run_variance, 1e-18)
    cap = 1e3 * params.long_run_variance
    if params.log_space:
        clipped = np.clip(raw, np.log(floor), np.log(cap))
        pred = params.smearing * np.exp(clipped)
    else:
        pred = np.clip(raw, floor, cap)
    pred[~np.isfinite(X).all(axis=1)] = np.nan
    return pred


def har_variance(
    rv: Union[pd.Series, np.ndarray],
    params: HarParameters,
    returns: Optional[Union[pd.Series, np.ndarray]] = None,
) -> np.ndarray:
    """
    Mean variance per bar over ``params.horizon`` bars ahead at each finite observation.

    Element ``t`` uses only ``rv[:t+1]`` (and ``returns[:t+1]`` when asymmetric).
    """
    rv_arr = np.asarray(rv, dtype=float).ravel()
    r_arr = None if returns is None else np.asarray(returns, dtype=float).ravel()
    ok = np.isfinite(rv_arr) & (rv_arr >= 0.0)
    if r_arr is not None:
        ok &= np.isfinite(r_arr)
    return _predict_har_on_clean(rv_arr[ok], r_arr[ok] if r_arr is not None else None, params)


class HarVolatility:
    """
    Corsi (2009) HAR-RV / Log-HAR multi-horizon variance forecaster, estimated out of sample.

    Drop-in peer of :class:`GarchVolatility` for :class:`~factorlab.risk.factor_model.FactorRiskModel`
    (``market_vol="log_har"``, ``market_vol="har"``, or ``market_vol=HarVolatility(...)``).
    Supports squared returns out of the box and daily OHLC range variance estimators
    (``Parkinson``, ``Garman-Klass``, ``Rogers-Satchell``, ``GKYZ``, ``Yang-Zhang``) when
    ``ohlc`` or ``rv`` is passed to :meth:`fit`.

    Parameters
    ----------
    lags : sequence of int
        Backward cascade horizons in bars (default ``(1, 5, 22)`` for daily, weekly, monthly).
    log_space : bool
        If ``True`` (default), estimate ``Log-HAR`` with exact positivity and QLIKE-consistent
        smearing calibration; if ``False``, estimate linear ``HAR-RV``.
    asymmetric : bool
        Include negative-return leverage effect (Corsi & Renò 2012).
    proxy : str
        Variance proxy used when ``rv`` is not explicitly supplied (default ``"squared_returns"``,
        or ``"gkyz"`` automatically when ``ohlc`` is passed and ``proxy="auto"``).
    min_obs : int
        Minimum observations before the first forecast is produced.
    refit_every : int
        Bars between parameter re-estimations.
    window : int, optional
        Rolling estimation window in bars; ``None`` (default) uses an expanding window.
    ridge : float
        Scale-free L2 ridge regularization on standardized HAR regressors.
    """

    def __init__(
        self,
        lags: Sequence[int] = (1, 5, 22),
        log_space: bool = True,
        asymmetric: bool = False,
        proxy: str = "auto",
        min_obs: int = 252,
        refit_every: int = 21,
        window: Optional[int] = None,
        ridge: float = 1e-3,
    ):
        lag_tuple = _validate_har_lags(lags)
        if int(min_obs) < lag_tuple[-1] + 1 + _MIN_HAR_TRAIN:
            raise ValueError(f"min_obs must be >= {lag_tuple[-1] + 1 + _MIN_HAR_TRAIN} for lags={lag_tuple}.")
        if int(refit_every) < 1:
            raise ValueError("refit_every must be >= 1.")
        if window is not None and int(window) < lag_tuple[-1] + 1 + _MIN_HAR_TRAIN:
            raise ValueError(f"window must be >= {lag_tuple[-1] + 1 + _MIN_HAR_TRAIN} when specified.")
        if float(ridge) < 0.0:
            raise ValueError("ridge must be >= 0.")
        proxy_clean = str(proxy).strip().lower()
        if proxy_clean != "auto" and proxy_clean not in _VALID_RV_PROXIES:
            raise ValueError(f"proxy must be 'auto' or one of {_VALID_RV_PROXIES}, got {proxy!r}.")

        self.lags = lag_tuple
        self.log_space = bool(log_space)
        self.asymmetric = bool(asymmetric)
        self.proxy = proxy_clean
        self.min_obs = int(min_obs)
        self.refit_every = int(refit_every)
        self.window = None if window is None else int(window)
        self.ridge = float(ridge)

    def fit(
        self,
        returns: Optional[Union[pd.Series, np.ndarray]] = None,
        *,
        ohlc: Optional[pd.DataFrame] = None,
        rv: Optional[Union[pd.Series, np.ndarray]] = None,
    ) -> "HarVolatility":
        """
        Prepare causal realized-variance series and estimate 1-bar parameters out of sample.

        Compatible with ``fit(returns)`` (as called by ``FactorRiskModel``) as well as
        ``fit(returns, ohlc=df_ohlc)`` or ``fit(returns, rv=rv_series)``.
        """
        idx: Optional[pd.Index] = None
        if isinstance(returns, pd.Series):
            idx = returns.index
            r_raw = returns.to_numpy(dtype=float)
        elif returns is not None:
            r_raw = np.asarray(returns, dtype=float).ravel()
        else:
            r_raw = None

        if rv is not None:
            if isinstance(rv, pd.Series):
                if idx is None:
                    idx = rv.index
                else:
                    rv = rv.reindex(idx)
                rv_raw = rv.to_numpy(dtype=float)
            else:
                rv_raw = np.asarray(rv, dtype=float).ravel()
        else:
            eff_proxy = (
                ("gkyz" if ohlc is not None else "squared_returns")
                if self.proxy == "auto"
                else self.proxy
            )
            if ohlc is not None and idx is not None and isinstance(ohlc, pd.DataFrame):
                ohlc = ohlc.reindex(idx)
            rv_res = realized_variance_proxy(returns, ohlc=ohlc, method=eff_proxy)
            if isinstance(rv_res, pd.Series):
                if idx is None:
                    idx = rv_res.index
                rv_raw = rv_res.to_numpy(dtype=float)
            else:
                rv_raw = np.asarray(rv_res, dtype=float).ravel()

        if r_raw is not None and len(r_raw) != len(rv_raw):
            raise ValueError("returns and realized variance proxy must have the same length.")
        if self.asymmetric and r_raw is None:
            if ohlc is not None:
                _, _, _, _, c = _extract_ohlc_arrays(ohlc, None, None, None, None)
                r_raw = np.zeros_like(c)
                r_raw[1:] = np.log(c[1:] / c[:-1])
            else:
                raise ValueError("returns (or ohlc) are required when asymmetric=True.")

        if idx is None:
            idx = pd.RangeIndex(len(rv_raw))

        valid = np.isfinite(rv_raw) & (rv_raw >= 0.0)
        if r_raw is not None:
            valid &= np.isfinite(r_raw)
        pos = np.flatnonzero(valid)

        self._index = idx
        self._pos = pos
        self._rv = rv_raw[pos]
        self._r = r_raw[pos] if r_raw is not None else None
        self._forecast_cache: Dict[int, Tuple[np.ndarray, pd.DataFrame]] = {}

        _, params_df = self._estimate_horizon(1)
        self.parameters_ = params_df
        self.variance_ = self.forecast(1)
        return self

    def _estimate_horizon(self, horizon: int) -> Tuple[np.ndarray, pd.DataFrame]:
        if horizon in self._forecast_cache:
            return self._forecast_cache[horizon]

        rv = self._rv
        r = self._r
        n = len(rv)
        preds = np.full(n, np.nan, dtype=float)
        lag_cols = [f"beta_{lag}" for lag in self.lags]
        param_cols = ["intercept", *lag_cols, "gamma", "smearing", "long_run_variance", "n_obs"]
        rows: List[dict] = []

        min_bar = max(self.min_obs - 1, self.lags[-1] + horizon + _MIN_HAR_TRAIN - 1)
        t = min_bar
        while t < n:
            start_idx = 0 if self.window is None else max(0, t + 1 - self.window)
            rv_sub = rv[start_idx : t + 1]
            r_sub = None if r is None else r[start_idx : t + 1]
            end = min(n, t + self.refit_every)
            try:
                params = fit_har(
                    rv_sub,
                    r_sub,
                    horizon=horizon,
                    lags=self.lags,
                    log_space=self.log_space,
                    asymmetric=self.asymmetric,
                    ridge=self.ridge,
                )
            except ValueError:
                t = end
                continue

            # Evaluate forecasts on [t, end) using only bars up to each forecast date (< end)
            eval_start = max(0, t - self.lags[-1] + 1)
            path = _predict_har_on_clean(
                rv[eval_start:end],
                None if r is None else r[eval_start:end],
                params,
            )
            preds[t:end] = path[t - eval_start : end - eval_start]

            row = {"date": self._index[self._pos[t]], "intercept": params.intercept}
            for col, w in zip(lag_cols, params.weights):
                row[col] = w
            row.update(
                {
                    "gamma": params.gamma,
                    "smearing": params.smearing,
                    "long_run_variance": params.long_run_variance,
                    "n_obs": params.n_obs,
                }
            )
            rows.append(row)
            t = end

        params_df = (
            pd.DataFrame(rows).set_index("date")
            if rows
            else pd.DataFrame(columns=param_cols, index=pd.Index([], name="date"), dtype=float)
        )
        self._forecast_cache[horizon] = (preds, params_df)
        return preds, params_df

    def forecast(self, horizon: int = 1) -> pd.Series:
        """
        Direct ``horizon``-bar mean variance forecast per bar, indexed by forecast date.

        Strictly causal: parameters and features used at date ``t`` read only returns
        and variance proxies realized at or before ``t``.
        """
        if not hasattr(self, "_rv"):
            raise RuntimeError("Call fit() first.")
        h = int(horizon)
        if h < 1:
            raise ValueError("horizon must be >= 1.")
        vals, _ = self._estimate_horizon(h)
        out = pd.Series(np.nan, index=self._index, dtype=float, name="variance")
        out.iloc[self._pos] = vals
        return out.ffill()


def _fit_log_var_qlike_ridge(
    y_target: np.ndarray,
    v_base: np.ndarray,
    G: np.ndarray,
    ridge: float,
) -> Tuple[float, np.ndarray]:
    """Minimize mean[Y / (v_base * exp(c + G @ theta)) + (c + G @ theta)] + 0.5 * ridge * ||theta||_2^2."""
    n, p = G.shape
    ratio_base = y_target / v_base

    def obj_and_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
        c = float(x[0])
        theta = x[1:]
        eta = np.clip(c + G @ theta, -8.0, 8.0)
        exp_neg = np.exp(-eta)
        term = ratio_base * exp_neg
        loss = float(np.mean(term + eta) + 0.5 * ridge * float(theta @ theta))
        d_eta = (1.0 - term) / float(n)
        grad_c = float(np.sum(d_eta))
        grad_theta = G.T @ d_eta + ridge * theta
        return loss, np.concatenate([[grad_c], grad_theta])

    x0 = np.zeros(p + 1, dtype=float)
    bounds = [(-4.0, 4.0)] + [(-4.0, 4.0)] * p
    res = optimize.minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds)
    if not np.isfinite(res.fun):
        return 0.0, np.zeros(p, dtype=float)
    return float(res.x[0]), np.asarray(res.x[1:], dtype=float)


def shrunk_log_variance_forecast(
    base_variance: Union[pd.Series, np.ndarray],
    realized_variance: Union[pd.Series, np.ndarray],
    auxiliary_features: Union[pd.Series, pd.DataFrame, np.ndarray],
    *,
    horizon: int = 1,
    min_obs: int = 126,
    refit_every: int = 21,
    ridge: float = 0.25,
    val_fraction: float = 0.30,
) -> Union[pd.Series, np.ndarray]:
    """
    Nested strictly-positive hybrid log-variance forecast (Hornback & Heston 2026, Eq. 44):

        ``log v_hat[t+h] = log v_econ[t+h] + lambda_t * (c_t + g_t' theta_t)``

    Estimates ``(c_t, theta_t)`` causally on completed targets ``s <= t - horizon`` under
    penalized QLIKE loss and selects the shrinkage gate ``lambda_t in [0, 1]`` on a
    chronological inner validation block so noisy auxiliary features collapse cleanly to
    ``lambda_t = 0`` (exact conventional fallback ``v_hat = v_econ``).
    """
    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be >= 1.")
    if int(min_obs) < 30:
        raise ValueError("min_obs must be >= 30.")
    if int(refit_every) < 1:
        raise ValueError("refit_every must be >= 1.")
    if float(ridge) <= 0.0:
        raise ValueError("ridge must be > 0.")
    if not 0.10 <= float(val_fraction) <= 0.50:
        raise ValueError("val_fraction must lie in [0.10, 0.50].")

    is_pandas = isinstance(base_variance, pd.Series)
    idx = base_variance.index if isinstance(base_variance, pd.Series) else None

    v_econ = np.asarray(base_variance, dtype=float).ravel()
    if isinstance(realized_variance, pd.Series) and idx is not None:
        rv_arr = realized_variance.reindex(idx).to_numpy(dtype=float).ravel()
    else:
        rv_arr = np.asarray(realized_variance, dtype=float).ravel()

    if isinstance(auxiliary_features, pd.Series):
        G_raw = (auxiliary_features.reindex(idx) if idx is not None else auxiliary_features).to_numpy(dtype=float)[:, None]
        feat_names = [str(auxiliary_features.name or "g0")]
    elif isinstance(auxiliary_features, pd.DataFrame):
        df_g = auxiliary_features.reindex(idx) if idx is not None else auxiliary_features
        G_raw = df_g.to_numpy(dtype=float)
        feat_names = [str(c) for c in df_g.columns]
    else:
        G_raw = np.asarray(auxiliary_features, dtype=float)
        if G_raw.ndim == 1:
            G_raw = G_raw[:, None]
        feat_names = [f"g{j}" for j in range(G_raw.shape[1])]

    n = len(v_econ)
    if len(rv_arr) != n or G_raw.shape[0] != n:
        raise ValueError("base_variance, realized_variance, and auxiliary_features must have matching length.")

    Y_fwd = _har_forward_mean(np.where(np.isfinite(rv_arr), np.maximum(rv_arr, 0.0), np.nan), h)
    # Require every bar in the forward window to have been finite
    rv_finite_fwd = _har_forward_mean(np.isfinite(rv_arr).astype(float), h)
    Y_fwd = np.where(np.isclose(rv_finite_fwd, 1.0), Y_fwd, np.nan)

    v_out = v_econ.copy()
    lam_records: List[dict] = []

    t = max(int(min_obs) - 1, h + 29)
    while t < n:
        end = min(n, t + int(refit_every))
        # Completed targets strictly at or before bar t: s + h <= t  <=>  s <= t - h
        max_train = t - h + 1
        if max_train < 25:
            t = end
            continue

        avail_mask = (
            np.isfinite(v_econ[:max_train])
            & (v_econ[:max_train] > 0.0)
            & np.isfinite(Y_fwd[:max_train])
            & (Y_fwd[:max_train] > 0.0)
            & np.isfinite(G_raw[:max_train]).all(axis=1)
        )
        avail_idx = np.flatnonzero(avail_mask)
        if len(avail_idx) < 25:
            t = end
            continue

        n_val = max(8, int(np.floor(len(avail_idx) * float(val_fraction))))
        split = len(avail_idx) - n_val
        fit_idx, val_idx = avail_idx[:split], avail_idx[split:]

        g_mean = G_raw[fit_idx].mean(axis=0)
        g_std = np.where(G_raw[fit_idx].std(axis=0) > 1e-12, G_raw[fit_idx].std(axis=0), 1.0)
        G_fit = np.clip((G_raw[fit_idx] - g_mean) / g_std, -5.0, 5.0)
        G_val = np.clip((G_raw[val_idx] - g_mean) / g_std, -5.0, 5.0)

        c_in, th_in = _fit_log_var_qlike_ridge(Y_fwd[fit_idx], v_econ[fit_idx], G_fit, float(ridge))
        eta_val = np.clip(c_in + G_val @ th_in, -6.0, 6.0)
        ratio_val = Y_fwd[val_idx] / v_econ[val_idx]
        base_val_qlike = float(np.mean(ratio_val - np.log(ratio_val) - 1.0))

        # 1D convex line search for shrinkage gate lambda_t in [0, 1] on chronological inner validation block
        res_lam = optimize.minimize_scalar(
            lambda lam: float(np.mean(ratio_val * np.exp(-lam * eta_val) - (np.log(ratio_val) - lam * eta_val) - 1.0)),
            bounds=(0.0, 1.0),
            method="bounded",
        )
        lam_opt = float(res_lam.x) if (np.isfinite(res_lam.fun) and res_lam.fun < base_val_qlike - 1e-6) else 0.0

        c_full = 0.0
        th_full = np.zeros(G_raw.shape[1], dtype=float)
        if lam_opt > 0.0:
            g_mean_all = G_raw[avail_idx].mean(axis=0)
            g_std_all = np.where(G_raw[avail_idx].std(axis=0) > 1e-12, G_raw[avail_idx].std(axis=0), 1.0)
            G_all = np.clip((G_raw[avail_idx] - g_mean_all) / g_std_all, -5.0, 5.0)
            c_full, th_full = _fit_log_var_qlike_ridge(Y_fwd[avail_idx], v_econ[avail_idx], G_all, float(ridge))

            eval_block = slice(t, end)
            ok_eval = (
                np.isfinite(v_econ[eval_block])
                & (v_econ[eval_block] > 0.0)
                & np.isfinite(G_raw[eval_block]).all(axis=1)
            )
            if np.any(ok_eval):
                G_ev = np.clip((G_raw[eval_block][ok_eval] - g_mean_all) / g_std_all, -5.0, 5.0)
                adj = np.clip(lam_opt * (c_full + G_ev @ th_full), -4.0, 4.0)
                block_vals = v_out[eval_block].copy()
                block_vals[ok_eval] = v_econ[eval_block][ok_eval] * np.exp(adj)
                v_out[eval_block] = block_vals

        rec = {"date": idx[t] if idx is not None else t, "lambda": lam_opt, "intercept": c_full}
        for name, val in zip(feat_names, th_full):
            rec[f"theta_{name}"] = float(val)
        lam_records.append(rec)
        t = end

    if is_pandas:
        out_s = pd.Series(v_out, index=idx, name="shrunk_variance", dtype=float)
        out_s.attrs["shrinkage_history"] = (
            pd.DataFrame(lam_records).set_index("date") if lam_records else pd.DataFrame()
        )
        return out_s
    return v_out

