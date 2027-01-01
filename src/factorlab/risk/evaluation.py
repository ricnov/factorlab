"""
Out-of-sample evaluation of covariance forecasts.

A risk model is judged by what it is used for, so no single number is enough
(Paleologo 2025, ch. 5). :func:`evaluate_risk_model` scores one-step-ahead
forecasts on several families of test portfolios and on two tests of the
precision matrix:

* **Bias statistic.** The standard deviation of ``z = r / predicted vol`` over
  time. 1 is a calibrated forecast, above 1 means risk was under-predicted.
  With ``T`` observations and normal returns the 95% band is about
  ``1 +/- sqrt(2 / T)``.
* **QLIKE**, ``mean[r^2 / s^2 - log(r^2 / s^2) - 1]``, and a relative **MSE**
  of the variance forecast. Both rank volatility forecasts consistently even
  though squared returns are a noisy proxy of the variance (Patton 2011). Lower
  is better; QLIKE punishes under-prediction more.
* **Random portfolios**, long-only and dollar-neutral: the average case.
* **Minimum-variance portfolio**: the portfolio an optimizer would build from
  the forecast. A better precision matrix gives a lower *realised* volatility
  (Engle & Colacito 2006), and an optimizer exploits every error of the model,
  so its bias statistic is the hardest test.
* **Mahalanobis distance**: ``r' S^-1 r / n`` has mean 1 and, for normal
  returns, variance ``2 / n`` when the whole covariance matrix is right.
* **Eigenfactor portfolios** (factor models only): the model's pure factor
  portfolios combined along the eigenvectors of its factor covariance, in
  thirds by predicted factor risk (Menchero, Wang & Orr 2012). The lowest
  third holds the hedged combinations of factors an optimizer prefers; a bias
  statistic above 1 there means their risk is under-predicted even when every
  single factor is forecast well.
* **Rolling bias statistics** (``rolling=``): the bias statistic of every run
  of a year of forecasts and the mean distance of those from 1, the MRAD of
  the USE4 Methodology Notes (Menchero, Orr & Wang 2011, appendix A). A
  statistic pooled over the sample can be 1 while risk was over-predicted for
  some years and under-predicted for others. :func:`calibrated_bias` gives
  what a perfect forecast would show.
* **Optimized portfolios** (``n_optimized=``): the portfolio of least
  predicted risk for each of many random alphas (USE4 notes, section 4.2).

Three more functions score what only a factor model forecasts, or what its
covariance implies: :func:`evaluate_factor_forecasts` (every factor on its
pure factor portfolio, and pairs of industries),
:func:`evaluate_specific_risk` (specific risk by decile of predicted specific
volatility) and :func:`evaluate_predicted_beta` (predicted against realised
betas, for any covariance).

R-squared of the cross-sectional regressions is deliberately absent: it rises
with every added factor, useful or not, and says nothing about the forecast.

Any object with a ``covariance(date, assets, on_missing="drop")`` method can be
evaluated: :class:`~factorlab.risk.factor_model.FactorRiskModel`, or
:class:`RollingCovariance`, which wraps the estimators of ``RiskMetrics`` so
that sample-based forecasts can be compared with a factor model.
"""
from __future__ import annotations

import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import integrate, special, stats

from factorlab.risk.estimators.covariance import RiskMetrics

__all__ = [
    "RollingCovariance",
    "qlike",
    "bias_statistic",
    "calibrated_bias",
    "rolling_bias_statistics",
    "tilt_portfolios",
    "evaluate_risk_model",
    "compare_risk_models",
    "evaluate_factor_forecasts",
    "evaluate_specific_risk",
    "evaluate_predicted_beta",
    "parametric_var_es",
    "christoffersen_var_backtest",
    "fissler_ziegel_var_es_loss",
    "acerbi_szekely_es_test",
    "quantile_pinball_loss",
    "winkler_interval_score",
    "crps_score",
]


def qlike(returns: Any, forecast_var: Any) -> float:
    """
    QLIKE loss of variance forecasts, ``mean[r^2/s^2 - log(r^2/s^2) - 1]`` (0 for a perfect forecast).

    Observations with a zero return are left out: the logarithm is not defined for them.
    """
    r, s2 = np.broadcast_arrays(np.asarray(returns, dtype=float), np.asarray(forecast_var, dtype=float))
    r2, s2 = r.ravel() ** 2, s2.ravel()
    ok = np.isfinite(r2) & np.isfinite(s2) & (s2 > 0.0) & (r2 > 0.0)
    if not ok.any():
        return float("nan")
    ratio = r2[ok] / s2[ok]
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def bias_statistic(returns: Any, forecast_vol: Any) -> float:
    """Standard deviation of returns standardized by the volatility predicted for them."""
    r, s = np.broadcast_arrays(np.asarray(returns, dtype=float), np.asarray(forecast_vol, dtype=float))
    r, s = r.ravel(), s.ravel()
    ok = np.isfinite(r) & np.isfinite(s) & (s > 0.0)
    if ok.sum() < 2:
        return float("nan")
    return float(np.std(r[ok] / s[ok], ddof=1))


def calibrated_bias(window: int, kurtosis: float = 3.0, n_sim: int = 20000, random_state: int = 0) -> Dict[str, Any]:
    """
    What a perfect risk forecast gives for a bias statistic of ``window`` observations.

    A bias statistic is an estimate and scatters around 1 even when every forecast is right, the more
    so the shorter the window and the fatter the tails of the returns. This is the yardstick for the
    rolling statistics of :func:`rolling_bias_statistics` (USE4 Methodology Notes, appendix A).

    Parameters
    ----------
    window : int
        Observations per bias statistic (12 for a year of monthly returns, 252 for a year of daily ones).
    kurtosis : float
        Kurtosis of the returns. 3 is the normal distribution, for which the answer is exact (the
        bias statistic follows a chi distribution). Above 3 the returns are drawn from a Student-t of
        that kurtosis, ``n_sim`` windows of them.

    Returns
    -------
    dict
        ``mean``, ``p05`` and ``p95`` of the bias statistic, ``mrad`` (its mean distance from 1, the
        floor of the mean rolling absolute deviation), ``band`` (the interval ``1 +/- sqrt(2 / window)``
        of the notes) and ``inside_band`` (the share of bias statistics a perfect forecast leaves
        inside that interval: about 95% for normal returns, fewer with fat tails).
    """
    window = int(window)
    if window < 2:
        raise ValueError("window must be >= 2.")
    kurtosis = float(kurtosis)
    if not kurtosis >= 3.0:
        raise ValueError("kurtosis must be 3 (normal returns) or above.")
    half = float(np.sqrt(2.0 / window))
    band = (1.0 - half, 1.0 + half)
    if kurtosis - 3.0 < 1e-9:
        dof = window - 1
        dist = stats.chi2(dof)

        def moment(fn: Any) -> float:
            # split at the mode of the integrand's kink (bias 1) and well into both tails
            lo, hi = float(dist.ppf(1e-12)), float(dist.ppf(1.0 - 1e-12))
            left = integrate.quad(lambda x: fn(np.sqrt(x / dof)) * dist.pdf(x), lo, dof, limit=200)[0]
            right = integrate.quad(lambda x: fn(np.sqrt(x / dof)) * dist.pdf(x), dof, hi, limit=200)[0]
            return float(left + right)

        mean = moment(lambda b: b)
        mrad = moment(lambda b: abs(b - 1.0))
        p05, p95 = (float(np.sqrt(dist.ppf(q) / dof)) for q in (0.05, 0.95))
        inside = float(dist.cdf(dof * band[1] ** 2) - dist.cdf(dof * max(band[0], 0.0) ** 2))
    else:
        nu = 4.0 + 6.0 / (kurtosis - 3.0)
        rng = np.random.default_rng(random_state)
        draws = rng.standard_t(nu, size=(int(n_sim), window)) * np.sqrt((nu - 2.0) / nu)
        b = draws.std(axis=1, ddof=1)
        mean, mrad = float(b.mean()), float(np.abs(b - 1.0).mean())
        p05, p95 = (float(v) for v in np.quantile(b, [0.05, 0.95]))
        inside = float(((b >= band[0]) & (b <= band[1])).mean())
    return {"window": window, "kurtosis": kurtosis, "mean": mean, "p05": p05, "p95": p95, "mrad": mrad,
            "band": band, "inside_band": inside}


def _rolling_bias(z: np.ndarray, window: int) -> np.ndarray:
    """
    Bias statistic of every run of ``window`` consecutive rows of ``z`` (observations x portfolios).

    Row ``i`` of the result covers observations ``i`` to ``i + window - 1``. A portfolio without a
    value on one of them gets NaN for that window.
    """
    z = np.asarray(z, dtype=float)
    if z.ndim == 1:
        z = z[:, None]
    n, m = z.shape
    if n < window:
        return np.empty((0, m))
    ok = np.isfinite(z)
    x = np.where(ok, z, 0.0)
    x = x - x.mean(axis=0, keepdims=True)                      # a common shift leaves the statistic unchanged
    zero = np.zeros((1, m))
    c1 = np.vstack([zero, np.cumsum(x, axis=0)])
    c2 = np.vstack([zero, np.cumsum(x * x, axis=0)])
    cn = np.vstack([zero, np.cumsum(ok, axis=0)])
    s1, s2, count = c1[window:] - c1[:-window], c2[window:] - c2[:-window], cn[window:] - cn[:-window]
    var = np.maximum(s2 - s1 ** 2 / window, 0.0) / (window - 1)
    out = np.sqrt(var)
    out[count < window] = np.nan
    return out


def rolling_bias_statistics(standardized: Union[pd.Series, pd.DataFrame], window: int = 12) -> pd.DataFrame:
    """
    Rolling bias statistics of a family of portfolios (USE4 Methodology Notes, appendix A2).

    A bias statistic over a whole sample can be 1 while risk was over-predicted for some years
    and under-predicted for others. The rolling statistic is computed on every run of ``window``
    consecutive observations instead, one observation forward at a time.

    Parameters
    ----------
    standardized : pd.DataFrame or pd.Series
        Returns divided by the volatility predicted for them, one column per portfolio
        (dates x portfolios). Rows are observations in time order; keep them non-overlapping.
    window : int
        Observations per window: 12 for monthly returns (the choice of the notes), 252 for daily ones.

    Returns
    -------
    pd.DataFrame
        Indexed by the date of the last observation of each window: ``mean`` (mean of the
        portfolios' bias statistics), ``p05`` and ``p95`` (their 5th and 95th percentile),
        ``mrad`` (mean distance of the bias statistics from 1) and ``n`` (portfolios with a
        complete window). ``.attrs["mrad"]`` is the mean rolling absolute deviation over all
        windows, and ``.attrs["calibrated"]`` what a perfect forecast of normal returns would
        give (:func:`calibrated_bias`): compare ``mrad`` with its ``mrad``, and the percentiles
        with its ``p05`` and ``p95``.
    """
    if isinstance(standardized, pd.Series):
        standardized = standardized.to_frame()
    if not isinstance(standardized, pd.DataFrame):
        raise TypeError("standardized must be a DataFrame (dates x portfolios) or a Series.")
    window = int(window)
    if window < 2:
        raise ValueError("window must be >= 2.")
    roll = _rolling_bias(standardized.to_numpy(dtype=float), window)
    out = _rolling_table(roll, standardized.index[window - 1:] if len(standardized) >= window else standardized.index[:0])
    out.attrs["mrad"] = float(np.nanmean(out["mrad"])) if out["mrad"].notna().any() else float("nan")
    out.attrs["calibrated"] = calibrated_bias(window)
    return out


def _rolling_table(roll: np.ndarray, index: pd.Index) -> pd.DataFrame:
    """Mean, percentiles and mean absolute deviation across portfolios of each row of rolling bias statistics."""
    out = pd.DataFrame(index=index, columns=["mean", "p05", "p95", "mrad", "n"], dtype=float)
    out.index.name = "window_end"
    if roll.shape[0] == 0:
        return out
    count = np.isfinite(roll).sum(axis=1)
    has = count > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # windows in which no portfolio is complete
        out["mean"] = np.nanmean(roll, axis=1)
        out["p05"], out["p95"] = np.nanpercentile(roll, 5.0, axis=1), np.nanpercentile(roll, 95.0, axis=1)
        out["mrad"] = np.nanmean(np.abs(roll - 1.0), axis=1)
    out.loc[~has, ["mean", "p05", "p95", "mrad"]] = np.nan
    out["n"] = count.astype(float)
    return out


class RollingCovariance:
    """
    Covariance forecasts from a rolling window of returns, with the interface of a risk model.

    Parameters
    ----------
    returns : pd.DataFrame
        Wide returns (dates x assets).
    estimator : str
        Name of a ``RiskMetrics`` method: ``"covariance"``, ``"ledoit_wolf"``,
        ``"nonlinear_shrinkage"``, ``"exponential_covariance"``, ...
    window : int
        Number of bars up to and including the forecast date.
    min_periods : int, optional
        Observations an asset needs inside the window to be covered. Default:
        the full window.
    **params
        Passed to the estimator.
    """

    def __init__(self, returns: pd.DataFrame, estimator: str = "ledoit_wolf", window: int = 252,
                 min_periods: Optional[int] = None, **params: Any):
        if not isinstance(returns, pd.DataFrame) or isinstance(returns.index, pd.MultiIndex):
            raise TypeError("returns must be a wide DataFrame (dates x assets).")
        if not hasattr(RiskMetrics, estimator):
            raise ValueError(f"RiskMetrics has no estimator named '{estimator}'.")
        if int(window) < 2:
            raise ValueError("window must be >= 2.")
        self.returns = returns.sort_index()
        self.estimator = estimator
        self.window = int(window)
        self.min_periods = self.window if min_periods is None else int(min_periods)
        self.params = dict(params)

    def covariance(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        t = int(self.returns.index.searchsorted(pd.Timestamp(date), side="right"))
        if t < self.min_periods:
            raise ValueError(f"Fewer than {self.min_periods} bars of returns up to {pd.Timestamp(date).date()}.")
        win = self.returns.iloc[max(0, t - self.window): t]
        cols = win.columns if assets is None else pd.Index(assets)
        known = cols.intersection(win.columns)
        win = win[known]
        covered = win.columns[(win.notna().sum(axis=0) >= self.min_periods).to_numpy()]
        if len(covered) < len(cols):
            if on_missing == "raise":
                bad = [str(c) for c in cols.difference(covered)[:8]]
                raise KeyError(f"{len(cols) - len(covered)} asset(s) lack {self.min_periods} returns in the window: {bad}.")
        if len(covered) == 0:
            raise ValueError("No asset has enough returns in the window.")
        clean = win[covered].dropna(how="any") if self.min_periods >= self.window else win[covered].fillna(0.0)
        cov = getattr(RiskMetrics, self.estimator)(clean, **self.params)
        cov = pd.DataFrame(np.asarray(cov, dtype=float), index=clean.columns, columns=clean.columns)
        return cov.reindex(index=covered, columns=covered)


def _eigenfactor_portfolios(model: Any, date: Any, assets: pd.Index) -> Optional[np.ndarray]:
    """
    Weights (portfolios x ``assets``) of the model's eigenfactor portfolios, by ascending predicted factor variance.

    ``None`` when the model has no factor structure on ``date`` or when ``assets`` misses more than
    5% of the weight of the pure factor portfolios (a test universe narrower than the estimation
    universe): the portfolios would no longer follow the eigenvectors.
    """
    try:
        pure = model.pure_factor_portfolios(date)
        fcov = model.factor_covariance(date)
    except (ValueError, KeyError):
        return None
    pure = pure.reindex(index=fcov.index)
    kept = pure.reindex(columns=assets).fillna(0.0).to_numpy(dtype=float)
    total = float(np.abs(pure.to_numpy(dtype=float)).sum())
    if not total > 0.0 or float(np.abs(kept).sum()) < 0.95 * total:
        return None
    _, vecs = np.linalg.eigh(fcov.to_numpy(dtype=float))
    weights = vecs.T @ kept
    gross = np.abs(weights).sum(axis=1)
    weights = weights[gross > 1e-8 * gross.max()]     # combinations of factors the model has no estimate for
    return weights if len(weights) >= 3 else None


def _covariance_of(model: Any, date: Any, assets: Sequence[Any]) -> Optional[pd.DataFrame]:
    try:
        if hasattr(model, "covariance"):
            cov = model.covariance(date, assets, on_missing="drop")
        else:
            cov = model(date, assets)
    except (ValueError, KeyError):
        return None
    if cov is None or cov.shape[0] == 0:
        return None
    return cov


def _period_windows(periods: Optional[Mapping[str, Any]]) -> Optional[Dict[str, List[Tuple[Any, Any]]]]:
    """Normalize ``periods`` to ``{name: [(first, last), ...]}`` with timestamps or ``None`` for an open side."""
    if periods is None:
        return None
    if not isinstance(periods, Mapping) or not periods:
        raise ValueError("periods must be a non-empty mapping {name: (first, last)}.")
    out: Dict[str, List[Tuple[Any, Any]]] = {}
    for name, spans in periods.items():
        if str(name) == "all":
            raise ValueError("'all' is the name of the whole sample; give the period another name.")
        spans = list(spans) if isinstance(spans, (list, tuple)) else None
        if spans is not None and len(spans) == 2 and not isinstance(spans[0], (list, tuple)):
            spans = [tuple(spans)]
        if not spans or any(not isinstance(sp, (list, tuple)) or len(sp) != 2 for sp in spans):
            raise ValueError(f"periods[{name!r}] must be (first, last) or a list of such pairs.")
        clean = []
        for first, last in spans:
            first = None if first is None else pd.Timestamp(first)
            last = None if last is None else pd.Timestamp(last)
            if first is not None and last is not None and first > last:
                raise ValueError(f"periods[{name!r}]: {first.date()} is after {last.date()}.")
            clean.append((first, last))
        out[str(name)] = clean
    return out


def tilt_portfolios(
    characteristic: Union[pd.Series, pd.DataFrame],
    universe: Optional[pd.DataFrame] = None,
    start: Any = None,
    end: Any = None,
    step: int = 21,
    share: float = 0.2,
    min_assets: int = 20,
) -> pd.DataFrame:
    """
    Portfolio long the stocks with the highest values of a characteristic and short those with the lowest.

    It is the test of whether a characteristic carries risk a model lacks.
    Random portfolios average over every direction and hide a common factor
    that a tenth of the stocks load on; a portfolio sorted on the
    characteristic is exposed to nothing else as much. Give the weights to
    :func:`evaluate_risk_model` (``portfolios={"name": weights}``): a bias
    statistic well above the one of random long-short portfolios says that
    stocks which share the characteristic move together more than the model
    knows, and adding it as a style factor should bring the statistic back.

    A characteristic estimated from past returns (a beta, a sensitivity to a
    macro series) passes this test more easily than one read from accounts:
    sorting on any past co-movement selects stocks that share whatever the
    model lacks. Compare such a characteristic with a placebo built the same
    way on random numbers (see
    :func:`~factorlab.risk.characteristics.macro_sensitivities`).

    Parameters
    ----------
    characteristic : pd.Series or pd.DataFrame
        Raw values: a Series indexed by ``(date, asset)`` or a wide frame
        (dates x assets). Only the order of the values on a date is used.
    universe : pd.DataFrame, optional
        Wide boolean mask (dates x assets) of the stocks that may be held,
        for example the mask given to :func:`evaluate_risk_model`. Default:
        every stock with a value.
    start, end : date-like, optional
        First and last date a portfolio is formed on.
    step : int
        Bars between two portfolios: 21 rebuilds it every month. The
        scorecard holds each row until the next one.
    share : float
        Share of the stocks on each side, 0.2 for the top and bottom fifth.
    min_assets : int
        Dates with fewer stocks that have a value are skipped.

    Returns
    -------
    pd.DataFrame
        Weights (formation dates x assets): ``1 / k`` for the ``k`` highest
        values, ``-1 / k`` for the ``k`` lowest, 0 elsewhere. Each row uses
        the values of its own date only.
    """
    if isinstance(characteristic, pd.Series):
        if not isinstance(characteristic.index, pd.MultiIndex) or characteristic.index.nlevels != 2:
            raise TypeError("A Series of characteristics must be indexed by (date, asset).")
        wide = characteristic.unstack()
    elif isinstance(characteristic, pd.DataFrame) and not isinstance(characteristic.index, pd.MultiIndex):
        wide = characteristic
    else:
        raise TypeError("characteristic must be a Series indexed by (date, asset) or a wide DataFrame (dates x assets).")
    if int(step) < 1:
        raise ValueError("step must be >= 1.")
    if not 0.0 < float(share) <= 0.5:
        raise ValueError("share must be in (0, 0.5].")
    wide = wide.sort_index()
    values = wide.to_numpy(dtype=float)
    ok = np.isfinite(values)
    if universe is not None:
        ok &= universe.reindex(index=wide.index, columns=wide.columns).fillna(False).to_numpy(dtype=bool)
    dates = wide.index
    lo = 0 if start is None else int(dates.searchsorted(pd.Timestamp(start), side="left"))
    hi = len(dates) - 1 if end is None else int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    rows, kept = [], []
    for t in range(lo, hi + 1, int(step)):
        idx = np.flatnonzero(ok[t])
        k = int(len(idx) * float(share))
        if len(idx) < int(min_assets) or k < 1:
            continue
        order = idx[np.argsort(values[t, idx], kind="stable")]
        w = np.zeros(values.shape[1])
        w[order[-k:]] = 1.0 / k
        w[order[:k]] = -1.0 / k
        rows.append(w)
        kept.append(dates[t])
    return pd.DataFrame(np.array(rows).reshape(len(rows), values.shape[1]), index=pd.Index(kept, name=dates.name), columns=wide.columns)


def evaluate_risk_model(
    model: Any,
    returns: pd.DataFrame,
    start: Any = None,
    end: Any = None,
    step: int = 1,
    horizon: int = 1,
    universe: Optional[pd.DataFrame] = None,
    caps: Optional[pd.DataFrame] = None,
    portfolios: Optional[Mapping[str, Union[pd.Series, pd.DataFrame]]] = None,
    n_random: int = 100,
    random_state: int = 0,
    min_assets: int = 10,
    ann_factor: int = 252,
    periods: Optional[Mapping[str, Any]] = None,
    eigenfactors: bool = True,
    rolling: Optional[int] = None,
    n_optimized: int = 0,
    by_date: bool = False,
) -> pd.DataFrame:
    """
    Score the covariance forecasts of ``model`` out of sample.

    On every ``step``-th date the forecast made at the close of that date is
    compared with the returns of the next ``horizon`` bars.

    Parameters
    ----------
    model : object or callable
        Anything with ``covariance(date, assets, on_missing="drop")`` returning
        a per-bar covariance for the assets it covers, or a callable
        ``(date, assets) -> pd.DataFrame``.
    returns : pd.DataFrame
        Wide realised returns (dates x assets).
    start, end : date-like, optional
        First and last forecast date.
    step, horizon : int
        Spacing of the forecast dates and length, in bars, of the period over
        which realised returns are summed. Keep ``step >= horizon`` so that the
        observations do not overlap: ``bias_band``, the rolling statistics and
        :func:`calibrated_bias` assume independent observations. With
        ``step < horizon`` the bias statistic and QLIKE still estimate the same
        quantities, from every starting date instead of one in ``horizon``
        (131 months of daily data hold 2,730 overlapping one-month forecasts,
        and the answer of the 131 depends on the day the count starts); the
        paired tests of :func:`compare_risk_models` allow for the overlap.
    universe : pd.DataFrame, optional
        Wide boolean mask (dates x assets) of the assets to test on.
    caps : pd.DataFrame, optional
        Wide capitalizations; adds a cap-weighted test portfolio.
    portfolios : mapping, optional
        Extra test portfolios: a Series of fixed weights by asset, or a wide
        DataFrame of weights by date (the row at or before the forecast date is
        used).
    n_random : int
        Number of random long-only and of random dollar-neutral portfolios.
    min_assets : int
        Dates with fewer covered assets are skipped.
    periods : mapping, optional
        ``{name: (first, last)}`` or ``{name: [(first, last), ...]}``: score
        these parts of the sample separately, in the same pass. The bounds are
        forecast dates, inclusive, like ``start`` and ``end``; ``None`` leaves
        a side open and periods may overlap. A statistic pooled over a calm
        and a stressed market can look calibrated while risk was
        over-predicted in one and under-predicted in the other, so name the
        stressed windows. Choose them by the calendar, not by the size of the
        returns: selecting dates on realised volatility makes every forecast
        look too low. With ``horizon > 1`` a forecast made in the last
        ``horizon`` bars of a period is scored on returns that fall partly
        after it: end a calm period that many bars early if it must not take
        in the start of the stress that follows.
    eigenfactors : bool
        Score eigenfactor portfolios when ``model`` is a factor model, that is
        when it has ``pure_factor_portfolios(date)`` and
        ``factor_covariance(date)``. The rows ``eigenfactors_low`` and
        ``eigenfactors_high`` hold the third of the eigenfactors with the
        lowest and with the highest predicted factor risk. They are left out
        on dates where the tested assets miss more than 5% of the weight of
        the pure factor portfolios.
    rolling : int, optional
        Also compute bias statistics on every run of this many consecutive
        observations (USE4 Methodology Notes, appendix A2): 252 for a year of
        one-day forecasts, 12 with ``step=horizon=21``. A statistic pooled
        over the sample can be 1 while risk was over-predicted in some years
        and under-predicted in others; unlike ``periods`` this needs no
        choice of dates.
    n_optimized : int
        Number of optimized portfolios: for each of ``n_optimized`` random
        alphas, fixed through time, the portfolio of minimum predicted risk
        with a unit exposure to the alpha, ``S^-1 a / (a' S^-1 a)`` (USE4
        notes, section 4.2). Like the minimum-variance portfolio they are
        built from the forecast under test and exploit its errors, but there
        are many of them, so their bias statistics have a distribution.
    by_date : bool
        Also return the figures of every forecast date in ``.attrs["by_date"]``:
        a DataFrame indexed by forecast date with columns ``(test,
        statistic)``, the statistics being ``qlike`` (the loss of that date,
        averaged over the portfolios of the test), ``squared_return`` and
        ``predicted_variance`` (for the whole horizon). They are what a paired
        test of two models needs (:func:`compare_risk_models` with
        ``baseline``). Off by default, because a table whose ``attrs`` carry a
        DataFrame cannot be concatenated with another.

    Returns
    -------
    pd.DataFrame
        One row per test with ``bias`` (mean bias statistic of the family),
        ``bias_abs_dev`` (mean distance of the bias statistics from 1),
        ``qlike``, ``mse`` (squared error of the variance forecast relative to
        the squared realised variance), ``predicted_vol``, ``realized_vol``
        (annualized) and ``n_obs``. ``.attrs`` holds ``n_dates``,
        ``mean_assets``, ``bias_band`` (95% band of a calibrated forecast),
        ``mahalanobis_mean`` (ideal 1), ``mahalanobis_var`` and
        ``mahalanobis_var_ideal`` (``2 / n``), and the ``step`` and
        ``horizon`` it was scored with.

        With ``rolling`` three more columns: ``mrad``, the mean rolling
        absolute deviation (mean distance from 1 of the rolling bias
        statistics, over all windows and all portfolios of the family), and
        ``rolling_bias_min`` and ``rolling_bias_max``, the lowest and highest
        value the family's mean rolling bias statistic took. ``.attrs`` gains
        ``rolling``, the mean, 5th and 95th percentile of the rolling bias
        statistics of each test by date of the window's last forecast
        (columns ``(test, statistic)``), and ``rolling_calibrated``, what a
        perfect forecast of normal returns would give
        (:func:`calibrated_bias`). A window belongs to a period when all its
        forecast dates do.

        With ``periods`` the index is ``(period, test)``: first ``"all"``,
        the whole range from ``start`` to ``end``, then each named period
        that has at least two scored dates. ``.attrs`` describes ``"all"``
        and ``.attrs["periods"]`` holds the same figures for every period.
    """
    if not isinstance(returns, pd.DataFrame) or isinstance(returns.index, pd.MultiIndex):
        raise TypeError("returns must be a wide DataFrame (dates x assets).")
    if int(step) < 1 or int(horizon) < 1:
        raise ValueError("step and horizon must be >= 1.")
    if rolling is not None and int(rolling) < 2:
        raise ValueError("rolling must be >= 2 observations.")
    if int(n_optimized) < 0:
        raise ValueError("n_optimized must be >= 0.")
    windows = _period_windows(periods)
    returns = returns.sort_index()
    dates, assets = returns.index, returns.columns
    R = returns.to_numpy(dtype=float)
    T, N = R.shape
    lo = 0 if start is None else int(dates.searchsorted(pd.Timestamp(start), side="left"))
    hi = T - 1 if end is None else int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    hi = min(hi, T - 1 - int(horizon))

    rng = np.random.default_rng(random_state)
    long_scores = rng.exponential(1.0, size=(int(n_random), N))
    ls_scores = rng.normal(size=(int(n_random), N))
    alphas = rng.normal(size=(int(n_optimized), N))        # drawn last: the portfolios above do not depend on it
    uni = None if universe is None else universe.reindex(index=dates, columns=assets).fillna(False).to_numpy(dtype=bool)
    cap = None if caps is None else caps.reindex(index=dates, columns=assets).to_numpy(dtype=float)
    custom: Dict[str, Any] = {}
    for name, w in (portfolios or {}).items():
        if isinstance(w, pd.DataFrame):
            custom[name] = w.reindex(columns=assets).sort_index()
        else:
            custom[name] = pd.Series(w).reindex(assets)

    single = ["equal_weight"] + (["cap_weight"] if cap is not None else []) + list(custom) + ["min_variance"]
    z: Dict[str, list] = {k: [] for k in single}
    pv: Dict[str, list] = {k: [] for k in single}
    rr: Dict[str, list] = {k: [] for k in single}
    fam_r: Dict[str, list] = {"random_long_only": [], "random_long_short": []}
    fam_v: Dict[str, list] = {"random_long_only": [], "random_long_short": []}
    opt_r: List[np.ndarray] = []
    opt_v: List[np.ndarray] = []
    opt_when: List[int] = []
    # eigenfactor portfolios: their number can change over time and they can be missing on some dates
    eigen = bool(eigenfactors) and hasattr(model, "pure_factor_portfolios") and hasattr(model, "factor_covariance")
    eig_r: Dict[str, list] = {"eigenfactors_low": [], "eigenfactors_high": []} if eigen else {}
    eig_v: Dict[str, list] = {"eigenfactors_low": [], "eigenfactors_high": []} if eigen else {}
    eig_when: List[int] = []
    maha, n_used = [], []
    when: Dict[str, list] = {k: [] for k in single}      # date position of each observation, per series
    fam_when: List[int] = []
    maha_when: List[int] = []

    for t in range(lo, hi + 1, int(step)):
        fwd = R[t + 1: t + 1 + int(horizon)]
        ok = np.isfinite(fwd).all(axis=0)
        if uni is not None:
            ok &= uni[t]
        if ok.sum() < min_assets:
            continue
        cov_df = _covariance_of(model, dates[t], list(assets[ok]))
        if cov_df is None or cov_df.shape[0] < min_assets:
            continue
        pos = assets.get_indexer(cov_df.index)
        cov = cov_df.to_numpy(dtype=float) * float(horizon)
        if not np.isfinite(cov).all():
            continue
        r = fwd[:, pos].sum(axis=0)
        n = len(pos)

        def score(name: str, w: np.ndarray) -> None:
            var = float(w @ cov @ w)
            if var > 0.0 and np.isfinite(var):
                ret = float(w @ r)
                z[name].append(ret / np.sqrt(var))
                pv[name].append(var)
                rr[name].append(ret)
                when[name].append(t)

        score("equal_weight", np.full(n, 1.0 / n))
        if cap is not None:
            cw = np.where(np.isfinite(cap[t, pos]) & (cap[t, pos] > 0.0), cap[t, pos], 0.0)
            if cw.sum() > 0.0:
                score("cap_weight", cw / cw.sum())
        for name, w in custom.items():
            if isinstance(w, pd.DataFrame):
                k = int(w.index.searchsorted(dates[t], side="right")) - 1
                wv = w.iloc[k].to_numpy(dtype=float)[pos] if k >= 0 else np.full(n, np.nan)
            else:
                wv = w.to_numpy(dtype=float)[pos]
            wv = np.where(np.isfinite(wv), wv, 0.0)
            if np.any(wv != 0.0):
                score(name, wv)

        try:
            chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            chol = None
        if chol is not None:
            x = np.linalg.solve(chol.T, np.linalg.solve(chol, np.ones(n)))
            score("min_variance", x / x.sum())
            half = np.linalg.solve(chol, r)
            maha.append(float(half @ half) / n)
            n_used.append(n)
            maha_when.append(t)
            if len(alphas):
                wo = np.linalg.solve(chol.T, np.linalg.solve(chol, alphas[:, pos].T)).T
                wo = wo / np.abs(wo).sum(axis=1, keepdims=True)
                opt_r.append(wo @ r)
                opt_v.append(((wo @ cov) * wo).sum(axis=1))
                opt_when.append(t)

        wl = long_scores[:, pos]
        wl = wl / wl.sum(axis=1, keepdims=True)
        ws = ls_scores[:, pos] - ls_scores[:, pos].mean(axis=1, keepdims=True)
        ws = ws / np.abs(ws).sum(axis=1, keepdims=True)
        for name, W in (("random_long_only", wl), ("random_long_short", ws)):
            fam_r[name].append(W @ r)
            fam_v[name].append(((W @ cov) * W).sum(axis=1))
        fam_when.append(t)

        we = _eigenfactor_portfolios(model, dates[t], cov_df.index) if eigen else None
        if we is not None:
            third = len(we) // 3
            for name, W in (("eigenfactors_low", we[:third]), ("eigenfactors_high", we[len(we) - third:])):
                eig_r[name].append(W @ r)
                eig_v[name].append(((W @ cov) * W).sum(axis=1))
            eig_when.append(t)

    ann = float(ann_factor) / float(horizon)

    def pad(rows: list) -> np.ndarray:
        # the number of eigenfactors can change with the number of factors the model has estimated
        width = max(len(row) for row in rows)
        out = np.full((len(rows), width), np.nan)
        for i, row in enumerate(rows):
            out[i, : len(row)] = row
        return out

    width = None if rolling is None else int(rolling)

    def rolled(roll: Optional[np.ndarray]) -> Dict[str, float]:
        # roll: rolling bias statistics (windows x portfolios) of the windows that count
        if width is None:
            return {}
        if roll is None or roll.shape[0] == 0 or not np.isfinite(roll).any():
            return {"mrad": float("nan"), "rolling_bias_min": float("nan"), "rolling_bias_max": float("nan")}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # windows in which no portfolio is complete
            mean = np.nanmean(roll, axis=1)
        return {"mrad": float(np.nanmean(np.abs(roll - 1.0))), "rolling_bias_min": float(np.nanmin(mean)),
                "rolling_bias_max": float(np.nanmax(mean))}

    def summarize(ret: np.ndarray, var: np.ndarray) -> Dict[str, float]:
        # ret, var: (n_dates, n_portfolios)
        if np.isnan(ret).any():
            return summarize_ragged(ret, var)
        zz = ret / np.sqrt(var)
        bias = zz.std(axis=0, ddof=1) if zz.shape[0] > 1 else np.full(zz.shape[1], np.nan)
        real = (ret ** 2).mean(axis=0)
        mse = ((ret ** 2 - var) ** 2).mean(axis=0) / np.where(real > 0.0, real ** 2, np.nan)
        return {
            "bias": float(np.nanmean(bias)),
            "bias_abs_dev": float(np.nanmean(np.abs(bias - 1.0))),
            "qlike": qlike(ret, var),
            "mse": float(np.nanmean(mse)),
            "predicted_vol": float(np.sqrt(var.mean() * ann)),
            "realized_vol": float(np.sqrt(real.mean() * ann)),
            "n_obs": float(zz.shape[0]),
        }

    def summarize_ragged(ret: np.ndarray, var: np.ndarray) -> Dict[str, float]:
        # the same statistics when some portfolios are missing on some dates (NaN)
        zz = ret / np.sqrt(var)
        count = np.isfinite(zz).sum(axis=0)
        use = count > 1
        bias = np.full(zz.shape[1], np.nan)
        bias[use] = np.nanstd(zz[:, use], axis=0, ddof=1)
        real = np.full(zz.shape[1], np.nan)
        real[use] = np.nanmean(ret[:, use] ** 2, axis=0)
        mse = np.full(zz.shape[1], np.nan)
        mse[use] = np.nanmean((ret[:, use] ** 2 - var[:, use]) ** 2, axis=0) / np.where(real[use] > 0.0, real[use] ** 2, np.nan)
        return {
            "bias": float(np.nanmean(bias)),
            "bias_abs_dev": float(np.nanmean(np.abs(bias - 1.0))),
            "qlike": qlike(ret, var),
            "mse": float(np.nanmean(mse)),
            "predicted_vol": float(np.sqrt(np.nanmean(var) * ann)),
            "realized_vol": float(np.sqrt(np.nanmean(real) * ann)),
            "n_obs": float(zz.shape[0]),
        }

    order = ["equal_weight", "cap_weight", *custom, "random_long_only", "random_long_short",
             "eigenfactors_low", "eigenfactors_high", "optimized", "min_variance"]
    series = {name: (np.asarray(when[name], dtype=int), np.asarray(rr[name], dtype=float)[:, None],
                     np.asarray(pv[name], dtype=float)[:, None]) for name in single if len(z[name])}
    for name in fam_r:
        if len(fam_r[name]):
            series[name] = (np.asarray(fam_when, dtype=int), np.vstack(fam_r[name]), np.vstack(fam_v[name]))
    for name in eig_r:
        if len(eig_r[name]):
            series[name] = (np.asarray(eig_when, dtype=int), pad(eig_r[name]), pad(eig_v[name]))
    if len(opt_r):
        series["optimized"] = (np.asarray(opt_when, dtype=int), np.vstack(opt_r), np.vstack(opt_v))
    # rolling bias statistics of every test: row i covers observations i to i + width - 1
    rolls: Dict[str, np.ndarray] = {}
    if width is not None:
        for name, (pos, ret, var) in series.items():
            rolls[name] = _rolling_bias(ret / np.sqrt(var), width)
    maha_t, maha_v, n_v = np.asarray(maha_when, dtype=int), np.asarray(maha, dtype=float), np.asarray(n_used, dtype=float)

    def table(inside: Optional[np.ndarray]) -> Optional[pd.DataFrame]:
        """Scorecard of the dates flagged in ``inside`` (all scored dates when it is ``None``)."""
        rows: Dict[str, Dict[str, float]] = {}
        for name, (pos, ret, var) in series.items():
            keep = np.ones(len(pos), dtype=bool) if inside is None else inside[pos]
            if keep.sum() > 1:
                rows[name] = summarize(ret[keep], var[keep])
                if width is not None:
                    roll = rolls[name]
                    if inside is not None and roll.shape[0]:
                        # a window counts when every one of its forecast dates lies in the period
                        full = np.concatenate([[0], np.cumsum(keep)])
                        roll = roll[(full[width:] - full[:-width]) == width]
                    rows[name].update(rolled(roll))
        if not rows:
            return None
        tab = pd.DataFrame(rows).T.reindex([k for k in order if k in rows])
        tab.index.name = "test"
        n_dates = int(tab["n_obs"].max())
        keep = np.ones(len(maha_t), dtype=bool) if inside is None else inside[maha_t]
        m, n_assets = maha_v[keep], n_v[keep]
        tab.attrs.update(
            {
                "n_dates": n_dates,
                "mean_assets": float(np.mean(n_assets)) if len(n_assets) else float("nan"),
                "bias_band": (1.0 - np.sqrt(2.0 / n_dates), 1.0 + np.sqrt(2.0 / n_dates)),
                "mahalanobis_mean": float(np.mean(m)) if len(m) else float("nan"),
                "mahalanobis_var": float(np.var(m, ddof=1)) if len(m) > 1 else float("nan"),
                "mahalanobis_var_ideal": float(np.mean(2.0 / n_assets)) if len(n_assets) else float("nan"),
            }
        )
        return tab

    out = table(None)
    if out is None:
        raise ValueError("No forecast date could be evaluated: check the dates, the universe and min_assets.")
    # the rolling statistics are attached last: a table that carries a DataFrame cannot be concatenated safely
    extra: Dict[str, Any] = {"step": int(step), "horizon": int(horizon)}
    if by_date:
        daily: Dict[Tuple[str, str], pd.Series] = {}
        for name in out.index:
            pos, ret, var = series[name]
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = ret ** 2 / var
                loss = np.where(ratio > 0.0, ratio - np.log(ratio) - 1.0, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)      # dates on which no portfolio of the family has a loss
                daily[(name, "qlike")] = pd.Series(np.nanmean(loss, axis=1), index=dates[pos])
                daily[(name, "squared_return")] = pd.Series(np.nanmean(ret ** 2, axis=1), index=dates[pos])
                daily[(name, "predicted_variance")] = pd.Series(np.nanmean(var, axis=1), index=dates[pos])
        frame = pd.DataFrame(daily).sort_index()
        frame.columns.names = ["test", "statistic"]
        extra["by_date"] = frame
    if width is not None:
        parts = {}
        for name in out.index:
            pos = series[name][0]
            ends = dates[pos[width - 1:]] if len(pos) >= width else dates[:0]
            parts[name] = _rolling_table(rolls[name], ends)[["mean", "p05", "p95"]]
        history = pd.concat(parts, axis=1).sort_index()
        history.columns.names = ["test", "statistic"]
        extra.update({"rolling": history, "rolling_calibrated": calibrated_bias(width)})
    if windows is None:
        out.attrs.update(extra)
        return out

    tables = {"all": out}
    for name, spans in windows.items():
        inside = np.zeros(T, dtype=bool)
        for first, last in spans:
            a = 0 if first is None else int(dates.searchsorted(first, side="left"))
            b = T if last is None else int(dates.searchsorted(last, side="right"))
            inside[a:b] = True
        tab = table(inside)
        if tab is not None:
            tables[name] = tab
    combined = pd.concat(tables, names=["period", "test"])
    combined.attrs.update(out.attrs)
    combined.attrs["periods"] = {name: dict(tab.attrs) for name, tab in tables.items()}
    combined.attrs.update(extra)
    return combined


def _loss_test(difference: Any, lags: int) -> Tuple[float, float]:
    """
    Mean of a series of loss differences and its t-statistic (Diebold & Mariano 1995), with the
    Newey-West variance of the mean over ``lags`` lags. ``nan`` when it cannot be computed.
    """
    d = np.asarray(difference, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 3:
        return float("nan"), float("nan")
    mean = float(d.mean())
    e = d - mean
    var = float(e @ e) / n
    for k in range(1, min(int(lags), n - 1) + 1):
        var += 2.0 * (1.0 - k / (lags + 1.0)) * float(e[k:] @ e[:-k]) / n
    if not var > 0.0:
        return mean, float("nan")
    return mean, mean / float(np.sqrt(var / n))


def compare_risk_models(
    models: Mapping[str, Any],
    returns: Optional[pd.DataFrame] = None,
    baseline: Optional[str] = None,
    test_lags: Optional[int] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Run :func:`evaluate_risk_model` for several models on the same dates and test portfolios.

    Returns a DataFrame indexed by ``(model, test)``. ``.attrs["precision"]`` is a table with one row
    per model: the Mahalanobis statistics and the realised volatility of each model's
    minimum-variance portfolio (lower is better). With ``rolling``, ``.attrs["rolling"]`` holds the
    rolling bias statistics of every model, with columns ``(model, test, statistic)``.

    With ``periods`` (see :func:`evaluate_risk_model`) the index is ``(model, period, test)`` and the
    precision table has one row per ``(model, period)``. With ``by_date=True``, ``.attrs["by_date"]``
    holds the figures of every forecast date, with columns ``(model, test, statistic)``.

    Parameters
    ----------
    models : mapping
        Name to model. A value may also be the scorecard of a model that was scored already: the
        table :func:`evaluate_risk_model` returned, with its ``attrs``. Scorecards let the models
        be fitted and scored one at a time, or in separate processes, and be compared afterwards.
        They must come from the same returns and the same settings as the ``kwargs`` given here
        (dates, ``step``, ``horizon``, test portfolios, ``periods``), and from ``by_date=True``
        when there is a ``baseline``.
    returns : pd.DataFrame, optional
        Wide realised returns (dates x assets). Not needed when every value of ``models`` is a
        scorecard.
    baseline : str, optional
        Name of the model the others are tested against, date by date. Two scorecards can differ
        by chance: a QLIKE of 1.42 against 1.43 says nothing until the difference is set against
        its own variability. With ``baseline`` the table gains ``qlike_diff``, the mean over the
        forecast dates of the model's QLIKE less the baseline's on the same portfolios (negative:
        the model forecasts better), and ``qlike_t``, its t-statistic (Diebold & Mariano 1995).
        Beyond about 2 in absolute value the difference is unlikely to be chance. The baseline's
        own rows hold ``nan``. Losses of neighbouring dates are correlated, the more so when the
        forecasts overlap (``step < horizon``), so the variance of the mean is a Newey-West one.

        The random and the fixed portfolios are the same for every model, so their test is a
        paired one. The minimum-variance, optimized and eigenfactor portfolios are each model's
        own: their ``qlike_diff`` compares how well each model forecasts the portfolios it builds.
        For the minimum-variance portfolio the question is rather which one had less risk: the
        precision table gains ``min_variance_var_ratio``, the realised variance of the model's
        portfolio over the baseline's (below 1: the model's precision matrix is better), and
        ``min_variance_var_t``, the t-statistic of the difference of their squared returns.
    test_lags : int, optional
        Lags of the Newey-West variance. Default ``floor(4 (n / 100) ** (2 / 9))`` for ``n``
        forecast dates (Newey & West 1994), plus twice the number of later forecasts each
        forecast overlaps with.
    **kwargs
        Passed to :func:`evaluate_risk_model`.
    """
    if not models:
        raise ValueError("models is empty.")
    if baseline is not None and baseline not in models:
        raise ValueError(f"baseline {baseline!r} is not one of the models: {list(models)}.")
    if test_lags is not None and int(test_lags) < 0:
        raise ValueError("test_lags must be >= 0.")

    def precision(tab: pd.DataFrame, attrs: Mapping[str, Any]) -> Dict[str, float]:
        has = "min_variance" in tab.index
        return {
            "min_variance_realized_vol": float(tab.loc["min_variance", "realized_vol"]) if has else float("nan"),
            "min_variance_bias": float(tab.loc["min_variance", "bias"]) if has else float("nan"),
            "mahalanobis_mean": attrs["mahalanobis_mean"],
            "mahalanobis_var": attrs["mahalanobis_var"],
            "mahalanobis_var_ideal": attrs["mahalanobis_var_ideal"],
            "n_dates": attrs["n_dates"],
        }

    by_period = kwargs.get("periods") is not None
    tables, prec, histories, calibrated = {}, {}, {}, None
    daily: Dict[str, pd.DataFrame] = {}
    spacing: set = set()                                       # (step, horizon) the models were scored with
    keep_daily = bool(kwargs.get("by_date", False))
    if baseline is not None:
        kwargs = dict(kwargs, by_date=True)
    for name, model in models.items():
        if isinstance(model, pd.DataFrame):
            tab = model.copy()
            tab.attrs = dict(model.attrs)                      # the caller's scorecard keeps its attrs
            scored = set(tab.attrs.get("periods", {})) - {"all"}
            if "mahalanobis_mean" not in tab.attrs or "horizon" not in tab.attrs or ("period" in tab.index.names) != by_period \
                    or not scored <= set(kwargs.get("periods") or {}):
                raise ValueError(
                    f"{name!r} is not a scorecard that fits: pass the table evaluate_risk_model returned, with its attrs, "
                    "scored with the same periods as given here."
                )
            if baseline is not None and "by_date" not in tab.attrs:
                raise ValueError(f"{name!r} was scored without by_date=True: the test against a baseline needs the figures by date.")
        else:
            if returns is None:
                raise ValueError(f"returns is needed to score {name!r}.")
            tab = evaluate_risk_model(model, returns, **kwargs)
        if "rolling" in tab.attrs:
            histories[name] = tab.attrs.pop("rolling")
            calibrated = tab.attrs.pop("rolling_calibrated")
        if "by_date" in tab.attrs:
            daily[name] = tab.attrs.pop("by_date")
        spacing.add((int(tab.attrs["step"]), int(tab.attrs["horizon"])))
        tables[name] = tab
        if by_period:
            for period, attrs in tab.attrs["periods"].items():
                prec[(name, period)] = precision(tab.xs(period, level="period"), attrs)
        else:
            prec[name] = precision(tab, tab.attrs)
    out = pd.concat(tables, names=["model", "period", "test"] if by_period else ["model", "test"])
    table = pd.DataFrame(prec).T
    if by_period:
        table.index.names = ["model", "period"]

    if len(spacing) > 1:
        raise ValueError(f"The models were scored with different step and horizon: {sorted(spacing)}.")
    if baseline is not None:
        step, horizon = next(iter(spacing))
        overlap = -(-horizon // step) - 1                      # later forecasts whose returns overlap with a forecast's
        ref = daily[baseline]
        spans: Dict[str, Optional[List[Tuple[Any, Any]]]] = {"all": None}
        spans.update(_period_windows(kwargs.get("periods")) or {})

        def inside(index: pd.Index, windows: Optional[List[Tuple[Any, Any]]]) -> np.ndarray:
            if windows is None:
                return np.ones(len(index), dtype=bool)
            keep = np.zeros(len(index), dtype=bool)
            for first, last in windows:
                keep |= np.asarray((index >= first if first is not None else True) & (index <= last if last is not None else True))
            return keep

        def tested(a: pd.Series, b: pd.Series, windows: Optional[List[Tuple[Any, Any]]]) -> Tuple[float, float, float]:
            both = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
            both = both[inside(both.index, windows)]
            n = len(both)
            lags = int(test_lags) if test_lags is not None else int(np.floor(4.0 * (max(n, 1) / 100.0) ** (2.0 / 9.0))) + 2 * overlap
            mean, t = _loss_test(both["a"].to_numpy() - both["b"].to_numpy(), lags)
            level = float(both["b"].mean()) if n else float("nan")
            return mean, t, level

        out["qlike_diff"], out["qlike_t"] = np.nan, np.nan
        table["min_variance_var_ratio"], table["min_variance_var_t"] = np.nan, np.nan
        for name, frame in daily.items():
            if name == baseline:
                continue
            for period, windows in spans.items():
                for test in frame.columns.get_level_values("test").unique():
                    key = (name, period, test) if by_period else (name, test)
                    if (not by_period and period != "all") or key not in out.index or (test, "qlike") not in ref.columns:
                        continue
                    mean, t, _ = tested(frame[(test, "qlike")], ref[(test, "qlike")], windows)
                    out.loc[key, ["qlike_diff", "qlike_t"]] = [mean, t]
                row = (name, period) if by_period else name
                if (by_period or period == "all") and row in table.index and ("min_variance", "squared_return") in frame.columns \
                        and ("min_variance", "squared_return") in ref.columns:
                    mean, t, level = tested(frame[("min_variance", "squared_return")], ref[("min_variance", "squared_return")], windows)
                    table.loc[row, ["min_variance_var_ratio", "min_variance_var_t"]] = [1.0 + mean / level if level > 0.0 else np.nan, t]
        out.attrs["baseline"] = baseline

    out.attrs["precision"] = table
    if histories:
        out.attrs["rolling"] = pd.concat(histories, axis=1, names=["model", "test", "statistic"]).sort_index()
        out.attrs["rolling_calibrated"] = calibrated
    if keep_daily:
        out.attrs["by_date"] = pd.concat(daily, axis=1, names=["model", "test", "statistic"]).sort_index()
    return out


def _span(dates: pd.Index, start: Any, end: Any, horizon: int) -> Tuple[int, int]:
    """Positions of the first and last forecast date between ``start`` and ``end`` that leave ``horizon`` bars to score."""
    lo = 0 if start is None else int(dates.searchsorted(pd.Timestamp(start), side="left"))
    hi = len(dates) - 1 if end is None else int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    return lo, min(hi, len(dates) - 1 - int(horizon))


def _family_statistics(ret: np.ndarray, var: np.ndarray, ann: float, width: Optional[int]) -> pd.DataFrame:
    """Bias statistic, QLIKE and volatilities of each column of ``ret`` (observations x portfolios), NaN where missing."""
    ok = np.isfinite(ret) & np.isfinite(var) & (var > 0.0)
    count = ok.sum(axis=0)
    use = count > 1
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)          # portfolios without an observation
        z = np.where(ok, ret / np.sqrt(np.where(ok, var, 1.0)), np.nan)
        out = pd.DataFrame(
            {
                "bias": np.where(use, np.nanstd(z, axis=0, ddof=1), np.nan),
                "qlike": [qlike(ret[ok[:, j], j], var[ok[:, j], j]) if use[j] else np.nan for j in range(ret.shape[1])],
                "predicted_vol": np.sqrt(np.nanmean(np.where(ok, var, np.nan), axis=0) * ann),
                "realized_vol": np.sqrt(np.nanmean(np.where(ok, ret ** 2, np.nan), axis=0) * ann),
                "n_obs": count.astype(float),
            }
        )
        if width is not None:
            roll = _rolling_bias(z, width)
            if roll.shape[0]:
                out["mrad"] = np.nanmean(np.abs(roll - 1.0), axis=0)
                out["rolling_bias_min"], out["rolling_bias_max"] = np.nanmin(roll, axis=0), np.nanmax(roll, axis=0)
            else:
                out["mrad"] = out["rolling_bias_min"] = out["rolling_bias_max"] = np.nan
    return out


def evaluate_factor_forecasts(
    model: Any,
    returns: pd.DataFrame,
    start: Any = None,
    end: Any = None,
    step: int = 1,
    horizon: int = 1,
    rolling: Optional[int] = None,
    pairs: bool = True,
    max_pairs: int = 500,
    random_state: int = 0,
    ann_factor: Optional[int] = None,
) -> pd.DataFrame:
    """
    Score the risk forecast of every factor of a factor model, one at a time and in pairs.

    The test portfolio of a factor is its pure factor portfolio
    (``model.pure_factor_portfolios``), built from the exposures known on the
    forecast date and held over the next ``horizon`` bars. Its return is the
    regression's estimate of the factor return. Its predicted variance is that
    of the whole portfolio, factor and specific risk together: an estimated
    factor return carries the specific returns of the stocks behind it, most of
    all for an industry with few stocks, so its variance is not the factor
    variance alone (column ``specific_share`` says how much of it is specific).

    A model can forecast the usual test portfolios well and one factor badly:
    a bias statistic far from 1 on a single row names the factor whose
    volatility forecast is off. The pairs test the correlations: the portfolio
    long one industry (or country) factor and short another has most of its
    risk in the correlation between the two (USE4 Methodology Notes, section 3.1).

    Parameters
    ----------
    model : FactorRiskModel
        A fitted factor model (it needs ``pure_factor_portfolios``,
        ``factor_structure`` and ``factor_groups_``).
    returns : pd.DataFrame
        Wide realised returns (dates x assets).
    start, end, step, horizon
        As in :func:`evaluate_risk_model`.
    rolling : int, optional
        Window, in observations, of the rolling bias statistics (see
        :func:`rolling_bias_statistics`).
    pairs : bool
        Score the long-short pairs of industry factors and of country factors.
    max_pairs : int
        At most this many pairs per group, drawn at random when there are more.
    ann_factor : int, optional
        Bars per year. Default: the model's.

    Returns
    -------
    pd.DataFrame
        One row per factor: ``group`` (market, industry, country, style),
        ``bias``, ``qlike``, ``predicted_vol`` and ``realized_vol``
        (annualized, of the pure factor portfolio), ``specific_share`` (mean
        share of specific risk in its predicted variance), ``n_obs`` and, with
        ``rolling``, ``mrad``, ``rolling_bias_min`` and ``rolling_bias_max``.
        A factor is not scored on a date on which it has no pure portfolio or
        on which more than 5% of its portfolio has no return.

        ``.attrs["groups"]`` summarizes each group, all factors together and
        the pairs: number of portfolios, mean bias statistic, mean distance
        from 1, pooled QLIKE and, with ``rolling``, the mean rolling absolute
        deviation. ``.attrs["rolling"]`` then holds the mean, 5th and 95th
        percentile of the rolling bias statistics of each group by date, and
        ``.attrs["rolling_calibrated"]`` what a perfect forecast would give.
    """
    for attr in ("pure_factor_portfolios", "factor_structure", "factor_groups_", "factors_"):
        if not hasattr(model, attr):
            raise TypeError("evaluate_factor_forecasts needs a fitted factor model (FactorRiskModel).")
    if not isinstance(returns, pd.DataFrame) or isinstance(returns.index, pd.MultiIndex):
        raise TypeError("returns must be a wide DataFrame (dates x assets).")
    if int(step) < 1 or int(horizon) < 1:
        raise ValueError("step and horizon must be >= 1.")
    if rolling is not None and int(rolling) < 2:
        raise ValueError("rolling must be >= 2 observations.")
    width = None if rolling is None else int(rolling)
    returns = returns.sort_index()
    dates, assets = returns.index, returns.columns
    R = returns.to_numpy(dtype=float)
    lo, hi = _span(dates, start, end, horizon)
    names = list(model.factors_)
    group_of = {name: kind for kind, members in model.factor_groups_.items() for name in members}
    place = {name: k for k, name in enumerate(names)}

    # the pairs of each group of 0/1 factors
    rng = np.random.default_rng(random_state)
    pair_index: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if pairs:
        for kind in ("industry", "country"):
            members = np.asarray([place[name] for name in model.factor_groups_.get(kind, [])], dtype=int)
            if len(members) < 2:
                continue
            i, j = np.triu_indices(len(members), k=1)
            if len(i) > int(max_pairs):
                keep = np.sort(rng.choice(len(i), size=int(max_pairs), replace=False))
                i, j = i[keep], j[keep]
            pair_index[kind] = (members, i, j)

    when: List[int] = []
    rets, vars_, specs = [], [], []
    pair_r: Dict[str, list] = {kind: [] for kind in pair_index}
    pair_v: Dict[str, list] = {kind: [] for kind in pair_index}
    for t in range(lo, hi + 1, int(step)):
        try:
            pure = model.pure_factor_portfolios(dates[t])
            B, F, dvar = model.factor_structure(dates[t], list(pure.columns), on_missing="drop")
        except (ValueError, KeyError):
            continue
        fwd = R[t + 1: t + 1 + int(horizon)]
        pos = assets.get_indexer(B.index)
        ok = pos >= 0
        ok[ok] = np.isfinite(fwd[:, pos[ok]]).all(axis=0)
        if not ok.any():
            continue
        total = np.abs(pure.to_numpy(dtype=float)).sum(axis=1)
        W = pure.reindex(index=names, columns=B.index[ok]).to_numpy(dtype=float)
        valid = (total > 0.0) & (np.abs(W).sum(axis=1) >= 0.95 * total)
        if not valid.any():
            continue
        r = fwd[:, pos[ok]].sum(axis=0)
        xb = W @ B.to_numpy(dtype=float)[ok]
        f = F.to_numpy(dtype=float) * float(horizon)
        dv = dvar.to_numpy(dtype=float)[ok] * float(horizon)
        common = xb @ f @ xb.T                                   # factor part of the covariance between pure portfolios
        spec = (W ** 2) @ dv
        var = np.diag(common) + spec
        pret = W @ r
        good = valid & np.isfinite(var) & (var > 0.0)
        when.append(t)
        rets.append(np.where(good, pret, np.nan))
        vars_.append(np.where(good, var, np.nan))
        specs.append(np.where(good, spec, np.nan))
        for kind, (members, i, j) in pair_index.items():
            Wg = W[members]
            cg = common[np.ix_(members, members)] + (Wg * dv) @ Wg.T
            pv = cg[i, i] + cg[j, j] - 2.0 * cg[i, j]
            both = good[members][i] & good[members][j] & (pv > 0.0)
            pair_r[kind].append(np.where(both, pret[members][i] - pret[members][j], np.nan))
            pair_v[kind].append(np.where(both, pv, np.nan))
    if len(when) < 2:
        raise ValueError("Fewer than two forecast dates could be scored: check the dates and the returns.")

    ann = float(ann_factor if ann_factor is not None else getattr(model, "ann_factor", 252)) / float(horizon)
    RET, VAR, SPEC = np.vstack(rets), np.vstack(vars_), np.vstack(specs)
    out = _family_statistics(RET, VAR, ann, width)
    out.index = pd.Index(names, name="factor")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out.insert(4, "specific_share", np.nanmean(SPEC / VAR, axis=0))
    out.insert(0, "group", [group_of.get(name, "") for name in names])

    # summaries by group, with the pairs as families of their own
    families: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for kind in model.factor_groups_:
        cols = [place[name] for name in model.factor_groups_[kind]]
        if cols:
            families[kind] = (RET[:, cols], VAR[:, cols])
    families["all factors"] = (RET, VAR)
    for kind in pair_index:
        families[f"{kind} pairs"] = (np.vstack(pair_r[kind]), np.vstack(pair_v[kind]))
    rows: Dict[str, Dict[str, float]] = {}
    history: Dict[str, pd.DataFrame] = {}
    stamp = dates[np.asarray(when, dtype=int)]
    for name, (ret, var) in families.items():
        tab = _family_statistics(ret, var, ann, width)
        scored = tab["n_obs"] > 1
        if not scored.any():
            continue
        ok = np.isfinite(ret) & np.isfinite(var) & (var > 0.0)
        rows[name] = {
            "n_portfolios": float(scored.sum()),
            "bias": float(tab.loc[scored, "bias"].mean()),
            "bias_abs_dev": float((tab.loc[scored, "bias"] - 1.0).abs().mean()),
            "qlike": qlike(ret[ok], var[ok]),
        }
        if width is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                roll = _rolling_bias(np.where(ok, ret / np.sqrt(np.where(ok, var, 1.0)), np.nan), width)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rows[name]["mrad"] = float(np.nanmean(np.abs(roll - 1.0))) if np.isfinite(roll).any() else float("nan")
            ends = stamp[width - 1:] if len(stamp) >= width else stamp[:0]
            history[name] = _rolling_table(roll, ends)[["mean", "p05", "p95"]]
    groups = pd.DataFrame(rows).T
    groups.index.name = "group"
    out.attrs["groups"] = groups
    out.attrs["n_dates"] = len(when)
    if width is not None:
        hist = pd.concat(history, axis=1)
        hist.columns.names = ["group", "statistic"]
        out.attrs["rolling"] = hist
        out.attrs["rolling_calibrated"] = calibrated_bias(width)
    return out


def evaluate_specific_risk(
    model: Any,
    start: Any = None,
    end: Any = None,
    groups: int = 10,
    by: Optional[pd.DataFrame] = None,
    bins: Optional[Sequence[float]] = None,
    caps: Optional[pd.DataFrame] = None,
    universe: Optional[pd.DataFrame] = None,
    rolling: Optional[int] = None,
    ann_factor: Optional[int] = None,
) -> pd.DataFrame:
    """
    Score the specific risk forecasts of a factor model by group of stocks (USE4 Methodology Notes, section 5).

    Each specific return is divided by the specific volatility predicted the
    bar before (``model.standardized_specific_returns``). On every date the
    stocks are sorted into groups, by default deciles of predicted specific
    volatility, and the bias statistic of a group is the root of the mean
    squared standardized return of its stocks over the sample. The notes use
    this test to show that plain time-series forecasts are too low for the
    calmest stocks and too high for the most volatile ones, which is what the
    shrinkage of specific volatilities corrects. A bias statistic that falls
    from the first decile to the last says the shrinkage is too weak; one
    that rises says it is too strong.

    Parameters
    ----------
    model : FactorRiskModel
        A fitted factor model (it needs ``standardized_specific_returns`` and
        ``specific_variances``).
    start, end : date-like, optional
        First and last bar scored.
    groups : int
        Number of groups of equal size on each date.
    by : pd.DataFrame, optional
        Wide values (dates x assets) to sort the stocks on, as known at the
        close of each date; the stocks of a bar are grouped on the row before
        it. Default: the predicted specific volatility. Pass the
        capitalizations to test by size, or the number of returns a stock has
        had (``model.specific_returns_.notna().cumsum()``) to test young stocks.
    bins : sequence of float, optional
        Edges of the groups in the units of ``by``, instead of ``groups``
        equal ones: ``[0, 60, 250, inf]`` gives ``[0, 60)``, ``[60, 250)`` and
        ``[250, inf)``.
    caps : pd.DataFrame, optional
        Wide capitalizations. With them a group's statistic is weighted by
        capitalization within each date (the cross-sectional bias statistic of
        the notes); without, every stock counts the same.
    universe : pd.DataFrame, optional
        Wide boolean mask of the stocks to test on.
    rolling : int, optional
        Window, in bars, of rolling bias statistics of each group.
    ann_factor : int, optional
        Bars per year. Default: the model's.

    Returns
    -------
    pd.DataFrame
        Row ``"all"`` and one row per group (1 is the lowest), with ``bias``,
        ``bias_robust`` (the same from the median absolute standardized
        return, which a few extreme returns do not move: far below ``bias``
        when the tails are fat), ``kurtosis`` of the standardized returns,
        ``predicted_vol`` and ``realized_vol`` (annualized), ``names`` (mean
        number of stocks per date) and ``n_obs`` (stock-bars); with
        ``rolling`` also ``mrad``, ``rolling_bias_min`` and
        ``rolling_bias_max``, and ``.attrs["rolling"]``, the rolling bias
        statistic of every group by date.
    """
    for attr in ("standardized_specific_returns", "specific_variances"):
        if not hasattr(model, attr):
            raise TypeError("evaluate_specific_risk needs a fitted factor model (FactorRiskModel).")
    if bins is None and int(groups) < 1:
        raise ValueError("groups must be >= 1.")
    if rolling is not None and int(rolling) < 2:
        raise ValueError("rolling must be >= 2 bars.")
    z_df = model.standardized_specific_returns()
    dates, assets = z_df.index, z_df.columns
    Z = z_df.to_numpy(dtype=float)
    spec = model.specific_variances().to_numpy(dtype=float)
    pred = np.full(Z.shape, np.nan)
    pred[1:] = spec[:-1]                                         # the forecast in hand before the bar

    def lagged(frame: pd.DataFrame, fill: Any = np.nan, dtype: Any = float) -> np.ndarray:
        wide = frame.reindex(index=dates, columns=assets)
        if dtype is bool:
            wide = wide.fillna(False)
        arr = wide.to_numpy(dtype=dtype)
        out = np.full(arr.shape, fill, dtype=dtype)
        out[1:] = arr[:-1]
        return out

    key = np.sqrt(pred) if by is None else lagged(by)
    weight = None if caps is None else lagged(caps)
    ok = np.isfinite(Z) & np.isfinite(pred) & (pred > 0.0) & np.isfinite(key)
    if universe is not None:
        ok &= lagged(universe, fill=False, dtype=bool)
    if weight is not None:
        ok &= np.isfinite(weight) & (weight > 0.0)
    lo = 0 if start is None else int(dates.searchsorted(pd.Timestamp(start), side="left"))
    hi = len(dates) if end is None else int(dates.searchsorted(pd.Timestamp(end), side="right"))
    ok[:lo] = False
    ok[hi:] = False
    if not ok.any():
        raise ValueError("No specific return could be scored: check the dates and the universe.")

    # group number of every stock on every date (-1: not scored)
    T, N = Z.shape
    label = np.full((T, N), -1, dtype=int)
    if bins is not None:
        edges = np.asarray(list(bins), dtype=float)
        if len(edges) < 2 or np.any(np.diff(edges) <= 0.0):
            raise ValueError("bins must be at least two increasing edges.")
        G = len(edges) - 1
        g = np.searchsorted(edges, key, side="right") - 1
        g = np.where((key >= edges[0]) & (key < edges[-1]), g, -1)
        label = np.where(ok, g, -1)
        tags = [f"[{edges[k]:g}, {edges[k + 1]:g})" for k in range(G)]
    else:
        G = int(groups)
        for t in np.flatnonzero(ok.any(axis=1)):
            idx = np.flatnonzero(ok[t])
            if len(idx) < G:
                continue
            rank = np.argsort(np.argsort(key[t, idx], kind="mergesort"), kind="mergesort")
            label[t, idx] = np.minimum((G * rank) // len(idx), G - 1)
        tags = [str(k + 1) for k in range(G)]
    scored = label >= 0

    ann = float(ann_factor if ann_factor is not None else getattr(model, "ann_factor", 252))
    width = None if rolling is None else int(rolling)
    w = np.where(scored, weight if weight is not None else 1.0, 0.0)
    z2 = np.where(scored, Z ** 2, 0.0)
    v = np.where(scored, pred, 0.0)

    def summarize(mask: np.ndarray) -> Tuple[Dict[str, float], Optional[np.ndarray]]:
        wm = np.where(mask, w, 0.0)
        tot = wm.sum(axis=1)
        live = tot > 0.0
        if live.sum() < 2:
            return {}, None
        # squared cross-sectional bias statistic of each date
        day = np.where(live, (wm * z2).sum(axis=1) / np.where(live, tot, 1.0), np.nan)
        pv = (wm * v).sum(axis=1)[live] / tot[live]
        rv = (wm * z2 * v).sum(axis=1)[live] / tot[live]
        zz = Z[mask]
        centred = zz - zz.mean()
        m2 = float(np.mean(centred ** 2))
        row = {
            "bias": float(np.sqrt(np.nanmean(day))),
            "bias_robust": float(np.median(np.abs(zz)) / 0.6744897501960817),
            "kurtosis": float(np.mean(centred ** 4) / m2 ** 2) if m2 > 0.0 else float("nan"),
            "predicted_vol": float(np.sqrt(pv.mean() * ann)),
            "realized_vol": float(np.sqrt(rv.mean() * ann)),
            "names": float(mask.sum() / live.sum()),
            "n_obs": float(mask.sum()),
        }
        roll = None
        if width is not None:
            series = day[live]
            if len(series) >= width:
                c = np.concatenate([[0.0], np.cumsum(series)])
                rolled = np.sqrt((c[width:] - c[:-width]) / width)
                roll = np.full(T, np.nan)
                roll[np.flatnonzero(live)[width - 1:]] = rolled
                row.update({"mrad": float(np.mean(np.abs(rolled - 1.0))), "rolling_bias_min": float(rolled.min()),
                            "rolling_bias_max": float(rolled.max())})
            else:
                row.update({"mrad": float("nan"), "rolling_bias_min": float("nan"), "rolling_bias_max": float("nan")})
        return row, roll

    rows: Dict[str, Dict[str, float]] = {}
    history: Dict[str, np.ndarray] = {}
    for name, mask in [("all", scored)] + [(tags[k], label == k) for k in range(G)]:
        row, roll = summarize(mask)
        if row:
            rows[name] = row
            if roll is not None:
                history[name] = roll
    out = pd.DataFrame(rows).T
    out.index.name = "group"
    out.attrs["n_dates"] = int(scored.any(axis=1).sum())
    out.attrs["weights"] = "capitalization" if weight is not None else "equal"
    if width is not None:
        hist = pd.DataFrame(history, index=dates).dropna(how="all")
        hist.index.name = "window_end"
        out.attrs["rolling"] = hist
    return out


def evaluate_predicted_beta(
    models: Any,
    returns: pd.DataFrame,
    benchmark: Optional[Union[pd.Series, pd.DataFrame]] = None,
    caps: Optional[pd.DataFrame] = None,
    universe: Optional[pd.DataFrame] = None,
    start: Any = None,
    end: Any = None,
    horizon: int = 63,
    step: Optional[int] = None,
    min_assets: int = 10,
    ann_factor: Optional[int] = None,
) -> pd.DataFrame:
    """
    Compare the betas a risk model predicts with the betas realised afterwards.

    The oldest test of a fundamental risk model (Rosenberg and Guy 1976;
    Sheikh 1996): on each test date the beta of every stock to a benchmark is
    computed from the model's covariance, ``S w / (w' S w)``, and compared
    with the beta measured on the daily returns of the next ``horizon`` bars.
    A hedge, a beta-neutral portfolio and the market part of a risk
    decomposition are only as good as these betas.

    Parameters
    ----------
    models : object or mapping
        A risk model (anything :func:`evaluate_risk_model` accepts) or
        ``{name: model}`` to compare several on the same stocks and dates.
        ``RollingCovariance(returns, "covariance", window)`` gives the
        historical beta of that window as the baseline.
    returns : pd.DataFrame
        Wide realised returns (dates x assets).
    benchmark : pd.Series or pd.DataFrame, optional
        Benchmark weights by asset, fixed or by date (the row at or before the
        test date is used). Default: capitalization weights when ``caps`` is
        given, else equal weights. The benchmark is rebuilt on the tested
        stocks of each date and held with fixed weights over the window.
    caps, universe : pd.DataFrame, optional
        Wide capitalizations, and a wide boolean mask of the stocks to test on.
    start, end : date-like, optional
        First and last test date.
    horizon : int
        Bars over which the realised beta is measured.
    step : int, optional
        Spacing of the test dates. Default: ``horizon``, so that the windows
        do not overlap.
    min_assets : int
        Dates with fewer stocks covered by every model are skipped.
    ann_factor : int, optional
        Bars per year, for ``benchmark_vol``. Default: the first model's, else 252.

    Returns
    -------
    pd.DataFrame
        One row per model with the means over the test dates of: ``slope`` and
        ``intercept`` of the cross-sectional regression of realised on
        predicted betas (1 and 0 for a perfect forecast; a slope below 1 means
        the predicted betas are too spread out, the mark of betas fitted to
        noise, and a slope above 1 that they are too close together),
        ``correlation`` and ``rank_correlation`` between the two, ``rmse``
        (root mean squared difference), ``rmse_floor`` (the part of it that is
        the sampling error of a beta measured on ``horizon`` returns, which no
        forecast can remove), ``error`` (what is left of ``rmse`` beyond that
        floor: the error of the predicted betas themselves),
        ``predicted_spread`` and ``realised_spread`` (standard deviation of
        the betas across stocks); then ``mean_assets`` and ``n_dates``.

        ``slope_weighted`` and ``error_weighted`` are ``slope`` and ``error``
        with every test date weighted by the variance of the benchmark over
        its window. The two readings differ when betas change with the size
        of the market's moves. A covariance is a sum of products of returns,
        so the betas it implies are fitted to the days on which the market
        moves most; if the betas of stocks lie closer together on those days,
        a forecast that is right where the variance is (``slope_weighted``
        near 1) shows a ``slope`` above 1, because most windows hold no such
        day. The weighted columns measure what a hedge loses, since the cost
        of a wrong beta grows with the variance of the benchmark; the
        unweighted ones describe the typical window.

        ``.attrs["by_date"]`` holds the unweighted figures for every test
        date, with ``benchmark_vol``, the annualized volatility of the
        benchmark over the window.
    """
    if not isinstance(returns, pd.DataFrame) or isinstance(returns.index, pd.MultiIndex):
        raise TypeError("returns must be a wide DataFrame (dates x assets).")
    horizon = int(horizon)
    if horizon < 3:
        raise ValueError("horizon must be >= 3 bars: a beta cannot be measured on fewer.")
    step = horizon if step is None else int(step)
    if step < 1:
        raise ValueError("step must be >= 1.")
    named = dict(models) if isinstance(models, Mapping) else {"model": models}
    if not named:
        raise ValueError("models is empty.")
    returns = returns.sort_index()
    dates, assets = returns.index, returns.columns
    R = returns.to_numpy(dtype=float)
    lo, hi = _span(dates, start, end, horizon)
    if ann_factor is None:
        ann_factor = next((getattr(m, "ann_factor") for m in named.values() if getattr(m, "ann_factor", None)), 252)
    ann = float(ann_factor)
    uni = None if universe is None else universe.reindex(index=dates, columns=assets).fillna(False).to_numpy(dtype=bool)
    cap = None if caps is None else caps.reindex(index=dates, columns=assets).to_numpy(dtype=float)
    if isinstance(benchmark, pd.DataFrame):
        benchmark = benchmark.reindex(columns=assets).sort_index()
    elif benchmark is not None:
        benchmark = pd.Series(benchmark).reindex(assets)

    records: Dict[Tuple[str, pd.Timestamp], Dict[str, float]] = {}
    for t in range(lo, hi + 1, step):
        fwd = R[t + 1: t + 1 + horizon]
        ok = np.isfinite(fwd).all(axis=0)
        if uni is not None:
            ok &= uni[t]
        if ok.sum() < min_assets:
            continue
        covs = {name: _covariance_of(model, dates[t], list(assets[ok])) for name, model in named.items()}
        if any(c is None for c in covs.values()):
            continue
        common = None
        for c in covs.values():
            good = c.index[np.isfinite(c.to_numpy(dtype=float)).all(axis=1)]
            common = good if common is None else common.intersection(good)
        if common is None or len(common) < min_assets:
            continue
        pos = assets.get_indexer(common)
        if isinstance(benchmark, pd.DataFrame):
            k = int(benchmark.index.searchsorted(dates[t], side="right")) - 1
            w = benchmark.iloc[k].to_numpy(dtype=float)[pos] if k >= 0 else np.full(len(pos), np.nan)
        elif benchmark is not None:
            w = benchmark.to_numpy(dtype=float)[pos]
        elif cap is not None:
            w = cap[t, pos]
        else:
            w = np.ones(len(pos))
        w = np.where(np.isfinite(w), w, 0.0)
        if not w.sum() > 0.0:
            continue
        w = w / w.sum()
        x = fwd[:, pos]
        rb = x @ w
        rb_c = rb - rb.mean()
        var_b = float(rb_c @ rb_c) / (horizon - 1)
        if not var_b > 0.0:
            continue
        xc = x - x.mean(axis=0)
        realised = (xc.T @ rb_c) / (horizon - 1) / var_b
        resid = xc - np.outer(rb_c, realised)
        floor = float(np.sqrt(np.mean((resid ** 2).sum(axis=0) / (horizon - 2) / (var_b * (horizon - 1)))))
        for name, c in covs.items():
            s = c.loc[common, common].to_numpy(dtype=float)
            sw = s @ w
            denom = float(w @ sw)
            if not denom > 0.0:
                continue
            predicted = sw / denom
            pc, rc = predicted - predicted.mean(), realised - realised.mean()
            spread = float(pc @ pc)
            slope = float(pc @ rc) / spread if spread > 0.0 else float("nan")
            rmse = float(np.sqrt(np.mean((realised - predicted) ** 2)))
            records[(name, dates[t])] = {
                "slope": slope,
                "intercept": float(realised.mean() - slope * predicted.mean()) if np.isfinite(slope) else float("nan"),
                "correlation": float(np.corrcoef(predicted, realised)[0, 1]) if spread > 0.0 else float("nan"),
                "rank_correlation": float(stats.spearmanr(predicted, realised)[0]) if spread > 0.0 else float("nan"),
                "rmse": rmse,
                "rmse_floor": floor,
                "error": float(np.sqrt(max(rmse ** 2 - floor ** 2, 0.0))),
                "predicted_spread": float(predicted.std(ddof=1)),
                "realised_spread": float(realised.std(ddof=1)),
                "n_assets": float(len(common)),
                "benchmark_vol": float(np.sqrt(var_b * ann)),
            }
    if not records:
        raise ValueError("No test date could be scored: check the dates, the universe, min_assets and horizon.")
    by_date = pd.DataFrame(records).T
    by_date.index.names = ["model", "date"]

    def per_model(values: pd.Series) -> Any:
        return values.groupby(level="model", sort=False)

    out = by_date.drop(columns="benchmark_vol").groupby(level="model", sort=False).mean()
    # the error beyond the floor is taken on the pooled squares, not as a mean of square roots
    excess = by_date["rmse"] ** 2 - by_date["rmse_floor"] ** 2
    out["rmse"] = np.sqrt(per_model(by_date["rmse"] ** 2).mean())
    out["rmse_floor"] = np.sqrt(per_model(by_date["rmse_floor"] ** 2).mean())
    out["error"] = np.sqrt(per_model(excess).mean().clip(lower=0.0))
    # the same with each window weighted by the variance of the benchmark over it
    weight = by_date["benchmark_vol"] ** 2
    sloped = weight.where(by_date["slope"].notna())
    out["slope_weighted"] = per_model(by_date["slope"] * sloped).sum(min_count=1) / per_model(sloped).sum(min_count=1)
    out["error_weighted"] = np.sqrt((per_model(excess * weight).sum() / per_model(weight).sum()).clip(lower=0.0))
    out["n_dates"] = per_model(by_date["slope"]).size().astype(float)
    out = out.rename(columns={"n_assets": "mean_assets"}).reindex(list(named))
    out = out[["slope", "slope_weighted", "intercept", "correlation", "rank_correlation", "rmse", "rmse_floor", "error",
               "error_weighted", "predicted_spread", "realised_spread", "mean_assets", "n_dates"]]
    out.attrs["by_date"] = by_date
    out.attrs["horizon"] = horizon
    return out


# ---------------------------------------------------------------------------
# Tail-risk (VaR, ES) & distributional forecast evaluation
# ---------------------------------------------------------------------------


def _validate_tail_alpha(alpha: float) -> float:
    a = float(alpha)
    if not 0.0 < a < 0.5:
        raise ValueError(f"alpha must lie strictly in (0, 0.5), got {alpha}.")
    return a


def _validate_convention(convention: str) -> str:
    c = str(convention).strip().lower()
    if c not in {"loss", "return"}:
        raise ValueError(f"convention must be 'loss' or 'return', got {convention!r}.")
    return c


def _align_1d_inputs(*items: Any) -> Tuple[Optional[pd.Index], Tuple[np.ndarray, ...]]:
    idx: Optional[pd.Index] = None
    for item in items:
        if isinstance(item, pd.Series):
            idx = item.index if idx is None else idx.intersection(item.index, sort=False)
    arrays: List[np.ndarray] = []
    if idx is not None and all(isinstance(it, pd.Series) or np.ndim(it) == 0 for it in items):
        for it in items:
            if isinstance(it, pd.Series):
                arrays.append(it.reindex(idx).to_numpy(dtype=float).ravel())
            else:
                arrays.append(np.full(len(idx), float(it), dtype=float))
        return idx, tuple(arrays)

    idx_first = next((it.index for it in items if isinstance(it, pd.Series)), None)
    bcast = np.broadcast_arrays(*[np.asarray(it, dtype=float) for it in items])
    flat = tuple(arr.ravel() for arr in bcast)
    if idx_first is not None and len(idx_first) == len(flat[0]):
        return idx_first, flat
    return None, flat


def _stationary_bootstrap_indices(n: int, n_boot: int, block_len: float, rng: np.random.Generator) -> np.ndarray:
    """Politis & Romano (1994) stationary circular block-bootstrap index matrix (n_boot x n)."""
    p = min(max(1.0 / max(float(block_len), 1.0), 1e-6), 1.0)
    starts = rng.integers(0, n, size=(n_boot, n))
    jumps = rng.random((n_boot, n)) < p
    jumps[:, 0] = True
    idx = np.empty((n_boot, n), dtype=int)
    idx[:, 0] = starts[:, 0]
    for t in range(1, n):
        idx[:, t] = np.where(jumps[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def parametric_var_es(
    forecast_vol: Any,
    alpha: float = 0.05,
    *,
    mean: Any = 0.0,
    dist: str = "normal",
    df: float = 5.0,
    convention: str = "loss",
) -> Tuple[Any, Any]:
    """
    Parametric Value-at-Risk and Expected Shortfall from volatility (and optional mean) forecasts.

    Under ``dist="student_t"`` (``df > 2``), innovations are standardized to unit variance so
    ``forecast_vol`` remains the forecast standard deviation. Under ``convention="loss"``
    (default), VaR and ES are positive loss thresholds (``ES >= VaR``); under ``convention="return"``,
    they are negative left-tail return thresholds.
    """
    a = _validate_tail_alpha(alpha)
    conv = _validate_convention(convention)
    d = str(dist).strip().lower()
    if d == "normal":
        q_loss = float(-stats.norm.ppf(a))
        es_mult = float(stats.norm.pdf(q_loss) / a)
    elif d in {"student_t", "t"}:
        nu = float(df)
        if not nu > 2.0:
            raise ValueError("df must be > 2.0 for finite-variance standardized Student-t forecasts.")
        scale = float(np.sqrt((nu - 2.0) / nu))
        q_t = float(-stats.t.ppf(a, df=nu))
        q_loss = scale * q_t
        es_mult = scale * float(stats.t.pdf(q_t, df=nu) / a * ((nu + q_t ** 2) / (nu - 1.0)))
    else:
        raise ValueError(f"dist must be 'normal' or 'student_t', got {dist!r}.")

    def _compute(sig: np.ndarray, mu: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        bad = np.isfinite(sig) & (sig < 0.0)
        if np.any(bad):
            raise ValueError("forecast_vol must be non-negative on finite entries.")
        var_loss = -mu + sig * q_loss
        es_loss = -mu + sig * es_mult
        if conv == "loss":
            return var_loss, es_loss
        return -var_loss, -es_loss

    if isinstance(forecast_vol, pd.DataFrame):
        sig_np = forecast_vol.to_numpy(dtype=float)
        if isinstance(mean, pd.DataFrame):
            mu_np = mean.reindex(index=forecast_vol.index, columns=forecast_vol.columns).to_numpy(dtype=float)
        elif isinstance(mean, pd.Series):
            mu_np = np.broadcast_to(mean.reindex(forecast_vol.columns).to_numpy(dtype=float), sig_np.shape)
        else:
            mu_np = np.broadcast_to(np.asarray(mean, dtype=float), sig_np.shape)
        v_np, e_np = _compute(sig_np, mu_np)
        return (
            pd.DataFrame(v_np, index=forecast_vol.index, columns=forecast_vol.columns),
            pd.DataFrame(e_np, index=forecast_vol.index, columns=forecast_vol.columns),
        )

    if isinstance(forecast_vol, pd.Series):
        sig_np = forecast_vol.to_numpy(dtype=float)
        mu_np = (
            mean.reindex(forecast_vol.index).to_numpy(dtype=float)
            if isinstance(mean, pd.Series)
            else np.broadcast_to(np.asarray(mean, dtype=float), sig_np.shape)
        )
        v_np, e_np = _compute(sig_np, mu_np)
        return (
            pd.Series(v_np, index=forecast_vol.index, name="var", dtype=float),
            pd.Series(e_np, index=forecast_vol.index, name="es", dtype=float),
        )

    if np.ndim(forecast_vol) == 0 and np.ndim(mean) == 0:
        v_np, e_np = _compute(np.array([float(forecast_vol)]), np.array([float(mean)]))
        return float(v_np[0]), float(e_np[0])

    sig_np, mu_np = np.broadcast_arrays(np.asarray(forecast_vol, dtype=float), np.asarray(mean, dtype=float))
    return _compute(sig_np, mu_np)


def christoffersen_var_backtest(
    returns: Any,
    var_forecast: Any,
    alpha: float = 0.05,
    *,
    convention: str = "loss",
) -> Dict[str, float]:
    """
    Kupiec (1995) unconditional coverage, Christoffersen (1998) Markov violation-clustering
    independence, and joint conditional coverage likelihood-ratio tests for VaR forecasts.
    """
    a = _validate_tail_alpha(alpha)
    conv = _validate_convention(convention)
    _, (r, v) = _align_1d_inputs(returns, var_forecast)

    loss = -r
    thresh = v if conv == "loss" else -v
    ok = np.isfinite(loss) & np.isfinite(thresh)
    n_obs = int(np.sum(ok))
    if n_obs < 2:
        raise ValueError("At least 2 finite (return, var_forecast) pairs are required.")

    hits_valid = loss[ok] > thresh[ok]
    n_ties = int(np.sum(np.isclose(loss[ok], thresh[ok], rtol=0.0, atol=1e-15)))
    n_viol = int(np.sum(hits_valid))
    n_non = n_obs - n_viol
    pi_hat = float(n_viol) / float(n_obs)

    ll_uc0 = float(special.xlogy(n_non, 1.0 - a) + special.xlogy(n_viol, a))
    ll_uc1 = float(special.xlogy(n_non, 1.0 - pi_hat) + special.xlogy(n_viol, pi_hat))
    lr_uc = float(max(0.0, -2.0 * (ll_uc0 - ll_uc1)))
    p_uc = float(stats.chi2.sf(lr_uc, df=1))

    # Count transitions strictly across chronologically adjacent valid bars
    hits_full = np.zeros(len(loss), dtype=int)
    hits_full[ok] = (loss[ok] > thresh[ok]).astype(int)
    adj = ok[:-1] & ok[1:]
    prev_h = hits_full[:-1][adj]
    curr_h = hits_full[1:][adj]

    n00 = int(np.sum((prev_h == 0) & (curr_h == 0)))
    n01 = int(np.sum((prev_h == 0) & (curr_h == 1)))
    n10 = int(np.sum((prev_h == 1) & (curr_h == 0)))
    n11 = int(np.sum((prev_h == 1) & (curr_h == 1)))

    n0_dot = n00 + n01
    n1_dot = n10 + n11
    n_tr = n0_dot + n1_dot

    if n0_dot == 0 or n1_dot == 0 or n_tr == 0:
        lr_ind = 0.0
        p_ind = 1.0
        pi_01 = float(n01 / n0_dot) if n0_dot > 0 else float("nan")
        pi_11 = float(n11 / n1_dot) if n1_dot > 0 else float("nan")
    else:
        pi_01 = float(n01) / float(n0_dot)
        pi_11 = float(n11) / float(n1_dot)
        pi_star = float(n01 + n11) / float(n_tr)
        ll_ind0 = float(
            special.xlogy(n00 + n10, 1.0 - pi_star) + special.xlogy(n01 + n11, pi_star)
        )
        ll_ind1 = float(
            special.xlogy(n00, 1.0 - pi_01)
            + special.xlogy(n01, pi_01)
            + special.xlogy(n10, 1.0 - pi_11)
            + special.xlogy(n11, pi_11)
        )
        lr_ind = float(max(0.0, -2.0 * (ll_ind0 - ll_ind1)))
        p_ind = float(stats.chi2.sf(lr_ind, df=1))

    lr_cc = lr_uc + lr_ind
    p_cc = float(stats.chi2.sf(lr_cc, df=2))

    return {
        "n_obs": float(n_obs),
        "n_violations": float(n_viol),
        "expected_violations": float(n_obs * a),
        "violation_rate": pi_hat,
        "violation_ratio": pi_hat / a,
        "n_ties": float(n_ties),
        "lr_uc": lr_uc,
        "p_uc": p_uc,
        "lr_ind": lr_ind,
        "p_ind": p_ind,
        "lr_cc": lr_cc,
        "p_cc": p_cc,
        "pi_01": pi_01,
        "pi_11": pi_11,
    }


def fissler_ziegel_var_es_loss(
    returns: Any,
    var_forecast: Any,
    es_forecast: Any,
    alpha: float = 0.05,
    *,
    convention: str = "loss",
    family: str = "fz0",
    return_series: bool = False,
) -> Union[float, pd.Series, np.ndarray]:
    """
    Strictly consistent joint scoring rule for ``(VaR_alpha, ES_alpha)`` forecasts
    (Fissler & Ziegel 2016; Nolde & Ziegel 2017; Patton, Ziegel & Chen 2019).

    Lower values indicate better joint tail-quantile and expected-shortfall accuracy.
    ``family="fz0"`` implements the 0-homogeneous scale-invariant Patton-Ziegel-Chen
    loss (requiring positive loss-ES ``e_t > 0``); ``family="exponential"`` is defined
    for arbitrary real ``(v_t, e_t)``.
    """
    a = _validate_tail_alpha(alpha)
    conv = _validate_convention(convention)
    fam = str(family).strip().lower()
    if fam not in {"fz0", "exponential"}:
        raise ValueError(f"family must be 'fz0' or 'exponential', got {family!r}.")

    idx, (r, v_raw, e_raw) = _align_1d_inputs(returns, var_forecast, es_forecast)
    loss = -r
    v = v_raw if conv == "loss" else -v_raw
    e = e_raw if conv == "loss" else -e_raw

    ok = np.isfinite(loss) & np.isfinite(v) & np.isfinite(e)
    if not np.any(ok):
        raise ValueError("No finite (returns, var_forecast, es_forecast) observations.")
    if np.any(e[ok] + 1e-10 < v[ok]):
        raise ValueError("Expected Shortfall (in loss units) must satisfy ES >= VaR on all finite bars.")

    scores = np.full(len(loss), np.nan, dtype=float)
    exceed = np.maximum(loss[ok] - v[ok], 0.0)
    if fam == "fz0":
        if np.any(e[ok] <= 0.0):
            raise ValueError("family='fz0' requires strictly positive loss ES forecasts (use family='exponential' otherwise).")
        scores[ok] = (exceed / (a * e[ok])) + (v[ok] / e[ok]) + np.log(e[ok]) - 1.0
    else:
        e_clip = np.clip(e[ok], -50.0, 50.0)
        scores[ok] = 1.0 + np.exp(-e_clip) * ((exceed / a) + v[ok] - e[ok] - 1.0)

    if return_series:
        return pd.Series(scores, index=idx, name="fz_loss", dtype=float) if idx is not None else scores
    return float(np.mean(scores[ok]))


def acerbi_szekely_es_test(
    returns: Any,
    var_forecast: Any,
    es_forecast: Any,
    alpha: float = 0.05,
    *,
    convention: str = "loss",
    n_boot: int = 2000,
    block_len: Optional[float] = None,
    random_state: int = 0,
) -> Dict[str, float]:
    """
    Acerbi & Szekely (2014) unconditional Expected Shortfall calibration test (``Z_2``)
    with Politis-Romano stationary block-bootstrap inference.

    Under exact joint ``(VaR_alpha, ES_alpha)`` calibration, ``E[Z_2] = 0``. Negative
    values (``Z_2 < 0``) indicate tail risk under-prediction (realized tail losses
    exceed predicted ES or occur more frequently than ``alpha``).
    """
    a = _validate_tail_alpha(alpha)
    conv = _validate_convention(convention)
    if int(n_boot) < 100:
        raise ValueError("n_boot must be >= 100.")

    _, (r, v_raw, e_raw) = _align_1d_inputs(returns, var_forecast, es_forecast)
    loss = -r
    v = v_raw if conv == "loss" else -v_raw
    e = e_raw if conv == "loss" else -e_raw

    ok = np.isfinite(loss) & np.isfinite(v) & np.isfinite(e)
    n_obs = int(np.sum(ok))
    if n_obs < 10:
        raise ValueError("At least 10 finite observations are required for Acerbi-Szekely ES backtesting.")
    if np.any(e[ok] <= 0.0):
        raise ValueError("Loss Expected Shortfall forecasts must be strictly positive on finite bars.")

    l_ok, v_ok, e_ok = loss[ok], v[ok], e[ok]
    hits = (l_ok > v_ok).astype(float)
    u = 1.0 - (l_ok * hits) / (a * e_ok)
    z2 = float(np.mean(u))

    b_len = float(max(1.0, np.floor(n_obs ** (1.0 / 3.0)))) if block_len is None else float(block_len)
    rng = np.random.default_rng(int(random_state))
    b_idx = _stationary_bootstrap_indices(n_obs, int(n_boot), b_len, rng)
    u_centered = u - z2
    boot_means = u_centered[b_idx].mean(axis=1)
    se = float(np.std(boot_means, ddof=1))

    # Left-tail p-value for risk under-prediction (H1: Z_2 < 0) and two-sided calibration p-value
    p_under = float((np.sum(boot_means <= z2) + 1.0) / (int(n_boot) + 1.0))
    p_two = float((np.sum(np.abs(boot_means) >= abs(z2)) + 1.0) / (int(n_boot) + 1.0))

    return {
        "z2_stat": z2,
        "se": se,
        "p_value_under": p_under,
        "p_value": p_two,
        "n_obs": float(n_obs),
        "n_violations": float(np.sum(hits)),
        "mean_tail_ratio": float(1.0 - z2),
    }


def quantile_pinball_loss(
    y_true: Any,
    y_quantile: Any,
    quantile: float = 0.05,
    *,
    return_series: bool = False,
) -> Union[float, pd.Series, np.ndarray]:
    """
    Strictly proper Koenker-Bassett pinball (tick) loss for ``quantile in (0, 1)``:
    ``(quantile - 1[y < q]) * (y - q) >= 0``.
    """
    tau = float(quantile)
    if not 0.0 < tau < 1.0:
        raise ValueError(f"quantile must lie in (0, 1), got {quantile}.")
    idx, (y, q) = _align_1d_inputs(y_true, y_quantile)
    ok = np.isfinite(y) & np.isfinite(q)
    if not np.any(ok):
        raise ValueError("No finite (y_true, y_quantile) pairs.")
    out = np.full(len(y), np.nan, dtype=float)
    diff = y[ok] - q[ok]
    out[ok] = np.where(diff < 0.0, (tau - 1.0) * diff, tau * diff)
    if return_series:
        return pd.Series(out, index=idx, name="pinball_loss", dtype=float) if idx is not None else out
    return float(np.mean(out[ok]))


def winkler_interval_score(
    y_true: Any,
    lower: Any,
    upper: Any,
    alpha: float = 0.10,
    *,
    return_series: bool = False,
) -> Union[Dict[str, float], pd.Series, np.ndarray]:
    """
    Strictly proper central ``(1 - alpha)`` prediction-interval score (Gneiting & Raftery 2007),
    jointly rewarding sharpness (narrow width) and nominal coverage ``1 - alpha``.
    """
    a = float(alpha)
    if not 0.0 < a < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    idx, (y, lo, hi) = _align_1d_inputs(y_true, lower, upper)
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if not np.any(ok):
        raise ValueError("No finite (y_true, lower, upper) observations.")
    if np.any(hi[ok] + 1e-12 < lo[ok]):
        raise ValueError("upper must be >= lower on all finite observations.")

    scores = np.full(len(y), np.nan, dtype=float)
    width = np.maximum(hi[ok] - lo[ok], 0.0)
    below = np.maximum(lo[ok] - y[ok], 0.0)
    above = np.maximum(y[ok] - hi[ok], 0.0)
    scores[ok] = width + (2.0 / a) * (below + above)

    if return_series:
        return pd.Series(scores, index=idx, name="interval_score", dtype=float) if idx is not None else scores

    inside = (y[ok] >= lo[ok]) & (y[ok] <= hi[ok])
    return {
        "score": float(np.mean(scores[ok])),
        "coverage": float(np.mean(inside)),
        "nominal_coverage": 1.0 - a,
        "coverage_error": float(np.mean(inside) - (1.0 - a)),
        "mean_width": float(np.mean(width)),
        "n_obs": float(np.sum(ok)),
    }


def crps_score(
    y_true: Any,
    *,
    mean: Any = None,
    std: Any = None,
    samples: Optional[np.ndarray] = None,
    dist: str = "normal",
    df: float = 5.0,
    return_series: bool = False,
) -> Union[float, pd.Series, np.ndarray]:
    """
    Strictly proper Continuous Ranked Probability Score (Gneiting & Raftery 2007) for
    predictive distributions: exact closed-form Gaussian or standardized Student-t
    when ``(mean, std)`` are given, or exact ``O(M log M)`` empirical ensemble CRPS
    when ``samples`` (shape ``(T, M)`` or ``(M,)``) are provided.
    """
    if samples is not None:
        idx = y_true.index if isinstance(y_true, pd.Series) else None
        y = np.asarray(y_true, dtype=float).ravel()
        samp = np.asarray(samples, dtype=float)
        if samp.ndim == 1:
            samp = np.broadcast_to(samp[None, :], (len(y), len(samp)))
        if samp.ndim != 2 or samp.shape[0] != len(y) or samp.shape[1] < 2:
            raise ValueError("samples must have shape (len(y_true), M) or (M,) with M >= 2.")
        ok = np.isfinite(y) & np.isfinite(samp).all(axis=1)
        if not np.any(ok):
            raise ValueError("No finite observations in (y_true, samples).")
        scores = np.full(len(y), np.nan, dtype=float)
        s_sorted = np.sort(samp[ok], axis=1)
        m = s_sorted.shape[1]
        weights = (2.0 * np.arange(1, m + 1, dtype=float) - 1.0 - float(m)) / float(m * m)
        mae_term = np.mean(np.abs(s_sorted - y[ok, None]), axis=1)
        spread_term = s_sorted @ weights
        scores[ok] = np.maximum(mae_term - spread_term, 0.0)
        if return_series:
            return pd.Series(scores, index=idx, name="crps", dtype=float) if idx is not None else scores
        return float(np.mean(scores[ok]))

    if mean is None or std is None:
        raise ValueError("Provide either samples=... or both mean=... and std=....")

    idx, (y, mu, sig) = _align_1d_inputs(y_true, mean, std)
    ok = np.isfinite(y) & np.isfinite(mu) & np.isfinite(sig)
    if not np.any(ok):
        raise ValueError("No finite (y_true, mean, std) observations.")
    if np.any(sig[ok] <= 0.0):
        raise ValueError("std must be strictly positive on all finite observations.")

    d = str(dist).strip().lower()
    scores = np.full(len(y), np.nan, dtype=float)
    if d == "normal":
        z = (y[ok] - mu[ok]) / sig[ok]
        scores[ok] = sig[ok] * (
            z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - (1.0 / np.sqrt(np.pi))
        )
    elif d in {"student_t", "t"}:
        nu = float(df)
        if not nu > 2.0:
            raise ValueError("df must be > 2.0 for standardized unit-variance Student-t CRPS.")
        scale = sig[ok] * np.sqrt((nu - 2.0) / nu)
        z = (y[ok] - mu[ok]) / scale
        b_ratio = float(np.exp(special.betaln(0.5, nu - 0.5) - 2.0 * special.betaln(0.5, 0.5 * nu)))
        c_nu = (2.0 * np.sqrt(nu) / (nu - 1.0)) * b_ratio
        scores[ok] = scale * (
            z * (2.0 * stats.t.cdf(z, df=nu) - 1.0)
            + 2.0 * stats.t.pdf(z, df=nu) * ((nu + z ** 2) / (nu - 1.0))
            - c_nu
        )
    else:
        raise ValueError(f"dist must be 'normal' or 'student_t', got {dist!r}.")

    scores[ok] = np.maximum(scores[ok], 0.0)
    if return_series:
        return pd.Series(scores, index=idx, name="crps", dtype=float) if idx is not None else scores
    return float(np.mean(scores[ok]))

