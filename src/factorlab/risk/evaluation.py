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

R-squared of the cross-sectional regressions is deliberately absent: it rises
with every added factor, useful or not, and says nothing about the forecast.

Any object with a ``covariance(date, assets, on_missing="drop")`` method can be
evaluated: :class:`~factorlab.risk.factor_model.FactorRiskModel`, or
:class:`RollingCovariance`, which wraps the estimators of ``RiskMetrics`` so
that sample-based forecasts can be compared with a factor model.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from factorlab.risk.estimators.covariance import RiskMetrics

__all__ = ["RollingCovariance", "qlike", "bias_statistic", "evaluate_risk_model", "compare_risk_models"]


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
    eigenfactors: bool = True,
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
        observations do not overlap.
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
    eigenfactors : bool
        Score eigenfactor portfolios when ``model`` is a factor model, that is
        when it has ``pure_factor_portfolios(date)`` and
        ``factor_covariance(date)``. The rows ``eigenfactors_low`` and
        ``eigenfactors_high`` hold the third of the eigenfactors with the
        lowest and with the highest predicted factor risk. They are left out
        on dates where the tested assets miss more than 5% of the weight of
        the pure factor portfolios.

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
        ``mahalanobis_var_ideal`` (``2 / n``).
    """
    if not isinstance(returns, pd.DataFrame) or isinstance(returns.index, pd.MultiIndex):
        raise TypeError("returns must be a wide DataFrame (dates x assets).")
    if int(step) < 1 or int(horizon) < 1:
        raise ValueError("step and horizon must be >= 1.")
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
    eigen = bool(eigenfactors) and hasattr(model, "pure_factor_portfolios") and hasattr(model, "factor_covariance")
    if eigen:
        for name in ("eigenfactors_low", "eigenfactors_high"):
            fam_r[name], fam_v[name] = [], []
    maha, n_used = [], []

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

        wl = long_scores[:, pos]
        wl = wl / wl.sum(axis=1, keepdims=True)
        ws = ls_scores[:, pos] - ls_scores[:, pos].mean(axis=1, keepdims=True)
        ws = ws / np.abs(ws).sum(axis=1, keepdims=True)
        for name, W in (("random_long_only", wl), ("random_long_short", ws)):
            fam_r[name].append(W @ r)
            fam_v[name].append(((W @ cov) * W).sum(axis=1))

        we = _eigenfactor_portfolios(model, dates[t], cov_df.index) if eigen else None
        if we is not None:
            third = len(we) // 3
            for name, W in (("eigenfactors_low", we[:third]), ("eigenfactors_high", we[len(we) - third:])):
                fam_r[name].append(W @ r)
                fam_v[name].append(((W @ cov) * W).sum(axis=1))

    rows: Dict[str, Dict[str, float]] = {}
    ann = float(ann_factor) / float(horizon)

    def pad(rows: list) -> np.ndarray:
        # the number of eigenfactors can change with the number of factors the model has estimated
        width = max(len(row) for row in rows)
        out = np.full((len(rows), width), np.nan)
        for i, row in enumerate(rows):
            out[i, : len(row)] = row
        return out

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

    for name in single:
        if len(z[name]) > 1:
            rows[name] = summarize(np.asarray(rr[name])[:, None], np.asarray(pv[name])[:, None])
    for name in fam_r:
        if len(fam_r[name]) > 1:
            rows[name] = summarize(pad(fam_r[name]), pad(fam_v[name]))
    if not rows:
        raise ValueError("No forecast date could be evaluated: check the dates, the universe and min_assets.")
    families = ["random_long_only", "random_long_short", "eigenfactors_low", "eigenfactors_high"]
    order = [k for k in ["equal_weight", "cap_weight", *custom, *families, "min_variance"] if k in rows]
    out = pd.DataFrame(rows).T.reindex(order)
    out.index.name = "test"
    n_dates = int(out["n_obs"].max())
    out.attrs.update(
        {
            "n_dates": n_dates,
            "mean_assets": float(np.mean(n_used)) if n_used else float("nan"),
            "bias_band": (1.0 - np.sqrt(2.0 / n_dates), 1.0 + np.sqrt(2.0 / n_dates)),
            "mahalanobis_mean": float(np.mean(maha)) if maha else float("nan"),
            "mahalanobis_var": float(np.var(maha, ddof=1)) if len(maha) > 1 else float("nan"),
            "mahalanobis_var_ideal": float(np.mean(2.0 / np.asarray(n_used))) if n_used else float("nan"),
        }
    )
    return out


def compare_risk_models(models: Mapping[str, Any], returns: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
    """
    Run :func:`evaluate_risk_model` for several models on the same dates and test portfolios.

    Returns a DataFrame indexed by ``(model, test)``. ``.attrs["precision"]`` is a table with one row
    per model: the Mahalanobis statistics and the realised volatility of each model's
    minimum-variance portfolio (lower is better).
    """
    if not models:
        raise ValueError("models is empty.")
    tables, prec = {}, {}
    for name, model in models.items():
        tab = evaluate_risk_model(model, returns, **kwargs)
        tables[name] = tab
        prec[name] = {
            "min_variance_realized_vol": float(tab.loc["min_variance", "realized_vol"]) if "min_variance" in tab.index else float("nan"),
            "min_variance_bias": float(tab.loc["min_variance", "bias"]) if "min_variance" in tab.index else float("nan"),
            "mahalanobis_mean": tab.attrs["mahalanobis_mean"],
            "mahalanobis_var": tab.attrs["mahalanobis_var"],
            "mahalanobis_var_ideal": tab.attrs["mahalanobis_var_ideal"],
            "n_dates": tab.attrs["n_dates"],
        }
    out = pd.concat(tables, names=["model", "test"])
    out.attrs["precision"] = pd.DataFrame(prec).T
    return out
