"""
How sure is a return forecast: standard errors of panel forecasts, and two ways of using them.

A forecast of a stock's expected return from a pooled regression of returns on characteristics,
``x_i' theta_hat``, is as uncertain as the coefficients ``theta_hat``. Those coefficients were learned
from a panel in which the stocks of one date share their surprises (the market fell, value had a bad
month), so the panel holds far less information than its number of rows suggests: the error of
``theta_hat`` shrinks with the number of dates, not with the number of stock-dates. A standard error
that treats the rows as independent, or a bootstrap that resamples stocks, understates the
uncertainty several times over.

Liao, Ma, Neuhierl & Schilling (2025) give the standard error that respects this, for a forecast made
by any machine-learning model: a sandwich in which the scores are summed within each date before they
are squared (their equation 2.11),

    SE(x' theta_hat)^2 = h' [ sum_t s_t s_t' ] h,     s_t = X_t' e_t,     h = (X'X)^-1 x.

It is the covariance of Driscoll & Kraay (1998) for panels with cross-sectional dependence, without
lags. This module computes it and adds what a daily user of the library needs:

* **lags** for targets that overlap (a 21-bar forward return observed every bar makes the scores of
  neighbouring dates correlated, and ignoring that understates the error again). The default covers
  ``horizon - 1`` lags with equal weights, as in Hansen & Hodrick (1980);
* **leave-one-date-out residuals** (the cluster jackknife, "CR3" in MacKinnon, Nielsen & Webb 2023),
  which remove the downward bias of the plain formula when the number of dates is not large against
  the number of features. They cost one small solve per date and are the default;
* **a ridge penalty** in the convention of ``factorlab.research.walk_forward_combination``, so that the
  standard errors belong to the forecasts that function makes;
* the **covariance of the forecast errors across stocks**, which has rank at most the number of
  features: two stocks with similar characteristics have nearly the same forecast error.

Two uses follow the paper. ``uncertainty_averse_weights`` solves the mean-variance problem of an
investor who takes, for every stock, the worst expected return inside its confidence interval; the
paper shows it is a lasso problem, so a stock whose forecast is not clearly different from zero gets
no position at all. ``significant_forecasts`` keeps the stocks whose forecast is significantly
positive after a false discovery correction. The standard errors are also the ``alpha_se`` input of
``ConstrainedMeanVarianceOptimizer`` and ``GarleanuPedersenOptimizer``.

What the standard error is not. It measures the sampling error of the fitted coefficients around
their own limit. It does not include the bias of that limit: a ridge penalty shrinks forecasts on
purpose, a linear model may miss the truth, and the theory of the paper excludes models with more
parameters than observations (its authors say so). Nor is it the error of the forecast against the
realised return, which is dominated by the return's own noise.

References (each read at the source):
    - Liao, Y., Ma, X., Neuhierl, A. & Schilling, L. (2025), "The Uncertainty of Machine Learning
      Predictions in Asset Pricing", arXiv:2503.00549 (version 1, March 2025; a preprint). Sections 1
      and 2 were read in full; the portfolio and selection results of section 3 through a summary.
    - Driscoll, J. C. & Kraay, A. C. (1998), "Consistent Covariance Matrix Estimation with Spatially
      Dependent Panel Data", Review of Economics and Statistics 80(4), 549-560 (bibliographic record
      checked; the estimator is the standard one).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "ForecastUncertainty",
    "panel_forecast_uncertainty",
    "significant_forecasts",
    "uncertainty_averse_weights",
]

_KERNELS = ("uniform", "bartlett")
_RESIDUALS = ("leave_date_out", "fit")


@dataclass
class ForecastUncertainty:
    """
    A fitted panel regression with the covariance of its coefficients.

    Attributes
    ----------
    coef : pd.Series
        Coefficients, one per feature.
    intercept : float
        Fitted intercept (``0.0`` when none was fitted).
    coef_cov : pd.DataFrame
        Covariance of the coefficients (and of the intercept, in the row and column ``"(intercept)"``,
        when one was fitted), clustered by date.
    n_dates, n_obs : int
        Dates and rows used.
    lags, kernel, residuals : settings of the covariance.
    psd_repaired : bool
        ``True`` when the sum over lags was not positive semi-definite and its negative eigenvalues
        were set to zero (it can happen with the ``"uniform"`` kernel).
    effective_parameters : float
        Trace of the hat matrix: the number of free parameters the penalty leaves.
    diagnostics : dict
        ``penalty`` (the absolute ridge penalty), ``dates_refit_by_least_squares`` (dates whose removal
        left the features collinear) and ``independent_dates``, ``n_dates / (lags + 1)``: with
        overlapping targets the covariance rests on about that many independent blocks, and when it
        is below about 30 a Student t quantile with that many degrees of freedom is the safer
        critical value.
    """

    coef: pd.Series
    intercept: float
    coef_cov: pd.DataFrame
    n_dates: int
    n_obs: int
    lags: int
    kernel: str
    residuals: str
    psd_repaired: bool
    effective_parameters: float
    fill_value: Optional[float] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ design of new rows
    def _design(self, features: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.coef.index if c not in features.columns]
        if missing:
            raise ValueError(f"features lack the columns {missing[:5]}{'...' if len(missing) > 5 else ''}.")
        x = features.loc[:, list(self.coef.index)].to_numpy(dtype=float)
        if self.fill_value is not None:
            x = np.where(np.isfinite(x), x, float(self.fill_value))
        if "(intercept)" in self.coef_cov.index:
            x = np.column_stack([x, np.ones(len(x))])
        return x

    def _theta(self) -> np.ndarray:
        theta = self.coef.to_numpy(dtype=float)
        return np.append(theta, self.intercept) if "(intercept)" in self.coef_cov.index else theta

    def predict(self, features: pd.DataFrame) -> pd.Series:
        """Forecast for every row of ``features`` (NaN where a feature is missing and nothing fills it)."""
        return pd.Series(self._design(features) @ self._theta(), index=features.index, name="forecast")

    def standard_errors(self, features: pd.DataFrame) -> pd.Series:
        """Standard error of the forecast of every row: ``sqrt(x' V x)``."""
        x = self._design(features)
        v = self.coef_cov.to_numpy(dtype=float)
        return pd.Series(np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", x, v, x), 0.0)), index=features.index, name="forecast_se")

    def table(self, features: pd.DataFrame) -> pd.DataFrame:
        """Forecast, standard error and their ratio for every row."""
        out = pd.DataFrame({"forecast": self.predict(features), "forecast_se": self.standard_errors(features)})
        with np.errstate(invalid="ignore", divide="ignore"):
            out["t_stat"] = out["forecast"] / out["forecast_se"].where(out["forecast_se"] > 0.0)
        return out

    def error_covariance(self, features: pd.DataFrame) -> pd.DataFrame:
        """Covariance of the forecast errors of the rows of ``features``, ``X V X'`` (rank at most the number of features)."""
        x = self._design(features)
        return pd.DataFrame(x @ self.coef_cov.to_numpy(dtype=float) @ x.T, index=features.index, columns=features.index)

    def error_loadings(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        ``L`` with ``L L' = error_covariance``: one row per row of ``features``, one column per feature.

        The error of a portfolio's forecast is ``|L' w|``, which an optimizer can penalize as a
        second-order cone without ever forming the full matrix.
        """
        x = self._design(features)
        values, vectors = np.linalg.eigh(self.coef_cov.to_numpy(dtype=float))
        root = vectors * np.sqrt(np.maximum(values, 0.0))
        return pd.DataFrame(x @ root, index=features.index, columns=[f"e{j}" for j in range(root.shape[1])])

    def portfolio_standard_error(self, weights: pd.Series, features: pd.DataFrame) -> float:
        """Standard error of the forecast of a portfolio's expected return, ``sqrt(w' X V X' w)``."""
        w = pd.Series(weights, dtype=float).reindex(features.index).fillna(0.0).to_numpy()
        exposure = w @ self._design(features)
        return float(np.sqrt(max(exposure @ self.coef_cov.to_numpy(dtype=float) @ exposure, 0.0)))


def _date_codes(index: pd.Index) -> Tuple[np.ndarray, pd.Index]:
    if isinstance(index, pd.MultiIndex):
        level = index.get_level_values(0)
    else:
        raise ValueError("features must be indexed by (date, asset), dates in the first level.")
    codes, dates = pd.factorize(level, sort=True)
    return codes.astype(np.int64), pd.Index(dates)


def panel_forecast_uncertainty(
    features: pd.DataFrame,
    target: pd.Series,
    ridge: float = 0.0,
    relative_ridge: bool = True,
    fit_intercept: bool = False,
    horizon: int = 1,
    lags: Optional[int] = None,
    kernel: str = "uniform",
    residuals: str = "leave_date_out",
    fill_value: Optional[float] = None,
) -> ForecastUncertainty:
    """
    Fit a pooled (ridge) regression of ``target`` on ``features`` and the date-clustered covariance of
    its coefficients.

    Parameters
    ----------
    features : pd.DataFrame
        One row per (date, asset), dates in the first index level; one column per feature, known on
        the row's date.
    target : pd.Series
        What the features forecast, on the same index: for example the return over the next
        ``horizon`` bars. Rows without a finite target are not used (the last dates of a live panel).
    ridge : float
        Penalty on the coefficients. With ``relative_ridge`` (default) it is a multiple of the mean
        diagonal of ``X'X``, the convention of ``walk_forward_combination``; otherwise it is added as
        it stands. The intercept is never penalized.
    fit_intercept : bool
        Add an intercept. Leave it out for features and targets that are centred within each date
        (ranks, z-scores), where it is zero by construction.
    horizon : int
        Number of panel dates a target spans. Targets that overlap make the scores of neighbouring
        dates correlated; ``lags`` defaults to ``horizon - 1``.
    lags : int, optional
        Lags of the date-level scores in the covariance, counted in dates of the panel.
    kernel : {"uniform", "bartlett"}
        Weights of the lags: all one (Hansen and Hodrick 1980; unbiased for overlapping targets, not
        always positive semi-definite, repaired when it is not) or declining linearly (Newey and West
        1987; always positive semi-definite, too small when ``lags`` only just covers the overlap).
    residuals : {"leave_date_out", "fit"}
        ``"leave_date_out"``: each date's residuals come from a fit without that date (cluster
        jackknife). ``"fit"``: the residuals of the fit itself, as in equation 2.11 of the paper; too
        small when the dates are few against the features.
    fill_value : float, optional
        Value for a missing feature (``0.0`` for centred ranks, as ``walk_forward_combination`` does).
        Without it a row with a missing feature is not used, and its forecast is NaN.

    Returns
    -------
    ForecastUncertainty
        ``.predict(X)``, ``.standard_errors(X)``, ``.table(X)``, ``.error_covariance(X)``,
        ``.error_loadings(X)``, ``.portfolio_standard_error(w, X)`` for any rows ``X``, usually the
        latest date.
    """
    if kernel not in _KERNELS:
        raise ValueError(f"kernel must be one of {_KERNELS}, got {kernel!r}.")
    if residuals not in _RESIDUALS:
        raise ValueError(f"residuals must be one of {_RESIDUALS}, got {residuals!r}.")
    if not np.isfinite(float(ridge)) or float(ridge) < 0.0:
        raise ValueError("ridge must be finite and not negative.")
    if int(horizon) < 1:
        raise ValueError("horizon must be at least 1.")
    n_lags = int(horizon) - 1 if lags is None else int(lags)
    if n_lags < 0:
        raise ValueError("lags must not be negative.")
    if not isinstance(features, pd.DataFrame) or features.shape[1] == 0:
        raise ValueError("features must be a DataFrame with at least one column.")
    if features.columns.has_duplicates:
        raise ValueError("features has duplicate column names.")
    if "(intercept)" in features.columns:
        raise ValueError("a feature may not be named '(intercept)'.")
    if not features.index.equals(target.index):
        target = target.reindex(features.index)

    names = list(features.columns)
    x_all = features.to_numpy(dtype=float)
    if fill_value is not None:
        x_all = np.where(np.isfinite(x_all), x_all, float(fill_value))
    y_all = target.to_numpy(dtype=float)
    codes_all, _ = _date_codes(features.index)
    keep = np.isfinite(y_all) & np.isfinite(x_all).all(axis=1)
    if not keep.any():
        raise ValueError("no row has a finite target and finite features.")
    x, y, codes = x_all[keep], y_all[keep], codes_all[keep]
    if fit_intercept:
        x = np.column_stack([x, np.ones(len(x))])
    order = np.argsort(codes, kind="stable")
    x, y, codes = x[order], y[order], codes[order]
    present, starts = np.unique(codes, return_index=True)
    stops = np.append(starts[1:], len(codes))
    n_dates, n_obs, p = len(present), len(y), x.shape[1]
    if n_dates < 3:
        raise ValueError(f"at least 3 dates with data are needed to cluster by date, got {n_dates}.")
    # Lags are counted in dates of the panel: a date without usable rows must still take its place.
    position = np.searchsorted(np.unique(codes_all), present)

    gram = x.T @ x
    moment = x.T @ y
    n_features = len(names)
    scale = float(np.trace(gram[:n_features, :n_features])) / n_features if relative_ridge else 1.0
    penalty = np.zeros(p)
    penalty[:n_features] = float(ridge) * scale
    gram_pen = gram + np.diag(penalty)
    try:
        theta = np.linalg.solve(gram_pen, moment)
        bread = np.linalg.inv(gram_pen)
    except np.linalg.LinAlgError as exc:
        raise ValueError("the features are collinear: drop a column or use ridge > 0.") from exc
    if not np.isfinite(theta).all() or np.linalg.cond(gram_pen) > 1e13:
        raise ValueError("the features are collinear: drop a column or use ridge > 0.")

    span = int(position.max()) + 1
    scores = np.zeros((span, p))
    singular_dates = 0
    for t, (a, b) in enumerate(zip(starts, stops)):
        x_t, y_t = x[a:b], y[a:b]
        m_t = x_t.T @ y_t
        g_t = x_t.T @ x_t
        if residuals == "fit":
            scores[position[t]] = m_t - g_t @ theta
            continue
        rest = gram_pen - g_t
        try:
            theta_t = np.linalg.solve(rest, moment - m_t)
            if not np.isfinite(theta_t).all() or np.linalg.cond(rest) > 1e13:
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            theta_t = np.linalg.lstsq(rest, moment - m_t, rcond=None)[0]
            singular_dates += 1
        scores[position[t]] = m_t - g_t @ theta_t

    meat = scores.T @ scores
    for lag in range(1, min(n_lags, span - 1) + 1):
        weight = 1.0 if kernel == "uniform" else 1.0 - lag / (n_lags + 1.0)
        cross = scores[lag:].T @ scores[:-lag]
        meat += weight * (cross + cross.T)
    values, vectors = np.linalg.eigh((meat + meat.T) / 2.0)
    repaired = bool(values.min() < -1e-10 * max(values.max(), 0.0))
    if repaired:
        meat = (vectors * np.maximum(values, 0.0)) @ vectors.T
    cov = bread @ meat @ bread
    cov = (cov + cov.T) / 2.0

    labels = names + (["(intercept)"] if fit_intercept else [])
    return ForecastUncertainty(
        coef=pd.Series(theta[:n_features], index=names, name="coef"),
        intercept=float(theta[-1]) if fit_intercept else 0.0,
        coef_cov=pd.DataFrame(cov, index=labels, columns=labels),
        n_dates=int(n_dates),
        n_obs=int(n_obs),
        lags=int(n_lags),
        kernel=kernel,
        residuals=residuals,
        psd_repaired=repaired,
        effective_parameters=float(np.trace(bread @ gram)),
        fill_value=None if fill_value is None else float(fill_value),
        diagnostics={"penalty": float(ridge) * scale, "dates_refit_by_least_squares": int(singular_dates),
                     "independent_dates": float(n_dates) / (n_lags + 1.0)},
    )


# ---------------------------------------------------------------------------------------------- uses
def _aligned(alpha: pd.Series, alpha_se: Union[pd.Series, float, Mapping[Any, float]]) -> Tuple[pd.Series, pd.Series]:
    alpha = pd.Series(alpha, dtype=float)
    if np.isscalar(alpha_se):
        se = pd.Series(float(alpha_se), index=alpha.index)
    else:
        se = pd.Series(alpha_se, dtype=float).reindex(alpha.index)
    return alpha, se


def _lasso_violation(w: np.ndarray, gradient: np.ndarray, q: np.ndarray, low: np.ndarray, high: np.ndarray, edge: float) -> np.ndarray:
    """
    How far each weight is from satisfying the optimality conditions of
    ``min a w'Sw - z'w - nu 1'w + q'|w|`` within ``[low, high]``; ``gradient`` is that of the smooth part.
    """
    up = gradient + q                                      # slope when the weight rises from a positive value (or from zero)
    down = gradient - q                                    # slope when it falls from a negative value (or from zero)
    out = np.zeros(len(w))
    positive, negative = w > edge, w < -edge
    zero = ~(positive | negative)
    at_high = positive & (w >= high - edge)
    at_low = negative & (w <= low + edge)
    out[positive & ~at_high] = np.abs(up[positive & ~at_high])
    out[at_high] = np.maximum(up[at_high], 0.0)            # at its cap a weight may still want to rise
    out[negative & ~at_low] = np.abs(down[negative & ~at_low])
    out[at_low] = np.maximum(-down[at_low], 0.0)
    can_rise, can_fall = zero & (high > edge), zero & (low < -edge)
    out[can_rise] = np.maximum(out[can_rise], -up[can_rise])
    out[can_fall] = np.maximum(out[can_fall], down[can_fall])
    return out


def uncertainty_averse_weights(
    alpha: pd.Series,
    alpha_se: Union[pd.Series, float, Mapping[Any, float]],
    covariance: pd.DataFrame,
    risk_aversion: float = 1.0,
    confidence: float = 0.5,
    budget: Optional[float] = None,
    long_only: bool = False,
    max_weight: Optional[float] = None,
    solver: str = "auto",
) -> pd.Series:
    """
    Mean-variance weights of an investor who assumes the worst expected return inside each stock's
    confidence interval.

    Solves ``max_w  min_{mu in box}  mu'w - risk_aversion * w' S w``, the box being
    ``alpha_i +- q_i`` with ``q_i = z * alpha_se_i`` and ``z`` the two-sided normal critical value of
    ``confidence``. Liao, Ma, Neuhierl & Schilling (2025, section 3) show the inner minimum turns the
    problem into a lasso,

        min_w  risk_aversion * w' S w - alpha'w + sum_i q_i |w_i|,

    so a stock is held only if the expected return, after the hedging the other positions provide,
    exceeds its own margin of error ``q_i``: the weight is exactly zero inside that band. The objective
    follows the library's convention (no one-half on the risk term; the paper's ``gamma`` is
    ``2 * risk_aversion``). In a long-only portfolio the problem is plain mean-variance on the lower
    end of each interval, ``alpha_i - q_i``.

    Parameters
    ----------
    alpha, alpha_se : pd.Series
        Expected return of each stock and its standard error (``ForecastUncertainty.standard_errors``),
        in the same unit and for the same period as ``covariance``.
    covariance : pd.DataFrame
        Covariance matrix of the returns, positive definite on the stocks of ``alpha``.
    confidence : float
        Coverage of the interval taken for each stock, in ``[0, 1)``. ``0`` is plain mean-variance;
        the paper reports 0.25, 0.5 and 0.75.
    budget : float, optional
        Sum of the weights (``1.0`` for a fully invested portfolio, ``0.0`` for a dollar-neutral one).
        Not constrained by default: the size of the positions then follows from ``risk_aversion``.
    long_only : bool
        No negative weights.
    max_weight : float, optional
        Largest absolute weight.
    solver : {"auto", "coordinate", "cvxpy"}
        How the first solution is found, before it is made exact. ``"coordinate"``: each weight in
        turn takes its optimum given the others, which is fast for a few dozen stocks and slow when
        the stocks share strong common factors. ``"cvxpy"``: an interior-point solve. ``"auto"``:
        the first up to 40 stocks, the second above. Either way the set of stocks held is then fixed
        and the weights solved exactly on it, the set being corrected until every optimality
        condition holds; weights that are zero are exactly zero.

    Returns
    -------
    pd.Series
        Weights on the index of ``alpha``. ``.attrs`` holds ``margin`` (``q``), ``multiplier`` (of the
        budget), ``kkt_violation`` (the largest breach of the optimality conditions, in the unit of
        ``alpha``), ``converged`` and ``zero_share``.
    """
    alpha, se = _aligned(alpha, alpha_se)
    if alpha.index.has_duplicates:
        raise ValueError("alpha has duplicate labels.")
    if solver not in ("auto", "coordinate", "cvxpy"):
        raise ValueError("solver must be 'auto', 'coordinate' or 'cvxpy'.")
    if not (0.0 <= float(confidence) < 1.0):
        raise ValueError("confidence must be in [0, 1).")
    if not np.isfinite(float(risk_aversion)) or float(risk_aversion) <= 0.0:
        raise ValueError("risk_aversion must be positive.")
    if max_weight is not None and not float(max_weight) > 0.0:
        raise ValueError("max_weight must be positive.")
    missing = [a for a in alpha.index if a not in covariance.index or a not in covariance.columns]
    if missing:
        raise ValueError(f"covariance lacks {missing[:5]}{'...' if len(missing) > 5 else ''}.")
    z = alpha.to_numpy()
    s = se.to_numpy()
    sigma = covariance.loc[alpha.index, alpha.index].to_numpy(dtype=float)
    if not (np.isfinite(z).all() and np.isfinite(s).all() and np.isfinite(sigma).all()):
        raise ValueError("alpha, alpha_se and covariance must be finite for every stock.")
    if (s < 0.0).any():
        raise ValueError("alpha_se must not be negative.")
    sigma = (sigma + sigma.T) / 2.0
    diag = np.diag(sigma).copy()
    if (diag <= 0.0).any() or np.linalg.eigvalsh(sigma).min() <= 0.0:
        raise ValueError("covariance must be positive definite.")
    n = len(z)
    q = float(stats.norm.ppf(0.5 + float(confidence) / 2.0)) * s
    a = float(risk_aversion)
    low = np.zeros(n) if long_only else np.full(n, -np.inf)
    high = np.full(n, np.inf)
    if max_weight is not None:
        high = np.minimum(high, float(max_weight))
        low = np.maximum(low, -float(max_weight))
    if budget is not None and not (low.sum() - 1e-12 <= float(budget) <= high.sum() + 1e-12):
        raise ValueError("budget cannot be reached within the bounds on the weights.")
    target_sum = None if budget is None else float(budget)

    # ------------------------------------------------------------------ a first solution
    def by_coordinates() -> np.ndarray:
        def solve(shift: float, start: np.ndarray, sweeps: int = 2000) -> np.ndarray:
            w = start.copy()
            sw = sigma @ w
            zs = z + shift
            scale = max(float(np.abs(zs).max()) / (2.0 * a * float(diag.min())), 1e-300)
            for _ in range(sweeps):
                change = 0.0
                for i in range(n):
                    pull = zs[i] - 2.0 * a * (sw[i] - diag[i] * w[i])
                    new = np.sign(pull) * max(abs(pull) - q[i], 0.0) / (2.0 * a * diag[i])
                    new = min(max(new, low[i]), high[i])
                    step = new - w[i]
                    if step != 0.0:
                        sw += step * sigma[:, i]
                        w[i] = new
                        change = max(change, abs(step))
                if change <= 1e-11 * scale:
                    break
            return w

        w = solve(0.0, np.zeros(n))
        if target_sum is None:
            return w
        memory = {"w": w}

        def gap(shift: float) -> float:
            memory["w"] = solve(shift, memory["w"])
            return float(memory["w"].sum()) - target_sum

        first = float(w.sum()) - target_sum
        if abs(first) <= 1e-10 * max(1.0, abs(target_sum)):
            return w
        # The sum of the weights rises with the multiplier of the budget: bracket the root, then Brent.
        direction = 1.0 if first < 0.0 else -1.0
        step = max(float(np.abs(z).max() + q.max()), 2.0 * a * float(diag.max()) * max(abs(target_sum), 1e-6) / n, 1e-12)
        inner, outer, at_outer = 0.0, direction * step, first
        for _ in range(200):
            at_outer = gap(outer)
            if at_outer * direction >= 0.0:
                break
            inner, outer = outer, outer * 2.0
        else:
            raise ValueError("budget could not be reached: check the bounds.")
        if at_outer != 0.0:
            shift = float(optimize.brentq(gap, min(inner, outer), max(inner, outer), xtol=1e-300, rtol=8.9e-16, maxiter=500))
            memory["w"] = solve(shift, memory["w"])
        return memory["w"]

    def by_cvxpy() -> np.ndarray:
        import cvxpy as cp

        scale_w = max(float(np.abs(z).max()) / (2.0 * a * float(np.median(diag))), 1e-12) if np.abs(z).max() > 0 else 1.0
        if target_sum is not None:
            scale_w = max(scale_w, abs(target_sum) / n, 1e-12)
        x = cp.Variable(n)                                  # weights in units of scale_w, so that the solver sees numbers near one
        root = np.linalg.cholesky(sigma).T
        unit = a * scale_w * scale_w
        objective = unit * cp.sum_squares(root @ x) - scale_w * (z @ x) + scale_w * (q @ cp.abs(x))
        constraints = []
        if target_sum is not None:
            constraints.append(cp.sum(x) == target_sum / scale_w)
        if np.isfinite(low).any():
            constraints.append(x[np.isfinite(low)] >= low[np.isfinite(low)] / scale_w)
        if np.isfinite(high).any():
            constraints.append(x[np.isfinite(high)] <= high[np.isfinite(high)] / scale_w)
        norm = max(float(np.abs(z).max()) * scale_w, unit * float(np.median(diag)), 1e-300)
        problem = cp.Problem(cp.Minimize(objective / norm), constraints)
        for name in ("CLARABEL", "SCS"):
            try:
                problem.solve(solver=name)
            except Exception:                               # the next solver may still succeed
                continue
            if x.value is not None and problem.status in ("optimal", "optimal_inaccurate"):
                return np.asarray(x.value, dtype=float) * scale_w
        raise ValueError("the portfolio problem could not be solved.")

    use = solver if solver != "auto" else ("coordinate" if n <= 40 else "cvxpy")
    w = by_coordinates() if use == "coordinate" else by_cvxpy()
    w = np.minimum(np.maximum(w, low), high)

    # ------------------------------------------------------------------ made exact: an active-set method from there
    # States: 0 at zero, +1 / -1 free on the positive / negative side, +2 at the cap, -2 at the floor.
    size = max(float(np.abs(w).max()), 1e-300)
    edge = 1e-6 * size
    tolerance = 1e-9 * max(float(np.abs(z).max()), float(q.max()), 2.0 * a * float(diag.max()) * size, 1e-300)
    rough = w.copy()
    state = np.zeros(n, dtype=int)
    state[w > edge] = 1
    state[w < -edge] = -1
    state[(w > edge) & (w >= high - edge)] = 2
    state[(w < -edge) & (w <= low + edge)] = -2
    w = np.where(state == 0, 0.0, w)
    w = np.where(state == 2, high, np.where(state == -2, low, w))
    startable = True
    if target_sum is not None:
        # snapping moved the sum of the weights a little: put the difference on the free stocks with the most room
        residual = target_sum - float(w.sum())
        free = np.flatnonzero(np.abs(state) == 1)
        if residual != 0.0 and len(free):
            if residual > 0.0:
                room = np.where(state[free] == 1, high[free] - w[free], -w[free])
            else:
                room = np.where(state[free] == 1, w[free], w[free] - low[free])
            room = np.maximum(room * (1.0 - 1e-9), 0.0)     # stay strictly inside, a free stock is neither at zero nor at a bound
            for j in np.argsort(-room):
                part = min(abs(residual), float(room[j]))
                w[free[j]] += np.sign(residual) * part
                residual -= np.sign(residual) * part
                if residual == 0.0:
                    break
        if abs(residual) > 1e-12 * max(1.0, abs(target_sum)):
            startable = False

    def stationary(state: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, Optional[float]]:
        """Optimum on the free stocks, the others kept where they are; with a budget, its multiplier too."""
        free = np.flatnonzero(np.abs(state) == 1)
        fixed = w.copy()
        fixed[free] = 0.0
        k = len(free)
        if k == 0:
            return fixed, (None if target_sum is not None else 0.0)
        rhs = z[free] - q[free] * state[free] - 2.0 * a * (sigma[free] @ fixed)
        block = 2.0 * a * sigma[np.ix_(free, free)]
        if target_sum is None:
            fixed[free] = np.linalg.solve(block, rhs)
            return fixed, 0.0
        system = np.zeros((k + 1, k + 1))
        system[:k, :k] = block
        system[:k, k] = -1.0
        system[k, :k] = 1.0
        both = np.linalg.solve(system, np.append(rhs, target_sum - fixed.sum()))
        fixed[free] = both[:k]
        return fixed, float(both[k])

    multiplier, exact = 0.0, False
    if startable:
        for _ in range(20 * n + 200):
            try:
                goal, nu = stationary(state, w)
            except np.linalg.LinAlgError:
                break
            free = np.flatnonzero(np.abs(state) == 1)
            # the longest step towards the goal that keeps every free stock on its side of zero and within its bounds
            step, blocker, lands = 1.0, -1, 0
            for i in free:
                move = goal[i] - w[i]
                if state[i] == 1:
                    if goal[i] <= 0.0 and move < 0.0:
                        t, where = w[i] / -move, 0
                    elif goal[i] > high[i] and move > 0.0:
                        t, where = (high[i] - w[i]) / move, 2
                    else:
                        continue
                else:
                    if goal[i] >= 0.0 and move > 0.0:
                        t, where = -w[i] / move, 0
                    elif goal[i] < low[i] and move < 0.0:
                        t, where = (low[i] - w[i]) / move, -2
                    else:
                        continue
                if t < step:
                    step, blocker, lands = max(t, 0.0), int(i), where
            if blocker >= 0:
                w = w + step * (goal - w)
                w[blocker] = 0.0 if lands == 0 else (high[blocker] if lands == 2 else low[blocker])
                state[blocker] = lands
                continue
            w = goal
            # at the optimum of this set: is every stock at zero, at its cap or at its floor rightly there?
            slope = 2.0 * a * (sigma @ w) - z
            can_rise = (state == 0) & (high > 0.0)
            can_fall = (state == 0) & (low < 0.0)
            if nu is None:                                  # no free stock: any multiplier between these two will do
                floor_nu = max([-np.inf] + list(slope[state == 2] + q[state == 2]) + list(slope[can_fall] - q[can_fall]))
                cap_nu = min([np.inf] + list(slope[can_rise] + q[can_rise]) + list(slope[state == -2] - q[state == -2]))
                if not np.isfinite(floor_nu) and not np.isfinite(cap_nu):
                    nu = 0.0
                elif not np.isfinite(floor_nu):
                    nu = cap_nu
                elif not np.isfinite(cap_nu):
                    nu = floor_nu
                else:
                    nu = 0.5 * (floor_nu + cap_nu)
            gradient = slope - nu
            worst, release, side = tolerance, -1, 0
            for i in np.flatnonzero(can_rise):
                if -(gradient[i] + q[i]) > worst:
                    worst, release, side = -(gradient[i] + q[i]), int(i), 1
            for i in np.flatnonzero(can_fall):
                if gradient[i] - q[i] > worst:
                    worst, release, side = gradient[i] - q[i], int(i), -1
            for i in np.flatnonzero(state == 2):
                if gradient[i] + q[i] > worst:
                    worst, release, side = gradient[i] + q[i], int(i), 1
            for i in np.flatnonzero(state == -2):
                if -(gradient[i] - q[i]) > worst:
                    worst, release, side = -(gradient[i] - q[i]), int(i), -1
            if release < 0:
                multiplier, exact = float(nu), True
                break
            state[release] = side
    if not exact:
        w = np.where(np.abs(rough) <= edge, 0.0, rough)
        if target_sum is not None:
            # the multiplier under which the conditions are breached least, for the report only
            slope = 2.0 * a * (sigma @ w) - z
            span = float(np.abs(slope).max() + q.max())
            fit = optimize.minimize_scalar(lambda nu: float(_lasso_violation(w, slope - nu, q, low, high, edge).max()),
                                           bounds=(-span, span), method="bounded", options={"xatol": 1e-14 * max(span, 1e-300)})
            multiplier = float(fit.x)
    violation = float(_lasso_violation(w, 2.0 * a * (sigma @ w) - z - multiplier, q, low, high, 0.0 if exact else edge).max()) if n else 0.0
    out = pd.Series(w, index=alpha.index, name="weight")
    out.attrs.update(
        margin=pd.Series(q, index=alpha.index), multiplier=float(multiplier), kkt_violation=violation,
        converged=bool(exact or violation <= 1e-6 * max(float(np.abs(z).max()), float(q.max()), 1e-300)),
        zero_share=float(np.mean(w == 0.0)), solver=use,
    )
    return out


def significant_forecasts(
    alpha: pd.Series,
    alpha_se: Union[pd.Series, float, Mapping[Any, float]],
    level: float = 0.05,
    method: str = "bh",
    alternative: str = "greater",
) -> pd.DataFrame:
    """
    Stocks whose forecast is significantly different from zero after a false discovery correction.

    ``t = alpha / alpha_se`` is referred to the standard normal; the p-values go through the
    Benjamini-Hochberg step-up (``"bh"``, the paper's choice) or the Benjamini-Yekutieli one
    (``"by"``, valid under any dependence between the forecasts, and they are strongly dependent:
    their errors share the coefficients' error). With ``alternative="greater"`` the selected stocks
    are candidates for a long-only portfolio, as in the paper; ``"less"`` and ``"two-sided"`` serve
    shorts and long-short books.

    Returns a table with ``t_stat``, ``p_value``, ``q_value`` (the smallest level at which the stock
    would be selected) and ``selected``, on the index of ``alpha``. Stocks without a finite forecast
    or a positive standard error are not tested.
    """
    if method not in ("bh", "by"):
        raise ValueError("method must be 'bh' or 'by'.")
    if alternative not in ("greater", "less", "two-sided"):
        raise ValueError("alternative must be 'greater', 'less' or 'two-sided'.")
    if not (0.0 < float(level) < 1.0):
        raise ValueError("level must be between 0 and 1.")
    alpha, se = _aligned(alpha, alpha_se)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (alpha / se.where(se > 0.0)).to_numpy(dtype=float)
    ok = np.isfinite(t)
    p = np.full(len(t), np.nan)
    if alternative == "greater":
        p[ok] = stats.norm.sf(t[ok])
    elif alternative == "less":
        p[ok] = stats.norm.cdf(t[ok])
    else:
        p[ok] = 2.0 * stats.norm.sf(np.abs(t[ok]))
    qv = np.full(len(t), np.nan)
    m = int(ok.sum())
    if m:
        factor = float(np.sum(1.0 / np.arange(1, m + 1))) if method == "by" else 1.0
        order = np.argsort(p[ok], kind="stable")
        ranked = p[ok][order] * m * factor / np.arange(1, m + 1)
        adjusted = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
        back = np.empty(m)
        back[order] = adjusted
        qv[ok] = back
    out = pd.DataFrame({"t_stat": t, "p_value": p, "q_value": qv}, index=alpha.index)
    out["selected"] = out["q_value"] <= float(level)
    return out
