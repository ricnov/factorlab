"""
Inference on the winner of a set of trials in FactorLab:
    src/factorlab/research/selection_inference.py

After the best of K backtests is picked, its measured performance is biased upwards by the picking,
and its usual confidence interval is wrong. The corrections already in the library answer other
questions: the Deflated Sharpe Ratio and Romano-Wolf ask whether the best trial beats zero given how
many were tried, and `empirical_bayes_sharpe` shrinks every trial by what the whole population shows.
This module gives an estimate and a confidence interval for the true performance of the one trial that
was picked, valid given that it was the one picked (Andrews, Kitagawa & McCloskey 2024).

The correction uses the actual race: a winner far ahead of the runner-up is hardly corrected, a winner
in a pack is corrected heavily. With estimates ``X ~ N(mu, Sigma)`` and the winner ``w = argmax X``,
write ``Z = X - Sigma[:, w] / Sigma[w, w] * X[w]``, which is independent of ``X[w]``. The event that
``w`` wins is ``L <= X[w] <= U`` with

    L = max over j with Sigma[w, w] > Sigma[w, j] of  Sigma[w, w] * Z[j] / (Sigma[w, w] - Sigma[w, j])
    U = min over j with Sigma[w, w] < Sigma[w, j] of the same ratio

(their Proposition 1), so that given the winner and ``Z`` the estimate ``X[w]`` is a normal with mean
``mu[w]`` truncated to ``[L, U]``. Inverting its distribution function in ``mu[w]`` gives

  - a median-unbiased estimate (the ``mu`` at which the observed value is the conditional median), and
  - an equal-tailed confidence interval with exact coverage given the winner.

Both can be very far from the data when the winner is barely ahead (``X[w]`` close to ``L``), because
then the data say almost nothing about ``mu[w]``. The hybrid of the same paper bounds them: it also
conditions on ``mu[w]`` lying in a projection interval of level ``beta = alpha / 10`` (the interval
that is valid for every trial at once), which adds the truncation ``mu[w] +/- c_beta * sigma[w]``.
The hybrid interval is never longer than the projection interval, and close to the usual interval
when the winner is well separated. Its coverage is between ``1 - alpha`` and
``(1 - alpha) / (1 - beta)``, over repeated samples and not given the winner.

  - `winner_inference(estimates, covariance)`: for any vector of jointly normal estimates.
  - `sharpe_vector_covariance(returns_matrix)`: the Sharpe ratios of the columns and the covariance
    matrix of their estimation errors, robust to fat tails, skewness, correlation between trials and
    serial correlation (delta method on the influence functions with a Newey-West long-run covariance).
  - `sharpe_winner_inference(returns_matrix)`: the two together, in annual Sharpe ratio units.

Limits. The result is asymptotic (normal estimates with a known covariance; the covariance is
estimated here). It is about selection by the highest value among exactly the trials given: a winner
chosen by another rule, or among trials that were dropped from the matrix, is not covered. The
conditional test has little power when the first two trials are close (Pav 2019).

References
----------
- Andrews, I., Kitagawa, T., & McCloskey, A. (2024). Inference on Winners. Quarterly Journal of
  Economics 139(1), 305-358. (Read in the NBER working paper version, w25456: Proposition 1, the
  estimators of section 3.2 and the hybrid of section 4.)
- Lee, J. D., Sun, D. L., Sun, Y., & Taylor, J. E. (2016). Exact Post-Selection Inference, with
  Application to the Lasso. Annals of Statistics 44(3), 907-927. (The truncated normal result.)
- Pav, S. E. (2019). Conditional Inference on the Asset with Maximum Sharpe Ratio. arXiv:1906.00573.
- Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal 58(4), 36-52.
- Ledoit, O., & Wolf, M. (2008). Robust Performance Hypothesis Testing with the Sharpe Ratio. Journal
  of Empirical Finance 15(5), 850-859. (Delta method with a HAC covariance.)
"""

from typing import Any, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import log_ndtr
from scipy.stats import norm

__all__ = [
    "winner_inference",
    "sharpe_vector_covariance",
    "sharpe_winner_inference",
]

_MAX_SIGMAS = 1e6     # how far (in standard errors) the conditional estimate is searched before it is called infinite


# ---------------------------------------------------------------------------------------------------
# Truncated normal
# ---------------------------------------------------------------------------------------------------
def _log_normal_mass(a: float, b: float) -> float:
    """log(Phi(b) - Phi(a)) for a < b, accurate far in either tail."""
    if not a < b:
        return -np.inf
    if a > 0.0:               # both in the upper tail: use the mirror image, where log_ndtr is accurate
        a, b = -b, -a
    lb = float(log_ndtr(b))
    la = float(log_ndtr(a))
    if not np.isfinite(lb):
        return -np.inf
    if not np.isfinite(la):
        return lb
    ratio = float(np.exp(min(la - lb, 0.0)))          # Phi(a) / Phi(b); 1 when the two are equal in double precision
    return lb + float(np.log1p(-ratio)) if ratio < 1.0 else -np.inf


def _truncated_normal_cdf(x: float, mu: float, sigma: float, lower: float, upper: float) -> float:
    """P(xi <= x | lower <= xi <= upper) for xi ~ N(mu, sigma^2)."""
    if x <= lower:
        return 0.0
    if x >= upper:
        return 1.0
    a, b, z = (lower - mu) / sigma, (upper - mu) / sigma, (x - mu) / sigma
    den = _log_normal_mass(a, b)
    if not np.isfinite(den):
        # no measurable mass in [lower, upper]: the distribution sits at the end nearer to mu
        return 1.0 if mu < lower else 0.0
    # the smaller of the two pieces is computed directly, which keeps precision at both ends
    below = _log_normal_mass(a, z)
    above = _log_normal_mass(z, b)
    if below <= above:
        return float(min(1.0, np.exp(below - den)))
    return float(max(0.0, 1.0 - np.exp(above - den)))


def _solve_mu(target: float, x: float, sigma: float, lower: float, upper: float, half_width: Optional[float]) -> float:
    """
    The mean ``mu`` at which the truncated normal distribution function at ``x`` equals ``target``.

    ``half_width=None``: truncation to ``[lower, upper]`` (conditional inference). Otherwise the
    truncation is also to ``mu +/- half_width`` (hybrid inference), and the root lies within
    ``x +/- half_width``.
    """
    if half_width is None:
        def f(mu: float) -> float:
            return _truncated_normal_cdf(x, mu, sigma, lower, upper) - target

        lo, hi = x - 8.0 * sigma, x + 8.0 * sigma
        step = 8.0 * sigma
        while f(lo) < 0.0:                        # the distribution function decreases in mu
            step *= 4.0
            lo -= step
            if x - lo > _MAX_SIGMAS * sigma:
                return -np.inf
        step = 8.0 * sigma
        while f(hi) > 0.0:
            step *= 4.0
            hi += step
            if hi - x > _MAX_SIGMAS * sigma:
                return np.inf
        return float(brentq(f, lo, hi, xtol=1e-12 * max(1.0, abs(x)), rtol=1e-12, maxiter=500))

    def g(mu: float) -> float:
        return _truncated_normal_cdf(x, mu, sigma, max(lower, mu - half_width), min(upper, mu + half_width)) - target

    lo, hi = x - half_width, x + half_width       # g(lo) = 1 - target > 0 and g(hi) = -target < 0
    return float(brentq(g, lo, hi, xtol=1e-12 * max(1.0, abs(x)), rtol=1e-12, maxiter=500))


def _projection_critical_value(cov: np.ndarray, level: float, n_sims: int, random_state: int) -> float:
    """The ``level`` quantile of ``max_j |xi_j| / sqrt(cov_jj)`` for ``xi ~ N(0, cov)``."""
    sd = np.sqrt(np.diag(cov))
    keep = sd > 0.0
    k = int(keep.sum())
    if k <= 1:
        return float(norm.ppf(0.5 + level / 2.0))
    corr = cov[np.ix_(keep, keep)] / np.outer(sd[keep], sd[keep])
    corr = (corr + corr.T) / 2.0
    vals, vecs = np.linalg.eigh(corr)
    root = vecs * np.sqrt(np.clip(vals, 0.0, None))
    rng = np.random.default_rng(random_state)
    best = np.zeros(n_sims)
    block = max(1, min(n_sims, int(4e6 // k)))       # bounded memory for many trials
    for start in range(0, n_sims, block):
        stop = min(n_sims, start + block)
        draws = rng.standard_normal((stop - start, k)) @ root.T
        best[start:stop] = np.abs(draws).max(axis=1)
    return float(np.quantile(best, level))


# ---------------------------------------------------------------------------------------------------
# The general result
# ---------------------------------------------------------------------------------------------------
def winner_inference(
    estimates: Union[pd.Series, np.ndarray],
    covariance: Union[pd.DataFrame, np.ndarray],
    alpha: float = 0.05,
    beta: Optional[float] = None,
    null_value: float = 0.0,
    n_sims: int = 50_000,
    random_state: int = 0,
) -> pd.Series:
    """
    Estimate and confidence intervals for the true value of the largest of several estimates.

    Parameters
    ----------
    estimates : the K estimates (Sharpe ratios, mean returns, information coefficients ...). The winner
        is the largest; missing values are not allowed.
    covariance : K x K covariance matrix of the estimation errors (not of the returns).
    alpha : one minus the confidence level of the intervals.
    beta : level of the projection interval inside the hybrid. Default ``alpha / 10``, the paper's.
    null_value : the conditional p-value tests "the true value of the winner is at most this".
    n_sims, random_state : simulation of the projection critical value.

    Returns
    -------
    pd.Series with
      ``winner`` (label or position), ``estimate``, ``std_error``;
      ``naive_low``, ``naive_high``: the usual interval, which ignores the selection;
      ``conditional_estimate``, ``conditional_low``, ``conditional_high``: median-unbiased estimate and
          equal-tailed interval given the winner (can be infinite when the winner is barely ahead);
      ``hybrid_estimate``, ``hybrid_low``, ``hybrid_high``: the hybrid versions, the ones to report;
      ``projection_low``, ``projection_high``: the level ``1 - beta`` interval valid for all trials at once;
      ``p_value``: of the null hypothesis, given the winner (one-sided);
      ``truncation_low``, ``truncation_high``: the range of the winner's estimate in which it stays the winner;
      ``margin_se``: distance of the estimate from ``truncation_low`` in standard errors. Below about 1
          the correction is large, above about 3 it is negligible;
      ``n_trials``.
    """
    labels = estimates.index if isinstance(estimates, pd.Series) else None
    x = np.asarray(estimates, dtype=float).ravel()
    cov = np.asarray(covariance.reindex(index=labels, columns=labels) if isinstance(covariance, pd.DataFrame) and labels is not None
                     else covariance, dtype=float)
    k = x.size
    if k < 1:
        raise ValueError("estimates is empty.")
    if cov.shape != (k, k):
        raise ValueError(f"covariance must be {k} x {k}, got {cov.shape}.")
    if not np.isfinite(x).all() or not np.isfinite(cov).all():
        raise ValueError("estimates and covariance must be finite (covariance labels must match the estimates).")
    if not np.allclose(cov, cov.T, rtol=1e-8, atol=1e-12 * max(1.0, float(np.abs(cov).max()))):
        raise ValueError("covariance must be symmetric.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")
    beta = alpha / 10.0 if beta is None else float(beta)
    if not 0.0 < beta < alpha:
        raise ValueError("beta must be in (0, alpha).")
    if n_sims < 1000:
        raise ValueError("n_sims must be at least 1000.")

    w = int(np.argmax(x))
    var_w = float(cov[w, w])
    if var_w <= 0.0:
        raise ValueError("The winner's estimate has zero variance.")
    sigma = float(np.sqrt(var_w))
    xw = float(x[w])

    # Proposition 1: the range of the winner's estimate in which it stays the largest
    z = x - cov[:, w] / var_w * xw
    gap = var_w - cov[:, w]
    tol = 1e-12 * var_w
    others = np.arange(k) != w
    ratio = np.full(k, np.nan)
    ok = others & (np.abs(gap) > tol)
    ratio[ok] = var_w * z[ok] / gap[ok]
    low_set = ok & (gap > tol)
    high_set = ok & (gap < -tol)
    lower = float(ratio[low_set].max()) if low_set.any() else -np.inf
    upper = float(ratio[high_set].min()) if high_set.any() else np.inf
    lower, upper = min(lower, xw), max(upper, xw)        # rounding only: the winner is inside by construction

    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    cond_mid = _solve_mu(0.5, xw, sigma, lower, upper, None)
    cond_low = _solve_mu(1.0 - alpha / 2.0, xw, sigma, lower, upper, None)
    cond_high = _solve_mu(alpha / 2.0, xw, sigma, lower, upper, None)

    c_beta = _projection_critical_value(cov, 1.0 - beta, int(n_sims), int(random_state))
    half = c_beta * sigma
    tail = (alpha - beta) / (2.0 * (1.0 - beta))
    hyb_mid = _solve_mu(0.5, xw, sigma, lower, upper, half)
    hyb_low = _solve_mu(1.0 - tail, xw, sigma, lower, upper, half)
    hyb_high = _solve_mu(tail, xw, sigma, lower, upper, half)

    p_value = 1.0 - _truncated_normal_cdf(xw, float(null_value), sigma, lower, upper)
    out = {
        "winner": labels[w] if labels is not None else w,
        "estimate": xw,
        "std_error": sigma,
        "naive_low": xw - z_alpha * sigma,
        "naive_high": xw + z_alpha * sigma,
        "conditional_estimate": cond_mid,
        "conditional_low": cond_low,
        "conditional_high": cond_high,
        "hybrid_estimate": hyb_mid,
        "hybrid_low": hyb_low,
        "hybrid_high": hyb_high,
        "projection_low": xw - half,
        "projection_high": xw + half,
        "p_value": float(p_value),
        "truncation_low": lower,
        "truncation_high": upper,
        "margin_se": (xw - lower) / sigma,
        "n_trials": k,
    }
    return pd.Series(out, name="winner_inference", dtype=object)


# ---------------------------------------------------------------------------------------------------
# Sharpe ratios
# ---------------------------------------------------------------------------------------------------
def sharpe_vector_covariance(
    returns_matrix: pd.DataFrame,
    lags: Optional[int] = None,
    min_periods: int = 60,
) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Per-period Sharpe ratios of the columns and the covariance matrix of their estimation errors.

    The Sharpe ratio is a smooth function of the first two moments, so its estimation error is, to first
    order, the average of the influence function

        psi_t = z_t - (SR / 2) * (z_t ** 2 - 1),        z_t = (r_t - mean) / std,

    and the covariance of the vector of Sharpe ratios is the long-run covariance of the vector ``psi_t``
    divided by the number of observations (Lo 2002; Ledoit & Wolf 2008). Nothing is assumed about the
    distribution: for normal returns without serial correlation the diagonal is ``(1 + SR^2 / 2) / T``.
    The long-run covariance is a Newey-West one, which is positive semidefinite.

    Parameters
    ----------
    returns_matrix : returns (dates x trials). Only dates on which every trial has a return are used.
    lags : Newey-West lags. Default ``floor(4 (T / 100) ** (2 / 9))``; 0 ignores serial correlation.
    min_periods : fewest common dates accepted.

    Returns
    -------
    (pd.Series of per-period Sharpe ratios, pd.DataFrame of their covariance).
    """
    if not isinstance(returns_matrix, pd.DataFrame):
        raise TypeError("returns_matrix must be a DataFrame (dates x trials).")
    mat = returns_matrix.dropna(how="any")
    t_obs, k = mat.shape
    if k < 1:
        raise ValueError("returns_matrix has no columns.")
    if t_obs < max(int(min_periods), 3):
        raise ValueError(f"Only {t_obs} dates have a return for every trial; at least {max(int(min_periods), 3)} are needed.")
    r = mat.to_numpy(dtype=float)
    mean = r.mean(axis=0)
    std = r.std(axis=0, ddof=1)
    constant = (r.max(axis=0) - r.min(axis=0)) <= 0.0      # the standard deviation of a constant is rounding noise, not zero
    if constant.any():
        flat = [str(c) for c in mat.columns[constant]]
        raise ValueError(f"Trials with constant returns have no Sharpe ratio: {flat[:5]}.")
    sr = mean / std
    zs = (r - mean) / std
    psi = zs - 0.5 * sr * (zs ** 2 - 1.0)
    psi = psi - psi.mean(axis=0)
    n_lags = int(lags) if lags is not None else int(np.floor(4.0 * (t_obs / 100.0) ** (2.0 / 9.0)))
    if n_lags < 0:
        raise ValueError("lags must be non-negative.")
    n_lags = min(n_lags, t_obs - 2)
    lrv = psi.T @ psi / t_obs
    for j in range(1, n_lags + 1):
        gamma = psi[j:].T @ psi[:-j] / t_obs
        lrv += (1.0 - j / (n_lags + 1.0)) * (gamma + gamma.T)
    cov = lrv / t_obs
    cov = (cov + cov.T) / 2.0
    return pd.Series(sr, index=mat.columns, name="sharpe"), pd.DataFrame(cov, index=mat.columns, columns=mat.columns)


def sharpe_winner_inference(
    returns_matrix: pd.DataFrame,
    alpha: float = 0.05,
    ann_factor: float = 252,
    lags: Optional[int] = None,
    min_periods: int = 60,
    **kwargs: Any,
) -> pd.Series:
    """
    Selection-corrected Sharpe ratio of the best trial of a return matrix, in annual units.

    The Sharpe ratios and the covariance of their errors come from `sharpe_vector_covariance`, and
    `winner_inference` does the rest; ``null_value`` (annual Sharpe ratio) and the other arguments are
    passed on. The matrix must hold every trial that competed, on common dates.

    Returns the Series of `winner_inference` with every Sharpe ratio annualized, plus ``n_obs`` and
    ``runner_up`` (the trial with the second highest Sharpe ratio).
    """
    sr, cov = sharpe_vector_covariance(returns_matrix, lags=lags, min_periods=min_periods)
    scale = float(np.sqrt(ann_factor))
    out = winner_inference(sr * scale, cov * scale ** 2, alpha=alpha, **kwargs)
    out["n_obs"] = int(returns_matrix.dropna(how="any").shape[0])
    order = sr.sort_values(ascending=False)
    out["runner_up"] = order.index[1] if len(order) > 1 else None
    return out
