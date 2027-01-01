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
conditions on ``mu[w]`` lying in a projection interval of level ``1 - beta`` with ``beta = alpha / 10``
(the interval that is valid for every trial at once), which adds the truncation
``mu[w] +/- c_beta * sigma[w]``.
The hybrid interval is never longer than the projection interval, and close to the usual interval
when the winner is well separated. Its coverage is between ``1 - alpha`` and
``(1 - alpha) / (1 - beta)``, over repeated samples and not given the winner.

  - `winner_inference(estimates, covariance)`: for any vector of jointly normal estimates.
  - `sharpe_vector_covariance(returns_matrix)`: the Sharpe ratios of the columns and the covariance
    matrix of their estimation errors, robust to fat tails, skewness, correlation between trials and
    serial correlation of the returns (delta method on the influence functions; long-run covariance
    by Newey-West after an AR(1) filter per trial).
  - `sharpe_winner_inference(returns_matrix)`: the two together, in annual Sharpe ratio units. How far
    each rival's Sharpe ratio moves with the winner's is read from same-day returns, and from the
    long-run covariance for the rivals where the lags demonstrably matter (``dependence``).

Limits. The result is asymptotic (normal estimates with a known covariance; the covariance is
estimated here). It is about selection by the highest value among exactly the trials given: a winner
chosen by another rule, or among trials that were dropped from the matrix, is not covered. The
conditional test has little power when the first two trials are close (Pav 2019). The hybrid values
are bounded and valid over repeated selections; only the conditional values are valid given which
trial won, so for a trial that was very unlikely to win the hybrid interval can cover less than stated.
Serial correlation in volatility (clustering that lasts for months) is not covered by a handful of
lags: at annual Sharpe ratios of 2 and more on daily data the standard error is then 10% to 20% too
small. Short samples cost too: with 50 trials without an edge and 250 days the test at 5% refuses the
true value in 6% of samples with normal returns and 7% with fat tails (5% to 6% with the covariance
known), and the hybrid interval covers in 92% to 95%.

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
- Andrews, D. W. K., & Monahan, J. C. (1992). An Improved Heteroskedasticity and Autocorrelation
  Consistent Covariance Matrix Estimator. Econometrica 60(4), 953-966. (The filter before the
  Newey-West sum, and the limit of 0.97 on its coefficient.)
"""

import warnings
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
_COPY_TOL = 1e-6      # a rival whose difference to the winner has a variance below this share of the winner's is a copy
_MIN_TAIL_DRAWS = 50  # simulated draws beyond the projection quantile that the critical value must rest on
_MAX_SIMS = 5_000_000
_MAX_AR = 0.97        # limit on the coefficient of the AR(1) filter (Andrews & Monahan 1992)
_LAG_LEVEL = 0.05     # level, over all rivals together, of the test that lets a rival's long-run covariance with the winner in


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


def _truncated_normal_sf(x: float, mu: float, sigma: float, lower: float, upper: float) -> float:
    """P(xi >= x | lower <= xi <= upper) for xi ~ N(mu, sigma^2), accurate when it is very small."""
    if x <= lower:
        return 1.0
    if x >= upper:
        return 0.0
    a, b, z = (lower - mu) / sigma, (upper - mu) / sigma, (x - mu) / sigma
    den = _log_normal_mass(a, b)
    if not np.isfinite(den):
        return 0.0 if mu < lower else 1.0
    below = _log_normal_mass(a, z)
    above = _log_normal_mass(z, b)
    if above <= below:
        return float(min(1.0, np.exp(above - den)))
    return float(max(0.0, 1.0 - np.exp(below - den)))


def _solve_shift(target: float, a: float, b: float, half_width: Optional[float]) -> float:
    """
    The shift ``d = (mu - x) / sigma`` at which the truncated normal distribution function at the
    observed value equals ``target``, with the truncation points given in standard errors from the
    observed value: ``a = (lower - x) / sigma <= 0 <= b = (upper - x) / sigma``. Working in standard
    errors keeps the result independent of the unit and of the level of the estimates.

    ``half_width=None``: truncation to ``[a, b]`` (conditional inference). Otherwise the truncation is
    also to ``d +/- half_width`` (hybrid inference), and the root lies within ``+/- half_width``.
    """
    if half_width is None:
        def f(d: float) -> float:
            return _truncated_normal_cdf(0.0, d, 1.0, a, b) - target

        lo, hi, step = -8.0, 8.0, 8.0
        while f(lo) < 0.0:                        # the distribution function decreases in the mean
            step *= 4.0
            lo -= step
            if -lo > _MAX_SIGMAS:
                return -np.inf
        step = 8.0
        while f(hi) > 0.0:
            step *= 4.0
            hi += step
            if hi > _MAX_SIGMAS:
                return np.inf
        return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=500))

    def g(d: float) -> float:
        return _truncated_normal_cdf(0.0, d, 1.0, max(a, d - half_width), min(b, d + half_width)) - target

    lo, hi = -half_width, half_width
    # g(lo) = 1 - target > 0 and g(hi) = -target < 0, except when the observed value sits on a truncation
    # point up to rounding: the root is then the end of the range itself
    if g(lo) <= 0.0:
        return lo
    if g(hi) >= 0.0:
        return hi
    return float(brentq(g, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=500))


def _projection_critical_value(cov: np.ndarray, level: float, n_sims: int, random_state: Optional[int]) -> float:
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
    n_sims: int = 200_000,
    random_state: Optional[int] = 0,
) -> pd.Series:
    """
    Estimate and confidence intervals for the true value of the largest of several estimates.

    Parameters
    ----------
    estimates : the K estimates (Sharpe ratios, mean returns, information coefficients ...). The winner
        is the largest; missing values are not allowed.
    covariance : K x K covariance matrix of the estimation errors (not of the returns). It must be
        symmetric and positive semi-definite.
    alpha : one minus the confidence level of the intervals.
    beta : level of the projection interval inside the hybrid. Default ``alpha / 10``, the paper's.
        Because the default moves with ``alpha``, hybrid values computed at different ``alpha`` are
        comparable (and the intervals nested) only when ``beta`` is passed and held fixed.
    null_value : the conditional p-value tests "the true value of the winner is at most this".
    n_sims, random_state : simulation of the projection critical value. At least ``50 / beta`` draws are
        used whatever ``n_sims`` says, so that the quantile rests on 50 draws or more. At the defaults
        the critical value carries a simulation error of about 0.01, so the hybrid values move by up to a
        few hundredths of a standard error with ``random_state`` and with the order of the trials.
        ``random_state=None`` draws a new seed at every call.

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
      ``margin_se``: distance of the estimate from the nearer of the two truncation points, in standard
          errors. Below about 1 the correction is large, above about 3 it is negligible. It is not the
          gap to the runner-up: for a rival correlated with the winner the gap is divided by one minus
          the regression coefficient of the rival's estimate on the winner's;
      ``margin_trial``, ``margin_side``: the trial that sets that truncation point, and ``"below"`` or
          ``"above"``. Below is the ordinary case, a rival that would overtake the winner if the winner's
          estimate were lower, and the correction is downwards. Above happens when a rival's estimate
          moves more than one for one with the winner's (a noisier, highly correlated variant): the
          winner then wins only while its own estimate is low, and the correction is upwards;
      ``n_copies``: rivals treated as copies of the winner and left out of the race, because the variance
          of their difference to the winner is below a millionth of the winner's variance (the same
          trial stored twice, or with rounded returns). Conditioning on beating a copy would make the
          result depend on rounding noise;
      ``n_trials``.

    A tie for first place between trials that are not copies has no winner in the sense of the method.
    The values returned are then the limits of the method (conditional values infinite, hybrid values at
    a projection bound, p-value 1 or 0), with a warning that names the tied trial.
    """
    return _winner_inference(estimates, covariance, None, alpha, beta, null_value, n_sims, random_state)


def _winner_inference(
    estimates: Union[pd.Series, np.ndarray],
    covariance: Union[pd.DataFrame, np.ndarray],
    winner_column: Optional[np.ndarray],
    alpha: float = 0.05,
    beta: Optional[float] = None,
    null_value: float = 0.0,
    n_sims: int = 200_000,
    random_state: Optional[int] = 0,
) -> pd.Series:
    """
    `winner_inference`, with the covariances of the estimates with the winner's optionally given apart
    from the matrix (``winner_column``, in the order of the estimates; the winner's own entry is not
    used). The truncation points then come from that column; the winner's variance, the copies and the
    projection interval from the matrix.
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
    scale = float(np.abs(cov).max())
    if not np.allclose(cov, cov.T, rtol=1e-8, atol=1e-12 * scale):
        raise ValueError("covariance must be symmetric.")
    if scale > 0.0:
        eig = np.linalg.eigvalsh((cov + cov.T) / 2.0)
        if eig[0] < -1e-8 * max(float(eig[-1]), 0.0) or eig[-1] <= 0.0:
            raise ValueError("covariance must be positive semi-definite.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")
    beta = alpha / 10.0 if beta is None else float(beta)
    if not 0.0 < beta < alpha:
        raise ValueError("beta must be in (0, alpha).")
    null_value = float(null_value)
    if not np.isfinite(null_value):
        raise ValueError("null_value must be finite.")
    n_sims = int(n_sims)
    if n_sims < 1:
        raise ValueError("n_sims must be positive.")
    needed = int(np.ceil(_MIN_TAIL_DRAWS / beta))
    if needed > _MAX_SIMS:
        raise ValueError(f"beta = {beta:g} needs {needed} simulated draws for the projection critical value; "
                         f"use a beta of at least {_MIN_TAIL_DRAWS / _MAX_SIMS:g}.")
    n_sims = max(n_sims, needed)

    w = int(np.argmax(x))
    var_w = float(cov[w, w])
    if var_w <= 0.0:
        raise ValueError("The winner's estimate has zero variance.")
    sigma = float(np.sqrt(var_w))
    xw = float(x[w])

    column = cov[:, w]
    if winner_column is not None:
        column = np.asarray(winner_column, dtype=float).ravel()
        if column.shape != (k,) or not np.isfinite(column).all():
            raise ValueError("winner_column must hold one finite covariance per estimate.")

    # Proposition 1: the range of the winner's estimate in which it stays the largest
    z = x - column / var_w * xw
    gap = var_w - column
    tol = 1e-12 * var_w
    others = np.arange(k) != w
    copies = others & (var_w + np.diag(cov) - 2.0 * cov[:, w] <= _COPY_TOL * var_w)
    ratio = np.full(k, np.nan)
    ok = others & ~copies & (np.abs(gap) > tol)
    ratio[ok] = var_w * z[ok] / gap[ok]
    low_set = ok & (gap > tol)
    high_set = ok & (gap < -tol)
    low_trial = int(np.flatnonzero(low_set)[np.argmax(ratio[low_set])]) if low_set.any() else None
    high_trial = int(np.flatnonzero(high_set)[np.argmin(ratio[high_set])]) if high_set.any() else None
    lower = float(ratio[low_trial]) if low_trial is not None else -np.inf
    upper = float(ratio[high_trial]) if high_trial is not None else np.inf
    lower, upper = min(lower, xw), max(upper, xw)        # rounding only: the winner is inside by construction
    a, b = (lower - xw) / sigma, (upper - xw) / sigma    # truncation points in standard errors from the estimate

    def name(i: Optional[int]) -> Any:
        return None if i is None else (labels[i] if labels is not None else i)

    c_beta = _projection_critical_value(cov, 1.0 - beta, n_sims, None if random_state is None else int(random_state))
    half = c_beta * sigma
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    tail = (alpha - beta) / (2.0 * (1.0 - beta))
    tied_low, tied_high = a >= 0.0, b <= 0.0
    if tied_low or tied_high:
        rival = name(low_trial if tied_low else high_trial)
        warnings.warn(
            f"The largest estimate is tied with trial {rival!r}: there is no single winner, and the values returned "
            "are the limits of the method.", RuntimeWarning, stacklevel=2)
        if tied_low and tied_high:
            cond_mid = cond_low = cond_high = hyb_mid = hyb_low = hyb_high = p_value = np.nan
        elif tied_low:
            cond_mid = cond_low = cond_high = -np.inf
            hyb_mid = hyb_low = hyb_high = xw - half
            p_value = 1.0
        else:
            cond_mid = cond_low = cond_high = np.inf
            hyb_mid = hyb_low = hyb_high = xw + half
            p_value = 0.0
    else:
        cond_mid = xw + sigma * _solve_shift(0.5, a, b, None)
        cond_low = xw + sigma * _solve_shift(1.0 - alpha / 2.0, a, b, None)
        cond_high = xw + sigma * _solve_shift(alpha / 2.0, a, b, None)
        hyb_mid = xw + sigma * _solve_shift(0.5, a, b, c_beta)
        hyb_low = xw + sigma * _solve_shift(1.0 - tail, a, b, c_beta)
        hyb_high = xw + sigma * _solve_shift(tail, a, b, c_beta)
        p_value = _truncated_normal_sf(0.0, (null_value - xw) / sigma, 1.0, a, b)

    from_below = -a <= b
    out = {
        "winner": name(w),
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
        "margin_se": float(min(-a, b)),
        "margin_trial": name(low_trial if from_below else high_trial),
        "margin_side": None if (low_trial is None and high_trial is None) else ("below" if from_below else "above"),
        "n_copies": int(copies.sum()),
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
    prewhiten: bool = True,
) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Per-period Sharpe ratios of the columns and the covariance matrix of their estimation errors.

    The Sharpe ratio is a smooth function of the first two moments, so its estimation error is, to first
    order, the average of the influence function

        psi_t = z_t - (SR / 2) * (z_t ** 2 - 1),        z_t = (r_t - mean) / std,

    and the covariance of the vector of Sharpe ratios is the long-run covariance of the vector ``psi_t``
    divided by the number of observations (Lo 2002; Ledoit & Wolf 2008). Nothing is assumed about the
    distribution of a return: for normal returns without serial correlation the diagonal is
    ``(1 + SR^2 / 2) / T``. The long-run covariance is a Newey-West one, which is positive semidefinite.
    With ``prewhiten`` each influence function first goes through an AR(1) filter and the result is
    scaled back (Andrews & Monahan 1992), which recovers most of what a handful of lags misses when
    returns are serially correlated: with a first-order autocorrelation of 0.2 and 250 days the variance
    is 10% too low without the filter and 1% with it. Serial correlation in volatility that lasts longer
    than the lags is not recovered (see the module docstring).

    Parameters
    ----------
    returns_matrix : returns (dates x trials), in time order (the order is not used, and not checked,
        with ``lags=0``). Only dates on which every trial has a return are used. A trial whose returns are all zero (a rule that never traded) has a Sharpe ratio
        of exactly 0 with no estimation error; any other constant column is refused.
    lags : Newey-West lags. Default ``floor(4 (T / 100) ** (2 / 9))``; 0 ignores serial correlation
        (and the filter).
    min_periods : fewest common dates accepted.
    prewhiten : apply the AR(1) filter (coefficient limited to 0.97 in size).

    Returns
    -------
    (pd.Series of per-period Sharpe ratios, pd.DataFrame of their covariance).
    """
    columns, sr, psi, _ = _sharpe_influence(returns_matrix, min_periods)
    t_obs = psi.shape[0]
    n_lags = _number_of_lags(returns_matrix, lags, t_obs)
    cov = _long_run_covariance(psi, n_lags, prewhiten) / t_obs
    return pd.Series(sr, index=columns, name="sharpe"), pd.DataFrame(cov, index=columns, columns=columns)


def _sharpe_influence(returns_matrix: pd.DataFrame, min_periods: int) -> Tuple[pd.Index, np.ndarray, np.ndarray, np.ndarray]:
    """Labels, per-period Sharpe ratios, centred influence functions (T x K) on the common dates, and which trials are idle."""
    if not isinstance(returns_matrix, pd.DataFrame):
        raise TypeError("returns_matrix must be a DataFrame (dates x trials).")
    mat = returns_matrix.dropna(how="any")
    t_obs, k = mat.shape
    if k < 1:
        raise ValueError("returns_matrix has no columns.")
    if t_obs < max(int(min_periods), 3):
        raise ValueError(f"Only {t_obs} dates have a return for every trial; at least {max(int(min_periods), 3)} are needed.")
    r = mat.to_numpy(dtype=float)
    bad = ~np.isfinite(r).all(axis=0)
    if bad.any():
        raise ValueError(f"Trials with infinite returns: {[str(c) for c in mat.columns[bad]][:5]}.")
    mean = r.mean(axis=0)
    std = r.std(axis=0, ddof=1)
    constant = (r.max(axis=0) - r.min(axis=0)) <= 0.0      # the standard deviation of a constant is rounding noise, not zero
    idle = constant & (r[0] == 0.0)
    if (constant & ~idle).any():
        flat = [str(c) for c in mat.columns[constant & ~idle]]
        raise ValueError(f"Trials with constant returns have no Sharpe ratio: {flat[:5]}.")
    safe = np.where(idle, 1.0, std)
    sr = np.where(idle, 0.0, mean / safe)
    zs = (r - mean) / safe
    psi = zs - 0.5 * sr * (zs ** 2 - 1.0)
    psi = psi - psi.mean(axis=0)
    psi[:, idle] = 0.0
    return mat.columns, sr, psi, idle


def _number_of_lags(returns_matrix: pd.DataFrame, lags: Optional[int], t_obs: int) -> int:
    n_lags = int(lags) if lags is not None else int(np.floor(4.0 * (t_obs / 100.0) ** (2.0 / 9.0)))
    if n_lags < 0:
        raise ValueError("lags must be non-negative.")
    n_lags = min(n_lags, t_obs - 3)
    if n_lags > 0 and not returns_matrix.index.is_monotonic_increasing:
        raise ValueError("The index of returns_matrix must be in time order (sort_index()): the serial "
                         "correlation is read from the order of the rows. (lags=0 does not use the order.)")
    return n_lags


def _long_run_covariance(psi: np.ndarray, n_lags: int, prewhiten: bool) -> np.ndarray:
    """Newey-West long-run covariance of the columns of ``psi``, after an AR(1) filter per column when asked."""
    if n_lags > 0 and prewhiten:
        own = (psi[:-1] ** 2).sum(axis=0)
        phi = np.where(own > 0.0, (psi[1:] * psi[:-1]).sum(axis=0) / np.where(own > 0.0, own, 1.0), 0.0)
        phi = np.clip(phi, -_MAX_AR, _MAX_AR)
        resid = psi[1:] - phi * psi[:-1]
        resid = resid - resid.mean(axis=0)
        back = 1.0 / (1.0 - phi)
        lrv = _newey_west(resid, n_lags) * np.outer(back, back)
    else:
        lrv = _newey_west(psi, n_lags)
    return (lrv + lrv.T) / 2.0


def _newey_west(x: np.ndarray, n_lags: int) -> np.ndarray:
    """Long-run covariance of the columns of ``x`` (already centred) with Bartlett weights."""
    t_obs = x.shape[0]
    out = x.T @ x / t_obs
    for j in range(1, n_lags + 1):
        gamma = x[j:].T @ x[:-j] / t_obs
        out += (1.0 - j / (n_lags + 1.0)) * (gamma + gamma.T)
    return out




def _lag_part_statistics(psi: np.ndarray, w: int, n_lags: int) -> np.ndarray:
    """
    For each rival j of trial ``w``: how many standard errors from zero is the part that the lags add to
    the long-run covariance between the winner's influence function and its difference to the rival's,
    ``psi_w - psi_j``?

    That covariance is ``Sigma_ww - Sigma_wj``, whose sign decides on which side the rival bounds the
    winner. Its lag part is the weighted sum of the cross-autocovariances of ``psi_w`` and ``psi_w - psi_j``
    at lags 1 to ``n_lags``, in both directions. If neither series is related to the other's past, each
    term has variance ``(v_w v_d + c ** 2) / T`` (``v`` the variances, ``c`` the same-period covariance),
    and the terms are uncorrelated. Returns the absolute ratios (zero for the winner itself, for an exact
    copy of it, and for everyone without lags).
    """
    t_obs, k = psi.shape
    own = psi[:, w]
    diff = own[:, None] - psi
    v_w = float((own ** 2).mean())
    v_d = (diff ** 2).mean(axis=0)
    c = (own[:, None] * diff).mean(axis=0)
    lag_part = np.zeros(k)
    weights_squared = 0.0
    for j in range(1, n_lags + 1):
        weight = 1.0 - j / (n_lags + 1.0)
        lag_part += weight * ((own[j:, None] * diff[:-j]).sum(axis=0) + (diff[j:] * own[:-j, None]).sum(axis=0)) / t_obs
        weights_squared += weight ** 2
    se = np.sqrt(2.0 / t_obs * (v_w * v_d + c ** 2) * weights_squared)
    out = np.divide(np.abs(lag_part), se, out=np.zeros(k), where=se > 0.0)
    out[w] = 0.0
    return out


def sharpe_winner_inference(
    returns_matrix: pd.DataFrame,
    alpha: float = 0.05,
    ann_factor: float = 252,
    lags: Optional[int] = None,
    min_periods: int = 60,
    dependence: str = "auto",
    prewhiten: bool = True,
    idle: str = "drop",
    **kwargs: Any,
) -> pd.Series:
    """
    Selection-corrected Sharpe ratio of the best trial of a return matrix, in annual units.

    The Sharpe ratios and the covariance of their errors are those of `sharpe_vector_covariance`, and
    `winner_inference` does the rest; ``null_value`` (annual Sharpe ratio) and the other arguments are
    passed on. The matrix must hold every trial that competed, in time order.

    Parameters
    ----------
    dependence : how the error of a rival's Sharpe ratio is taken to move with the winner's. The winner's
        standard error is the long-run one under every setting. What differs is the covariance of each
        rival with the winner: if the rival's Sharpe ratio moves less than one for one with the winner's,
        it bounds the winner from below and the correction is downwards; if more, from above.
        ``"same_period"``: as the influence functions move within a period (the one-period matrix,
        scaled to the winner's long-run variance). Right for variants of one strategy, whose Sharpe
        ratios move almost one for one: the difference from one is then smaller than the noise of the
        lag terms. With 50 variants correlated 0.995 and 250 days, ``"long_run"`` puts a rival above
        the winner in nine samples of ten and moves the corrected estimate up by more than half a
        standard error in one of twenty; this setting in none.
        ``"long_run"``: every entry from the long-run covariance. Right when returns relate across
        days: trials that follow one another with a delay (markets that close at different hours, a
        rule and the same rule a day late), and trials that differ in serial correlation (a slow and a
        fast version of one signal). There ``"same_period"`` misreads how far a rival moves with the
        winner: the intervals keep their coverage, but given the kind of winner the corrected estimate
        is off (above the true value in 58% of samples for the slow winners and 25% for the fast ones,
        in a simulation with half the trials autocorrelated 0.4), and the test at 5% refuses a true
        value in 8% and 1% of samples.
        ``"auto"`` (default): rival by rival. Each rival starts from ``"same_period"``; the long-run
        covariance is used for a rival when its lag part is distinguishable from zero, at 5% over all
        rivals together. In simulation this gives the results of ``"same_period"`` for near-copies and
        those of ``"long_run"`` for delays and for different serial correlation. ``n_long_run`` in the
        result counts the rivals read from the long-run covariance.
    prewhiten, lags, min_periods : as in `sharpe_vector_covariance`.
    idle : what to do with a trial whose returns are zero on every common date (a rule that never
        traded). ``"drop"`` (default): it is left out of the race, and the result is the one without
        it; ``n_idle`` counts such trials. ``"zero"``: it competes with a Sharpe ratio of exactly zero
        and no error, so that the winner is corrected for having also beaten doing nothing, which is
        a stricter reading: the range in which the winner stays the winner then starts at zero or
        above. An error is raised when the idle trial is the best.

    Returns the Series of `winner_inference` with every Sharpe ratio annualized, plus ``n_obs``,
    ``n_idle``, ``n_long_run`` and ``runner_up`` (the trial with the second highest Sharpe ratio, which
    is not always the one that sets ``margin_se``: see ``margin_trial``).
    """
    if dependence not in {"auto", "same_period", "long_run"}:
        raise ValueError("dependence must be 'auto', 'same_period' or 'long_run'.")
    if idle not in {"drop", "zero"}:
        raise ValueError("idle must be 'drop' or 'zero'.")
    if not np.isfinite(ann_factor) or ann_factor <= 0.0:
        raise ValueError("ann_factor must be a positive number.")
    columns, sr, psi, is_idle = _sharpe_influence(returns_matrix, min_periods)
    t_obs = psi.shape[0]
    n_lags = _number_of_lags(returns_matrix, lags, t_obs)
    n_idle = int(is_idle.sum())
    if n_idle == len(columns):
        raise ValueError("Every trial has returns of zero throughout: there is no winner to correct.")
    if idle == "drop" and n_idle:
        columns, sr, psi, is_idle = columns[~is_idle], sr[~is_idle], psi[:, ~is_idle], is_idle[~is_idle]
    scale = float(np.sqrt(ann_factor))
    values = sr * scale
    w = int(np.argmax(values))              # on the values handed on, so that the two always name the same winner
    if is_idle[w]:
        raise ValueError(f"The best trial ({columns[w]!r}) has returns of zero throughout: no trial that traded has a "
                         "positive Sharpe ratio, and there is no winner to correct.")
    cov = _long_run_covariance(psi, n_lags, prewhiten) / t_obs
    column = None
    n_long_run = len(columns) - 1
    if dependence != "long_run" and n_lags > 0:
        long_run = cov
        same = psi.T @ psi / t_obs / t_obs
        cov = same * (long_run[w, w] / same[w, w])
        n_long_run = 0
        if dependence == "auto" and len(columns) > 1:
            # two-sided at _LAG_LEVEL over all rivals together (Bonferroni)
            use = _lag_part_statistics(psi, w, n_lags) > float(norm.ppf(1.0 - _LAG_LEVEL / (2.0 * (len(columns) - 1))))
            n_long_run = int(use.sum())
            if n_long_run:
                column = np.where(use, long_run[:, w], cov[:, w]) * scale ** 2
    out = _winner_inference(pd.Series(values, index=columns), pd.DataFrame(cov * scale ** 2, index=columns, columns=columns),
                            column, alpha=alpha, **kwargs)
    out["n_obs"] = int(t_obs)
    out["n_idle"] = n_idle
    out["n_long_run"] = n_long_run
    others = np.delete(np.arange(values.size), w)
    out["runner_up"] = columns[others[int(np.argmax(values[others]))]] if others.size else None
    return out
