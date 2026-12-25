"""
Sharpe ratio inference for non-normal, serially correlated returns in FactorLab:
    src/factorlab/research/sharpe_inference.py

The textbook standard error of a Sharpe ratio, sqrt((1 + SR^2 / 2) / T), assumes independent normal
returns. Strategy returns are neither: negative skewness and fat tails widen the sampling distribution,
and positive serial correlation (smoothed marks, trend following, overlapping holdings) widens it again.
This module implements the closed-form inference of Lopez de Prado, Lipton and Zoonekynd (2026), which
handles the three effects with one variance formula, and builds the tests practitioners need on top of it:

  - `sharpe_variance`: sampling variance of the Sharpe ratio with skewness, kurtosis and first-order
    autocorrelation.
  - `sharpe_psr`: Probabilistic Sharpe Ratio with the variance evaluated under the null hypothesis, and,
    for the best of several trials, the Deflated Sharpe Ratio built from the exact mean and variance of
    the maximum of the trials.
  - `sharpe_critical_value`, `sharpe_min_track_record`, `sharpe_power`: the Sharpe ratio a backtest has
    to exceed, how long a track record has to be, and the probability of detecting a true Sharpe ratio.
  - `planned_fdr`, `observed_fdr`, `fdr_critical_sharpe`: the probability that a "significant" strategy
    is a false positive given how rare true strategies are, before and after seeing the estimate.
  - `sharpe_inference`, `sharpe_inference_table`: all of the above from return series.

All Sharpe ratios taken and returned by the scalar functions are per period (not annualized) and
`kurtosis` is the raw fourth standardized moment (3 for a normal distribution). `sharpe_inference` and
`sharpe_inference_table` take and return annualized Sharpe ratios.

The variance formula. For returns that follow an AR(1) process with autocorrelation rho, skewness g3
and kurtosis g4, the delta method on the long-run covariance of (r, r^2) gives

    Var[SR_hat] = (a - b * g3 * SR + c * (g4 - 1) / 4 * SR^2) / T
    a = (1 + rho) / (1 - rho),  b = 1 + rho / (1 - rho) + rho^2 / (1 - rho^2),  c = (1 + rho^2) / (1 - rho^2)

With rho = 0 this is the Mertens (2002) / Opdyke (2007) formula used by the classic PSR, and with
g3 = 0, g4 = 3 as well it is the Lo (2002) formula (1 + SR^2 / 2) / T.

References
----------
- Lopez de Prado, M., Lipton, A., & Zoonekynd, V. (2026). Sharpe Ratio Inference: A New Standard for
  Decision Making and Reporting. Journal of Portfolio Management 52(6), 6-50.
  doi:10.3905/jpm.2026.1.837. (Variance with serial correlation, variance under the null, power,
  planned and observed false discovery rates.)
- Bailey, D. H., & Lopez de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. Journal of Risk 15(2).
- Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio. Journal of Portfolio
  Management 40(5).
- Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal 58(4).
- Mertens, E. (2002). Comments on Variance of the IID Estimator in Lo (2002). Working paper.
- Opdyke, J. D. (2007). Comparing Sharpe Ratios: So Where Are the p-Values? Journal of Asset
  Management 8(5).

The formulas were checked against the MIT-licensed `jsharpe` package (Jebel Quant Research), a Python
port of the paper's companion code. One deliberate difference: for equicorrelated trials the mean of
the maximum is scaled here by sqrt(1 - correlation), which is what the one-factor representation of
equicorrelated normals implies (and what simulation confirms); the port scales it by (1 - correlation).
"""

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

__all__ = [
    "sharpe_variance",
    "max_normal_moments",
    "sharpe_moments",
    "sharpe_psr",
    "sharpe_critical_value",
    "sharpe_min_track_record",
    "sharpe_power",
    "planned_fdr",
    "observed_fdr",
    "fdr_critical_sharpe",
    "sharpe_inference",
    "sharpe_inference_table",
]

_MAX_ABS_AUTOCORR = 0.95


# ---------------------------------------------------------------------------------------------------
# Variance of the Sharpe ratio estimator
# ---------------------------------------------------------------------------------------------------
def _check_moments(n_obs: float, kurtosis: float, autocorr: float) -> None:
    if not np.isfinite(n_obs) or n_obs <= 0:
        raise ValueError(f"n_obs must be positive, got {n_obs}.")
    if not np.isfinite(kurtosis) or kurtosis < 1.0:
        raise ValueError(f"kurtosis is the raw fourth standardized moment and cannot be below 1, got {kurtosis}.")
    if not np.isfinite(autocorr) or abs(autocorr) >= 1.0:
        raise ValueError(f"autocorr must lie strictly between -1 and 1, got {autocorr}.")


def sharpe_variance(
    sharpe: float,
    n_obs: float,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    autocorr: float = 0.0,
) -> float:
    """
    Sampling variance of the estimated per-period Sharpe ratio when the true per-period Sharpe ratio is
    `sharpe`, over `n_obs` periods, for returns with the given skewness, raw kurtosis (3 = normal) and
    first-order autocorrelation (AR(1) dependence).

    To test a null hypothesis, pass the Sharpe ratio of the null, not the estimate: the sampling
    distribution that matters for a p-value is the one under the null.
    """
    sr, t, g3, g4, rho = float(sharpe), float(n_obs), float(skew), float(kurtosis), float(autocorr)
    _check_moments(t, g4, rho)
    a = (1.0 + rho) / (1.0 - rho)
    b = 1.0 + rho / (1.0 - rho) + rho ** 2 / (1.0 - rho ** 2)
    c = (1.0 + rho ** 2) / (1.0 - rho ** 2)
    numerator = a - b * g3 * sr + c * (g4 - 1.0) / 4.0 * sr ** 2
    # The quadratic is positive for admissible moments (g4 >= 1 + g3^2); the floor guards estimated inputs
    return float(max(numerator, 1e-12) / t)


def max_normal_moments(n_trials: float, avg_correlation: float = 0.0) -> Tuple[float, float]:
    """
    Mean and variance of the maximum of `n_trials` standard normal variables with common pairwise
    correlation `avg_correlation` (0 = independent).

    `n_trials` may be fractional (an effective number of trials). The independent case is integrated
    numerically from the density n * phi(x) * Phi(x)^(n - 1); equicorrelated variables are
    sqrt(c) * Z0 + sqrt(1 - c) * Z_i, so their maximum has mean sqrt(1 - c) * E[max] and variance
    c + (1 - c) * Var[max].
    """
    n = float(n_trials)
    c = float(avg_correlation)
    if not np.isfinite(n) or n < 1.0:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}.")
    if not np.isfinite(c) or not (0.0 <= c <= 1.0):
        raise ValueError(f"avg_correlation must lie in [0, 1], got {avg_correlation}.")
    if n == 1.0:
        return 0.0, 1.0
    upper = max(8.0, float(np.sqrt(2.0 * np.log(n))) + 7.0)
    x = np.linspace(-9.0, upper, 20001)
    dens = n * norm.pdf(x) * np.exp((n - 1.0) * norm.logcdf(x))
    dx = x[1] - x[0]
    mass = float(np.sum(dens) * dx)
    mean = float(np.sum(x * dens) * dx / mass)
    var = float(np.sum((x - mean) ** 2 * dens) * dx / mass)
    return float(np.sqrt(1.0 - c) * mean), float(c + (1.0 - c) * var)


def sharpe_moments(returns: Union[pd.Series, np.ndarray]) -> Dict[str, float]:
    """
    Per-period Sharpe ratio, number of observations, skewness, raw kurtosis and first-order
    autocorrelation of a return series (missing and infinite values dropped). Moments are the plain
    sample moments; the autocorrelation is clipped to +/-0.95.
    """
    r = pd.Series(returns).astype(float).replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
    t = int(r.size)
    if t < 4:
        raise ValueError(f"Need at least 4 observations, got {t}.")
    mu = float(r.mean())
    d = r - mu
    m2 = float(np.mean(d ** 2))
    if m2 <= 1e-24:
        raise ValueError("The return series has zero variance.")
    sd = float(np.sqrt(m2 * t / (t - 1.0)))
    skew = float(np.mean(d ** 3) / m2 ** 1.5)
    kurt = float(np.mean(d ** 4) / m2 ** 2)
    rho = float(np.sum(d[1:] * d[:-1]) / np.sum(d ** 2))
    rho = float(np.clip(rho, -_MAX_ABS_AUTOCORR, _MAX_ABS_AUTOCORR))
    return {"sharpe": mu / sd, "n_obs": float(t), "skew": skew, "kurtosis": max(kurt, 1.0), "autocorr": rho}


# ---------------------------------------------------------------------------------------------------
# Tests of one Sharpe ratio, alone or as the best of several trials
# ---------------------------------------------------------------------------------------------------
def _null_location_scale(
    benchmark: float, n_obs: float, skew: float, kurtosis: float, autocorr: float, n_trials: float, avg_correlation: float
) -> Tuple[float, float]:
    """Mean and standard deviation of the (best) estimated Sharpe ratio when every trial's true Sharpe is `benchmark`."""
    sigma0 = float(np.sqrt(sharpe_variance(benchmark, n_obs, skew, kurtosis, autocorr)))
    m_mean, m_var = max_normal_moments(n_trials, avg_correlation)
    return float(benchmark + sigma0 * m_mean), float(sigma0 * np.sqrt(m_var))


def sharpe_psr(
    sharpe: float,
    n_obs: float,
    benchmark: float = 0.0,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    autocorr: float = 0.0,
    n_trials: float = 1.0,
    avg_correlation: float = 0.0,
) -> float:
    """
    Probabilistic Sharpe Ratio: one minus the p-value of H0 "the true Sharpe ratio is at most
    `benchmark`", with the standard error evaluated under the null.

    With `n_trials` > 1 the estimate is treated as the best of that many trials whose estimates have
    pairwise correlation `avg_correlation`: the null distribution becomes that of the maximum (mean
    shifted up by the expected maximum, variance scaled by the variance of the maximum), which is the
    Deflated Sharpe Ratio.
    """
    loc, scale = _null_location_scale(benchmark, n_obs, skew, kurtosis, autocorr, n_trials, avg_correlation)
    return float(norm.cdf((float(sharpe) - loc) / scale))


def sharpe_critical_value(
    n_obs: float,
    benchmark: float = 0.0,
    alpha: float = 0.05,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    autocorr: float = 0.0,
    n_trials: float = 1.0,
    avg_correlation: float = 0.0,
) -> float:
    """Smallest estimated per-period Sharpe ratio that rejects H0 "true Sharpe <= benchmark" at level `alpha` (one-sided)."""
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    loc, scale = _null_location_scale(benchmark, n_obs, skew, kurtosis, autocorr, n_trials, avg_correlation)
    return float(loc + norm.ppf(1.0 - float(alpha)) * scale)


def sharpe_min_track_record(
    sharpe: float,
    benchmark: float = 0.0,
    alpha: float = 0.05,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    autocorr: float = 0.0,
    n_trials: float = 1.0,
    avg_correlation: float = 0.0,
) -> float:
    """
    Minimum number of periods for an estimated per-period Sharpe ratio `sharpe` to reject
    H0 "true Sharpe <= benchmark" at level `alpha`; with `n_trials` > 1, as the best of that many trials.
    Infinite when the estimate does not exceed the benchmark, or when the test cannot reject at any length.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    gap = float(sharpe) - float(benchmark)
    if not np.isfinite(gap) or gap <= 0.0:
        return float("inf")
    unit_var = sharpe_variance(benchmark, 1.0, skew, kurtosis, autocorr)
    m_mean, m_var = max_normal_moments(n_trials, avg_correlation)
    # critical value at length T: benchmark + sqrt(unit_var / T) * (E[max] + z * sd[max])
    hurdle = m_mean + norm.ppf(1.0 - float(alpha)) * np.sqrt(m_var)
    if hurdle <= 0.0:
        return 0.0
    return float(unit_var * (hurdle / gap) ** 2)


def sharpe_power(
    alternative: float,
    n_obs: float,
    benchmark: float = 0.0,
    alpha: float = 0.05,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    autocorr: float = 0.0,
) -> float:
    """
    Probability that a strategy whose true per-period Sharpe ratio is `alternative` rejects
    H0 "true Sharpe <= benchmark" at level `alpha` over `n_obs` periods (1 minus the type II error).
    """
    critical = sharpe_critical_value(n_obs, benchmark, alpha, skew, kurtosis, autocorr)
    sigma1 = float(np.sqrt(sharpe_variance(alternative, n_obs, skew, kurtosis, autocorr)))
    return float(norm.sf((critical - float(alternative)) / sigma1))


# ---------------------------------------------------------------------------------------------------
# False discovery rates
# ---------------------------------------------------------------------------------------------------
def _check_prior(prior_h1: float) -> float:
    p1 = float(prior_h1)
    if not (0.0 < p1 < 1.0):
        raise ValueError(f"prior_h1 must lie strictly between 0 and 1, got {prior_h1}.")
    return p1


def planned_fdr(prior_h1: float, alpha: float, power: float) -> float:
    """
    Probability that a strategy is false given that it passed the test, before seeing its estimate:

        P[H0 | reject] = alpha * P[H0] / (alpha * P[H0] + power * P[H1])

    `prior_h1` is the share of tried strategies that truly have the alternative Sharpe ratio. With a 5%
    test, 50% power and one true strategy in twenty, about two discoveries in three are false.
    """
    p1 = _check_prior(prior_h1)
    a, pw = float(alpha), float(power)
    if not (0.0 < a < 1.0) or not (0.0 <= pw <= 1.0):
        raise ValueError("alpha must lie in (0, 1) and power in [0, 1].")
    return float(a * (1.0 - p1) / (a * (1.0 - p1) + pw * p1))


def observed_fdr(
    sharpe: float,
    n_obs: float,
    alternative: float,
    prior_h1: float,
    benchmark: float = 0.0,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    autocorr: float = 0.0,
) -> float:
    """
    Probability that the strategy is false given an estimate at least as large as the one observed:

        P[H0 | SR_hat >= sharpe] = p0 * P[H0] / (p0 * P[H0] + p1 * P[H1])

    where p0 and p1 are the probabilities of such an estimate when the true Sharpe ratio is `benchmark`
    (H0) and `alternative` (H1). Unlike `planned_fdr` it uses how far the estimate is from each hypothesis.
    """
    p1_prior = _check_prior(prior_h1)
    if not float(alternative) > float(benchmark):
        raise ValueError("alternative must exceed benchmark.")
    s0 = float(np.sqrt(sharpe_variance(benchmark, n_obs, skew, kurtosis, autocorr)))
    s1 = float(np.sqrt(sharpe_variance(alternative, n_obs, skew, kurtosis, autocorr)))
    p0 = float(norm.sf((float(sharpe) - float(benchmark)) / s0))
    p1 = float(norm.sf((float(sharpe) - float(alternative)) / s1))
    denom = p0 * (1.0 - p1_prior) + p1 * p1_prior
    return float(p0 * (1.0 - p1_prior) / denom) if denom > 0.0 else float("nan")


def fdr_critical_sharpe(
    q: float,
    n_obs: float,
    alternative: float,
    prior_h1: float,
    benchmark: float = 0.0,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    autocorr: float = 0.0,
) -> Dict[str, float]:
    """
    Critical per-period Sharpe ratio c such that P[H0 | SR_hat > c] = q, for a two-point prior
    (true Sharpe is `benchmark` with probability 1 - prior_h1 and `alternative` otherwise).

    Returns a dict with `critical_sharpe`, the implied test size `alpha` and `power`. The critical value
    is NaN when no threshold reaches the requested rate (possible when the estimate is much noisier
    under the null than under the alternative) and -inf when every threshold does.
    """
    p1_prior = _check_prior(prior_h1)
    if not (0.0 < float(q) < 1.0):
        raise ValueError(f"q must lie in (0, 1), got {q}.")
    sr0, sr1 = float(benchmark), float(alternative)
    if not sr1 > sr0:
        raise ValueError("alternative must exceed benchmark.")
    s0 = float(np.sqrt(sharpe_variance(sr0, n_obs, skew, kurtosis, autocorr)))
    s1 = float(np.sqrt(sharpe_variance(sr1, n_obs, skew, kurtosis, autocorr)))

    def gap(c: float) -> float:
        log_a = norm.logsf((c - sr0) / s0) + np.log(1.0 - p1_prior)
        log_b = norm.logsf((c - sr1) / s1) + np.log(p1_prior)
        return float(1.0 / (1.0 + np.exp(np.clip(log_b - log_a, -700.0, 700.0))) - float(q))

    lo, hi = sr0 - 12.0 * max(s0, s1), sr1 + 12.0 * max(s0, s1)
    g_lo, g_hi = gap(lo), gap(hi)
    if g_lo < 0.0:
        crit = float("-inf")
    elif g_lo * g_hi > 0.0:
        crit = float("nan")
    else:
        crit = float(brentq(gap, lo, hi, xtol=1e-12))
    if np.isfinite(crit):
        alpha = float(norm.sf((crit - sr0) / s0))
        power = float(norm.sf((crit - sr1) / s1))
    else:
        alpha, power = (1.0, 1.0) if crit == float("-inf") else (float("nan"), float("nan"))
    return {"critical_sharpe": crit, "alpha": alpha, "power": power}


# ---------------------------------------------------------------------------------------------------
# From return series
# ---------------------------------------------------------------------------------------------------
def sharpe_inference(
    returns: Union[pd.Series, np.ndarray],
    benchmark_sr: float = 0.0,
    alternative_sr: Optional[float] = None,
    prior_h1: Optional[float] = None,
    alpha: float = 0.05,
    n_trials: float = 1.0,
    avg_correlation: float = 0.0,
    ann_factor: float = 252,
    autocorr: Union[str, float] = "estimate",
) -> pd.Series:
    """
    Full Sharpe ratio report of one return series.

    Parameters
    ----------
    returns : per-period returns (excess returns if the Sharpe ratio is meant over cash).
    benchmark_sr : annualized Sharpe ratio of the null hypothesis.
    alternative_sr : annualized Sharpe ratio a true strategy is expected to have. Needed for the power
        and the false discovery rates.
    prior_h1 : share of tried strategies believed to be true, in (0, 1). Needed for the false discovery rates.
    alpha : one-sided test size.
    n_trials, avg_correlation : number of (effective) trials the series was selected from and the
        average correlation between them; see `sharpe_psr`.
    ann_factor : periods per year.
    autocorr : "estimate" (sample first-order autocorrelation) or a number (0.0 to ignore serial correlation).

    Returns
    -------
    pd.Series with: sharpe (annualized), n_obs, skew, kurtosis, autocorr, std_error (annualized, at the
    estimate), std_error_iid_normal (annualized, the textbook value), psr, dsr (equal to psr for one
    trial), p_value (of the deflated test), critical_sharpe (annualized) and min_track_record (periods),
    both for the deflated test, and, when the inputs allow, power, planned_fdr, observed_fdr (single
    trial: the prior already says how rare a true strategy is).
    """
    m = sharpe_moments(returns)
    if isinstance(autocorr, str):
        if autocorr != "estimate":
            raise ValueError("autocorr must be 'estimate' or a number.")
        rho = m["autocorr"]
    else:
        rho = float(autocorr)
    ann = float(np.sqrt(ann_factor))
    sr, t, g3, g4 = m["sharpe"], m["n_obs"], m["skew"], m["kurtosis"]
    sr0 = float(benchmark_sr) / ann

    out: Dict[str, Any] = {
        "sharpe": sr * ann,
        "n_obs": t,
        "skew": g3,
        "kurtosis": g4,
        "autocorr": rho,
        "std_error": float(np.sqrt(sharpe_variance(sr, t, g3, g4, rho))) * ann,
        "std_error_iid_normal": float(np.sqrt(sharpe_variance(sr, t))) * ann,
        "psr": sharpe_psr(sr, t, sr0, g3, g4, rho),
    }
    out["dsr"] = sharpe_psr(sr, t, sr0, g3, g4, rho, n_trials, avg_correlation)
    out["p_value"] = 1.0 - out["dsr"]
    out["critical_sharpe"] = sharpe_critical_value(t, sr0, alpha, g3, g4, rho, n_trials, avg_correlation) * ann
    out["min_track_record"] = sharpe_min_track_record(sr, sr0, alpha, g3, g4, rho, n_trials, avg_correlation)
    if alternative_sr is not None:
        sr1 = float(alternative_sr) / ann
        out["power"] = sharpe_power(sr1, t, sr0, alpha, g3, g4, rho)
        if prior_h1 is not None:
            out["planned_fdr"] = planned_fdr(prior_h1, alpha, out["power"])
            out["observed_fdr"] = observed_fdr(sr, t, sr1, prior_h1, sr0, g3, g4, rho)
    return pd.Series(out, name=getattr(returns, "name", None))


def sharpe_inference_table(returns_matrix: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
    """
    `sharpe_inference` for every column of a wide DataFrame of return series (one row per column).
    Columns with fewer than 4 observations or no variance give a row of NaN. Keyword arguments are
    passed to `sharpe_inference`; pass `n_trials` (for example the effective number of trials of the
    matrix) to deflate every row for the selection among the columns.
    """
    if not isinstance(returns_matrix, pd.DataFrame) or returns_matrix.shape[1] < 1:
        raise ValueError("returns_matrix must be a wide DataFrame with one column per series.")
    rows = {}
    for col in returns_matrix.columns:
        try:
            rows[col] = sharpe_inference(returns_matrix[col], **kwargs)
        except ValueError as exc:
            if "observations" not in str(exc) and "variance" not in str(exc):
                raise
            rows[col] = pd.Series(dtype=float)
    return pd.DataFrame(rows).T
