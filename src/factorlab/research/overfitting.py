"""
Selection-bias control for strategy research in FactorLab:
    src/factorlab/research/overfitting.py

Every backtest variant you try is a trial. The best of many trials has a high Sharpe ratio even when
none of them has any skill, so the statistics that correct for this (Deflated Sharpe Ratio, Probability
of Backtest Overfitting, Romano-Wolf stepdown) need the full set of trials, not a guessed count.

This module provides:
  - `TrialRegistry`: records the return series and configuration of every trial (optionally on disk)
    and computes the corrected statistics from what was actually tried.
  - `effective_n_trials`: the number of effectively independent trials among correlated ones.
  - `expected_max_sharpe`, `deflated_sharpe_table`: the False Strategy Theorem benchmark and the
    Deflated Sharpe Ratio of every trial. By default the benchmark is simulated from the correlation
    between trials instead of relying on a trial count.
  - `sharpe_difference_test`: is strategy A's Sharpe ratio really higher than strategy B's?

References
----------
- Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias,
  Backtest Overfitting and Non-Normality. Journal of Portfolio Management 40(5).
- Lopez de Prado, M., & Lewis, M. J. (2019). Detection of False Investment Strategies Using Unsupervised
  Learning Methods. Quantitative Finance 19(9).
- Lopez de Prado, M. (2020). Machine Learning for Asset Managers. Cambridge University Press. (ONC clustering.)
- Ledoit, O., & Wolf, M. (2008). Robust Performance Hypothesis Testing with the Sharpe Ratio.
  Journal of Empirical Finance 15(5).
- White, H. (2000). A Reality Check for Data Snooping. Econometrica 68(5).
"""

import hashlib
import json
import os
import warnings
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.stats import norm

_EULER_GAMMA = 0.5772156649015329
_MIN_CLEAR_SILHOUETTE = 0.15


# ---------------------------------------------------------------------------------------------------
# Expected maximum Sharpe ratio and effective number of trials
# ---------------------------------------------------------------------------------------------------
def expected_max_sharpe(n_trials: float, sr_std: float) -> float:
    """
    Expected maximum Sharpe ratio among `n_trials` independent trials with zero true Sharpe ratio and
    cross-trial Sharpe standard deviation `sr_std` (False Strategy Theorem, Bailey & Lopez de Prado 2014):

        E[max SR] = sr_std * ((1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e)))

    `sr_std` and the result share the same units (per period or annualized). Returns 0 for N <= 1.
    """
    n = float(n_trials)
    s = float(sr_std)
    if not np.isfinite(n) or not np.isfinite(s) or n <= 1.0 or s <= 0.0:
        return 0.0
    p1 = np.clip(1.0 - 1.0 / n, 1e-12, 1.0 - 1e-12)
    p2 = np.clip(1.0 - 1.0 / (n * np.e), 1e-12, 1.0 - 1e-12)
    return float(max(s * ((1.0 - _EULER_GAMMA) * norm.ppf(p1) + _EULER_GAMMA * norm.ppf(p2)), 0.0))


def _clean_matrix(returns_matrix: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(returns_matrix, pd.DataFrame) or returns_matrix.shape[1] < 1:
        raise ValueError("returns_matrix must be a wide DataFrame with one column per trial.")
    return returns_matrix.sort_index().astype(float).replace([np.inf, -np.inf], np.nan)


def _trial_correlation(mat: pd.DataFrame, min_periods: int) -> np.ndarray:
    """Pairwise-complete correlation; pairs without enough overlap are treated as uncorrelated."""
    corr = mat.corr(min_periods=int(min_periods)).to_numpy(dtype=float)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _expected_max_iid(n: float) -> float:
    """Expected maximum of n independent standard normals, for any real n >= 1 (numerical integration)."""
    n = float(n)
    if not np.isfinite(n) or n <= 1.0:
        return 0.0
    x = np.linspace(-8.0, max(8.0, float(np.sqrt(2.0 * np.log(n))) + 6.0), 6001)
    dens = n * norm.pdf(x) * np.exp((n - 1.0) * norm.logcdf(x))
    return float(trapezoid(x * dens, x))


def _independent_equivalent(target: float, m: int) -> float:
    """Number of independent trials (between 1 and m) whose expected maximum equals `target`."""
    if not np.isfinite(target) or target <= 0.0:
        return 1.0
    if target >= _expected_max_iid(m):
        return float(m)
    lo, hi = 1.0, float(m)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _expected_max_iid(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _null_expected_max(mat: pd.DataFrame, min_periods: int, n_sims: Optional[int], random_state: int):
    """
    Expected maximum of the estimated Sharpe ratios when no trial has skill, by Monte Carlo.

    With a true Sharpe ratio of zero, the per-period estimate of trial i is approximately N(0, 1 / (T_i - 1))
    whatever the skewness and kurtosis of its returns, and two estimates are correlated like the returns
    they come from, scaled by the share of dates the two trials have in common. The maximum of such a
    Gaussian vector has no closed form, so it is simulated (antithetic draws, fixed seed).

    Returns (expected maximum of the standardized estimates, expected maximum of the per-period estimates).
    """
    m = mat.shape[1]
    if m == 1:
        return 0.0, 0.0
    valid = mat.notna().to_numpy(dtype=float)
    t_i = valid.sum(axis=0)
    t_safe = np.maximum(t_i, 1.0)
    scale = 1.0 / np.sqrt(np.maximum(t_i - 1.0, 1.0))
    overlap = (valid.T @ valid) / np.sqrt(np.outer(t_safe, t_safe))
    r = _trial_correlation(mat, min_periods) * overlap
    np.fill_diagonal(r, 1.0)
    w, v = np.linalg.eigh(r)
    keep = w > 1e-10 * max(float(w.max()), 1e-300)
    load = v[:, keep] * np.sqrt(w[keep])
    norms = np.sqrt((load ** 2).sum(axis=1, keepdims=True))
    load = load / np.where(norms > 1e-12, norms, 1.0)  # unit variance after dropping negative eigenvalues

    n = int(n_sims) if n_sims is not None else int(np.clip(4_000_000 // m, 2_000, 20_000))
    if n < 100:
        raise ValueError("n_sims must be >= 100.")
    rng = np.random.default_rng(int(random_state))
    chunk = max(1, int(2_000_000 // m))
    tot_unit, tot_sr, done = 0.0, 0.0, 0
    while done < n:
        k = min(chunk, n - done)
        z = rng.standard_normal((k, load.shape[1])) @ load.T
        zs = z * scale
        tot_unit += float(z.max(axis=1).sum() - z.min(axis=1).sum())
        tot_sr += float(zs.max(axis=1).sum() - zs.min(axis=1).sum())
        done += k
    return tot_unit / (2.0 * n), tot_sr / (2.0 * n)


def _hierarchical_k_grid(m: int) -> List[int]:
    """Cluster counts scanned on the dendrogram: every K for moderate M, a thinning grid beyond 100."""
    if m - 1 <= 150:
        return list(range(2, m))
    sparse = np.unique(np.geomspace(101, m - 1, 50).astype(int))
    return sorted(set(range(2, 101)) | {int(k) for k in sparse})


def _onc_base(corr: np.ndarray, max_clusters: int, n_init: int, random_state: int):
    """
    Partition of the trials with the highest silhouette quality (mean / standard deviation of the
    silhouette coefficients), the selection rule of the base step of the Optimal Number of Clusters
    algorithm (Lopez de Prado & Lewis 2019). The features are the rows of the correlation-distance matrix.

    Candidates: K-means partitions for K = 2..max_clusters with `n_init` restarts (as in ONC), plus the Ward
    hierarchical partition for every K up to M - 1. The hierarchical scan costs one dendrogram and keeps
    the search complete when there are more clusters than `max_clusters`.
    Returns (labels, quality, mean_silhouette).
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist, squareform
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_samples

    m = corr.shape[0]
    x = np.sqrt(np.clip((1.0 - corr) / 2.0, 0.0, 1.0))
    cond = pdist(x)
    dist = squareform(cond)
    best = [None, -np.inf, np.nan]

    def _consider(labels: np.ndarray) -> None:
        n_lab = len(np.unique(labels))
        if n_lab < 2 or n_lab > m - 1:
            return
        silh = silhouette_samples(dist, labels, metric="precomputed")
        mean_s, sd_s = float(silh.mean()), float(silh.std())
        quality = mean_s / sd_s if sd_s > 1e-12 else (np.inf if mean_s > 1e-12 else -np.inf)
        if quality > best[1]:
            best[:] = [labels, quality, mean_s]

    k_max = min(int(max_clusters), m - 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for init in range(int(n_init)):
            for k in range(2, k_max + 1):
                _consider(KMeans(n_clusters=k, n_init=1, random_state=int(random_state) + 1000 * init + k).fit(x).labels_)
    if cond.size and float(cond.max()) > 1e-12:
        tree = linkage(cond, method="ward")
        for k in _hierarchical_k_grid(m):
            _consider(fcluster(tree, t=k, criterion="maxclust") - 1)
    return best[0], best[1], best[2]


def effective_n_trials(
    returns_matrix: pd.DataFrame,
    method: str = "mc",
    max_clusters: Optional[int] = None,
    n_init: int = 10,
    min_periods: int = 20,
    n_sims: Optional[int] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Estimates how many effectively independent trials a set of (correlated) backtests represents.

    Parameters
    ----------
    returns_matrix : pd.DataFrame
        Wide frame of per-period returns, one column per trial. Columns may cover different dates.
    method : {"mc", "onc", "avg_corr", "raw"}
        "mc" (default): the number of independent trials that would have the same expected maximum
            Sharpe ratio as these trials if none had skill. The expected maximum is simulated from the
            trial correlation matrix (see Notes), so no clustering or tuning is involved. N = M for
            independent trials and N = 1 for identical ones.
        "onc": number of clusters in the partition of the trial correlation matrix with the best
            silhouette quality, the base step of ONC clustering (Lopez de Prado & Lewis 2019). K-means
            partitions up to `max_clusters` and Ward hierarchical partitions for every K are compared;
            the recursive re-clustering of weak clusters is not applied.
        "avg_corr": N = rho + (1 - rho) * M with rho the average pairwise correlation (Bailey & Lopez de
            Prado 2014).
        "raw": N = M, every trial counted as independent.
    max_clusters : int, optional
        Largest number of clusters tried with K-means ("onc"). Default: min(M - 1, 25). Larger cluster
        counts are still covered by the hierarchical partitions.
    min_periods : int
        Common observations two trials need for their correlation to be used; below it they are treated
        as uncorrelated.
    n_sims : int, optional
        Monte Carlo draws for "mc". Default: between 2,000 and 20,000 depending on M.

    Returns
    -------
    dict with n_effective, n_trials, avg_correlation, method, clusters ({cluster_id: [column names]} for
    "onc", else None), silhouette (mean silhouette of the "onc" partition, else NaN) and
    expected_max_sharpe (per-period expected maximum Sharpe ratio of unskilled trials for "mc", else NaN).

    Notes
    -----
    "onc", "avg_corr" and "raw" were written for the Deflated Sharpe Ratio, where the trial count is
    combined with the dispersion of the Sharpe ratios across trials. `examples/trial_count_calibration.py`
    simulates unskilled trials with known correlation and compares each resulting benchmark with the best
    Sharpe ratio those trials realise on average (12 trial sets; normal returns over 750 bars and
    Student-t(4) returns over 250 bars). The benchmark was 0.99 to 1.07 times the realised value for "mc",
    0.98 to 1.11 for "raw", 0.53 to 1.05 for "avg_corr" (too lenient when all trials are highly correlated)
    and 0.11 to 0.93 for "onc" (too lenient when clusters are few or loose, because the best variant
    inside each cluster is itself selected, and when unrelated trials end up in one cluster). "mc" tests
    the same null as White's (2000) Reality Check, that no trial has a positive expected Sharpe ratio.
    """
    if method not in {"mc", "onc", "avg_corr", "raw"}:
        raise ValueError("method must be one of 'mc', 'onc', 'avg_corr', 'raw'.")
    mat = _clean_matrix(returns_matrix)
    m = mat.shape[1]
    corr = _trial_correlation(mat, min_periods)
    avg_rho = float((corr.sum() - m) / (m * (m - 1))) if m > 1 else 1.0
    n_avg = float(np.clip(avg_rho + (1.0 - avg_rho) * m, 1.0, m)) if m > 1 else 1.0
    out: Dict[str, Any] = {
        "n_trials": m, "avg_correlation": avg_rho, "clusters": None, "silhouette": np.nan, "expected_max_sharpe": np.nan,
    }

    if method == "mc":
        e_unit, e_sr = _null_expected_max(mat, min_periods, n_sims, random_state)
        out.update(
            n_effective=_independent_equivalent(e_unit, m),
            method="mc",
            expected_max_sharpe=float(e_sr),
            expected_max_z=float(e_unit),
        )
        return out
    if method == "raw" or m == 1:
        out.update(n_effective=float(m), method="raw")
        return out
    if method == "avg_corr" or m < 3:
        # Clustering needs at least 3 trials
        out.update(n_effective=n_avg, method="avg_corr")
        return out

    k_cap = min(m - 1, 25) if max_clusters is None else int(max_clusters)
    labels, _, mean_s = _onc_base(corr, k_cap, n_init, random_state)
    if labels is None:
        # No partition into >= 2 clusters exists: the trials are numerically identical
        out.update(n_effective=1.0, method="onc", clusters={0: list(mat.columns)})
        return out
    out["silhouette"] = float(mean_s)
    clusters = {int(c): [mat.columns[i] for i in np.where(labels == c)[0]] for c in np.unique(labels)}
    if mean_s < _MIN_CLEAR_SILHOUETTE:
        warnings.warn(
            f"effective_n_trials: no clear cluster structure among the {m} trials (mean silhouette {mean_s:.2f}), "
            f"so the {len(clusters)} clusters found by method='onc' are arbitrary and may understate the number of "
            "independent trials. Use method='mc'.",
            RuntimeWarning,
            stacklevel=2,
        )
    out.update(n_effective=float(len(clusters)), method="onc", clusters=clusters)
    return out


def _cluster_returns(mat: pd.DataFrame, clusters: Dict[int, List[Any]]) -> pd.DataFrame:
    """Inverse-variance weighted return series of each cluster (NaN-aware)."""
    out = {}
    for cid, cols in clusters.items():
        sub = mat[cols]
        var = sub.var(ddof=1).replace(0.0, np.nan)
        w = (1.0 / var).fillna(0.0)
        if float(w.sum()) <= 0.0:
            w = pd.Series(1.0, index=cols)
        num = sub.mul(w, axis=1).sum(axis=1, min_count=1)
        den = sub.notna().mul(w, axis=1).sum(axis=1)
        out[cid] = num / den.where(den > 0.0)
    return pd.DataFrame(out)


def _per_period_sharpe(mat: pd.DataFrame) -> pd.Series:
    sd = mat.std(ddof=1)
    return (mat.mean() / sd.where(sd > 1e-12)).astype(float)


def _psr(r: pd.Series, sr_star_per_period: float) -> float:
    """Probabilistic Sharpe Ratio of one return series against a per-period benchmark Sharpe ratio."""
    x = r.dropna().astype(float)
    t_obs = len(x)
    sd = float(x.std(ddof=1)) if t_obs > 2 else 0.0
    if t_obs < 3 or sd <= 1e-12:
        return np.nan
    sr = float(x.mean()) / sd
    g3 = float(x.skew())
    g4 = (float(x.kurt()) + 3.0) if t_obs >= 4 else 3.0
    denom_sq = 1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * sr ** 2
    if denom_sq <= 1e-12:
        return np.nan
    return float(norm.cdf((sr - sr_star_per_period) * np.sqrt(t_obs - 1.0) / np.sqrt(denom_sq)))


def deflated_sharpe_table(
    returns_matrix: pd.DataFrame,
    ann_factor: int = 252,
    method: str = "mc",
    **effective_kwargs: Any,
) -> pd.DataFrame:
    """
    Deflated Sharpe Ratio of every trial (Bailey & Lopez de Prado 2014): the probability that its true
    Sharpe ratio exceeds the Sharpe ratio the best of these trials would be expected to show if none of
    them had skill.
    """
    mat = _clean_matrix(returns_matrix)
    eff = effective_n_trials(mat, method=method, **effective_kwargs)
    sr_trials = _per_period_sharpe(mat)
    n_eff = float(eff["n_effective"])
    n_obs = mat.notna().sum().to_numpy(dtype=float)

    e_unit = float(eff.get("expected_max_z", 0.0))
    if eff["method"] == "mc":
        sr_star = float(eff["expected_max_sharpe"])
        sr_std = float(np.sqrt(np.mean(1.0 / np.maximum(n_obs - 1.0, 1.0))))
    else:
        if eff["method"] == "onc" and eff["clusters"] is not None and len(eff["clusters"]) >= 2:
            sr_basis = _per_period_sharpe(_cluster_returns(mat, eff["clusters"])).dropna()
        else:
            sr_basis = sr_trials.dropna()
        sr_var = float(sr_basis.var(ddof=1)) if len(sr_basis) >= 2 else np.nan
        if not np.isfinite(sr_var) or sr_var <= 1e-18:
            sr_var = 1.0 / (max(float(np.median(n_obs)), 3.0) - 1.0)
        sr_std = float(np.sqrt(sr_var))
        sr_star = expected_max_sharpe(n_eff, sr_std)

    rows = {}
    for col in mat.columns:
        r = mat[col]
        t_col = int(r.notna().sum())
        col_star = (e_unit / np.sqrt(max(t_col - 1.0, 1.0))) if eff["method"] == "mc" else sr_star
        rows[col] = {
            "n_obs": t_col,
            "sharpe": float(sr_trials[col] * np.sqrt(ann_factor)) if np.isfinite(sr_trials[col]) else np.nan,
            "psr": _psr(r, 0.0),
            "dsr": _psr(r, col_star),
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.attrs.update(
        n_trials=int(eff["n_trials"]),
        n_effective=n_eff,
        method=eff["method"],
        avg_correlation=float(eff["avg_correlation"]),
        sr_std=sr_std * float(np.sqrt(ann_factor)),
        expected_max_sharpe=sr_star * float(np.sqrt(ann_factor)),
    )
    return out


# ---------------------------------------------------------------------------------------------------
# Sharpe ratio difference test
# ---------------------------------------------------------------------------------------------------
def _sr_diff_and_gradient(a: np.ndarray, b: np.ndarray):
    mu_a, mu_b = float(a.mean()), float(b.mean())
    g_a, g_b = float(np.mean(a * a)), float(np.mean(b * b))
    var_a, var_b = g_a - mu_a ** 2, g_b - mu_b ** 2
    if var_a <= 1e-18 or var_b <= 1e-18:
        raise ValueError("Both return series need a positive variance.")
    sr_a, sr_b = mu_a / np.sqrt(var_a), mu_b / np.sqrt(var_b)
    grad = np.array([g_a / var_a ** 1.5, -g_b / var_b ** 1.5, -0.5 * mu_a / var_a ** 1.5, 0.5 * mu_b / var_b ** 1.5])
    y = np.column_stack([a - mu_a, b - mu_b, a * a - g_a, b * b - g_b])
    return sr_a, sr_b, grad, y


def sharpe_difference_test(
    returns_a: pd.Series,
    returns_b: pd.Series,
    method: str = "hac",
    ann_factor: int = 252,
    max_lags: Optional[int] = None,
    n_boot: int = 2000,
    block_size: Optional[int] = None,
    random_state: int = 42,
) -> Dict[str, float]:
    """
    Tests H0: the two strategies have the same Sharpe ratio (Ledoit & Wolf 2008), allowing for fat
    tails, serial correlation and correlation between the two return series.

    Parameters
    ----------
    method : {"hac", "bootstrap"}
        "hac": delta-method standard error from a heteroskedasticity- and autocorrelation-consistent
            covariance of the first and second moments. A Bartlett (Newey-West) kernel is used here
            instead of the prewhitened QS kernel of the paper.
        "bootstrap": studentized circular block bootstrap, the paper's recommendation for small samples
            and heavy tails.
    max_lags : int, optional
        HAC lags. Default: floor(4 * (T / 100) ** (2 / 9)).
    block_size : int, optional
        Bootstrap block length. Default: round(T ** (1 / 3)).

    Returns
    -------
    dict with sharpe_a, sharpe_b, difference (all annualized), std_error (annualized), z_stat,
    p_value (two-sided), n_obs, method.
    """
    if method not in {"hac", "bootstrap"}:
        raise ValueError("method must be 'hac' or 'bootstrap'.")
    pair = pd.concat([pd.Series(returns_a).rename("a"), pd.Series(returns_b).rename("b")], axis=1)
    pair = pair.astype(float).replace([np.inf, -np.inf], np.nan).dropna().sort_index()
    t_obs = len(pair)
    if t_obs < 20:
        raise ValueError(f"Need at least 20 aligned observations, got {t_obs}.")
    a, b = pair["a"].to_numpy(), pair["b"].to_numpy()
    sr_a, sr_b, grad, y = _sr_diff_and_gradient(a, b)
    diff = sr_a - sr_b

    lags = int(max_lags) if max_lags is not None else int(np.floor(4.0 * (t_obs / 100.0) ** (2.0 / 9.0)))
    lags = max(0, min(lags, t_obs - 2))
    psi = (y.T @ y) / t_obs
    for j in range(1, lags + 1):
        gamma_j = (y[j:].T @ y[:-j]) / t_obs
        psi += (1.0 - j / (lags + 1.0)) * (gamma_j + gamma_j.T)
    psi *= t_obs / (t_obs - 4.0)
    se = float(np.sqrt(max(float(grad @ psi @ grad), 0.0) / t_obs))
    tol = 1e-10 * (1.0 + abs(sr_a) + abs(sr_b))
    degenerate = se <= tol
    if degenerate and abs(diff) > tol:
        raise ValueError("The standard error of the Sharpe difference is zero although the Sharpe ratios differ.")
    # Identical or proportional series: the Sharpe ratios are equal by construction
    z = 0.0 if degenerate else diff / se

    if degenerate:
        diff, p_val = 0.0, 1.0
    elif method == "hac":
        p_val = float(2.0 * norm.sf(abs(z)))
    else:
        if int(n_boot) < 100:
            raise ValueError("n_boot must be >= 100.")
        blk = int(block_size) if block_size is not None else max(1, int(round(t_obs ** (1.0 / 3.0))))
        blk = max(1, min(blk, t_obs // 2))
        n_blocks = t_obs // blk
        rng = np.random.default_rng(int(random_state))
        offsets = np.arange(blk)
        exceed = 0
        d_obs = abs(z)
        for _ in range(int(n_boot)):
            starts = rng.integers(0, t_obs, size=n_blocks)
            idx = ((starts[:, None] + offsets[None, :]) % t_obs).ravel()
            try:
                sa, sb, g_star, y_star = _sr_diff_and_gradient(a[idx], b[idx])
            except ValueError:
                continue
            zeta = y_star.reshape(n_blocks, blk, 4).sum(axis=1) / np.sqrt(blk)
            psi_star = (zeta.T @ zeta) / n_blocks
            se_star = np.sqrt(max(float(g_star @ psi_star @ g_star), 0.0) / (n_blocks * blk))
            if se_star > 0.0 and abs((sa - sb) - diff) / se_star >= d_obs:
                exceed += 1
        p_val = float((exceed + 1) / (int(n_boot) + 1))

    ann = float(np.sqrt(ann_factor))
    return {
        "sharpe_a": float(sr_a * ann),
        "sharpe_b": float(sr_b * ann),
        "difference": float(diff * ann),
        "std_error": float(se * ann),
        "z_stat": float(z),
        "p_value": p_val,
        "n_obs": int(t_obs),
        "method": method,
    }


# ---------------------------------------------------------------------------------------------------
# Trial registry
# ---------------------------------------------------------------------------------------------------
# transform_id, target_id and feature_id are random per object, so they must not enter the fingerprint
_SKIP_ATTRS = {"transform_id", "target_id", "feature_id", "description", "estimators", "name"}
_PRIMITIVES = (bool, int, float, str, np.integer, np.floating)
_MAX_DEPTH = 2
_MAX_ITEMS = 32


def _jsonable(obj: Any) -> Any:
    """Converts parameters to JSON-safe, order-stable values so identical configurations hash identically."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple, set, frozenset)):
        seq = sorted(obj, key=str) if isinstance(obj, (set, frozenset)) else obj
        return [_jsonable(v) for v in seq]
    if isinstance(obj, (bool, str)) or obj is None:
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else str(obj)
    return str(obj)


def _describe_value(v: Any, depth: int) -> Any:
    """Stable description of one attribute value. Data is recorded as present, its content is not hashed."""
    if v is None or isinstance(v, _PRIMITIVES):
        return v
    if isinstance(v, (pd.DataFrame, pd.Series, pd.Index, np.ndarray)):
        return f"<{type(v).__name__}>"
    if isinstance(v, (date, datetime, timedelta, Path, Enum)):
        return str(v)
    if isinstance(v, (dict, list, tuple, set, frozenset)):
        if isinstance(v, dict):
            out: Any = {str(k): _describe_value(x, depth) for k, x in v.items()}
        else:
            items = sorted(v, key=str) if isinstance(v, (set, frozenset)) else v
            out = [_describe_value(x, depth) for x in items]
        if len(v) > _MAX_ITEMS:
            # Long containers (for example a ticker list) are summarised by length and content hash
            digest = hashlib.sha1(json.dumps(_jsonable(out), sort_keys=True).encode("utf-8")).hexdigest()[:8]
            return f"<{type(v).__name__} len={len(v)} {digest}>"
        return out
    if isinstance(v, type):
        return f"<class {v.__name__}>"
    if callable(v) and hasattr(v, "__qualname__"):
        return f"<function {v.__qualname__}>"
    if depth < _MAX_DEPTH:
        return _describe_obj(v, depth + 1)
    return f"<{type(v).__name__}>"


def _describe_obj(obj: Any, depth: int = 0) -> Any:
    """Class name plus public configuration attributes of a strategy component (nested up to `_MAX_DEPTH`)."""
    if obj is None:
        return None
    desc: Dict[str, Any] = {"class": type(obj).__name__}
    attrs: Optional[Dict[str, Any]] = None
    if callable(getattr(obj, "get_params", None)) and not type(obj).__module__.startswith("factorlab"):
        try:
            attrs = dict(obj.get_params(deep=False))  # scikit-learn style estimators
        except Exception:
            attrs = None
    if attrs is None:
        try:
            attrs = dict(vars(obj))
        except TypeError:
            return desc  # no instance dictionary: the class name is all there is to record
    for k, v in sorted(attrs.items(), key=lambda kv: str(kv[0])):
        k = str(k)
        if k.startswith("_") or k.endswith("_") or k in _SKIP_ATTRS:
            continue  # private state, fitted results (sklearn-style trailing underscore), volatile ids
        desc[k] = _describe_value(v, depth)
    return desc


def describe_backtest(engine: Any) -> Dict[str, Any]:
    """Configuration fingerprint of a `BacktestEngine` run: strategy, optimizer, costs, pipeline, execution options."""
    cfg = engine.config
    pipe = getattr(cfg, "data_pipeline", None)
    steps = getattr(pipe, "steps", None)
    pipe_desc = [[str(n), _describe_obj(t)] for n, t in steps] if isinstance(steps, list) else _describe_obj(pipe)
    cost = getattr(cfg, "cost_model", None)
    sub_models = getattr(cost, "models", None)
    cost_desc = [_describe_obj(m) for m in sub_models] if isinstance(sub_models, list) else _describe_obj(cost)
    engine_keys = ("initial_capital", "signal_lag", "fill", "max_stale_bars", "delisting_return", "max_participation",
                   "min_trade_notional", "refit_every", "fit_window")
    return _jsonable(
        {
            "strategy": getattr(cfg, "name", None),
            "rebal_freq": getattr(cfg, "rebal_freq", None),
            "optimizer": _describe_obj(getattr(cfg, "optimizer", None)),
            "cost_model": cost_desc,
            "pipeline": pipe_desc,
            "engine": {k: getattr(engine, k) for k in engine_keys if hasattr(engine, k)},
        }
    )


class TrialRegistry:
    """
    Records every backtest variant you try, so selection-bias statistics use the real trial set.

    Log every configuration you evaluate, including the ones you discard: the correction is only as
    honest as the record. A trial is identified by its name and parameters: re-running the same
    configuration with the same results (or on a longer sample) replaces the earlier entry instead of
    counting twice. If the same name and parameters come back with different returns, something the
    parameters do not show has changed, so the run is kept as a separate trial and a warning says so.

    Parameters
    ----------
    path : str or Path, optional
        Directory to persist the registry (`trials.json` plus one CSV of returns per trial). If the
        directory already holds a registry it is loaded. If None, the registry lives in memory only.
    ann_factor : int, default 252
        Periods per year of the logged return series.

    Examples
    --------
    >>> reg = TrialRegistry("research/momentum_study")
    >>> for lookback in (63, 126, 252):
    ...     engine = BacktestEngine(make_strategy(lookback), data, verbose=False, ann_factor=252)
    ...     engine.run_backtest()
    ...     reg.log_backtest(engine, params={"lookback": lookback})
    >>> reg.summary()          # Sharpe, PSR, DSR, Romano-Wolf p-value and BHY q-value per trial
    >>> reg.pbo()["pbo"]       # probability that the in-sample winner underperforms out of sample
    """

    def __init__(self, path: Optional[Union[str, Path]] = None, ann_factor: int = 252):
        if int(ann_factor) <= 0:
            raise ValueError("ann_factor must be positive.")
        self.path = Path(path) if path is not None else None
        self.ann_factor = int(ann_factor)
        self._meta: Dict[str, Dict[str, Any]] = {}
        self._returns: Dict[str, pd.Series] = {}
        self._warned_ann = False
        if self.path is not None and (self.path / "trials.json").exists():
            self._load()

    # -- persistence --------------------------------------------------------------------------------
    def _load(self) -> None:
        with open(self.path / "trials.json", "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        for tid, meta in sorted(payload.get("trials", {}).items(), key=lambda kv: kv[1].get("seq", 0)):
            f_ret = self.path / "returns" / f"{tid}.csv"
            if not f_ret.exists():
                warnings.warn(f"TrialRegistry: returns file missing for trial {tid}; skipping it.", RuntimeWarning)
                continue
            s = pd.read_csv(f_ret, index_col=0).iloc[:, 0].astype(float)
            if meta.get("datetime_index", True):
                s.index = pd.to_datetime(s.index)
            s.name = tid
            meta.setdefault("label_id", None)
            meta.setdefault("seq", 1 + max((int(m.get("seq", 0)) for m in self._meta.values()), default=0))
            self._meta[tid] = meta
            self._returns[tid] = s

    def _save(self, tid: Optional[str] = None) -> None:
        if self.path is None:
            return
        (self.path / "returns").mkdir(parents=True, exist_ok=True)
        if tid is not None:
            self._returns[tid].to_frame("ret").to_csv(self.path / "returns" / f"{tid}.csv")
        tmp = self.path / "trials.json.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"ann_factor": self.ann_factor, "trials": self._meta}, fh, indent=1, sort_keys=True)
        os.replace(tmp, self.path / "trials.json")

    # -- logging ------------------------------------------------------------------------------------
    @staticmethod
    def _digest(payload: str) -> str:
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

    @classmethod
    def _label_id(cls, name: str, params: Dict[str, Any]) -> Optional[str]:
        """Hash of the name and parameters, or None for a trial logged without either."""
        if not (name or params):
            return None
        return cls._digest(json.dumps({"name": name, "params": params}, sort_keys=True))

    @classmethod
    def _returns_id(cls, returns: pd.Series) -> str:
        return cls._digest(json.dumps([[str(i) for i in returns.index], [repr(float(v)) for v in returns.to_numpy()]]))

    @staticmethod
    def _same_results(old: pd.Series, new: pd.Series) -> bool:
        """True if two runs agree on their common dates and those cover at least half of the shorter run."""
        try:
            common = old.index.intersection(new.index)
        except TypeError:
            return False
        if len(common) == 0 or len(common) < 0.5 * min(len(old), len(new)):
            return False
        a, b = old.reindex(common).to_numpy(dtype=float), new.reindex(common).to_numpy(dtype=float)
        return bool(np.allclose(a, b, rtol=1e-9, atol=1e-12))

    def _resolve_id(self, name: str, params: Dict[str, Any], returns: pd.Series):
        """Returns (trial_id, label_id). See the class docstring for the identity rules."""
        label = self._label_id(name, params)
        if label is None:
            return self._returns_id(returns), None
        siblings = [t for t, m in self._meta.items() if m.get("label_id") == label]
        for tid in siblings:
            if self._same_results(self._returns[tid], returns):
                return tid, label
        if not siblings:
            return label, label
        warnings.warn(
            f"TrialRegistry: '{name or label}' was already logged with the same parameters but different returns. "
            "It is kept as a separate trial; pass `params` that tell the two runs apart.",
            RuntimeWarning,
            stacklevel=3,
        )
        return self._digest(f"{label}:{self._returns_id(returns)}"), label

    def log(
        self,
        returns: pd.Series,
        name: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
        notes: str = "",
    ) -> str:
        """
        Records one trial and returns its id.

        `returns` is the per-period net return series of the trial. `name` and `params` identify the
        configuration: logging the same pair again with the same returns on the common dates replaces
        the earlier entry, while different returns are recorded as a separate trial (with a warning).
        Without a name and parameters, the trial is identified by its return series.
        """
        if isinstance(returns, pd.DataFrame):
            if returns.shape[1] != 1:
                raise ValueError("returns must be a single return series.")
            returns = returns.iloc[:, 0]
        r = pd.Series(returns).astype(float).replace([np.inf, -np.inf], np.nan).dropna().sort_index()
        if len(r) < 3:
            raise ValueError("A trial needs at least 3 finite returns.")
        if r.index.has_duplicates:
            raise ValueError("returns has duplicate index entries.")
        p = _jsonable(dict(params) if params else {})
        nm = str(name) if name else ""
        tid, label = self._resolve_id(nm, p, r)
        prev = self._meta.get(tid)
        if prev is not None and len(r) < len(self._returns[tid]):
            r = self._returns[tid]  # the same run on a shorter sample: keep the longer record
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        sd = float(r.std(ddof=1))
        self._meta[tid] = {
            "trial_id": tid,
            "label_id": label,
            "seq": int(prev["seq"]) if prev else 1 + max((int(m.get("seq", 0)) for m in self._meta.values()), default=0),
            "name": nm or tid,
            "params": p,
            "tags": sorted(str(t) for t in (tags or [])),
            "notes": str(notes),
            "created_at": prev["created_at"] if prev else now,
            "updated_at": now,
            "runs": int(prev["runs"]) + 1 if prev else 1,
            "n_obs": int(len(r)),
            "start": str(r.index[0]),
            "end": str(r.index[-1]),
            "sharpe": float(r.mean() / sd * np.sqrt(self.ann_factor)) if sd > 1e-12 else float("nan"),
            "datetime_index": bool(isinstance(r.index, pd.DatetimeIndex)),
        }
        r.name = tid
        self._returns[tid] = r
        self._save(tid)
        return tid

    def log_backtest(
        self,
        engine: Any,
        name: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
        notes: str = "",
    ) -> str:
        """
        Records a finished `BacktestEngine` run. The engine configuration (strategy, optimizer, cost
        models, pipeline steps, execution options) is fingerprinted automatically and merged with
        `params`, which should hold the research choices the fingerprint cannot see (for example the
        factor definition or the universe).
        """
        res = getattr(engine, "results", None) or {}
        if "returns" not in res or len(res["returns"]) == 0:
            raise ValueError("Run engine.run_backtest() before logging it.")
        self._check_ann_factor(getattr(engine, "ann_factor", None))
        merged = {"backtest": describe_backtest(engine), **(dict(params) if params else {})}
        return self.log(res["returns"], name=name or getattr(engine.config, "name", None), params=merged, tags=tags, notes=notes)

    def _check_ann_factor(self, eng_ann: Optional[int]) -> None:
        if eng_ann is not None and int(eng_ann) != self.ann_factor and not self._warned_ann:
            self._warned_ann = True
            warnings.warn(
                f"TrialRegistry: the engine annualizes with {int(eng_ann)} periods per year and the registry with "
                f"{self.ann_factor}; registry statistics use {self.ann_factor}. This warning is shown once.",
                RuntimeWarning,
                stacklevel=3,
            )

    def log_cpcv(
        self,
        result: Any,
        name: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
        notes: str = "",
        which: str = "median",
    ) -> Union[str, List[str]]:
        """
        Records the outcome of `BacktestEngine.run_cpcv()` (a `CPCVResult`).

        which="median" (default) logs one trial: the path with the median Sharpe ratio. One configuration
        then counts as one trial, and its return series is a full out-of-sample backtest, so the Sharpe
        ratio, PSR and DSR of the registry mean the same as for a `run_backtest()` trial. The average of
        the path returns is deliberately not used: averaging imperfectly correlated paths lowers the
        volatility but not the mean, which would overstate the Sharpe ratio.

        which="all" logs every path as its own trial (named "<name> [path i]") and returns their ids.
        The trial count then includes the paths; with the default "mc" benchmark the Deflated Sharpe
        Ratio accounts for their high correlation and is only slightly stricter.

        The trial is identified by the engine fingerprint, the CPCV settings and `params`.
        """
        if which not in {"median", "all"}:
            raise ValueError("which must be 'median' or 'all'.")
        paths = getattr(result, "paths", None)
        if not isinstance(paths, pd.DataFrame) or paths.shape[1] == 0:
            raise ValueError("result must be the CPCVResult returned by BacktestEngine.run_cpcv().")
        self._check_ann_factor(getattr(result, "ann_factor", None))
        merged = {**dict(getattr(result, "fingerprint", {}) or {}), **(dict(params) if params else {})}
        nm = name or getattr(result, "name", None) or None
        if not dict(getattr(result, "config", {}) or {}).get("fitted", True):
            # Nothing was cross-validated: the single path is an ordinary backtest and is logged as one
            return self.log(paths.iloc[:, 0], name=nm, params=merged, tags=tags, notes=notes)
        all_tags = sorted({str(t) for t in (tags or [])} | {"cpcv"})
        stats = result.summary()
        dist = (
            f"CPCV, {int(stats['n_paths'])} paths from {int(stats['n_fits'])} fits: path Sharpe mean "
            f"{stats['sharpe_mean']:.2f}, std {stats['sharpe_std']:.2f}, min {stats['sharpe_min']:.2f}, "
            f"max {stats['sharpe_max']:.2f}."
        )
        if which == "median":
            pid = result.representative_path
            text = f"{notes} {dist} Logged path {pid} (median Sharpe).".strip()
            return self.log(paths[pid], name=nm, params=merged, tags=all_tags, notes=text)
        ids = []
        for pid in paths.columns:
            ids.append(
                self.log(
                    paths[pid],
                    name=f"{nm or 'cpcv'} [path {pid}]",
                    params={**merged, "cpcv_path": int(pid)},
                    tags=all_tags,
                    notes=f"{notes} {dist}".strip(),
                )
            )
        return ids

    def remove(self, trial_id: str) -> None:
        """Deletes a trial. Only remove entries logged by mistake: dropping losers defeats the purpose."""
        if trial_id not in self._meta:
            raise KeyError(trial_id)
        del self._meta[trial_id], self._returns[trial_id]
        if self.path is not None:
            f_ret = self.path / "returns" / f"{trial_id}.csv"
            if f_ret.exists():
                f_ret.unlink()
        self._save()

    # -- access -------------------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._meta)

    def __contains__(self, trial_id: str) -> bool:
        return trial_id in self._meta

    @property
    def n_trials(self) -> int:
        return len(self._meta)

    @property
    def trials(self) -> pd.DataFrame:
        """Metadata of every trial (one row per trial, oldest first)."""
        cols = ["name", "n_obs", "start", "end", "sharpe", "runs", "tags", "params", "created_at", "updated_at"]
        if not self._meta:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame.from_dict(self._meta, orient="index")
        return df.sort_values("seq", kind="stable")[cols]

    def returns_matrix(self, how: str = "outer") -> pd.DataFrame:
        """Wide frame of trial returns (columns are trial ids). `how="inner"` keeps only common dates."""
        if how not in {"outer", "inner"}:
            raise ValueError("how must be 'outer' or 'inner'.")
        if not self._returns:
            return pd.DataFrame()
        ids = sorted(self._returns, key=lambda t: self._meta[t].get("seq", 0))  # logging order, also after a reload
        mat = pd.concat([self._returns[t] for t in ids], axis=1, sort=True)
        return mat.dropna(how="any") if how == "inner" else mat

    def best(self) -> str:
        """Id of the trial with the highest Sharpe ratio."""
        if not self._meta:
            raise ValueError("The registry is empty.")
        return max(self._meta, key=lambda t: (-np.inf if not np.isfinite(self._meta[t]["sharpe"]) else self._meta[t]["sharpe"]))

    # -- statistics ---------------------------------------------------------------------------------
    def _require(self, n: int) -> None:
        if len(self) < n:
            raise ValueError(f"Need at least {n} logged trial(s), have {len(self)}.")

    def effective_n_trials(self, method: str = "mc", **kwargs: Any) -> Dict[str, Any]:
        """Effective number of independent trials. See `effective_n_trials`."""
        self._require(1)
        return effective_n_trials(self.returns_matrix(), method=method, **kwargs)

    def deflated_sharpe(self, method: str = "mc", **kwargs: Any) -> pd.DataFrame:
        """Deflated Sharpe Ratio of every trial given everything that was tried. See `deflated_sharpe_table`."""
        self._require(1)
        return deflated_sharpe_table(self.returns_matrix(), ann_factor=self.ann_factor, method=method, **kwargs)

    def pbo(self, n_splits: int = 8, **kwargs: Any) -> Dict[str, Any]:
        """Probability of Backtest Overfitting (CSCV) across the logged trials, on their common dates."""
        from factorlab.research.sota import probability_of_backtest_overfitting

        self._require(2)
        return probability_of_backtest_overfitting(
            self.returns_matrix("inner"), n_splits=n_splits, ann_factor=self.ann_factor, **kwargs
        )

    def multiple_testing(self, **kwargs: Any) -> pd.DataFrame:
        """Romano-Wolf stepdown p-values and BHY q-values across the logged trials."""
        from factorlab.research.sota import romano_wolf_stepdown

        self._require(1)
        outer = self.returns_matrix("outer")
        inner = outer.dropna(how="any")
        if len(inner) >= 8 and len(inner) >= 0.5 * len(outer):
            return romano_wolf_stepdown(inner, ann_factor=self.ann_factor, **kwargs)
        return romano_wolf_stepdown(outer, ann_factor=self.ann_factor, allow_missing=True, **kwargs)

    def sharpe_inference(self, deflate: bool = True, **kwargs: Any) -> pd.DataFrame:
        """
        Sharpe ratio report of every trial allowing for skewness, fat tails and serial correlation
        (standard error, PSR, critical Sharpe ratio, minimum track record, and with `alternative_sr` and
        `prior_h1` the power and false discovery rates). See `factorlab.research.sharpe_statistics`.

        With `deflate` (default) the `dsr`, `p_value`, `critical_sharpe` and `min_track_record` columns
        treat each trial as the best of all the trials logged, with the average pairwise correlation of
        their returns (floored at zero), unless `n_trials` or `avg_correlation` is passed. The count is
        the number of trials and not an effective number of independent ones: correlated trials have a
        lower expected maximum but a wider one, and a test that only lowers the count rejects too often.
        """
        from factorlab.research.sharpe_statistics import sharpe_inference_table

        self._require(1)
        mat = self.returns_matrix()
        if deflate and "n_trials" not in kwargs and "avg_correlation" not in kwargs and mat.shape[1] > 1:
            avg_rho = float(effective_n_trials(mat, method="raw")["avg_correlation"])
            kwargs["n_trials"] = float(mat.shape[1])
            kwargs["avg_correlation"] = float(np.clip(avg_rho, 0.0, 1.0)) if np.isfinite(avg_rho) else 0.0
        return sharpe_inference_table(mat, ann_factor=self.ann_factor, **kwargs)

    def winner_inference(self, **kwargs: Any) -> pd.Series:
        """
        Estimate and confidence interval of the annual Sharpe ratio of the best trial, corrected for
        having been picked as the best of the trials logged. It answers "what is the winner worth", where
        `deflated_sharpe` and `multiple_testing` answer "does it beat zero". Read the `hybrid_` values
        (bounded, and valid over repeated selections; the `conditional_` values are the ones valid given
        which trial won, and can be infinite in a close race), and `margin_se` for how much of a
        correction there is: the distance, in standard errors, to the point at which the winner would
        lose first place, set by the trial `margin_trial`. See `factorlab.research.selection_inference`.

        Only the dates on which every trial has a return are used, so one short trial shortens the
        sample for all, and the winner on those dates need not be `best()`. ``common_share`` in the
        result is the number of rows used over the length of the longest trial; below one half a warning
        names the shortest trial, and another warning says when the winner is not `best()`. A trial
        whose returns are zero throughout has no Sharpe ratio: as for `best()` it is not a candidate,
        and ``n_idle`` counts such trials (``idle="zero"`` lets it compete at exactly zero instead).
        Keyword arguments go to `sharpe_winner_inference`.
        """
        from factorlab.research.selection_inference import sharpe_winner_inference

        self._require(2)
        inner = self.returns_matrix("inner")
        lengths = {t: int(r.notna().sum()) for t, r in self._returns.items()}
        longest = max(lengths.values())
        shortest = min(lengths, key=lengths.get)

        def label(trial: str) -> str:
            name = self._meta[trial].get("name")
            return f"{name!r} ({trial})" if name else repr(trial)

        share = len(inner) / longest if longest else 0.0
        if share < 0.5:
            warnings.warn(
                f"Only {len(inner)} dates are common to all trials, against {longest} for the longest: the shortest "
                f"trial, {label(shortest)}, has {lengths[shortest]}. The result describes that window only.",
                RuntimeWarning, stacklevel=2)
        try:
            out = sharpe_winner_inference(inner, ann_factor=self.ann_factor, **kwargs)
        except ValueError as exc:
            message = str(exc)
            for trial in inner.columns:                      # the message names trials by id: add their names
                message = message.replace(f"'{trial}'", label(trial))
            raise ValueError(message) from None
        for key in ("winner", "runner_up", "margin_trial"):
            out[key + "_name"] = self._meta[out[key]]["name"] if out[key] in self._meta else None
        out["common_share"] = float(share)
        if out["winner"] != self.best():
            warnings.warn(
                f"On the common dates the best trial is {label(out['winner'])}, not {label(self.best())}, which "
                "best() names on each trial's own dates.", RuntimeWarning, stacklevel=2)
        return out

    def shrunk_sharpe(self, **kwargs: Any) -> pd.DataFrame:
        """
        Expected out-of-sample Sharpe ratio of every trial after removing selection luck (empirical-Bayes
        shrinkage of the trials' t-statistics). See `factorlab.research.data_snooping.empirical_bayes_sharpe`.
        """
        from factorlab.research.data_snooping import empirical_bayes_sharpe

        self._require(5)
        return empirical_bayes_sharpe(self.returns_matrix(), ann_factor=self.ann_factor, **kwargs)

    def rademacher(self, **kwargs: Any) -> pd.DataFrame:
        """
        Rademacher Anti-Serum lower bounds on the Sharpe ratio of every trial, on the trials' common dates.
        See `factorlab.research.data_snooping.rademacher_antiserum`.
        """
        from factorlab.research.data_snooping import rademacher_antiserum

        self._require(1)
        return rademacher_antiserum(self.returns_matrix("inner"), kind="sharpe", ann_factor=self.ann_factor, **kwargs)

    def simultaneous_bounds(self, **kwargs: Any) -> pd.DataFrame:
        """
        Lower bounds on the Sharpe ratio of every trial that hold for all trials logged at once, from the distribution
        of the largest error. Trials may cover different dates. The usable version of :meth:`rademacher`.
        See `factorlab.research.data_snooping.simultaneous_bounds`.
        """
        from factorlab.research.data_snooping import simultaneous_bounds

        self._require(1)
        return simultaneous_bounds(self.returns_matrix(), kind="sharpe", ann_factor=self.ann_factor, **kwargs)

    def summary(self, method: str = "mc", n_boot: int = 500, random_state: int = 42) -> pd.DataFrame:
        """
        One row per trial, best Sharpe first: name, n_obs, sharpe, psr, dsr, p_val_romano_wolf,
        q_val_bhy_hlz. `DataFrame.attrs` carries n_trials, n_effective, method, expected_max_sharpe and
        pbo (NaN when it cannot be computed, for example with a single trial or too few common dates).
        """
        self._require(1)
        dsr = self.deflated_sharpe(method=method)
        out = dsr.copy()
        out.insert(0, "name", [self._meta[t]["name"] for t in out.index])
        out["p_val_romano_wolf"] = np.nan
        out["q_val_bhy_hlz"] = np.nan
        pbo_val = np.nan
        try:
            mt = self.multiple_testing(n_boot=n_boot, random_state=random_state)
            out.loc[mt.index, "p_val_romano_wolf"] = mt["p_val_romano_wolf"]
            out.loc[mt.index, "q_val_bhy_hlz"] = mt["q_val_bhy_hlz"]
        except ValueError as exc:
            warnings.warn(f"TrialRegistry.summary: multiple-testing p-values not computed ({exc}).", RuntimeWarning)
        if len(self) >= 2:
            try:
                pbo_val = float(self.pbo()["pbo"])
            except ValueError as exc:
                warnings.warn(f"TrialRegistry.summary: PBO not computed ({exc}).", RuntimeWarning)
        out = out.sort_values("sharpe", ascending=False, kind="stable")
        out.index.name = "trial_id"
        out.attrs.update(dsr.attrs)
        out.attrs["pbo"] = pbo_val
        return out


# ---------------------------------------------------------------------------------------------------
# Attribution-based residual decomposition & overfitting detection (Bilokon 2025)
# ---------------------------------------------------------------------------------------------------
def residual_attribution_overfitting(
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray],
    X_test: Union[pd.DataFrame, np.ndarray],
    y_test: Union[pd.Series, np.ndarray],
    ridge: float = 0.0,
    inflation_threshold: float = 1.25,
) -> pd.DataFrame:
    """
    Feature-level residual decomposition, out-of-sample error inflation and shrinkage weights for
    linear predictive models (Bilokon 2025, "Attribution-Based Residual Decomposition and Overfitting
    Detection in Linear Regression").

    Given training data ``(X_train, y_train)`` and out-of-sample validation data ``(X_test, y_test)``:

    1. Fits the centered linear / ridge regression ``beta = (X'X + ridge * n * I)^-1 X'y``.
    2. Decomposes each observation's prediction error ``e_t = y_t - y_hat_t`` across features in
       proportion to their active signal leverage ``|x_{t,j} * beta_j| / sum_k |x_{t,k} * beta_k|``
       (exact additive decomposition ``sum_j e_{t,j} = e_t`` wherever ``y_hat_t != intercept``), and
       also evaluates the exact leave-one-feature-out marginal MSE degradation
       ``oos_mse_harm_j = MSE_oos(full) - MSE_oos(without j)`` (positive when keeping ``beta_j``
       increases out-of-sample squared error).
    3. Computes the residual-variance inflation ratio ``Var_oos(e_j) / Var_is(e_j)`` and an optimal
       feature-level post-shrinkage multiplier ``shrinkage_weight in [0, 1]`` that downweights
       coefficients whose residual attribution inflates out of sample.

    Returns
    -------
    pd.DataFrame indexed by feature name with columns ``coef``, ``is_signal_var``, ``is_residual_var``,
    ``oos_residual_var``, ``residual_var_inflation``, ``oos_mse_harm``, ``shrinkage_weight``,
    ``shrunk_coef`` and ``overfit`` (bool). ``.attrs`` records ``is_r2``, ``oos_r2`` and
    ``oos_r2_shrunk``.
    """
    lam = float(ridge)
    thresh = float(inflation_threshold)
    if not (np.isfinite(lam) and lam >= 0.0):
        raise ValueError(f"ridge must be >= 0, got {ridge}.")
    if not (np.isfinite(thresh) and thresh > 1.0):
        raise ValueError(f"inflation_threshold must exceed 1.0, got {inflation_threshold}.")

    if isinstance(X_train, pd.DataFrame):
        feat_names = list(X_train.columns)
        x_tr_raw = X_train.to_numpy(dtype=float)
    else:
        x_tr_raw = np.asarray(X_train, dtype=float)
        if x_tr_raw.ndim != 2:
            raise ValueError("X_train must be 2-dimensional.")
        feat_names = [f"f_{j}" for j in range(x_tr_raw.shape[1])]

    x_te_raw = X_test[feat_names].to_numpy(dtype=float) if isinstance(X_test, pd.DataFrame) else np.asarray(X_test, dtype=float)
    y_tr_raw = np.asarray(y_train, dtype=float).ravel()
    y_te_raw = np.asarray(y_test, dtype=float).ravel()

    if x_tr_raw.ndim != 2 or x_te_raw.ndim != 2 or x_tr_raw.shape[1] != x_te_raw.shape[1] or x_tr_raw.shape[1] < 1:
        raise ValueError("X_train and X_test must be 2D matrices with the same non-zero number of columns.")
    if x_tr_raw.shape[0] != y_tr_raw.size or x_te_raw.shape[0] != y_te_raw.size:
        raise ValueError("Row counts of X and y must match in both train and test.")

    ok_tr = np.isfinite(x_tr_raw).all(axis=1) & np.isfinite(y_tr_raw)
    ok_te = np.isfinite(x_te_raw).all(axis=1) & np.isfinite(y_te_raw)
    x_tr, y_tr = x_tr_raw[ok_tr], y_tr_raw[ok_tr]
    x_te, y_te = x_te_raw[ok_te], y_te_raw[ok_te]
    n_tr, p = x_tr.shape
    n_te = x_te.shape[0]
    if n_tr < max(10, p + 2 if lam == 0.0 else 10) or n_te < 10:
        raise ValueError("Insufficient clean rows in train or test split for residual attribution.")

    x_mean = x_tr.mean(axis=0)
    y_mean = float(y_tr.mean())
    xc_tr = x_tr - x_mean[None, :]
    yc_tr = y_tr - y_mean
    xc_te = x_te - x_mean[None, :]
    yc_te = y_te - y_mean

    gram = (xc_tr.T @ xc_tr) / n_tr + lam * np.eye(p)
    rhs = (xc_tr.T @ yc_tr) / n_tr
    beta = np.linalg.solve(gram, rhs)

    contrib_tr = xc_tr * beta[None, :]
    contrib_te = xc_te * beta[None, :]
    pred_tr = contrib_tr.sum(axis=1)
    pred_te = contrib_te.sum(axis=1)
    err_tr = yc_tr - pred_tr
    err_te = yc_te - pred_te

    # Exact additive error attribution proportional to active feature contribution |x_{t,j} * beta_j|
    abs_tr = np.abs(contrib_tr)
    denom_tr = abs_tr.sum(axis=1, keepdims=True)
    shares_tr = np.where(denom_tr > 1e-15, abs_tr / np.where(denom_tr > 1e-15, denom_tr, 1.0), 1.0 / p)
    e_attr_tr = shares_tr * err_tr[:, None]

    abs_te = np.abs(contrib_te)
    denom_te = abs_te.sum(axis=1, keepdims=True)
    shares_te = np.where(denom_te > 1e-15, abs_te / np.where(denom_te > 1e-15, denom_te, 1.0), 1.0 / p)
    e_attr_te = shares_te * err_te[:, None]

    is_sig_var = np.var(contrib_tr, axis=0, ddof=1)
    is_res_var = np.maximum(np.var(e_attr_tr, axis=0, ddof=1), 1e-18)
    oos_res_var = np.var(e_attr_te, axis=0, ddof=1)
    inflation = oos_res_var / is_res_var

    # Normalize against overall OOS/IS market-wide return variance shift so macro vol spikes aren't mislabeled as feature overfit
    base_y_ratio = max(float(np.var(yc_te, ddof=1)) / max(float(np.var(yc_tr, ddof=1)), 1e-18), 1e-6)
    rel_inflation = inflation / base_y_ratio

    mse_full = float(np.mean(err_te ** 2))
    # MSE(without j) = mean((err_te + contrib_te[:, j])^2) => harm = MSE(full) - MSE(without j)
    mse_without = np.mean((err_te[:, None] + contrib_te) ** 2, axis=0)
    oos_mse_harm = mse_full - mse_without

    # Optimal 1D coordinate shrinkage s_j minimizing OOS MSE holding others fixed:
    # min_{s in [0, 1]} mean(( (err_te + c_j) - s * c_j )^2) => s_j* = Cov_te(err_te + c_j, c_j) / Var_te(c_j)
    # Blended conservatively with 1 / max(rel_inflation, 1) so noisy features shrink smoothly:
    c_te_sq = np.mean(contrib_te ** 2, axis=0)
    opt_s = np.where(
        c_te_sq > 1e-18,
        np.sum((err_te[:, None] + contrib_te) * contrib_te, axis=0) / (n_te * np.where(c_te_sq > 1e-18, c_te_sq, 1.0)),
        1.0,
    )
    infl_weight = 1.0 / np.maximum(rel_inflation, 1.0)
    shrink_w = np.clip(0.5 * np.clip(opt_s, 0.0, 1.0) + 0.5 * infl_weight, 0.0, 1.0)
    # Only shrink features that actually show excess inflation or OOS harm
    no_overfit_mask = (rel_inflation <= 1.0) & (oos_mse_harm <= 0.0)
    shrink_w = np.where(no_overfit_mask, 1.0, shrink_w)
    shrunk_beta = beta * shrink_w

    overfit_flag = (rel_inflation > thresh) | (oos_mse_harm > 0.0)

    ss_tr = max(float(np.mean(yc_tr ** 2)), 1e-18)
    ss_te = max(float(np.mean(yc_te ** 2)), 1e-18)
    is_r2 = 1.0 - float(np.mean(err_tr ** 2)) / ss_tr
    oos_r2 = 1.0 - mse_full / ss_te
    oos_r2_shrunk = 1.0 - float(np.mean((yc_te - xc_te @ shrunk_beta) ** 2)) / ss_te

    out = pd.DataFrame(
        {
            "coef": beta,
            "is_signal_var": is_sig_var,
            "is_residual_var": is_res_var,
            "oos_residual_var": oos_res_var,
            "residual_var_inflation": rel_inflation,
            "oos_mse_harm": oos_mse_harm,
            "shrinkage_weight": shrink_w,
            "shrunk_coef": shrunk_beta,
            "overfit": overfit_flag,
        },
        index=pd.Index(feat_names, name="feature"),
    )
    out.attrs.update(
        intercept=y_mean - float(x_mean @ beta),
        shrunk_intercept=y_mean - float(x_mean @ shrunk_beta),
        is_r2=is_r2,
        oos_r2=oos_r2,
        oos_r2_shrunk=oos_r2_shrunk,
        base_target_var_ratio=base_y_ratio,
    )
    return out

