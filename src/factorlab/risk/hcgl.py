"""
Hierarchical Clustering Group Lasso (HCGL) for sign-constrained multi-asset factor loadings and covariance.

Sepp, Ossa and Kastenholz (2026, *Journal of Portfolio Management* 52(4), 86-120, "Robust Optimization
of Strategic and Tactical Asset Allocation for Multi-Asset Portfolios") estimate multi-asset covariance
matrices by:

1. Clustering correlated tradable risk factors into interpretable hierarchical blocks;
2. Fitting EWMA-weighted factor regressions with a Group Lasso penalty over those factor clusters,
   paired with economically motivated sign and zero-exposure constraints (for example, preventing a
   sovereign bond ETF from acquiring a spurious negative loading on an equity value factor, or forcing
   an asset sleeve's own-market beta to be non-negative);
3. Forming the positive-definite multi-asset covariance ``Cov = B Cov_F B' + diag(d)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

__all__ = [
    "HCGLCovarianceResult",
    "cluster_tradable_factors",
    "fit_hcgl_loadings",
    "hcgl_multi_asset_covariance",
]


@dataclass
class HCGLCovarianceResult:
    """Result of :func:`hcgl_multi_asset_covariance`."""

    covariance: pd.DataFrame
    loadings: pd.DataFrame
    factor_covariance: pd.DataFrame
    specific_variance: pd.Series
    factor_clusters: pd.Series


def _ewma_weights(n: int, halflife: Optional[float]) -> np.ndarray:
    if halflife is None:
        return np.full(n, 1.0 / max(n, 1), dtype=float)
    hl = float(halflife)
    if not (hl > 0.0 and math.isfinite(hl)):
        raise ValueError("halflife must be finite and > 0 (or None for equal weights).")
    w = 0.5 ** (np.arange(n - 1, -1, -1, dtype=float) / hl)
    return w / float(w.sum())


def cluster_tradable_factors(
    factor_returns: pd.DataFrame,
    corr_threshold: float = 0.55,
    max_clusters: Optional[int] = None,
    halflife: Optional[float] = 126.0,
) -> pd.Series:
    """
    Cluster correlated tradable factors via hierarchical average-linkage clustering on EWMA correlation
    distance ``sqrt(0.5 * (1 - corr))``.

    Returns
    -------
    pd.Series mapping factor name -> integer cluster id ``1 .. C``.
    """
    if not isinstance(factor_returns, pd.DataFrame) or factor_returns.shape[1] < 1:
        raise ValueError("factor_returns must be a wide DataFrame with at least 1 column.")
    if factor_returns.shape[1] == 1:
        return pd.Series([1], index=factor_returns.columns, name="cluster", dtype=int)
    if not (-1.0 < float(corr_threshold) <= 1.0):
        raise ValueError("corr_threshold must lie in (-1, 1].")

    clean = factor_returns.sort_index().astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(clean) < 10:
        raise ValueError("Need at least 10 complete rows in factor_returns to cluster factors.")

    w = _ewma_weights(len(clean), halflife)
    x = clean.to_numpy(dtype=float)
    mu = w @ x
    xc = x - mu[None, :]
    cov = (xc * w[:, None]).T @ xc
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    corr = np.clip(cov / np.outer(sd, sd), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(0.5 * (dist + dist.T), checks=False)
    z = linkage(condensed, method="average")

    if max_clusters is not None:
        if int(max_clusters) < 1:
            raise ValueError("max_clusters must be >= 1.")
        labels = fcluster(z, t=int(max_clusters), criterion="maxclust")
    else:
        cut_dist = math.sqrt(max(0.5 * (1.0 - float(corr_threshold)), 0.0))
        labels = fcluster(z, t=cut_dist, criterion="distance")

    return pd.Series(labels.astype(int), index=factor_returns.columns, name="cluster")


def _project_bounds(vec: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(vec, lo), hi)


def fit_hcgl_loadings(
    asset_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    *,
    factor_clusters: Optional[pd.Series] = None,
    corr_threshold: float = 0.55,
    halflife: Optional[float] = 126.0,
    group_lasso: float = 0.02,
    ridge: float = 1e-3,
    sign_constraints: Optional[Mapping[Tuple[str, str], int]] = None,
    factor_sign_defaults: Optional[Mapping[str, int]] = None,
    max_iter: int = 200,
    tol: float = 1e-7,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Estimate ``assets x factors`` loadings via Hierarchical Clustering Group Lasso (HCGL) with optional
    sign and zero-exposure constraints (Sepp, Ossa & Kastenholz 2026).

    Parameters
    ----------
    asset_returns, factor_returns : pd.DataFrame
        Wide ``dates x assets`` and ``dates x factors`` return tables.
    factor_clusters : pd.Series, optional
        Precomputed factor -> cluster mapping; defaults to :func:`cluster_tradable_factors`.
    group_lasso : float, default 0.02
        Group-L2 penalty ``lambda_group * sqrt(|G_c|)`` encouraging sparse group exposures on standardized
        factors.
    ridge : float, default 1e-3
        Within-group L2 stabilization when two factors in one cluster are collinear.
    sign_constraints : mapping of ``(asset, factor) -> {-1, 0, +1}``, optional
        ``+1`` restricts loading ``>= 0``, ``-1`` restricts ``<= 0``, ``0`` pins loading to ``0``.
    factor_sign_defaults : mapping of ``factor -> {-1, 0, +1}``, optional
        Default sign restriction applied across all assets for a factor unless overridden in
        ``sign_constraints``.

    Returns
    -------
    (loadings, specific_variance, clusters)
        ``loadings``: ``assets x factors`` DataFrame in return units;
        ``specific_variance``: per-bar EWMA residual variance Series by asset;
        ``clusters``: factor cluster assignment Series.
    """
    if not isinstance(asset_returns, pd.DataFrame) or not isinstance(factor_returns, pd.DataFrame):
        raise TypeError("asset_returns and factor_returns must be pandas DataFrames.")
    lam_g = float(group_lasso)
    lam_2 = float(ridge)
    if lam_g < 0.0 or lam_2 < 0.0:
        raise ValueError("group_lasso and ridge must be >= 0.")

    f_clean = factor_returns.sort_index().astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="any")
    a_clean = asset_returns.sort_index().astype(float).replace([np.inf, -np.inf], np.nan)
    common_dates = f_clean.index.intersection(a_clean.index)
    if len(common_dates) < 20:
        raise ValueError(f"Need at least 20 aligned dates between assets and factors, got {len(common_dates)}.")
    f_clean = f_clean.loc[common_dates]
    a_clean = a_clean.loc[common_dates]

    clusters = (
        cluster_tradable_factors(f_clean, corr_threshold=corr_threshold, halflife=halflife)
        if factor_clusters is None
        else factor_clusters.reindex(f_clean.columns).astype(int)
    )
    if clusters.isna().any():
        raise ValueError("factor_clusters is missing entries for one or more factors.")

    f_names = list(f_clean.columns)
    a_names = list(a_clean.columns)
    n_f = len(f_names)
    group_indices = [np.flatnonzero(clusters.to_numpy() == cid) for cid in sorted(clusters.unique())]

    sign_map = dict(sign_constraints or {})
    def_map = dict(factor_sign_defaults or {})

    f_arr = f_clean.to_numpy(dtype=float)
    loadings_mat = np.zeros((len(a_names), n_f), dtype=float)
    spec_var = np.full(len(a_names), np.nan, dtype=float)

    for i, asset in enumerate(a_names):
        y_ser = a_clean[asset]
        ok = y_ser.notna().to_numpy()
        if int(ok.sum()) < max(15, n_f + 2):
            continue
        y_raw = y_ser.to_numpy(dtype=float)[ok]
        x_raw = f_arr[ok]
        w = _ewma_weights(len(y_raw), halflife)

        y_mu = float(w @ y_raw)
        x_mu = w @ x_raw
        yc = y_raw - y_mu
        xc = x_raw - x_mu[None, :]
        x_sd = np.sqrt(np.maximum(w @ (xc ** 2), 1e-18))
        y_sd = float(math.sqrt(max(float(w @ (yc ** 2)), 1e-18)))

        # Standardize for scale-invariant group lasso penalty, then map beta back to raw return units
        xs = xc / x_sd[None, :]
        ys = yc / y_sd

        lo = np.full(n_f, -np.inf, dtype=float)
        hi = np.full(n_f, np.inf, dtype=float)
        for j, fname in enumerate(f_names):
            rule = sign_map.get((asset, fname), def_map.get(fname, None))
            if rule is not None:
                r_int = int(rule)
                if r_int == 0:
                    lo[j], hi[j] = 0.0, 0.0
                elif r_int > 0:
                    lo[j] = 0.0
                else:
                    hi[j] = 0.0

        gram = (xs * w[:, None]).T @ xs + lam_2 * np.eye(n_f)
        rhs = (xs * w[:, None]).T @ ys

        # Block proximal gradient descent per factor cluster
        group_lipschitz = [
            float(max(np.linalg.eigvalsh(gram[np.ix_(g_idx, g_idx)]).max(), 1e-8))
            for g_idx in group_indices
        ]
        beta_s = np.zeros(n_f, dtype=float)
        for _ in range(int(max_iter)):
            prev = beta_s.copy()
            for g_idx, lip in zip(group_indices, group_lipschitz):
                # Gradient of 0.5 * beta' gram beta - rhs' beta on block g_idx
                grad_g = gram[g_idx] @ beta_s - rhs[g_idx]
                step = 1.0 / lip
                cand = _project_bounds(beta_s[g_idx] - step * grad_g, lo[g_idx], hi[g_idx])
                thresh = step * lam_g * math.sqrt(float(len(g_idx)))
                norm_c = float(np.linalg.norm(cand))
                if norm_c <= thresh:
                    beta_s[g_idx] = 0.0
                else:
                    beta_s[g_idx] = cand * (1.0 - thresh / norm_c)
            if float(np.max(np.abs(beta_s - prev))) <= float(tol):
                break

        beta_raw = beta_s * (y_sd / x_sd)
        loadings_mat[i, :] = beta_raw
        resid = yc - xc @ beta_raw
        # Effective degrees of freedom adjustment on EWMA residual variance
        active_df = min(float(np.sum(np.abs(beta_raw) > 1e-12)), 0.5 * len(y_raw))
        dof_scale = len(y_raw) / max(len(y_raw) - 1.0 - active_df, 1.0)
        spec_var[i] = max(float(w @ (resid ** 2)) * dof_scale, 1e-12)

    loadings_df = pd.DataFrame(loadings_mat, index=pd.Index(a_names, name="asset"), columns=f_names)
    spec_ser = pd.Series(spec_var, index=pd.Index(a_names, name="asset"), name="specific_variance")
    return loadings_df, spec_ser, clusters


def hcgl_multi_asset_covariance(
    asset_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    *,
    ann_factor: float = 252.0,
    halflife: Optional[float] = 126.0,
    corr_threshold: float = 0.55,
    group_lasso: float = 0.02,
    ridge: float = 1e-3,
    sign_constraints: Optional[Mapping[Tuple[str, str], int]] = None,
    factor_sign_defaults: Optional[Mapping[str, int]] = None,
) -> HCGLCovarianceResult:
    """
    Full multi-asset HCGL factor covariance ``Cov = B Cov_F B' + diag(d)`` scaled by ``ann_factor``
    (pass ``ann_factor=1.0`` for per-bar units).
    """
    ann = float(ann_factor)
    if not (ann > 0.0 and math.isfinite(ann)):
        raise ValueError("ann_factor must be finite and > 0.")

    loadings, spec_var, clusters = fit_hcgl_loadings(
        asset_returns,
        factor_returns,
        corr_threshold=corr_threshold,
        halflife=halflife,
        group_lasso=group_lasso,
        ridge=ridge,
        sign_constraints=sign_constraints,
        factor_sign_defaults=factor_sign_defaults,
    )
    f_clean = factor_returns.sort_index().astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="any")
    w = _ewma_weights(len(f_clean), halflife)
    fx = f_clean.to_numpy(dtype=float)
    fxc = fx - (w @ fx)[None, :]
    f_cov_bar = ((fxc * w[:, None]).T @ fxc) * (len(f_clean) / max(len(f_clean) - 1.0, 1.0))
    f_cov_ann = 0.5 * (f_cov_bar + f_cov_bar.T) * ann

    valid_assets = spec_var.dropna().index
    b_sub = loadings.loc[valid_assets].to_numpy(dtype=float)
    d_sub = spec_var.loc[valid_assets].to_numpy(dtype=float) * ann
    cov_mat = b_sub @ f_cov_ann @ b_sub.T
    cov_mat[np.diag_indices_from(cov_mat)] += d_sub
    cov_mat = 0.5 * (cov_mat + cov_mat.T)

    return HCGLCovarianceResult(
        covariance=pd.DataFrame(cov_mat, index=valid_assets, columns=valid_assets),
        loadings=loadings.loc[valid_assets],
        factor_covariance=pd.DataFrame(f_cov_ann, index=f_clean.columns, columns=f_clean.columns),
        specific_variance=pd.Series(d_sub, index=valid_assets, name="specific_variance"),
        factor_clusters=clusters,
    )
