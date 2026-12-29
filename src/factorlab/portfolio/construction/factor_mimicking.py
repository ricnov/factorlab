"""
Factor-Mimicking Portfolios (FMP / MacroFMP) & Factor Attribution Module:
    src/factorlab/portfolio/construction/factor_mimicking.py

Implements:
  - Classical Two-Pass Cross-Sectional Regression (OLS-CSR, WLS-CSR, GLS/ML) and
    Maximum Correlation Portfolio (MCP, Lamont 2001) factor-mimicking portfolios.
  - Jurczenko & Teiletche (2020 / 2023, SSRN #3363598) Machine-Learning Macro
    Factor-Mimicking Portfolio estimators:
      * ``"pc-iv"``: Principal Components Instrumental Variables FMP estimator
        (with DOF-adjusted Bai & Ng 2002 ``PC_p2`` latent factor count selection)
        eliminating errors-in-variables attenuation bias in noisy macro surprises.
      * ``"target-pca"``: Supervised Target-PCA (Bai & Ng 2008 soft-thresholding
        coordinate-descent LASSO subset selection + PCA-IV denoising) isolating
        macro-relevant base assets for weak/localized macro factors.
  - ``MacroFMP``: Mixed-frequency observable macro surprises -> monthly or daily
    investable Macro Factor-Mimicking Portfolios (MFMPs) with Klein & Chow (2013)
    pre-orthogonalization, homogeneous target-volatility scaling, and strict
    ``publication_lag`` point-in-time causality enforcement.
  - Klein & Chow (2013) / Löwdin (1970) / Schweinler & Wigner (1970) symmetric
    orthogonalization (``lowdin_orthogonalize``) and strictly non-negative
    orthogonal :math:`R^2` systematic risk decomposition
    (``PortfolioAnalysis.klein_chow_risk_decomposition``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

try:
    from factorlab.risk.estimators.covariance import RiskMetrics
except ImportError:
    RiskMetrics = None

__all__ = [
    "FMP",
    "MacroFMP",
    "PortfolioAnalysis",
    "lowdin_orthogonalize",
    "bai_ng_num_factors",
]


def lowdin_orthogonalize(
    factors_df: pd.DataFrame,
    *,
    preserve_variance: bool = True,
    preserve_mean: bool = True,
) -> pd.DataFrame:
    """
    Scale-invariant correlation-based symmetric simultaneous orthogonalization
    of Schweinler & Wigner (1970), Löwdin (1970), and Klein & Chow (2013).

    Minimizes the standardized Frobenius distance between the original factors
    and their mutually orthogonal counterparts independently of factor ordering.
    """
    arr = factors_df.to_numpy(dtype=float)
    if arr.shape[0] <= 1 or arr.shape[1] <= 1:
        return factors_df.copy()
    mu = arr.mean(axis=0, keepdims=True)
    xc = arr - mu
    std = np.std(xc, axis=0, ddof=1)
    col_scale = np.maximum(np.max(np.abs(arr), axis=0), 1e-30)
    active = (std > 0.0) & (std > 1e-13 * col_scale)
    out = arr.copy()
    if int(np.sum(active)) <= 1:
        return pd.DataFrame(out, index=factors_df.index, columns=factors_df.columns)
    z = xc[:, active] / std[active][None, :]
    corr = np.atleast_2d(np.cov(z, rowvar=False, ddof=1))
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    eigvals, eigvecs = np.linalg.eigh(corr)
    tol = 1e-12 * max(float(np.max(eigvals)), 1e-30)
    inv_sqrt = np.where(eigvals > tol, np.maximum(eigvals, tol) ** (-0.5), 0.0)
    c_inv_sqrt = eigvecs @ np.diag(inv_sqrt) @ eigvecs.T
    z_orth = z @ c_inv_sqrt
    scaled = (z_orth * std[active][None, :]) if preserve_variance else z_orth
    out[:, active] = (scaled + mu[:, active]) if preserve_mean else scaled
    return pd.DataFrame(out, index=factors_df.index, columns=factors_df.columns)


# Backward-compatible private alias
_lowdin_orthogonalize = lowdin_orthogonalize


def _infer_ann_factor_from_dates(dates: pd.DatetimeIndex) -> int:
    if not isinstance(dates, pd.DatetimeIndex) or len(dates) <= 1:
        return 252
    sorted_d = dates.unique().sort_values()
    if len(sorted_d) <= 1:
        return 252
    med_sec = float(np.median((sorted_d[1:] - sorted_d[:-1]).total_seconds()))
    if med_sec <= 0.0:
        return 252
    if med_sec < 86400.0 * 0.9:
        return max(1, int(round((365.25 * 86400.0) / med_sec)))
    if med_sec <= 86400.0 * 1.5:
        return 365 if bool((sorted_d.day_of_week >= 5).any()) else 252
    if med_sec <= 86400.0 * 10.0:
        return 52
    if med_sec <= 86400.0 * 45.0:
        return 12
    if med_sec <= 86400.0 * 120.0:
        return 4
    return 1


def _estimate_cov(returns_df: pd.DataFrame, risk_estimator: str = "ledoit_wolf") -> np.ndarray:
    if RiskMetrics is not None and hasattr(RiskMetrics, risk_estimator):
        cov_mat = np.asarray(getattr(RiskMetrics, risk_estimator)(returns_df), dtype=float)
    else:
        cov_mat = np.atleast_2d(np.cov(returns_df.to_numpy(dtype=float), rowvar=False))
    cov_mat = 0.5 * (cov_mat + cov_mat.T)
    avg_diag = float(np.mean(np.maximum(np.diag(cov_mat), 0.0)))
    floor = (1e-8 * avg_diag) if avg_diag > 1e-30 else 1e-18
    eigvals, eigvecs = np.linalg.eigh(cov_mat)
    reg = eigvecs @ np.diag(np.maximum(eigvals, floor)) @ eigvecs.T
    return 0.5 * (reg + reg.T)


def _standardize_columns(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (Z_active, mean, std, active_mask) with zero-mean unit-variance active columns."""
    mu = np.mean(mat, axis=0)
    xc = mat - mu[None, :]
    sd = np.std(xc, axis=0, ddof=0)
    col_scale = np.maximum(np.max(np.abs(mat), axis=0), 1e-30)
    active = (sd > 0.0) & (sd > 1e-13 * col_scale)
    if not np.any(active):
        return np.zeros((mat.shape[0], 0), dtype=float), mu, sd, active
    Z = xc[:, active] / sd[active][None, :]
    return Z, mu, sd, active


def bai_ng_num_factors(
    returns_std: np.ndarray,
    *,
    min_factors: int = 1,
    max_factors: Optional[int] = None,
) -> int:
    """
    Degrees-of-freedom-adjusted Bai & Ng (*Econometrica* 2002) ``PC_p2`` latent factor
    number estimator on standardized return matrix ``returns_std`` (``T x N``).

    Safely handles both small cross-asset universes (``N = 5 .. 15``) and large equity
    panels (``N >= 50``) by bounding ``k_max < N`` so residual variance never degenerates
    identically to zero.
    """
    Z = np.asarray(returns_std, dtype=float)
    if Z.ndim != 2:
        raise ValueError("returns_std must be a 2D array (T x N).")
    t_obs, n_cols = Z.shape
    if n_cols <= 1 or t_obs <= 2:
        return 1

    hard_cap = min(n_cols - 1, t_obs - 2, 15)
    if hard_cap < 1:
        return 1
    r_min = min(max(int(min_factors), 1), hard_cap)
    if max_factors is None:
        default_cap = max(r_min, int(np.floor(0.75 * n_cols)))
        r_max = min(default_cap, hard_cap)
    else:
        r_max = min(max(int(max_factors), r_min), hard_cap)

    # Singular values of Z / sqrt(N * T) give exact residual sum of squares V(r) = sum_{j > r} s_j^2
    svals = np.linalg.svd(Z, full_matrices=False, compute_uv=False)
    sq = (svals ** 2) / float(n_cols * t_obs)
    total_ss = float(np.sum(sq))
    if total_ss <= 1e-30:
        return r_min

    cum_explained = np.concatenate([[0.0], np.cumsum(sq)])
    m_dim = float(min(n_cols, t_obs))
    penalty_unit = ((float(n_cols + t_obs)) / float(n_cols * t_obs)) * float(np.log(max(m_dim, 2.0)))

    best_r = r_min
    best_crit = float("inf")
    for r in range(r_min, r_max + 1):
        v_r = max(total_ss - float(cum_explained[min(r, len(sq))]), 1e-15 * total_ss)
        dof_scale = m_dim / max(m_dim - float(r), 1.0)
        crit = float(np.log(dof_scale * v_r)) + float(r) * penalty_unit
        if crit < best_crit:
            best_crit = crit
            best_r = r
    return int(best_r)


def _extract_standardized_pcs(
    Z_sub: np.ndarray,
    n_pc: Union[int, str],
    min_factors: int = 1,
) -> Tuple[np.ndarray, int]:
    """Extract top L orthonormal principal component scores V (T x L, (1/T) V'V = I_L) from Z_sub."""
    t_obs, n_sub = Z_sub.shape
    if n_sub == 0:
        return np.zeros((t_obs, 0), dtype=float), 0
    if n_sub == 1:
        col = Z_sub[:, [0]]
        norm = float(np.sqrt(np.mean(col ** 2)))
        return (col / norm if norm > 1e-15 else col), 1

    if isinstance(n_pc, str):
        mode = n_pc.strip().lower()
        if mode != "bai_ng":
            raise ValueError(f"String n_pc must be 'bai_ng', got {n_pc!r}.")
        k_sel = bai_ng_num_factors(Z_sub, min_factors=min_factors)
    else:
        k_req = int(n_pc)
        if k_req < 1:
            raise ValueError("Integer n_pc must be >= 1.")
        # Never set k_sel == n_sub when n_sub > 1 unless explicitly requested & <= t_obs - 1
        k_sel = min(k_req, n_sub, max(t_obs - 1, 1))

    U, svals, _ = np.linalg.svd(Z_sub, full_matrices=False)
    tol = 1e-12 * max(float(svals[0]) if len(svals) else 0.0, 1e-30)
    valid_r = int(np.sum(svals > tol))
    k_eff = min(k_sel, max(valid_r, 1))
    # Scale U[:, :k_eff] by sqrt(T) so PC scores have unit sample second moment
    V = U[:, :k_eff] * np.sqrt(float(t_obs))
    return V, k_eff


def _lasso_select_target_assets(
    Z_ret: np.ndarray,
    z_fac: np.ndarray,
    min_assets: int = 2,
    n_grid: int = 25,
    max_iter: int = 80,
) -> np.ndarray:
    """
    Bai & Ng (2008) soft-thresholding LASSO subset selection of base assets for a
    single standardized macro factor ``z_fac`` via warm-started cyclic coordinate
    descent with Zou-Hastie-Tibshirani (2007) BIC degrees-of-freedom selection.

    Returns integer indices into columns of ``Z_ret``.
    """
    t_obs, n_cols = Z_ret.shape
    min_req = min(n_cols, max(int(min_assets), 1))
    if n_cols <= min_req:
        return np.arange(n_cols, dtype=int)

    G = (Z_ret.T @ Z_ret) / float(t_obs)
    c = (Z_ret.T @ z_fac) / float(t_obs)
    y_ss = float(np.mean(z_fac ** 2))
    lam_max = float(np.max(np.abs(c)))
    if not np.isfinite(lam_max) or lam_max <= 1e-14 or y_ss <= 1e-24:
        return np.arange(min_req, dtype=int)

    diag_g = np.maximum(np.diag(G), 1e-12)
    lams = np.geomspace(lam_max * 0.95, lam_max * 0.015, num=int(n_grid))
    theta = np.zeros(n_cols, dtype=float)
    best_bic = float("inf")
    best_supp: Optional[np.ndarray] = None
    log_t = float(np.log(max(t_obs, 2)))
    max_df = max(min(n_cols - 1, t_obs - 3), min_req)

    for lam in lams:
        for _ in range(int(max_iter)):
            prev = theta.copy()
            for j in range(n_cols):
                r_j = c[j] - float(G[j] @ theta - diag_g[j] * theta[j])
                theta[j] = float(np.sign(r_j) * max(abs(r_j) - lam, 0.0)) / diag_g[j]
            if float(np.max(np.abs(theta - prev))) <= 1e-6:
                break

        supp = np.flatnonzero(np.abs(theta) > 1e-10)
        df = len(supp)
        if min_req <= df <= max_df:
            mse = max(y_ss - 2.0 * float(c @ theta) + float(theta @ G @ theta), 1e-12 * y_ss)
            bic = float(t_obs) * float(np.log(mse)) + float(df) * log_t
            if bic < best_bic:
                best_bic = bic
                best_supp = supp.copy()

    if best_supp is not None and len(best_supp) >= min_req:
        return np.sort(best_supp)

    # Fallback: top marginal-correlation assets so Target-PCA subspace always has >= min_req assets
    top_idx = np.argsort(-np.abs(c))[:min_req]
    return np.sort(top_idx)


class FMP:
    """
    Factor-Mimicking Portfolio constructor supporting classical Two-Pass CSR / MCP
    and Jurczenko & Teiletche (2020 / 2023) Machine-Learning ``pc-iv`` and
    ``target-pca`` (LASSO + PCA-IV) macro factor-mimicking estimators.
    """

    VALID_METHODS = {"ols-csr", "wls-csr", "mcp", "ml", "pc-iv", "target-pca"}

    def __init__(
        self,
        returns: pd.DataFrame,
        factors: Union[pd.Series, pd.DataFrame],
        method: str = "ml",
        risk_estimator: str = "ledoit_wolf",
        orthogonalize: bool = False,
        normalize_weights: Optional[str] = None,
        ann_factor: Optional[int] = None,
        n_pc: Union[int, str] = "bai_ng",
        lasso_min_assets: int = 2,
        iv_ridge: float = 1e-4,
    ):
        if method not in self.VALID_METHODS:
            raise ValueError(f"Invalid method '{method}'. Must be one of {sorted(self.VALID_METHODS)}.")
        if normalize_weights not in {None, "unit_l1", "dollar_neutral"}:
            raise ValueError("normalize_weights must be None, 'unit_l1', or 'dollar_neutral'.")
        if isinstance(n_pc, str) and n_pc.strip().lower() != "bai_ng":
            raise ValueError("n_pc must be 'bai_ng' or a positive integer.")
        if not isinstance(n_pc, str) and int(n_pc) < 1:
            raise ValueError("Integer n_pc must be >= 1.")
        if int(lasso_min_assets) < 1:
            raise ValueError("lasso_min_assets must be >= 1.")
        if float(iv_ridge) < 0.0:
            raise ValueError("iv_ridge must be >= 0.")

        self.method = method
        self.risk_estimator = risk_estimator
        self.orthogonalize = bool(orthogonalize)
        self.normalize_weights = normalize_weights
        self.ann_factor = ann_factor
        self.n_pc = n_pc if isinstance(n_pc, str) else int(n_pc)
        self.lasso_min_assets = int(lasso_min_assets)
        self.iv_ridge = float(iv_ridge)

        if isinstance(returns.index, pd.MultiIndex):
            ret_s = returns.iloc[:, 0] if isinstance(returns, pd.DataFrame) else returns
            ret_df = ret_s.sort_index().unstack(level=1)
        else:
            ret_df = returns.to_frame() if isinstance(returns, pd.Series) else returns.copy()

        if isinstance(factors.index, pd.MultiIndex):
            fac_raw = factors.to_frame(name=factors.name or "factor") if isinstance(factors, pd.Series) else factors.copy()
            if not fac_raw.empty:
                max_nunique = int(fac_raw.groupby(level=0).nunique(dropna=True).max().max())
                if max_nunique > 1:
                    raise ValueError(
                        "FMP expects time-series factor realizations (constant across tickers on each date); "
                        "received cross-sectionally varying asset characteristics on a MultiIndex."
                    )
            fac_df = fac_raw.sort_index().groupby(level=0).first()
        else:
            fac_df = factors.to_frame(name=factors.name or "factor") if isinstance(factors, pd.Series) else factors.copy()

        ret_df = ret_df.sort_index()
        fac_df = fac_df.sort_index()
        common_idx = ret_df.index.intersection(fac_df.index).sort_values()
        ret_df = ret_df.loc[common_idx].astype(float).replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
        fac_df = fac_df.loc[common_idx].astype(float).replace([np.inf, -np.inf], np.nan)

        fac_ok = fac_df.notna().all(axis=1)
        ret_df = ret_df.loc[fac_ok]
        fac_df = fac_df.loc[fac_ok]

        min_obs_req = max(3, fac_df.shape[1] + 2)
        if len(ret_df) >= min_obs_req and ret_df.isna().any().any():
            min_keep = max(min_obs_req, len(ret_df) // 2)
            if ret_df.dropna(how="any").shape[0] < min_keep:
                col_counts = ret_df.notna().sum(axis=0)
                dense_cols = col_counts[col_counts >= min_keep].index
                if len(dense_cols) >= 1:
                    ret_df = ret_df[dense_cols]

        valid_mask = ret_df.notna().all(axis=1) & fac_df.notna().all(axis=1)

        self.returns = ret_df.loc[valid_mask]
        self.factors = fac_df.loc[valid_mask]
        if len(self.returns) < max(3, self.factors.shape[1] + 2):
            raise ValueError(
                f"Insufficient aligned non-NaN observations ({len(self.returns)}) for {self.factors.shape[1]} factor(s)."
            )

        self.index = self.returns.index
        self.return_cols = self.returns.columns.tolist()
        self.factor_cols = self.factors.columns.tolist()

        if self.ann_factor is None and isinstance(self.index, pd.DatetimeIndex) and len(self.index) > 1:
            self.ann_factor = _infer_ann_factor_from_dates(self.index)

        self.betas: Optional[pd.DataFrame] = None
        self.idio_var: Optional[pd.Series] = None
        self.weights: Optional[pd.DataFrame] = None
        self.fmp_returns: Optional[pd.DataFrame] = None
        self.orthogonal_factors_: Optional[pd.DataFrame] = None
        self.fitted_factors_: Optional[pd.DataFrame] = None
        self.selected_assets_: Dict[str, List[str]] = {}
        self.n_pc_selected_: Dict[str, int] = {}

    @staticmethod
    def _estimate_exposures(ret_win: pd.DataFrame, fac_win: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r_mat = ret_win.to_numpy(dtype=float)
        f_mat = fac_win.to_numpy(dtype=float)
        t_obs = r_mat.shape[0]
        x_design = np.column_stack([np.ones(t_obs, dtype=float), f_mat])
        coef, _, _, _ = np.linalg.lstsq(x_design, r_mat, rcond=None)
        resid = r_mat - x_design @ coef
        dof = max(t_obs - x_design.shape[1], 1)
        avg_var = float(np.mean(np.var(r_mat, axis=0, ddof=1))) if t_obs > 1 else 1.0
        idio_floor = (1e-10 * avg_var) if avg_var > 1e-30 else 1e-24
        idio_var = np.maximum(np.sum(resid ** 2, axis=0) / float(dof), idio_floor)
        return coef[0, :], coef[1:, :].T, idio_var

    def _denoise_factors_iv(
        self,
        ret_win: pd.DataFrame,
        fac_eff: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, Dict[str, List[str]], Dict[str, int]]:
        """
        Denoise observable macro surprises by projecting onto return principal components:
          - ``pc-iv``: global standardized base-asset PCs (Section 3.1).
          - ``target-pca``: per-factor LASSO-selected base-asset PCs (Section 3.2, Bai & Ng 2008).
        """
        r_mat = ret_win.to_numpy(dtype=float)
        f_mat = fac_eff.to_numpy(dtype=float)
        t_obs, k_facs = f_mat.shape
        asset_cols = list(ret_win.columns)
        fac_cols = list(fac_eff.columns)

        Z_ret, _, _, active_r = _standardize_columns(r_mat)
        active_indices = np.flatnonzero(active_r)
        if Z_ret.shape[1] == 0:
            return fac_eff.copy(), {c: [] for c in fac_cols}, {c: 0 for c in fac_cols}

        f_mean = np.mean(f_mat, axis=0, keepdims=True)
        f_c = f_mat - f_mean
        fitted = np.empty_like(f_mat)
        selected_map: Dict[str, List[str]] = {}
        npc_map: Dict[str, int] = {}

        if self.method == "pc-iv":
            V, l_used = _extract_standardized_pcs(Z_ret, self.n_pc, min_factors=min(k_facs, max(Z_ret.shape[1] - 1, 1)))
            if V.shape[1] == 0:
                fitted = f_mat.copy()
            else:
                gamma = np.linalg.lstsq(V, f_c, rcond=None)[0]
                fitted = f_mean + V @ gamma
            sel_names = [asset_cols[i] for i in active_indices]
            for c_name in fac_cols:
                selected_map[c_name] = list(sel_names)
                npc_map[c_name] = int(l_used)
        else:
            # Supervised Target-PCA (LASSO asset screening + targeted PCA per macro factor)
            min_sel = min(Z_ret.shape[1], max(self.lasso_min_assets, 2))
            for k in range(k_facs):
                c_name = fac_cols[k]
                fk_c = f_c[:, k]
                fk_sd = float(np.std(fk_c, ddof=0))
                fk_scale = max(float(np.max(np.abs(f_mat[:, k]))), 1e-30)
                if fk_sd <= 1e-13 * fk_scale:
                    fitted[:, k] = f_mat[:, k]
                    selected_map[c_name] = []
                    npc_map[c_name] = 0
                    continue

                z_fk = fk_c / fk_sd
                sub_local = _lasso_select_target_assets(Z_ret, z_fk, min_assets=min_sel)
                Z_target = Z_ret[:, sub_local]
                V_k, l_k = _extract_standardized_pcs(Z_target, self.n_pc, min_factors=1)
                if V_k.shape[1] == 0:
                    fitted[:, k] = f_mat[:, k]
                else:
                    gamma_k = np.linalg.lstsq(V_k, fk_c, rcond=None)[0]
                    fitted[:, k] = f_mean[0, k] + V_k @ gamma_k
                selected_map[c_name] = [asset_cols[int(active_indices[idx])] for idx in sub_local]
                npc_map[c_name] = int(l_k)

        fitted_df = pd.DataFrame(fitted, index=fac_eff.index, columns=fac_cols)
        return fitted_df, selected_map, npc_map

    def _estimate_iv_exposures(
        self,
        ret_win: pd.DataFrame,
        fitted_fac_win: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Regress base-asset returns onto PCA/Target-PCA denoised macro factors ``F_hat``
        with scale-relative ridge safeguard against degenerate unspanned factor noise.
        """
        r_mat = ret_win.to_numpy(dtype=float)
        f_hat = fitted_fac_win.to_numpy(dtype=float)
        t_obs, k_facs = f_hat.shape

        r_mean = np.mean(r_mat, axis=0)
        f_mean = np.mean(f_hat, axis=0)
        rc = r_mat - r_mean[None, :]
        fc = f_hat - f_mean[None, :]

        gram = fc.T @ fc
        avg_diag = float(np.mean(np.maximum(np.diag(gram), 0.0)))
        if avg_diag <= 1e-30:
            alphas = r_mean
            B = np.zeros((r_mat.shape[1], k_facs), dtype=float)
            resid = rc
        else:
            reg = gram + (self.iv_ridge * avg_diag) * np.eye(k_facs, dtype=float)
            B_t = np.linalg.solve(reg, fc.T @ rc)  # (K, N)
            B = B_t.T  # (N, K)
            alphas = r_mean - B @ f_mean
            resid = r_mat - (alphas[None, :] + f_hat @ B_t)

        dof = max(t_obs - (k_facs + 1), 1)
        avg_var = float(np.mean(np.var(r_mat, axis=0, ddof=1))) if t_obs > 1 else 1.0
        idio_floor = (1e-10 * avg_var) if avg_var > 1e-30 else 1e-24
        idio_var = np.maximum(np.sum(resid ** 2, axis=0) / float(dof), idio_floor)
        return alphas, B, idio_var

    def _compute_weights_and_state(
        self,
        ret_win: pd.DataFrame,
        fac_win: pd.DataFrame,
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        pd.DataFrame,
        Optional[pd.DataFrame],
        Dict[str, List[str]],
        Dict[str, int],
    ]:
        fac_eff = lowdin_orthogonalize(fac_win) if (self.orthogonalize and fac_win.shape[1] > 1) else fac_win

        if self.method in {"pc-iv", "target-pca"}:
            fitted_df, sel_map, npc_map = self._denoise_factors_iv(ret_win, fac_eff)
            _, B, idio_var = self._estimate_iv_exposures(ret_win, fitted_df)
        else:
            fitted_df, sel_map, npc_map = None, {}, {}
            _, B, idio_var = self._estimate_exposures(ret_win, fac_eff)

        n_assets, k_facs = B.shape

        if self.normalize_weights == "dollar_neutral":
            ones = np.ones((n_assets, 1), dtype=float)
            resid_1 = ones - B @ (np.linalg.pinv(B) @ ones)
            can_jointly_constrain = n_assets > k_facs and float(np.linalg.norm(resid_1)) > 1e-10
            B_aug = np.hstack([ones, B])
            rhs = np.vstack([np.zeros((1, k_facs), dtype=float), np.eye(k_facs, dtype=float)])

            if self.method == "mcp":
                inv_cov = np.linalg.pinv(_estimate_cov(ret_win, self.risk_estimator))
                rc = ret_win.to_numpy(dtype=float) - ret_win.to_numpy(dtype=float).mean(axis=0, keepdims=True)
                fc = fac_eff.to_numpy(dtype=float) - fac_eff.to_numpy(dtype=float).mean(axis=0, keepdims=True)
                cov_rf = (rc.T @ fc) / float(max(len(ret_win) - 1, 1))
                W0 = inv_cov @ cov_rf
                s_inv_1 = inv_cov @ ones
                denom = float((ones.T @ s_inv_1).item())
                W_dn = W0 - (s_inv_1 @ (ones.T @ W0)) / denom if denom > 1e-30 else (W0 - W0.mean(axis=0, keepdims=True))
                return W_dn, B, idio_var, fac_eff, fitted_df, sel_map, npc_map

            if can_jointly_constrain:
                if self.method == "ols-csr":
                    W_dn = B_aug @ np.linalg.pinv(B_aug.T @ B_aug) @ rhs
                elif self.method == "wls-csr":
                    inv_d = 1.0 / idio_var
                    d_inv_ba = B_aug * inv_d[:, None]
                    W_dn = d_inv_ba @ np.linalg.pinv(B_aug.T @ d_inv_ba) @ rhs
                else:
                    # 'ml', 'pc-iv', and 'target-pca' all form GLS minimum-idiosyncratic-risk FMP weights
                    inv_cov = np.linalg.pinv(_estimate_cov(ret_win, self.risk_estimator))
                    s_inv_ba = inv_cov @ B_aug
                    W_dn = s_inv_ba @ np.linalg.pinv(B_aug.T @ s_inv_ba) @ rhs
                return W_dn, B, idio_var, fac_eff, fitted_df, sel_map, npc_map

        if self.method == "ols-csr":
            W = B @ np.linalg.pinv(B.T @ B)
        elif self.method == "wls-csr":
            inv_d = 1.0 / idio_var
            d_inv_b = B * inv_d[:, None]
            W = d_inv_b @ np.linalg.pinv(B.T @ d_inv_b)
        elif self.method in {"ml", "pc-iv", "target-pca"}:
            inv_cov = np.linalg.pinv(_estimate_cov(ret_win, self.risk_estimator))
            s_inv_b = inv_cov @ B
            W = s_inv_b @ np.linalg.pinv(B.T @ s_inv_b)
        else:  # 'mcp'
            inv_cov = np.linalg.pinv(_estimate_cov(ret_win, self.risk_estimator))
            rc = ret_win.to_numpy(dtype=float) - ret_win.to_numpy(dtype=float).mean(axis=0, keepdims=True)
            fc = fac_eff.to_numpy(dtype=float) - fac_eff.to_numpy(dtype=float).mean(axis=0, keepdims=True)
            cov_rf = (rc.T @ fc) / float(max(len(ret_win) - 1, 1))
            W = inv_cov @ cov_rf

        if self.normalize_weights == "dollar_neutral":
            W = W - W.mean(axis=0, keepdims=True)
        elif self.normalize_weights == "unit_l1":
            norms = np.sum(np.abs(W), axis=0, keepdims=True)
            safe_n = np.where(norms > 1e-12, norms, 1.0)
            W = np.where(norms > 1e-12, W / safe_n, 0.0)

        return W, B, idio_var, fac_eff, fitted_df, sel_map, npc_map

    def _compute_weights_window(self, ret_win: pd.DataFrame, fac_win: pd.DataFrame) -> np.ndarray:
        W, _, _, _, _, _, _ = self._compute_weights_and_state(ret_win, fac_win)
        return W

    def fit(self) -> "FMP":
        W, B, idio_var, fac_eff, fitted_df, sel_map, npc_map = self._compute_weights_and_state(
            self.returns, self.factors
        )
        self.orthogonal_factors_ = fac_eff
        self.fitted_factors_ = fitted_df
        self.selected_assets_ = sel_map
        self.n_pc_selected_ = npc_map
        self.betas = pd.DataFrame(B, index=self.return_cols, columns=self.factor_cols)
        self.idio_var = pd.Series(idio_var, index=self.return_cols, name="idio_var")
        self.weights = pd.DataFrame(W, index=self.return_cols, columns=self.factor_cols)
        return self

    def get_portfolio_weights(self, method: Optional[str] = None) -> pd.DataFrame:
        if method is not None:
            if method not in self.VALID_METHODS:
                raise ValueError(f"Invalid method '{method}'.")
            self.method = method
        self.fit()
        return self.weights

    def get_fmp(self, window_type: str = "fixed", window_size: int = 60, rebal_step: int = 1) -> pd.DataFrame:
        if window_type not in {"fixed", "rolling", "expanding"}:
            raise ValueError("window_type must be 'fixed', 'rolling', or 'expanding'.")
        if window_type == "fixed":
            W = self.get_portfolio_weights().to_numpy(dtype=float)
            self.fmp_returns = pd.DataFrame(
                self.returns.to_numpy(dtype=float) @ W, index=self.index, columns=self.factor_cols
            )
            return self.fmp_returns

        t_obs = len(self.returns)
        min_w = max(3, len(self.factor_cols) + 2)
        if window_size < min_w:
            raise ValueError(f"window_size ({window_size}) must be >= {min_w} for {len(self.factor_cols)} factor(s).")
        if t_obs <= window_size:
            raise ValueError(f"Insufficient observations ({t_obs}) for window_size={window_size}.")

        r_np = self.returns.to_numpy(dtype=float)
        out = np.full((t_obs, len(self.factor_cols)), np.nan, dtype=float)
        curr_w = None
        last_state = None
        for t in range(window_size, t_obs):
            if curr_w is None or ((t - window_size) % max(rebal_step, 1) == 0):
                start = (t - window_size) if window_type == "rolling" else 0
                last_state = self._compute_weights_and_state(self.returns.iloc[start:t], self.factors.iloc[start:t])
                curr_w = last_state[0]
            out[t, :] = r_np[t, :] @ curr_w

        if last_state is not None:
            _, B_last, idio_last, fac_last, fit_last, sel_last, npc_last = last_state
            self.betas = pd.DataFrame(B_last, index=self.return_cols, columns=self.factor_cols)
            self.idio_var = pd.Series(idio_last, index=self.return_cols, name="idio_var")
            self.orthogonal_factors_ = fac_last
            self.fitted_factors_ = fit_last
            self.selected_assets_ = sel_last
            self.n_pc_selected_ = npc_last
        self.weights = pd.DataFrame(curr_w, index=self.return_cols, columns=self.factor_cols)
        self.fmp_returns = pd.DataFrame(out, index=self.index, columns=self.factor_cols).dropna(how="all")
        return self.fmp_returns


class MacroFMP:
    """
    Jurczenko & Teiletche (2020 / 2023) Macro Factor-Mimicking Portfolio (MFMP) builder.

    Takes observable macroeconomic surprises (e.g., monthly Growth, Inflation, Financial
    Stress innovations) and investable base-asset returns (cross-asset ETFs / futures),
    orthogonalizes correlated macro surprises via Klein & Chow (2013) symmetric Löwdin,
    denoises measurement error via Supervised Target-PCA (``"target-pca"``) or PC-IV
    (``"pc-iv"``), and constructs **monthly or daily** Macro Factor-Mimicking Portfolios
    with strict point-in-time ``publication_lag`` causality enforcement.

    Parameters
    ----------
    macro_factors : pd.Series or pd.DataFrame
        Observable macroeconomic innovations/surprises indexed by period-end date.
    base_returns : pd.DataFrame
        Base-asset return panel. May be at the same frequency as ``macro_factors``
        (e.g., monthly) or higher frequency (e.g., daily, in which case period returns
        are compounded automatically across each macro period).
    daily_returns : pd.DataFrame, optional
        High-frequency (daily) base-asset returns onto which estimated MFMP weights are
        projected when ``frequency="daily"``. Automatically inferred if ``base_returns``
        is already daily while ``macro_factors`` is monthly/quarterly.
    method : str
        FMP estimator (default ``"target-pca"``; also ``"pc-iv"``, ``"ml"``, ``"mcp"``,
        ``"ols-csr"``, ``"wls-csr"``).
    orthogonalize : bool
        Apply Klein & Chow (2013) symmetric Löwdin orthogonalization (default ``True``).
    target_vol : float, optional
        If specified (e.g., ``0.01`` for 1% monthly volatility as in Jurczenko & Teiletche
        Section 3), causally standardizes each macro factor within each estimation window
        to ``target_vol`` so portfolio leverage is homogeneous across macro factors.
    publication_lag : int, str, or pd.Timedelta
        Point-in-time release lag before a macro observation dated ``t_m`` becomes usable
        out of sample: an integer ``k >= 0`` shifts availability by ``k`` macro periods,
        while a ``Timedelta`` / offset string (e.g. ``"15D"``) shifts availability to
        ``t_m + Timedelta(publication_lag)``.
    ret_type : {"simple", "log"}
        Compounding rule used when aggregating high-frequency ``base_returns`` to macro
        periods (default ``"simple"``).
    """

    def __init__(
        self,
        macro_factors: Union[pd.Series, pd.DataFrame],
        base_returns: pd.DataFrame,
        *,
        daily_returns: Optional[pd.DataFrame] = None,
        method: str = "target-pca",
        risk_estimator: str = "ledoit_wolf",
        orthogonalize: bool = True,
        normalize_weights: Optional[str] = None,
        target_vol: Optional[float] = None,
        publication_lag: Union[int, str, pd.Timedelta] = 0,
        n_pc: Union[int, str] = "bai_ng",
        lasso_min_assets: int = 2,
        iv_ridge: float = 1e-4,
        ret_type: str = "simple",
    ):
        if method not in FMP.VALID_METHODS:
            raise ValueError(f"method must be one of {sorted(FMP.VALID_METHODS)}, got {method!r}.")
        if target_vol is not None and (not np.isfinite(float(target_vol)) or float(target_vol) <= 0.0):
            raise ValueError("target_vol must be a finite positive float when specified.")
        if ret_type not in {"simple", "log"}:
            raise ValueError("ret_type must be 'simple' or 'log'.")

        fac_df = (
            macro_factors.to_frame(name=macro_factors.name or "macro_factor")
            if isinstance(macro_factors, pd.Series)
            else macro_factors.copy()
        )
        if not isinstance(fac_df.index, pd.DatetimeIndex):
            fac_df.index = pd.to_datetime(fac_df.index)
        fac_df = fac_df.sort_index().astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="any")
        if len(fac_df) < 4:
            raise ValueError("macro_factors must contain at least 4 complete time-series observations.")

        if isinstance(base_returns.index, pd.MultiIndex):
            ret_s = base_returns.iloc[:, 0]
            base_df = ret_s.sort_index().unstack(level=1)
        else:
            base_df = base_returns.copy()
        if not isinstance(base_df.index, pd.DatetimeIndex):
            base_df.index = pd.to_datetime(base_df.index)
        base_df = base_df.sort_index().astype(float).replace([np.inf, -np.inf], np.nan)

        if daily_returns is not None:
            d_df = daily_returns.copy()
            if not isinstance(d_df.index, pd.DatetimeIndex):
                d_df.index = pd.to_datetime(d_df.index)
            d_df = d_df.sort_index().astype(float).replace([np.inf, -np.inf], np.nan)
        else:
            d_df = None

        self.method = method
        self.risk_estimator = risk_estimator
        self.orthogonalize = bool(orthogonalize)
        self.normalize_weights = normalize_weights
        self.target_vol = None if target_vol is None else float(target_vol)
        self.publication_lag = publication_lag
        self.n_pc = n_pc
        self.lasso_min_assets = int(lasso_min_assets)
        self.iv_ridge = float(iv_ridge)
        self.ret_type = ret_type

        period_ret, inferred_daily = self._align_period_and_daily_returns(fac_df, base_df, d_df, ret_type)
        common = period_ret.index.intersection(fac_df.index).sort_values()
        valid = period_ret.loc[common].notna().all(axis=1) & fac_df.loc[common].notna().all(axis=1)
        self.period_returns_ = period_ret.loc[common].loc[valid]
        self.macro_factors_ = fac_df.loc[common].loc[valid]
        if len(self.period_returns_) < max(4, self.macro_factors_.shape[1] + 2):
            raise ValueError(
                f"Insufficient aligned period observations ({len(self.period_returns_)}) between macro_factors and base_returns."
            )

        if inferred_daily is not None:
            self.daily_returns_: Optional[pd.DataFrame] = inferred_daily.reindex(columns=self.period_returns_.columns)
        else:
            self.daily_returns_ = None

        self.availability_dates_ = self._compute_availability_dates(self.macro_factors_.index, publication_lag)
        self.fmp_: Optional[FMP] = None
        self.weights_: Optional[pd.DataFrame] = None
        self.betas_: Optional[pd.DataFrame] = None
        self.fitted_factors_: Optional[pd.DataFrame] = None
        self.orthogonal_factors_: Optional[pd.DataFrame] = None
        self.selected_assets_: Dict[str, List[str]] = {}
        self.mfmp_returns_: Optional[pd.DataFrame] = None

    @staticmethod
    def _align_period_and_daily_returns(
        fac_df: pd.DataFrame,
        base_df: pd.DataFrame,
        daily_df: Optional[pd.DataFrame],
        ret_type: str,
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        fac_dt = float(np.median((fac_df.index[1:] - fac_df.index[:-1]).total_seconds()))
        base_dt = float(np.median((base_df.index[1:] - base_df.index[:-1]).total_seconds())) if len(base_df) > 1 else fac_dt

        # Check if base_df is substantially higher frequency than macro_factors (e.g., daily base_returns + monthly macro)
        is_high_freq_base = (fac_dt > 2.5 * max(base_dt, 1.0)) and (len(fac_df.index.intersection(base_df.index)) < len(base_df) // 2)
        if not is_high_freq_base:
            return base_df, daily_df

        high_df = daily_df if daily_df is not None else base_df
        m_dates = fac_df.index
        med_delta = pd.Timedelta(seconds=fac_dt)
        rows: Dict[pd.Timestamp, np.ndarray] = {}
        cols = list(base_df.columns)

        for j, dt_end in enumerate(m_dates):
            dt_start = (m_dates[j - 1] if j > 0 else (dt_end - med_delta))
            sub = base_df.loc[(base_df.index > dt_start) & (base_df.index <= dt_end)]
            if sub.empty:
                continue
            arr = sub.to_numpy(dtype=float)
            if ret_type == "log":
                comp = np.nansum(arr, axis=0)
            else:
                comp = np.nanprod(1.0 + arr, axis=0) - 1.0
            all_nan = np.all(~np.isfinite(arr), axis=0)
            comp[all_nan] = np.nan
            rows[dt_end] = comp

        period_df = pd.DataFrame.from_dict(rows, orient="index", columns=cols).sort_index()
        return period_df, high_df

    @staticmethod
    def _compute_availability_dates(
        period_index: pd.DatetimeIndex,
        publication_lag: Union[int, str, pd.Timedelta],
    ) -> pd.DatetimeIndex:
        if isinstance(publication_lag, (pd.Timedelta, str)):
            delta = pd.Timedelta(publication_lag) if not isinstance(publication_lag, pd.Timedelta) else publication_lag
            if delta < pd.Timedelta(0):
                raise ValueError("publication_lag must be non-negative.")
            return pd.DatetimeIndex(period_index + delta)

        lag_int = int(publication_lag)
        if lag_int < 0:
            raise ValueError("publication_lag must be >= 0.")
        if lag_int == 0:
            return period_index.copy()
        med_delta = period_index[1:] - period_index[:-1]
        step = med_delta.median() if len(med_delta) > 0 else pd.Timedelta(days=30)
        avail: List[pd.Timestamp] = []
        n = len(period_index)
        for i in range(n):
            if i + lag_int < n:
                avail.append(period_index[i + lag_int])
            else:
                avail.append(period_index[-1] + (i + lag_int - (n - 1)) * step)
        return pd.DatetimeIndex(avail)

    def _scale_factors_window(self, fac_win: pd.DataFrame) -> pd.DataFrame:
        if self.target_vol is None:
            return fac_win
        arr = fac_win.to_numpy(dtype=float)
        mu = np.mean(arr, axis=0, keepdims=True)
        sd = np.std(arr, axis=0, ddof=1, keepdims=True)
        scaled = np.where(sd > 1e-15, ((arr - mu) / np.where(sd > 1e-15, sd, 1.0)) * self.target_vol, 0.0)
        return pd.DataFrame(scaled, index=fac_win.index, columns=fac_win.columns)

    def _build_window_fmp(self, ret_win: pd.DataFrame, fac_win: pd.DataFrame) -> FMP:
        f_scaled = self._scale_factors_window(fac_win)
        model = FMP(
            ret_win,
            f_scaled,
            method=self.method,
            risk_estimator=self.risk_estimator,
            orthogonalize=self.orthogonalize,
            normalize_weights=self.normalize_weights,
            n_pc=self.n_pc,
            lasso_min_assets=self.lasso_min_assets,
            iv_ridge=self.iv_ridge,
        )
        model.fit()
        return model

    def fit(self) -> "MacroFMP":
        model = self._build_window_fmp(self.period_returns_, self.macro_factors_)
        self.fmp_ = model
        self.weights_ = model.weights
        self.betas_ = model.betas
        self.fitted_factors_ = model.fitted_factors_
        self.orthogonal_factors_ = model.orthogonal_factors_
        self.selected_assets_ = dict(model.selected_assets_)
        return self

    def get_mfmp(
        self,
        *,
        frequency: str = "auto",
        window_type: str = "expanding",
        window_size: int = 36,
        rebal_step: int = 1,
    ) -> pd.DataFrame:
        """
        Compute Macro Factor-Mimicking Portfolio returns at ``frequency="monthly"`` (period)
        or ``frequency="daily"`` (mixed-frequency daily projection).

        In ``"expanding"`` or ``"rolling"`` mode, weights applied to any period or daily
        return at timestamp ``d`` are estimated strictly from macro observations whose
        ``availability_date < d`` (for daily returns) or ``availability_date < period_end``
        (for period returns), guaranteeing zero macro publication look-ahead.
        """
        freq = str(frequency).strip().lower()
        if freq not in {"auto", "period", "monthly", "daily"}:
            raise ValueError("frequency must be 'auto', 'monthly' ('period'), or 'daily'.")
        if window_type not in {"fixed", "rolling", "expanding"}:
            raise ValueError("window_type must be 'fixed', 'rolling', or 'expanding'.")

        use_daily = (freq == "daily") or (freq == "auto" and self.daily_returns_ is not None)
        if use_daily and self.daily_returns_ is None:
            raise ValueError("daily_returns must be provided (or base_returns must be daily) for frequency='daily'.")

        k_facs = self.macro_factors_.shape[1]
        fac_cols = list(self.macro_factors_.columns)
        min_w = max(4, k_facs + 2)

        if window_type == "fixed":
            self.fit()
            W = self.weights_.to_numpy(dtype=float)
            target_ret = self.daily_returns_.dropna(how="any") if use_daily else self.period_returns_
            out_df = pd.DataFrame(target_ret.to_numpy(dtype=float) @ W, index=target_ret.index, columns=fac_cols)
            self.mfmp_returns_ = out_df
            return out_df

        win = int(window_size)
        if win < min_w:
            raise ValueError(f"window_size ({win}) must be >= {min_w} for {k_facs} macro factor(s).")
        n_periods = len(self.period_returns_)
        if n_periods <= win:
            raise ValueError(f"Insufficient aligned macro periods ({n_periods}) for window_size={win}.")

        # Precompute causal weight schedule indexed by the release date on which period j becomes known
        # Weight set estimated on periods [start : m_count] becomes tradeable strictly AFTER avail_date[m_count - 1]!
        schedule_dates: List[pd.Timestamp] = []
        schedule_weights: List[np.ndarray] = []
        last_model: Optional[FMP] = None

        for m_count in range(win, n_periods + 1):
            if schedule_weights and ((m_count - win) % max(int(rebal_step), 1) != 0):
                continue
            start = (m_count - win) if window_type == "rolling" else 0
            last_model = self._build_window_fmp(
                self.period_returns_.iloc[start:m_count],
                self.macro_factors_.iloc[start:m_count],
            )
            eff_avail = self.availability_dates_[m_count - 1]
            if schedule_dates and eff_avail <= schedule_dates[-1]:
                schedule_dates[-1] = eff_avail
                schedule_weights[-1] = last_model.weights.to_numpy(dtype=float)
            else:
                schedule_dates.append(eff_avail)
                schedule_weights.append(last_model.weights.to_numpy(dtype=float))

        if last_model is not None:
            self.fmp_ = last_model
            self.weights_ = last_model.weights
            self.betas_ = last_model.betas
            self.fitted_factors_ = last_model.fitted_factors_
            self.orthogonal_factors_ = last_model.orthogonal_factors_
            self.selected_assets_ = dict(last_model.selected_assets_)

        sched_idx = pd.DatetimeIndex(schedule_dates)
        target_ret = self.daily_returns_.dropna(how="any") if use_daily else self.period_returns_
        r_mat = target_ret.to_numpy(dtype=float)
        out = np.full((len(target_ret), k_facs), np.nan, dtype=float)

        # For return realized over period/day ending at `dt`, only releases strictly before `dt` (`side="left"`) were tradeable at period entry!
        pos = sched_idx.searchsorted(target_ret.index, side="left") - 1
        for i, p_idx in enumerate(pos):
            if p_idx >= 0:
                out[i, :] = r_mat[i, :] @ schedule_weights[int(p_idx)]

        self.mfmp_returns_ = pd.DataFrame(out, index=target_ret.index, columns=fac_cols).dropna(how="all")
        return self.mfmp_returns_


class PortfolioAnalysis:
    """
    Exact Multi-Factor Additive Return, Euler Variance, and Klein & Chow (2013)
    Symmetric Orthogonal :math:`R^2` Risk Attribution Engine.
    """

    def __init__(
        self,
        returns: Union[pd.Series, pd.DataFrame],
        factors: Union[pd.Series, pd.DataFrame],
        ann_factor: int = 252,
        orthogonalize: bool = False,
    ):
        ret_df = returns.to_frame(name=returns.name or "portfolio") if isinstance(returns, pd.Series) else returns.copy()
        fac_df = factors.to_frame(name=factors.name or "factor") if isinstance(factors, pd.Series) else factors.copy()

        common = ret_df.index.intersection(fac_df.index).sort_values()
        ret_sub = ret_df.loc[common].astype(float).replace([np.inf, -np.inf], np.nan)
        fac_sub = fac_df.loc[common].astype(float).replace([np.inf, -np.inf], np.nan)
        keep_rows = fac_sub.notna().all(axis=1) & ret_sub.notna().any(axis=1)

        self.returns = ret_sub.loc[keep_rows]
        self.raw_factors = fac_sub.loc[keep_rows]
        self.orthogonalize = bool(orthogonalize)
        self.factors = (
            lowdin_orthogonalize(self.raw_factors)
            if (self.orthogonalize and self.raw_factors.shape[1] > 1)
            else self.raw_factors.copy()
        )
        min_req = max(3, self.factors.shape[1] + 2)
        if len(self.returns) < min_req or int(self.returns.notna().sum(axis=0).max()) < min_req:
            raise ValueError(f"Insufficient aligned rows ({len(self.returns)}) for {self.factors.shape[1]} factor(s).")

        self.ann_factor = int(ann_factor)
        self._col_fac_means: Dict[str, pd.Series] = {}
        self._col_fac_cov: Dict[str, np.ndarray] = {}
        self._fit_ols()

    def _fit_ols(self) -> None:
        f_all = self.factors.to_numpy(dtype=float)
        n_rows, k_facs = f_all.shape
        min_req = max(3, k_facs + 2)

        alphas = {}
        betas = {}
        resids = {}
        r2s = {}

        for col in self.returns.columns:
            y_all = self.returns[col].to_numpy(dtype=float)
            mask_c = np.isfinite(y_all)
            n_c = int(np.sum(mask_c))
            if n_c < min_req:
                alphas[col] = np.nan
                betas[col] = np.full(k_facs, np.nan, dtype=float)
                resids[col] = np.full(n_rows, np.nan, dtype=float)
                r2s[col] = np.nan
                self._col_fac_means[col] = pd.Series(np.nan, index=self.factors.columns, dtype=float)
                self._col_fac_cov[col] = np.full((k_facs, k_facs), np.nan, dtype=float)
                continue

            y_c = y_all[mask_c]
            f_c = f_all[mask_c, :]
            y_mean = float(np.mean(y_c))
            f_mean = np.mean(f_c, axis=0)
            dy = y_c - y_mean
            df_mat = f_c - f_mean[None, :]

            f_std = np.std(df_mat, axis=0, ddof=1)
            active_f = f_std > 1e-15
            beta_vec = np.zeros(k_facs, dtype=float)
            if np.any(active_f):
                beta_vec[active_f], _, _, _ = np.linalg.lstsq(df_mat[:, active_f], dy, rcond=None)

            alpha_c = float(y_mean - float(np.dot(f_mean, beta_vec)))
            resid_c = y_c - (alpha_c + f_c @ beta_vec)
            resid_full = np.full(n_rows, np.nan, dtype=float)
            resid_full[mask_c] = resid_c

            ss_res = float(np.dot(resid_c, resid_c))
            ss_tot = float(np.dot(dy, dy))
            r2_c = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-16 else 0.0

            alphas[col] = alpha_c
            betas[col] = beta_vec
            resids[col] = resid_full
            r2s[col] = r2_c
            self._col_fac_means[col] = pd.Series(f_mean, index=self.factors.columns, dtype=float)
            self._col_fac_cov[col] = np.atleast_2d(np.cov(f_c, rowvar=False, ddof=1))

        self._alphas = pd.Series(alphas, index=self.returns.columns, name="alpha", dtype=float)
        self._betas = pd.DataFrame.from_dict(betas, orient="index", columns=self.factors.columns).reindex(self.returns.columns)
        self._resids = pd.DataFrame(resids, index=self.returns.index, columns=self.returns.columns)
        self._r2 = pd.Series(r2s, index=self.returns.columns, name="r_squared", dtype=float)

    def get_correl_matrix(self) -> pd.DataFrame:
        return self.factors.corr()

    def get_cov_matrix(self) -> pd.DataFrame:
        return self.factors.cov()

    def beta_returns(self) -> pd.DataFrame:
        raw_br = pd.DataFrame(
            self.factors.to_numpy(dtype=float) @ self._betas.to_numpy(dtype=float).T,
            index=self.returns.index,
            columns=self.returns.columns,
        )
        return raw_br.where(self.returns.notna())

    def alpha_returns(self) -> pd.DataFrame:
        return self._resids.add(self._alphas, axis=1)

    def return_attribution(self, annualized: bool = True) -> pd.DataFrame:
        mult = float(self.ann_factor) if annualized else 1.0
        rows = {}
        for col in self.returns.columns:
            fac_means = self._col_fac_means[col]
            row = {f: float(self._betas.loc[col, f] * fac_means[f] * mult) for f in self.factors.columns}
            row["alpha"] = float(self._alphas[col] * mult)
            row["total_explained"] = sum(row[f] for f in self.factors.columns)
            row["total_return"] = float(self.returns[col].dropna().mean() * mult)
            row["r_squared"] = float(self._r2[col])
            rows[col] = row
        return pd.DataFrame(rows).T

    def risk_attribution(self) -> pd.DataFrame:
        rows = {}
        for col in self.returns.columns:
            y_s = self.returns[col]
            mask = y_s.notna() & self.factors.notna().all(axis=1)
            n_v = int(mask.sum())
            if n_v < 2:
                row = {f: 0.0 for f in self.factors.columns}
                row["idiosyncratic"] = 0.0
                row["ann_vol"] = np.nan
                rows[col] = row
                continue
            y_v = y_s.loc[mask].to_numpy(dtype=float)
            f_v = self.factors.loc[mask].to_numpy(dtype=float)
            e_v = self._resids.loc[mask, col].to_numpy(dtype=float)
            b = self._betas.loc[col].to_numpy(dtype=float)
            yc = y_v - np.mean(y_v)
            fc = f_v - np.mean(f_v, axis=0, keepdims=True)
            ec = e_v - np.mean(e_v)
            denom = float(n_v - 1)
            marg_var = b * ((fc.T @ yc) / denom)
            idio_var = float(np.dot(ec, yc) / denom)
            tot_var = float(np.dot(yc, yc) / denom)
            if np.isfinite(tot_var) and tot_var > 1e-30:
                row = {f: float(marg_var[i] / tot_var) for i, f in enumerate(self.factors.columns)}
                row["idiosyncratic"] = float(idio_var / tot_var)
            else:
                row = {f: 0.0 for f in self.factors.columns}
                row["idiosyncratic"] = 0.0
            row["ann_vol"] = float(np.sqrt(max(tot_var, 0.0) * self.ann_factor)) if np.isfinite(tot_var) else np.nan
            rows[col] = row
        return pd.DataFrame(rows).T

    def klein_chow_risk_decomposition(self) -> pd.DataFrame:
        """
        Klein & Chow (2013) symmetric Löwdin orthogonal :math:`R^2` systematic risk
        decomposition.

        Unlike raw Euler marginal variance contributions (which can turn negative when
        correlated factors offset), decomposing each asset's return on the symmetric
        variance-preserving Löwdin-orthogonalized factors yields **strictly non-negative,
        order-invariant** factor variance shares ``R^2_k = (beta_orth_k * sigma_k)^2 / sigma_y^2 >= 0``
        satisfying ``sum_k R^2_k == systematic_r2`` and ``systematic_r2 + idiosyncratic == 1.0``.
        """
        fac_cols = list(self.raw_factors.columns)
        k_facs = len(fac_cols)
        min_req = max(3, k_facs + 2)
        rows: Dict[str, Dict[str, float]] = {}
        orth_betas: Dict[str, np.ndarray] = {}

        for col in self.returns.columns:
            y_s = self.returns[col]
            mask = y_s.notna() & self.raw_factors.notna().all(axis=1)
            n_v = int(mask.sum())
            if n_v < min_req:
                row = {f: np.nan for f in fac_cols}
                row["systematic_r2"] = np.nan
                row["idiosyncratic"] = np.nan
                row["ann_vol"] = np.nan
                rows[col] = row
                orth_betas[col] = np.full(k_facs, np.nan, dtype=float)
                continue

            y_v = y_s.loc[mask].to_numpy(dtype=float)
            yc = y_v - float(np.mean(y_v))
            tot_var = float(np.dot(yc, yc) / float(n_v - 1))

            f_orth_df = (
                lowdin_orthogonalize(self.raw_factors.loc[mask])
                if k_facs > 1
                else self.raw_factors.loc[mask].copy()
            )
            fc_orth = f_orth_df.to_numpy(dtype=float) - f_orth_df.to_numpy(dtype=float).mean(axis=0, keepdims=True)
            f_std = np.std(fc_orth, axis=0, ddof=1)
            active = f_std > 1e-15

            b_orth = np.zeros(k_facs, dtype=float)
            if np.any(active):
                # Since fc_orth columns are mutually orthogonal with sample variance f_std^2:
                # beta_orth_k = Cov(f_orth_k, y) / Var(f_orth_k)
                cov_fy = (fc_orth[:, active].T @ yc) / float(n_v - 1)
                b_orth[active] = cov_fy / (f_std[active] ** 2)

            orth_betas[col] = b_orth
            if np.isfinite(tot_var) and tot_var > 1e-30:
                shares = np.maximum(((b_orth * f_std) ** 2) / tot_var, 0.0)
                sys_r2 = float(np.clip(np.sum(shares), 0.0, 1.0))
                row = {fac_cols[i]: float(shares[i]) for i in range(k_facs)}
                row["systematic_r2"] = sys_r2
                row["idiosyncratic"] = float(max(1.0 - sys_r2, 0.0))
            else:
                row = {f: 0.0 for f in fac_cols}
                row["systematic_r2"] = 0.0
                row["idiosyncratic"] = 0.0
            row["ann_vol"] = float(np.sqrt(max(tot_var, 0.0) * self.ann_factor)) if np.isfinite(tot_var) else np.nan
            rows[col] = row

        out = pd.DataFrame(rows).T
        out.attrs["orthogonal_betas"] = pd.DataFrame.from_dict(orth_betas, orient="index", columns=fac_cols).reindex(
            self.returns.columns
        )
        return out
