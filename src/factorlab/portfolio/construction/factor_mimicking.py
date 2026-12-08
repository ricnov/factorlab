"""
Modernized V2 Factor-Mimicking Portfolio (FMP) & Factor Attribution Module:
    src/factorlab/portfolio/construction/factor_mimicking.py

Audit Pass 4 Fixes:
  - Scale-relative covariance eigenvalue floor `max(1e-12, 1e-8 * avg_diag)`
    (preserves precision on low-vol bonds, FX, and intraday bars).
  - Validates minimum aligned observations (`T >= K + 2`) in `FMP` and `PortfolioAnalysis`.
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

try:
    from factorlab.risk.estimators.covariance import RiskMetrics
except ImportError:
    RiskMetrics = None


def _lowdin_orthogonalize(factors_df: pd.DataFrame) -> pd.DataFrame:
    arr = factors_df.to_numpy(dtype=float)
    if arr.shape[0] <= 1 or arr.shape[1] <= 1:
        return factors_df.copy()
    mu = arr.mean(axis=0, keepdims=True)
    xc = arr - mu
    std = np.std(xc, axis=0, ddof=1)
    active = std > 1e-15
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
    out[:, active] = z_orth * std[active][None, :] + mu[:, active]
    return pd.DataFrame(out, index=factors_df.index, columns=factors_df.columns)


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
    floor = (1e-8 * avg_diag) if avg_diag > 1e-30 else 1e-12
    eigvals, eigvecs = np.linalg.eigh(cov_mat)
    reg = eigvecs @ np.diag(np.maximum(eigvals, floor)) @ eigvecs.T
    return 0.5 * (reg + reg.T)


class FMP:
    """Factor-Mimicking Portfolio constructor (OLS-CSR, WLS-CSR, GLS/ML, MCP)."""

    VALID_METHODS = {"ols-csr", "wls-csr", "mcp", "ml"}

    def __init__(
        self,
        returns: pd.DataFrame,
        factors: Union[pd.Series, pd.DataFrame],
        method: str = "ml",
        risk_estimator: str = "ledoit_wolf",
        orthogonalize: bool = False,
        normalize_weights: Optional[str] = None,
        ann_factor: Optional[int] = None,
    ):
        if method not in self.VALID_METHODS:
            raise ValueError(f"Invalid method '{method}'. Must be one of {sorted(self.VALID_METHODS)}.")
        if normalize_weights not in {None, "unit_l1", "dollar_neutral"}:
            raise ValueError("normalize_weights must be None, 'unit_l1', or 'dollar_neutral'.")

        self.method = method
        self.risk_estimator = risk_estimator
        self.orthogonalize = bool(orthogonalize)
        self.normalize_weights = normalize_weights
        self.ann_factor = ann_factor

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
        idio_floor = (1e-10 * avg_var) if avg_var > 1e-30 else 1e-16
        idio_var = np.maximum(np.sum(resid ** 2, axis=0) / float(dof), idio_floor)
        return coef[0, :], coef[1:, :].T, idio_var

    def _compute_weights_window(self, ret_win: pd.DataFrame, fac_win: pd.DataFrame) -> np.ndarray:
        fac_eff = _lowdin_orthogonalize(fac_win) if (self.orthogonalize and fac_win.shape[1] > 1) else fac_win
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
                return W0 - (s_inv_1 @ (ones.T @ W0)) / denom if denom > 1e-30 else (W0 - W0.mean(axis=0, keepdims=True))

            if can_jointly_constrain:
                if self.method == "ols-csr":
                    return B_aug @ np.linalg.pinv(B_aug.T @ B_aug) @ rhs
                if self.method == "wls-csr":
                    inv_d = 1.0 / idio_var
                    d_inv_ba = B_aug * inv_d[:, None]
                    return d_inv_ba @ np.linalg.pinv(B_aug.T @ d_inv_ba) @ rhs
                inv_cov = np.linalg.pinv(_estimate_cov(ret_win, self.risk_estimator))
                s_inv_ba = inv_cov @ B_aug
                return s_inv_ba @ np.linalg.pinv(B_aug.T @ s_inv_ba) @ rhs

        if self.method == "ols-csr":
            W = B @ np.linalg.pinv(B.T @ B)
        elif self.method == "wls-csr":
            inv_d = 1.0 / idio_var
            d_inv_b = B * inv_d[:, None]
            W = d_inv_b @ np.linalg.pinv(B.T @ d_inv_b)
        elif self.method == "ml":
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

        return W

    def fit(self) -> "FMP":
        fac_eff = _lowdin_orthogonalize(self.factors) if (self.orthogonalize and self.factors.shape[1] > 1) else self.factors
        _, B, idio_var = self._estimate_exposures(self.returns, fac_eff)
        self.betas = pd.DataFrame(B, index=self.return_cols, columns=self.factor_cols)
        self.idio_var = pd.Series(idio_var, index=self.return_cols, name="idio_var")
        self.weights = pd.DataFrame(self._compute_weights_window(self.returns, self.factors), index=self.return_cols, columns=self.factor_cols)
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
            self.fmp_returns = pd.DataFrame(self.returns.to_numpy(dtype=float) @ W, index=self.index, columns=self.factor_cols)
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
        for t in range(window_size, t_obs):
            if curr_w is None or ((t - window_size) % max(rebal_step, 1) == 0):
                start = (t - window_size) if window_type == "rolling" else 0
                curr_w = self._compute_weights_window(self.returns.iloc[start:t], self.factors.iloc[start:t])
            out[t, :] = r_np[t, :] @ curr_w

        self.weights = pd.DataFrame(curr_w, index=self.return_cols, columns=self.factor_cols)
        self.fmp_returns = pd.DataFrame(out, index=self.index, columns=self.factor_cols).dropna(how="all")
        return self.fmp_returns


class PortfolioAnalysis:
    """Exact Multi-Factor Additive Return & Euler Variance Attribution Engine."""

    def __init__(self, returns: Union[pd.Series, pd.DataFrame], factors: Union[pd.Series, pd.DataFrame], ann_factor: int = 252):
        ret_df = returns.to_frame(name=returns.name or "portfolio") if isinstance(returns, pd.Series) else returns.copy()
        fac_df = factors.to_frame(name=factors.name or "factor") if isinstance(factors, pd.Series) else factors.copy()

        common = ret_df.index.intersection(fac_df.index).sort_values()
        ret_sub = ret_df.loc[common].astype(float).replace([np.inf, -np.inf], np.nan)
        fac_sub = fac_df.loc[common].astype(float).replace([np.inf, -np.inf], np.nan)
        keep_rows = fac_sub.notna().all(axis=1) & ret_sub.notna().any(axis=1)

        self.returns = ret_sub.loc[keep_rows]
        self.factors = fac_sub.loc[keep_rows]
        min_req = max(3, self.factors.shape[1] + 2)
        if len(self.returns) < min_req or int(self.returns.notna().sum(axis=0).max()) < min_req:
            raise ValueError(f"Insufficient aligned rows ({len(self.returns)}) for {self.factors.shape[1]} factor(s).")

        self.ann_factor = int(ann_factor)
        self._col_fac_means = {}
        self._col_fac_cov = {}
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

    def get_correl_matrix(self) -> pd.DataFrame: return self.factors.corr()
    def get_cov_matrix(self) -> pd.DataFrame: return self.factors.cov()

    def beta_returns(self) -> pd.DataFrame:
        raw_br = pd.DataFrame(self.factors.to_numpy(dtype=float) @ self._betas.to_numpy(dtype=float).T, index=self.returns.index, columns=self.returns.columns)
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
