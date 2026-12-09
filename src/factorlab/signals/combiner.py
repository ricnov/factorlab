"""
Shrinkage IC-Covariance Optimal Alpha Factor Combiner:
    src/factorlab/signals/combiner.py

Reference:
    Qian, E. E., Hua, R. H., & Sorensen, E. H. (2007). "Quantitative Equity Portfolio
    Management: Modern Techniques and Applications" (Chapter 5: Optimal Factor Combination
    via IC Mean-Covariance / ICIR Maximization). Chapman & Hall/CRC.
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np
import pandas as pd

from factorlab.core.base_transform import BaseTransform


class OptimalICFactorCombiner(BaseTransform):
    """
    Causally combines `K` cross-sectional alpha factors to maximize expected out-of-sample
    Information Ratio using shrunk trailing Information Coefficient (IC) mean & covariance:
        w*_t  propto  ( (1 - delta) * Sigma_IC + delta * diag(Sigma_IC) )^{-1} * mu_IC

    Strict Causality Guarantee:
        When combining factors on date `t_i` against an `h`-period forward target (`horizon=h`),
        ONLY historical IC realizations from dates `t_tau` with `tau <= i - h` (whose forward
        returns have already fully realized by `t_i`) enter `(mu_IC, Sigma_IC)`.
    """

    def __init__(
        self,
        factor_cols: List[str],
        target_col: str = "fwd_ret",
        output_col: str = "ic_optimal_alpha",
        horizon: int = 21,
        window_type: str = "rolling",
        window_size: int = 252,
        min_obs: int = 42,
        ic_method: str = "spearman",
        shrinkage: float = 0.35,
        long_only_factors: bool = False,
        cs_standardize_output: bool = True,
    ):
        if not factor_cols or len(factor_cols) < 1:
            raise ValueError("factor_cols must be a non-empty list of factor column names.")
        if int(horizon) < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}.")
        if window_type not in {"rolling", "expanding", "fixed"}:
            raise ValueError(f"window_type must be 'rolling', 'expanding', or 'fixed', got {window_type!r}.")
        if ic_method not in {"spearman", "pearson"}:
            raise ValueError(f"ic_method must be 'spearman' or 'pearson', got {ic_method!r}.")
        if not (0.0 <= float(shrinkage) <= 1.0):
            raise ValueError(f"shrinkage must lie in [0.0, 1.0], got {shrinkage}.")

        super().__init__(
            name="OptimalICFactorCombiner",
            description="Qian-Hua-Sorensen (2007) horizon-purged shrunk IC-covariance factor combiner.",
        )
        self.factor_cols = list(factor_cols)
        self.target_col = target_col
        self.output_col = output_col
        self.horizon = int(horizon)
        self.window_type = window_type
        self.window_size = int(window_size)
        self.min_obs = int(min_obs)
        self.ic_method = ic_method
        self.shrinkage = float(shrinkage)
        self.long_only_factors = bool(long_only_factors)
        self.cs_standardize_output = bool(cs_standardize_output)

        self.fixed_weights_: Optional[pd.Series] = None
        self.ic_history_: Optional[pd.DataFrame] = None
        self.factor_weights_history_: Optional[pd.DataFrame] = None

    @property
    def inputs(self) -> List[str]:
        return list(self.factor_cols)

    def validate_inputs(self, df: pd.DataFrame) -> None:
        super().validate_inputs(df)
        if df.index.has_duplicates:
            raise ValueError("Duplicate (date, ticker) index labels are not supported in OptimalICFactorCombiner.")

    def _compute_daily_ic_matrix(self, df_s: pd.DataFrame) -> pd.DataFrame:
        u_dates = df_s.index.get_level_values(0).unique().sort_values()
        k = len(self.factor_cols)
        if self.target_col not in df_s.columns:
            return pd.DataFrame(np.nan, index=u_dates, columns=self.factor_cols)

        ic_rows = np.full((len(u_dates), k), np.nan, dtype=float)
        sub_all = df_s[[*self.factor_cols, self.target_col]].astype(float).replace([np.inf, -np.inf], np.nan)

        date_pos = {dt: idx for idx, dt in enumerate(u_dates)}
        for dt, grp in sub_all.groupby(level=0, sort=True):
            y = grp[self.target_col]
            if int(y.notna().sum()) < 3:
                continue
            r_idx = date_pos[dt]
            for j, fc in enumerate(self.factor_cols):
                x = grp[fc]
                m = x.notna() & y.notna()
                if int(m.sum()) < 3:
                    continue
                xv = x.loc[m]
                yv = y.loc[m]
                if self.ic_method == "spearman":
                    xv = xv.rank(method="average")
                    yv = yv.rank(method="average")
                xsd = float(xv.std(ddof=1))
                ysd = float(yv.std(ddof=1))
                if xsd <= 1e-15 or ysd <= 1e-15:
                    continue
                ic_rows[r_idx, j] = float(np.corrcoef(xv.to_numpy(dtype=float), yv.to_numpy(dtype=float))[0, 1])

        return pd.DataFrame(ic_rows, index=u_dates, columns=self.factor_cols)

    @staticmethod
    def _solve_nonneg_qp(sigma: np.ndarray, mu: np.ndarray, max_iter: int = 500, tol: float = 1e-13) -> np.ndarray:
        """
        Solves strictly convex KKT non-negative QP `min_{w >= 0} 0.5 * w' sigma w - mu' w`
        for SPD `sigma` via projected Gauss-Seidel coordinate descent.
        """
        k = len(mu)
        if not np.any(mu > 1e-12):
            return np.zeros(k, dtype=float)
        diag_s = np.maximum(np.diag(sigma), 1e-18)
        w = np.maximum(mu / diag_s, 0.0)
        for _ in range(max_iter):
            max_diff = 0.0
            for j in range(k):
                r_j = mu[j] - (float(np.dot(sigma[j, :], w)) - sigma[j, j] * w[j])
                w_new = max(0.0, r_j / diag_s[j])
                diff = abs(w_new - w[j])
                if diff > max_diff:
                    max_diff = diff
                w[j] = w_new
            if max_diff <= tol * max(1.0, float(np.max(w))):
                break
        return w

    def _solve_ic_weights(self, ic_win: np.ndarray) -> np.ndarray:
        k = ic_win.shape[1]
        # Strip rows where every factor IC is NaN
        any_fin = np.any(np.isfinite(ic_win), axis=1)
        ic_clean = ic_win[any_fin]
        if len(ic_clean) < 3:
            return np.zeros(k, dtype=float) if self.long_only_factors else np.full(k, 1.0 / float(k), dtype=float)

        if k == 1:
            col0 = ic_clean[np.isfinite(ic_clean[:, 0]), 0]
            if len(col0) < 3:
                return np.array([0.0], dtype=float)
            mu1 = float(np.mean(col0))
            if self.long_only_factors:
                return np.array([1.0 if mu1 > 1e-12 else 0.0], dtype=float)
            if not np.isfinite(mu1) or abs(mu1) <= 1e-12:
                return np.array([0.0], dtype=float)
            return np.array([1.0 if mu1 > 0.0 else -1.0], dtype=float)

        # Estimate marginal IC mean & std strictly on each factor's own finite dates (avoiding mean-imputation variance deflation)
        fin_mask = np.isfinite(ic_clean)
        col_counts = np.sum(fin_mask, axis=0)
        active = col_counts >= 3
        k_act = int(np.sum(active))
        if k_act == 0:
            return np.zeros(k, dtype=float)
        if k_act == 1:
            out_1 = np.zeros(k, dtype=float)
            j_only = int(np.flatnonzero(active)[0])
            out_1[j_only] = float(self._solve_ic_weights(ic_clean[:, [j_only]])[0])
            return out_1

        act_idx = np.flatnonzero(active)
        ic_act = ic_clean[:, act_idx]
        fin_act = fin_mask[:, act_idx]

        if np.all(fin_act):
            mu_act = np.mean(ic_act, axis=0)
            cov_act = np.atleast_2d(np.cov(ic_act, rowvar=False, ddof=1))
            cov_act = 0.5 * (cov_act + cov_act.T)
        else:
            mu_act = np.zeros(k_act, dtype=float)
            sd_act = np.zeros(k_act, dtype=float)
            for a in range(k_act):
                vals_a = ic_act[fin_act[:, a], a]
                mu_act[a] = float(np.mean(vals_a))
                sd_act[a] = max(float(np.std(vals_a, ddof=1)), 1e-6)

            corr_act = np.eye(k_act, dtype=float)
            for a in range(k_act):
                for b in range(a + 1, k_act):
                    m_ab = fin_act[:, a] & fin_act[:, b]
                    if int(np.sum(m_ab)) >= 3:
                        va = ic_act[m_ab, a]
                        vb = ic_act[m_ab, b]
                        if float(np.std(va, ddof=1)) > 1e-15 and float(np.std(vb, ddof=1)) > 1e-15:
                            r_ab = float(np.corrcoef(va, vb)[0, 1])
                            if np.isfinite(r_ab):
                                corr_act[a, b] = corr_act[b, a] = float(np.clip(r_ab, -1.0, 1.0))

            evals, evecs = np.linalg.eigh(0.5 * (corr_act + corr_act.T))
            corr_psd = evecs @ np.diag(np.maximum(evals, 1e-6)) @ evecs.T
            d_inv = 1.0 / np.sqrt(np.maximum(np.diag(corr_psd), 1e-12))
            corr_psd = corr_psd * np.outer(d_inv, d_inv)
            cov_act = np.outer(sd_act, sd_act) * corr_psd
            cov_act = 0.5 * (cov_act + cov_act.T)

        diag_v = np.maximum(np.diag(cov_act), 1e-10)
        avg_v = max(float(np.mean(diag_v)), 1e-10)
        shrunk_cov = (1.0 - self.shrinkage) * cov_act + self.shrinkage * np.diag(diag_v)
        shrunk_cov = 0.5 * (shrunk_cov + shrunk_cov.T) + np.eye(k_act) * (1e-6 * avg_v)

        if self.long_only_factors:
            raw_act = self._solve_nonneg_qp(shrunk_cov, mu_act)
        else:
            raw_act = np.linalg.solve(shrunk_cov, mu_act)

        raw_w = np.zeros(k, dtype=float)
        raw_w[act_idx] = raw_act
        l1 = float(np.sum(np.abs(raw_w)))
        if not np.isfinite(l1) or l1 <= 1e-12:
            return np.zeros(k, dtype=float)
        return raw_w / l1

    def fit(self, X: pd.DataFrame, y=None) -> "OptimalICFactorCombiner":
        if not isinstance(X, pd.DataFrame) or not isinstance(X.index, pd.MultiIndex):
            raise ValueError("OptimalICFactorCombiner requires a MultiIndex (date, ticker) panel DataFrame.")
        self.validate_inputs(X)
        df_s = X.sort_index()
        if y is not None:
            df_s = df_s.copy()
            y_s = y.iloc[:, 0] if isinstance(y, pd.DataFrame) else pd.Series(y, index=X.index if not isinstance(y, pd.Series) else y.index)
            df_s[self.target_col] = y_s.reindex(df_s.index).astype(float)

        if self.window_type == "fixed":
            if self.target_col not in df_s.columns:
                raise ValueError(f"target_col {self.target_col!r} required in X (or y) for fixed-window fit.")
            ic_df = self._compute_daily_ic_matrix(df_s)
            valid_ic = ic_df.dropna(how="all")
            if len(valid_ic) < 3:
                w_fixed = (
                    np.zeros(len(self.factor_cols), dtype=float)
                    if self.long_only_factors
                    else np.full(len(self.factor_cols), 1.0 / len(self.factor_cols), dtype=float)
                )
            else:
                w_fixed = self._solve_ic_weights(valid_ic.to_numpy(dtype=float))
            self.fixed_weights_ = pd.Series(w_fixed, index=self.factor_cols, name="ic_weights")
        self._is_fitted = True
        return self

    @staticmethod
    def _cs_zscore_df(f_df: pd.DataFrame) -> pd.DataFrame:
        def _z(grp: pd.DataFrame) -> pd.DataFrame:
            mu = grp.mean(axis=0)
            sd = grp.std(axis=0, ddof=1).replace(0.0, np.nan)
            return grp.sub(mu, axis=1).div(sd, axis=1)

        return f_df.groupby(level=0, group_keys=False).apply(_z)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("OptimalICFactorCombiner must be fitted before calling transform().")
        if not isinstance(X, pd.DataFrame) or not isinstance(X.index, pd.MultiIndex):
            raise ValueError("OptimalICFactorCombiner requires a MultiIndex (date, ticker) panel DataFrame.")
        self.validate_inputs(X)

        out = X.copy(deep=True)
        df_s = out.sort_index()
        u_dates = df_s.index.get_level_values(0).unique().sort_values()
        k = len(self.factor_cols)

        f_std = self._cs_zscore_df(df_s[self.factor_cols].astype(float).replace([np.inf, -np.inf], np.nan))

        if self.window_type == "fixed":
            w_mat = np.tile(self.fixed_weights_.to_numpy(dtype=float), (len(u_dates), 1))
            self.factor_weights_history_ = pd.DataFrame(w_mat, index=u_dates, columns=self.factor_cols)
        else:
            if self.target_col not in df_s.columns:
                raise ValueError(
                    f"target_col {self.target_col!r} required in X for causal {self.window_type} IC estimation."
                )
            ic_df = self._compute_daily_ic_matrix(df_s)
            self.ic_history_ = ic_df
            ic_arr = ic_df.to_numpy(dtype=float)
            has_any_ic = np.any(np.isfinite(ic_arr), axis=1)

            w_mat = np.full((len(u_dates), k), np.nan, dtype=float)
            m_obs = max(3, self.min_obs)
            h = self.horizon

            for i in range(len(u_dates)):
                max_tau = i - h
                if max_tau < m_obs - 1:
                    continue
                lo = 0 if self.window_type == "expanding" else max(0, max_tau - self.window_size + 1)
                win_slice = ic_arr[lo : max_tau + 1]
                if int(np.sum(has_any_ic[lo : max_tau + 1])) < m_obs:
                    continue
                w_mat[i, :] = self._solve_ic_weights(win_slice)

            self.factor_weights_history_ = pd.DataFrame(w_mat, index=u_dates, columns=self.factor_cols)

        # Broadcast per-date weights to (date, ticker) panel rows and combine standardized factors
        lvl0 = f_std.index.get_level_values(0)
        w_panel = self.factor_weights_history_.reindex(lvl0).to_numpy(dtype=float)
        f_np = f_std.to_numpy(dtype=float)

        valid_w = np.all(np.isfinite(w_panel), axis=1)
        any_f = np.any(np.isfinite(f_np), axis=1)
        comb_np = np.sum(np.where(np.isfinite(f_np), f_np, 0.0) * np.where(np.isfinite(w_panel), w_panel, 0.0), axis=1)
        comb_np = np.where(valid_w & any_f, comb_np, np.nan)

        comb_s = pd.Series(comb_np, index=f_std.index, dtype=float)
        if self.cs_standardize_output:
            def _z1(s: pd.Series) -> pd.Series:
                sd = float(s.std(ddof=1))
                return ((s - float(s.mean())) / sd) if (np.isfinite(sd) and sd > 1e-12) else (s * 0.0)

            comb_s = comb_s.groupby(level=0, group_keys=False).apply(_z1)

        out[self.output_col] = comb_s.reindex(out.index)
        return out
