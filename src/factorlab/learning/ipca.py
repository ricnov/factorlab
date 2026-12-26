"""
Instrumented Principal Component Analysis (IPCA) for Panel Asset Pricing:
    src/factorlab/learning/ipca.py

Reference:
    Kelly, B. T., Pruitt, S., & Su, Y. (2019). "Characteristics are covariances:
    A unified model of risk and return." Journal of Financial Economics, 134(3), 501-524.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from factorlab.core.base_transform import BaseTransform


class IPCA(BaseTransform):
    """
    Kelly, Pruitt & Su (2019) Instrumented Principal Component Analysis:
        r_{i, t->t+h} = z_{i,t}' Gamma_alpha + z_{i,t}' Gamma_beta f_{t->t+h} + eps_{i, t->t+h}

    Estimates characteristic-to-beta mapping `Gamma_beta` (orthonormal `Gamma_beta' Gamma_beta = I_K`),
    optional anomaly intercept mapping `Gamma_alpha` (`Gamma_beta' Gamma_alpha = 0`), and latent factor
    realizations `f_t` via Alternating Least Squares (ALS) in managed-portfolio space, plus strictly
    causal `horizon`-purged walk-forward `rolling_predict` / `expanding_predict`.
    """

    def __init__(
        self,
        feature_cols: Optional[List[str]] = None,
        target_col: str = "fwd_ret",
        output_col: str = "ipca_pred",
        n_factors: int = 3,
        include_alpha: bool = False,
        rank_standardize: bool = True,
        add_intercept_instrument: bool = True,
        reg_alpha: float = 1e-6,
        max_iter: int = 100,
        tol: float = 1e-6,
        horizon: int = 1,
    ):
        if int(n_factors) < 1:
            raise ValueError(f"n_factors must be >= 1, got {n_factors}.")
        if float(reg_alpha) < 0.0:
            raise ValueError(f"reg_alpha must be >= 0, got {reg_alpha}.")
        if int(max_iter) < 1:
            raise ValueError("max_iter must be >= 1.")
        if int(horizon) < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}.")

        super().__init__(
            name="IPCA",
            description="Kelly, Pruitt & Su (2019) Instrumented Principal Component Analysis.",
        )
        self.feature_cols = list(feature_cols) if feature_cols is not None else None
        self.target_col = target_col
        self.output_col = output_col
        self.n_factors = int(n_factors)
        self.include_alpha = bool(include_alpha)
        self.rank_standardize = bool(rank_standardize)
        self.add_intercept_instrument = bool(add_intercept_instrument)
        self.reg_alpha = float(reg_alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.horizon = int(horizon)

        self.instrument_names_: Optional[List[str]] = None
        self.gamma_beta_: Optional[pd.DataFrame] = None
        self.gamma_alpha_: Optional[pd.Series] = None
        self.factors_: Optional[pd.DataFrame] = None
        self.factor_premia_: Optional[pd.Series] = None
        self.n_iter_: int = 0
        self._converged = True
        self._train_total_r2: Optional[float] = None
        self._train_pred_r2: Optional[float] = None

    @staticmethod
    def _validate_panel_index(X: pd.DataFrame, method_name: str) -> None:
        if not isinstance(X, pd.DataFrame) or not isinstance(X.index, pd.MultiIndex):
            raise ValueError(f"IPCA.{method_name} requires a MultiIndex (date, ticker) panel DataFrame.")
        if X.index.has_duplicates:
            raise ValueError("Duplicate (date, ticker) index labels are not supported in IPCA.")

    def _infer_feature_cols(self, df: pd.DataFrame) -> List[str]:
        if self.feature_cols is not None:
            missing = [c for c in self.feature_cols if c not in df.columns]
            if missing:
                raise ValueError(f"IPCA missing feature_cols in DataFrame: {missing}")
            return list(self.feature_cols)
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cols = [c for c in num_cols if c not in {self.target_col, self.output_col}]
        if not cols:
            raise ValueError("IPCA could not infer numeric feature_cols from DataFrame.")
        return cols

    def _build_instruments(self, df: pd.DataFrame, feat_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
        if not isinstance(df.index, pd.MultiIndex):
            raise ValueError("IPCA requires a MultiIndex (date, ticker) panel DataFrame.")
        z_df = df[feat_cols].astype(float).replace([np.inf, -np.inf], np.nan).copy()
        if self.rank_standardize:
            # Exact zero-mean symmetric midpoint rank ((rk - 0.5) / N_t) - 0.5 in (-0.5, +0.5) per date
            rk = z_df.groupby(level=0).rank(method="average", na_option="keep")
            cnt = z_df.groupby(level=0).transform("count")
            c_min = z_df.groupby(level=0).transform("min")
            c_max = z_df.groupby(level=0).transform("max")
            z_ranked = ((rk - 0.5) / cnt.where(cnt > 0, np.nan)) - 0.5
            const_cs = z_df.notna() & ((cnt <= 1) | ((c_max - c_min).abs() <= 1e-15))
            z_df = z_ranked.where(~const_cs, 0.0)
        names = list(feat_cols)
        if self.add_intercept_instrument:
            const_name = "_const_inst"
            while const_name in names:
                const_name = "_" + const_name
            z_df[const_name] = 1.0
            names.append(const_name)
        return z_df, names

    def _identify_and_anchor(
        self,
        gb: np.ndarray,
        ga: np.ndarray,
        f_mat: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Enforces `Gamma_beta' Gamma_beta = I_K`, `Gamma_beta' Gamma_alpha = 0`, descending factor energy & deterministic signs."""
        k = gb.shape[1]
        # 1. Orthonormalize Gamma_beta via QR
        q_mat, r_mat = np.linalg.qr(gb, mode="reduced")
        diag_r = np.diag(r_mat)
        for j in range(k):
            if abs(diag_r[j]) < 1e-14:
                r_mat[j, j] = 1e-14 if diag_r[j] >= 0.0 else -1e-14
        f_rot = (r_mat @ f_mat.T).T  # (T x K)
        gb_orth = q_mat

        # 2. If include_alpha, shift Gamma_beta-collinear component of Gamma_alpha into factor premia
        if self.include_alpha:
            proj = gb_orth.T @ ga
            ga_orth = ga - gb_orth @ proj
            f_rot = f_rot + proj[None, :]
        else:
            ga_orth = np.zeros(gb.shape[0], dtype=float)

        # 3. Rotate by descending eigenvectors of (1/T) * F'F
        sec_mom = (f_rot.T @ f_rot) / float(max(f_rot.shape[0], 1))
        sec_mom = 0.5 * (sec_mom + sec_mom.T)
        evals, evecs = np.linalg.eigh(sec_mom)
        ord_desc = np.argsort(evals)[::-1]
        u_rot = evecs[:, ord_desc]
        gb_id = gb_orth @ u_rot
        f_id = f_rot @ u_rot

        # 4. Deterministic sign anchor: non-negative mean factor return relative to factor RMS
        f_means = np.mean(f_id, axis=0)
        signs = np.ones(k, dtype=float)
        for j in range(k):
            f_rms = float(np.sqrt(np.mean(f_id[:, j] ** 2)))
            if abs(f_means[j]) > 1e-12 * max(f_rms, 1e-30):
                signs[j] = 1.0 if f_means[j] >= 0.0 else -1.0
            else:
                idx_max = int(np.argmax(np.abs(gb_id[:, j])))
                signs[j] = 1.0 if gb_id[idx_max, j] >= 0.0 else -1.0
        gb_id = gb_id * signs[None, :]
        f_id = f_id * signs[None, :]
        return gb_id, ga_orth, f_id

    def _fit_als_moments(
        self,
        dates_list: list,
        w_list: Union[List[np.ndarray], np.ndarray],
        x_list: Union[List[np.ndarray], np.ndarray],
        l_dim: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        t_cnt = len(dates_list)
        k = min(self.n_factors, l_dim)
        reg_rel = max(self.reg_alpha, 1e-12)

        w_stack = np.asarray(w_list, dtype=float)  # (T x L x L)
        x_mat = np.asarray(x_list, dtype=float) if isinstance(x_list, np.ndarray) else np.vstack(x_list)  # (T x L)
        x_scale = float(np.sqrt(np.mean(x_mat ** 2)))
        if not np.isfinite(x_scale) or x_scale <= 1e-30:
            return np.eye(l_dim, k, dtype=float), np.zeros(l_dim, dtype=float), np.zeros((t_cnt, k), dtype=float), 1

        # Solve ALS on dimensionless unit-RMS moments x_t / x_scale so stopping tolerance `self.tol`,
        # mixed (f_t, 1) Kronecker conditioning, and iteration count `n_iter_` are invariant to return units.
        x_mat_scaled = x_mat / x_scale

        x_cov = (x_mat_scaled.T @ x_mat_scaled) / float(max(t_cnt, 1))
        evals0, evecs0 = np.linalg.eigh(0.5 * (x_cov + x_cov.T))
        gb = evecs0[:, np.argsort(evals0)[::-1][:k]]
        ga = np.zeros(l_dim, dtype=float)
        f_mat = np.zeros((t_cnt, k), dtype=float)

        eye_k = np.eye(k, dtype=float)
        eye_l = np.eye(l_dim, dtype=float)
        k_aug = (k + 1) if self.include_alpha else k
        ones_t = np.ones((t_cnt, 1), dtype=float)

        def _solve_step_a(gb_curr: np.ndarray, ga_curr: np.ndarray) -> np.ndarray:
            gwg = np.einsum("li,tlm,mj->tij", gb_curr, w_stack, gb_curr)
            gwg = 0.5 * (gwg + np.swapaxes(gwg, 1, 2))
            tr_scale = np.maximum(np.trace(gwg, axis1=1, axis2=2) / float(k), 1e-12)
            lhs_f = gwg + (reg_rel * tr_scale)[:, None, None] * eye_k[None, :, :]
            x_eff = (x_mat_scaled - (w_stack @ ga_curr)) if self.include_alpha else x_mat_scaled
            rhs_f = x_eff @ gb_curr
            return np.linalg.solve(lhs_f, rhs_f[:, :, None])[..., 0]

        n_it = 0
        for it in range(1, self.max_iter + 1):
            n_it = it
            gb_prev = gb.copy()
            ga_prev = ga.copy()
            proj_prev = gb_prev @ gb_prev.T

            # Step A: Update latent factor realizations f_t across all dates simultaneously
            f_mat = _solve_step_a(gb, ga)

            # Step B: Update Gamma_beta (and Gamma_alpha) jointly via vectorized Kronecker normal equations
            f_aug = np.hstack([f_mat, ones_t]) if self.include_alpha else f_mat
            lhs_g = np.einsum("tp,tq,tij->piqj", f_aug, f_aug, w_stack).reshape(l_dim * k_aug, l_dim * k_aug)
            rhs_g = (f_aug.T @ x_mat_scaled).reshape(l_dim * k_aug)

            # Dimensionless per-block trace regularization so factor and alpha blocks remain scale-equivariant
            for blk_j in range(k_aug):
                sl = slice(blk_j * l_dim, (blk_j + 1) * l_dim)
                blk_tr = max(float(np.trace(lhs_g[sl, sl])) / float(l_dim), 1e-18)
                lhs_g[sl, sl] = lhs_g[sl, sl] + (reg_rel * blk_tr) * eye_l

            g_vec = np.linalg.solve(0.5 * (lhs_g + lhs_g.T), rhs_g)
            # Note: np.kron(ft_aug, x_t) stacks blocks by factor index j in 0..k_aug-1 of length L
            g_full = g_vec.reshape(k_aug, l_dim).T  # (L x k_aug)
            if self.include_alpha:
                gb_raw = g_full[:, :k]
                ga_raw = g_full[:, k]
            else:
                gb_raw = g_full
                ga_raw = np.zeros(l_dim, dtype=float)

            gb, ga, f_mat = self._identify_and_anchor(gb_raw, ga_raw, f_mat)

            diff_b = min(
                float(np.max(np.abs(gb - gb_prev))),
                float(np.max(np.abs((gb @ gb.T) - proj_prev))),
            )
            diff_a = float(np.max(np.abs(ga - ga_prev))) if self.include_alpha else 0.0
            if max(diff_b, diff_a) < self.tol:
                break

        self._converged = bool(max(diff_b, diff_a) < self.tol)

        # Final synchronized Step-A GLS solve for f_t given converged (Gamma_beta, Gamma_alpha),
        # followed by orthogonal eigen-ordering (which commutes exactly with trace-scaled Step A)
        f_mat = _solve_step_a(gb, ga)
        gb, ga, f_mat = self._identify_and_anchor(gb, ga, f_mat)
        return gb, ga * x_scale, f_mat * x_scale, n_it

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "IPCA":
        self._validate_panel_index(X, "fit")

        df_s = X.sort_index()
        feat_cols = self._infer_feature_cols(df_s)
        if y is not None:
            y_s = y.reindex(df_s.index).astype(float)
        else:
            if self.target_col not in df_s.columns:
                raise ValueError(f"target_col {self.target_col!r} not found in DataFrame.")
            y_s = df_s[self.target_col].astype(float)

        z_df, inst_names = self._build_instruments(df_s, feat_cols)
        l_dim = len(inst_names)
        if self.n_factors > l_dim:
            raise ValueError(
                f"n_factors ({self.n_factors}) cannot exceed number of instruments ({l_dim})."
            )

        valid_mask = y_s.notna() & np.isfinite(y_s) & z_df.notna().all(axis=1)
        z_valid = z_df.loc[valid_mask]
        y_valid = y_s.loc[valid_mask]

        dates_list = []
        w_list = []
        x_list = []
        min_cs = max(self.n_factors + 1, 3)

        for dt, z_grp in z_valid.groupby(level=0, sort=True):
            n_t = len(z_grp)
            if n_t < min_cs:
                continue
            z_np = z_grp.to_numpy(dtype=float)
            r_np = y_valid.loc[z_grp.index].to_numpy(dtype=float)
            dates_list.append(dt)
            w_list.append((z_np.T @ z_np) / float(n_t))
            x_list.append((z_np.T @ r_np) / float(n_t))

        if len(dates_list) < max(self.n_factors + 2, 5):
            raise ValueError(
                f"Insufficient valid cross-sectional dates ({len(dates_list)}) to fit IPCA."
            )

        gb, ga, f_mat, n_it = self._fit_als_moments(dates_list, w_list, x_list, l_dim)
        fac_cols = [f"IPCA_{j + 1}" for j in range(gb.shape[1])]

        self.feature_cols = feat_cols
        self.instrument_names_ = inst_names
        self.gamma_beta_ = pd.DataFrame(gb, index=inst_names, columns=fac_cols)
        self.gamma_alpha_ = pd.Series(ga, index=inst_names, name="gamma_alpha")
        self.factors_ = pd.DataFrame(f_mat, index=pd.Index(dates_list, name="date"), columns=fac_cols)
        self.factor_premia_ = self.factors_.mean(axis=0).rename("factor_premia")
        self.n_iter_ = n_it
        if not self._converged:
            warnings.warn(
                f"IPCA stopped after max_iter={self.max_iter} steps before the coefficients settled (tol={self.tol:g}); raise max_iter.",
                RuntimeWarning, stacklevel=2,
            )

        # Compute Kelly-Pruitt-Su uncentered Total R^2 and Predictive R^2 on training sample
        f_map = {dates_list[i]: f_mat[i, :] for i in range(len(dates_list))}
        lam_f = self.factor_premia_.to_numpy(dtype=float)
        ss_tot = 0.0
        ss_res_tot = 0.0
        ss_res_pred = 0.0
        for dt, z_grp in z_valid.groupby(level=0, sort=True):
            if dt not in f_map:
                continue
            z_np = z_grp.to_numpy(dtype=float)
            r_np = y_valid.loc[z_grp.index].to_numpy(dtype=float)
            r_hat_tot = z_np @ (ga + gb @ f_map[dt])
            r_hat_pred = z_np @ (ga + gb @ lam_f)
            ss_tot += float(np.dot(r_np, r_np))
            ss_res_tot += float(np.sum((r_np - r_hat_tot) ** 2))
            ss_res_pred += float(np.sum((r_np - r_hat_pred) ** 2))

        self._train_total_r2 = float(1.0 - ss_res_tot / ss_tot) if ss_tot > 1e-24 else np.nan
        self._train_pred_r2 = float(1.0 - ss_res_pred / ss_tot) if ss_tot > 1e-24 else np.nan
        self._is_fitted = True
        return self

    def total_r2(self) -> float:
        if not self._is_fitted:
            raise RuntimeError("IPCA must be fitted before calling total_r2().")
        return float(self._train_total_r2)

    def predictive_r2(self) -> float:
        if not self._is_fitted:
            raise RuntimeError("IPCA must be fitted before calling predictive_r2().")
        return float(self._train_pred_r2)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Predicts conditional expected returns `z_{i,t}' (Gamma_alpha + Gamma_beta * mean(f_train))`."""
        if not self._is_fitted or self.gamma_beta_ is None:
            raise RuntimeError("IPCA must be fitted before calling predict().")
        self._validate_panel_index(X, "predict")
        df_s = X.sort_index()
        z_df, _ = self._build_instruments(df_s, self.feature_cols)
        valid = z_df.notna().all(axis=1)

        pred_coef = self.gamma_alpha_.to_numpy(dtype=float) + (
            self.gamma_beta_.to_numpy(dtype=float) @ self.factor_premia_.to_numpy(dtype=float)
        )
        preds = pd.Series(np.nan, index=df_s.index, name=self.output_col, dtype=float)
        if valid.any():
            preds.loc[valid] = z_df.loc[valid].to_numpy(dtype=float) @ pred_coef
        return preds.reindex(X.index)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("IPCA must be fitted before calling transform().")
        self._validate_panel_index(X, "transform")
        out = X.copy(deep=True)
        out[self.output_col] = self.predict(out)
        return out

    def rolling_predict(
        self,
        X: pd.DataFrame,
        window_size: int = 252,
        min_obs: int = 84,
        refit_step: int = 21,
        expanding: bool = False,
    ) -> pd.Series:
        """
        Strictly causal `horizon`-purged walk-forward IPCA return forecasts across `(date, ticker)` panels.
        At forecast date `t_i`, fits IPCA ONLY on historical dates `t_tau` with `tau <= i - self.horizon`
        so overlapping `h`-period forward labels never leak into date `t_i`'s forecast.
        """
        self._validate_panel_index(X, "rolling_predict")
        if int(refit_step) < 1:
            raise ValueError("refit_step must be >= 1.")

        df_s = X.sort_index()
        feat_cols = self._infer_feature_cols(df_s)
        if self.target_col not in df_s.columns:
            raise ValueError(f"target_col {self.target_col!r} required in X for rolling_predict.")

        # _build_instruments is purely cross-sectional within each date (level=0), with zero cross-date coupling
        z_df, inst_names = self._build_instruments(df_s, feat_cols)
        l_dim = len(inst_names)
        if self.n_factors > l_dim:
            raise ValueError(
                f"n_factors ({self.n_factors}) cannot exceed number of instruments ({l_dim})."
            )

        lvl0 = df_s.index.get_level_values(0)
        u_dates = lvl0.unique().sort_values()
        n_dates = len(u_dates)
        lvl0_arr = lvl0.to_numpy()
        u_arr = u_dates.to_numpy()
        date_starts = np.searchsorted(lvl0_arr, u_arr, side="left")
        date_ends = np.searchsorted(lvl0_arr, u_arr, side="right")

        z_full = z_df.to_numpy(dtype=float, copy=True)
        y_full = df_s[self.target_col].to_numpy(dtype=float, copy=True)
        y_full[~np.isfinite(y_full)] = np.nan
        z_row_ok = ~np.isnan(z_full).any(axis=1)
        both_ok = z_row_ok & ~np.isnan(y_full)

        # Precompute per-date cross-sectional moments W_t and X_t once (strictly within each date t)
        min_cs = max(self.n_factors + 1, 3)
        w_per_date = np.zeros((n_dates, l_dim, l_dim), dtype=float)
        x_per_date = np.zeros((n_dates, l_dim), dtype=float)
        valid_date_flag = np.zeros(n_dates, dtype=bool)
        for i in range(n_dates):
            s_pos, e_pos = date_starts[i], date_ends[i]
            ok_i = both_ok[s_pos:e_pos]
            n_t = int(ok_i.sum())
            if n_t < min_cs:
                continue
            z_np = z_full[s_pos:e_pos][ok_i]
            r_np = y_full[s_pos:e_pos][ok_i]
            w_per_date[i] = (z_np.T @ z_np) / float(n_t)
            x_per_date[i] = (z_np.T @ r_np) / float(n_t)
            valid_date_flag[i] = True

        pred_vals = np.full(len(df_s), np.nan, dtype=float)
        curr_coef: Optional[np.ndarray] = None
        steps_since_fit = int(refit_step)
        h = self.horizon
        w = int(window_size)
        m_dates = max(int(min_obs), self.n_factors + 2, 5)
        n_fits = n_open = 0

        for i in range(n_dates):
            max_train_i = i - h
            if max_train_i < 0:
                continue
            lo_i = 0 if expanding else max(0, max_train_i - w + 1)
            valid_idx = np.flatnonzero(valid_date_flag[lo_i : max_train_i + 1]) + lo_i
            if len(valid_idx) < m_dates:
                continue

            if curr_coef is None or steps_since_fit >= int(refit_step):
                gb, ga, f_mat, _ = self._fit_als_moments(
                    valid_idx.tolist(),
                    w_per_date[valid_idx],
                    x_per_date[valid_idx],
                    l_dim,
                )
                curr_coef = ga + (gb @ np.mean(f_mat, axis=0))
                steps_since_fit = 0
                n_fits += 1
                n_open += not self._converged

            s_pos, e_pos = date_starts[i], date_ends[i]
            ok_z = z_row_ok[s_pos:e_pos]
            if ok_z.any():
                sub_pred = np.full(e_pos - s_pos, np.nan, dtype=float)
                sub_pred[ok_z] = z_full[s_pos:e_pos][ok_z] @ curr_coef
                pred_vals[s_pos:e_pos] = sub_pred
            steps_since_fit += 1

        if n_open:
            warnings.warn(
                f"{n_open} of {n_fits} IPCA refits stopped after max_iter={self.max_iter} steps before the coefficients settled; "
                "the forecasts depend on where they stopped. Raise max_iter.",
                RuntimeWarning, stacklevel=2,
            )
        return pd.Series(pred_vals, index=df_s.index, name=self.output_col, dtype=float).reindex(X.index)
