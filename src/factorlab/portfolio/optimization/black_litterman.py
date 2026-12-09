"""
Bayesian Black-Litterman Factor-Views Portfolio Optimizer:
    src/factorlab/portfolio/optimization/black_litterman.py

References:
    - Black, F., & Litterman, R. (1992). "Global Portfolio Optimization."
      Financial Analysts Journal, 48(5), 28-43.
    - He, G., & Litterman, R. (1999). "The Intuition Behind Black-Litterman Model Portfolios."
    - Idzorek, T. M. (2005). "A Step-by-Step Guide to the Black-Litterman Model."
    - Walters, J. (2014). "The Black-Litterman Model in Detail."
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union
from warnings import warn

import numpy as np
import pandas as pd
from scipy.optimize import minimize

try:
    import cvxpy as cp

    _HAS_CVXPY = True
except ImportError:
    cp = None
    _HAS_CVXPY = False

from factorlab.portfolio.optimization.mvo import MeanVarianceOptimizer


class BlackLittermanOptimizer(MeanVarianceOptimizer):
    """
    Bayesian Black-Litterman Optimizer combining reverse-optimized equilibrium prior returns
    `Pi = delta * Sigma * w_eq` with cross-sectional alpha signal views `(P, Q, Omega)` via
    Woodbury-exact posterior mean & covariance `(mu_BL, Sigma_BL)` under Idzorek (2005) view confidence.

    Utility optimized:
        max_w  w' mu_BL - (delta / 2) * w' Sigma_BL w - turnover_penalty * ||w - w_{t-1}||_1
    so zero views (`signals=None` or `view_confidence -> 0`) with `use_posterior_cov=False`
    analytically recovers `w* = w_eq` under unconstrained optimization.
    """

    VALID_VIEW_MODES = {"absolute", "factor_characteristic"}

    def __init__(
        self,
        risk_aversion: float = 2.5,
        tau: float = 0.05,
        view_confidence: float = 0.50,
        ic: Optional[float] = 0.05,
        view_mode: str = "absolute",
        prior_weights: Optional[Union[str, pd.Series, Dict[str, float]]] = "equal",
        use_posterior_cov: bool = True,
        turnover_penalty: float = 0.0,
        max_weight: float = 1.0,
        min_weight: float = 0.0,
        budget: float = 1.0,
        dollar_neutral: bool = False,
        fully_invested: bool = True,
        risk_estimator: str = "ledoit_wolf",
        solver: Optional[str] = None,
        **kwargs: Any,
    ):
        if float(tau) <= 0.0 or not np.isfinite(float(tau)):
            raise ValueError(f"tau must be finite and > 0, got {tau}.")
        if not (0.0 <= float(view_confidence) <= 1.0):
            raise ValueError(f"view_confidence must lie in [0.0, 1.0], got {view_confidence}.")
        if view_mode not in self.VALID_VIEW_MODES:
            raise ValueError(f"view_mode must be one of {sorted(self.VALID_VIEW_MODES)}, got {view_mode!r}.")
        if isinstance(prior_weights, str) and prior_weights not in {"equal", "inverse_vol"}:
            raise ValueError("String prior_weights must be 'equal' or 'inverse_vol'.")

        super().__init__(
            risk_aversion=risk_aversion,
            turnover_penalty=turnover_penalty,
            max_weight=max_weight,
            min_weight=min_weight,
            budget=budget,
            dollar_neutral=dollar_neutral,
            fully_invested=fully_invested,
            risk_estimator=risk_estimator,
            solver=solver,
            ic=ic,
            **kwargs,
        )
        self.name = "BlackLittermanOptimizer"
        self.description = (
            "Bayesian Black-Litterman optimizer with Idzorek (2005) confidence and posterior covariance."
        )
        self.tau = float(tau)
        self.view_confidence = float(view_confidence)
        self.view_mode = view_mode
        self.prior_weights = prior_weights
        self.use_posterior_cov = bool(use_posterior_cov)

        self.equilibrium_weights_: Optional[pd.Series] = None
        self.prior_returns_: Optional[pd.Series] = None
        self.posterior_returns_: Optional[pd.Series] = None
        self.posterior_cov_: Optional[pd.DataFrame] = None

    def _resolve_prior_weights(self, asset_names: List[str], cov_np: np.ndarray) -> np.ndarray:
        n = len(asset_names)
        if self.dollar_neutral:
            # Dollar-neutral books have zero net market exposure in prior equilibrium
            return np.zeros(n, dtype=float)

        if isinstance(self.prior_weights, (pd.Series, dict)):
            s = pd.Series(self.prior_weights).reindex(asset_names).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            s = s.clip(lower=0.0)
            tot = float(s.sum())
            if tot > 1e-12:
                return (s.to_numpy(dtype=float) / tot) * self.budget

        if self.prior_weights == "inverse_vol":
            sd = np.sqrt(np.maximum(np.diag(cov_np), 0.0))
            inv_sd = np.where(sd > 1e-15, 1.0 / sd, 0.0)
            tot = float(np.sum(inv_sd))
            if tot > 1e-15:
                return (inv_sd / tot) * self.budget

        return np.full(n, self.budget / float(n), dtype=float)

    def compute_posterior(
        self,
        cov_np: np.ndarray,
        asset_names: List[str],
        signals: Optional[pd.Series],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes exact Black-Litterman posterior `(mu_BL, Sigma_BL)` via Kalman/Woodbury update
        (singularity-free across the entire Idzorek confidence domain `view_confidence in [0, 1]`).
        """
        n = len(asset_names)
        w_eq = self._resolve_prior_weights(asset_names, cov_np)
        pi = self.risk_aversion * (cov_np @ w_eq)
        sigma_0 = self.tau * cov_np

        self.equilibrium_weights_ = pd.Series(w_eq, index=asset_names, name="w_eq", dtype=float)
        self.prior_returns_ = pd.Series(pi, index=asset_names, name="pi_prior", dtype=float)

        # Pure prior limit when signals are absent or view_confidence == 0
        if signals is None or self.view_confidence <= 1e-12:
            mu_post = pi.copy()
            cov_post = (cov_np + sigma_0) if self.use_posterior_cov else cov_np.copy()
            cov_post = self._regularize_cov_matrix(cov_post)
            self.posterior_returns_ = pd.Series(mu_post, index=asset_names, name="mu_bl", dtype=float)
            self.posterior_cov_ = pd.DataFrame(cov_post, index=asset_names, columns=asset_names)
            return mu_post, cov_post

        sig_s = signals.reindex(asset_names).astype(float).replace([np.inf, -np.inf], np.nan)
        valid_mask = sig_s.notna().to_numpy(dtype=bool)
        if not np.any(valid_mask):
            mu_post = pi.copy()
            cov_post = self._regularize_cov_matrix((cov_np + sigma_0) if self.use_posterior_cov else cov_np)
            self.posterior_returns_ = pd.Series(mu_post, index=asset_names, name="mu_bl", dtype=float)
            self.posterior_cov_ = pd.DataFrame(cov_post, index=asset_names, columns=asset_names)
            return mu_post, cov_post

        raw_sig = sig_s.fillna(0.0).to_numpy(dtype=float)
        sigma_vec = np.sqrt(np.maximum(np.diag(cov_np), 0.0))

        # Idzorek (2005) uncertainty multiplier: alpha_idz = (1 - c) / c (equals 1.0 at c = 0.50 -> He & Litterman 1999!)
        c_eff = min(max(self.view_confidence, 1e-12), 1.0)
        alpha_idz = (1.0 - c_eff) / c_eff

        if self.view_mode == "factor_characteristic":
            s_act = raw_sig.copy()
            s_centered = np.where(valid_mask, s_act - float(np.mean(s_act[valid_mask])), 0.0)
            l1_norm = float(np.sum(np.abs(s_centered)))
            scale_ref = max(1.0, float(np.sum(np.abs(s_act[valid_mask]))))
            if l1_norm <= 1e-14 * scale_ref:
                # Flat cross-sectional signal carries zero long-short factor characteristic view -> equilibrium prior
                mu_post = pi.copy()
                cov_post = self._regularize_cov_matrix((cov_np + sigma_0) if self.use_posterior_cov else cov_np)
                self.posterior_returns_ = pd.Series(mu_post, index=asset_names, name="mu_bl", dtype=float)
                self.posterior_cov_ = pd.DataFrame(cov_post, index=asset_names, columns=asset_names)
                return mu_post, cov_post

            # Unit long / unit short characteristic factor portfolio (1'p = 0, ||p||_1 = 2)
            p_row = (2.0 * s_centered / l1_norm).reshape(1, n)
            p_mat = p_row
            if self.ic is not None:
                port_sd = float(np.sqrt(max(float((p_row @ cov_np @ p_row.T).item()), 0.0)))
                q_vec = np.array([float((p_row @ pi).item()) + float(self.ic) * port_sd], dtype=float)
            else:
                # Direct active return view units
                q_vec = np.array([float((p_row @ (pi + raw_sig)).item())], dtype=float)
        else:
            p_mat = np.eye(n, dtype=float)[valid_mask, :]
            if self.ic is not None:
                q_vec = pi[valid_mask] + float(self.ic) * sigma_vec[valid_mask] * raw_sig[valid_mask]
            else:
                q_vec = pi[valid_mask] + raw_sig[valid_mask]

        p_s0_pt = p_mat @ sigma_0 @ p_mat.T
        prior_view_var = np.maximum(np.diag(p_s0_pt), 1e-30)
        omega = np.diag(alpha_idz * prior_view_var)

        # Kalman / Woodbury update: S_v = P * Sigma_0 * P' + Omega
        s_v = 0.5 * (p_s0_pt + p_s0_pt.T) + omega
        # Scale-relative jitter for exact invertibility even at c = 1.0 (Omega = 0)
        sv_trace = float(np.mean(np.maximum(np.diag(s_v), 0.0)))
        s_v_reg = s_v + np.eye(s_v.shape[0]) * max(1e-14 * sv_trace, 1e-24)

        s0_pt = sigma_0 @ p_mat.T
        kalman_gain = np.linalg.solve(s_v_reg, s0_pt.T).T  # Sigma_0 * P' * S_v^{-1}

        mu_post = pi + kalman_gain @ (q_vec - (p_mat @ pi))
        m_post = sigma_0 - kalman_gain @ (p_mat @ sigma_0)
        m_post = 0.5 * (m_post + m_post.T)
        cov_post = (cov_np + m_post) if self.use_posterior_cov else cov_np.copy()
        cov_post = self._regularize_cov_matrix(cov_post)

        self.posterior_returns_ = pd.Series(mu_post, index=asset_names, name="mu_bl", dtype=float)
        self.posterior_cov_ = pd.DataFrame(cov_post, index=asset_names, columns=asset_names)
        return mu_post, cov_post

    def _compute_weights(
        self,
        estimators: Dict[str, Any],
        signals: Optional[pd.Series],
        current_weights: Optional[pd.Series],
    ) -> pd.Series:
        n_assets = estimators["n_assets"]
        asset_names = estimators["assets"]
        cov_np = estimators.get("cov_matrix_np", np.asarray(estimators["cov_matrix"], dtype=float))

        mu_bl, cov_bl = self.compute_posterior(cov_np, asset_names, signals)
        prev_w = (
            current_weights.reindex(asset_names)
            .astype(float)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=float)
            if current_weights is not None
            else None
        )
        lb, ub = self._effective_bounds(n_assets)

        # MeanVarianceOptimizer minimizes `ra_mvo * w' Sigma w - mu' w`; setting `ra_mvo = 0.5 * delta`
        # optimizes `max_w w' mu_BL - (delta / 2) * w' Sigma_BL w - tau_to ||w - w_{t-1}||_1`!
        half_delta = 0.5 * self.risk_aversion

        if _HAS_CVXPY:
            avg_diag = float(np.mean(np.maximum(np.diag(cov_bl), 0.0)))
            obj_scale = max(half_delta * avg_diag, float(np.max(np.abs(mu_bl))), self.turnover_penalty, 1e-30)
            weights = cp.Variable(n_assets)
            cov_psd = cp.psd_wrap(0.5 * (cov_bl + cov_bl.T) / obj_scale)
            obj_expr = half_delta * cp.quad_form(weights, cov_psd) - ((mu_bl / obj_scale) @ weights)
            if self.turnover_penalty > 0.0 and prev_w is not None:
                obj_expr = obj_expr + (self.turnover_penalty / obj_scale) * cp.norm1(weights - prev_w)
            constraints = [weights >= lb, weights <= ub]
            if self.dollar_neutral:
                constraints.extend([cp.sum(weights) == 0.0, cp.norm1(weights) <= self.budget])
            elif self.fully_invested:
                constraints.append(cp.sum(weights) == self.budget)
            else:
                constraints.append(cp.sum(weights) <= self.budget)
            try:
                prob = cp.Problem(cp.Minimize(obj_expr), constraints)
                prob.solve(solver=self.solver)
                if weights.value is not None and prob.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                    return pd.Series(np.asarray(weights.value, dtype=float), index=asset_names)
            except Exception as exc:
                warn(f"{self.name} CVXPY solve failed ({exc}); falling back to SciPy SLSQP.")

        # Reuse MeanVarianceOptimizer._solve_scipy with temporary `0.5 * risk_aversion`
        orig_ra = self.risk_aversion
        try:
            self.risk_aversion = half_delta
            w_scipy = self._solve_scipy(cov_bl, mu_bl, prev_w, lb, ub)
        finally:
            self.risk_aversion = orig_ra
        return pd.Series(w_scipy, index=asset_names, dtype=float)
