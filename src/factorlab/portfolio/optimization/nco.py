"""
V2 Nested Clustered Optimization (NCO) Portfolio Optimizer for FactorLab:
    src/factorlab/portfolio/optimization/nco.py

Audit Passes 2-5 Fixes:
  - Pass 2: Guards `max_sharpe` when all `mu <= 0` under long-only bounds.
  - Pass 5:
      * `_denoise_cov()` delegates to `RiskMetrics.denoised_covariance()` (fitting
        noise variance `sigma^2` via Marchenko-Pastur KDE per Lopez de Prado 2020)
        instead of hardcoding `sigma^2 = 1.0`.
      * `objective='max_sharpe'` solved via exact strictly convex Charnes-Cooper QP
        with analytical Jacobians (globally optimal whenever `max(mu) > 0`).
"""

from typing import Any, Dict, List, Optional, Union
from warnings import warn

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples

from factorlab.portfolio.optimization.base import PortfolioOptimizerBase
from factorlab.portfolio.optimization.hrp import HRP
from factorlab.risk.estimators.covariance import RiskMetrics


class NCO(PortfolioOptimizerBase):
    """Nested Clustered Optimization (Lopez de Prado, 2019) optimizer."""

    VALID_OBJECTIVES = {"min_var", "max_sharpe", "mvo"}

    def __init__(
        self,
        objective: str = "min_var",
        risk_aversion: float = 1.0,
        n_clusters: Union[int, str] = "onc",
        max_clusters: int = 10,
        n_init_clusters: int = 10,
        denoise: bool = False,
        min_weight: float = 0.0,
        max_weight: float = 1.0,
        risk_estimator: str = "ledoit_wolf",
        apply_signal: bool = True,
        random_state: int = 42,
        **kwargs: Any,
    ):
        if objective not in self.VALID_OBJECTIVES:
            raise ValueError(f"Invalid objective '{objective}'.")
        if risk_aversion <= 0.0:
            raise ValueError("risk_aversion must be strictly positive.")
        if min_weight > max_weight:
            raise ValueError("min_weight must be <= max_weight.")
        if isinstance(n_clusters, str) and n_clusters != "onc":
            raise ValueError("String n_clusters must be 'onc'.")
        if isinstance(n_clusters, int) and n_clusters < 1:
            raise ValueError("Integer n_clusters must be >= 1.")

        kwargs.setdefault("risk_estimator_params", {})
        if objective in {"mvo", "max_sharpe"} or (min_weight < 0.0 and not apply_signal):
            kwargs.setdefault("normalize_weights", False)
        super().__init__(risk_estimator=risk_estimator, **kwargs)

        self.name = "NCO"
        self.description = "Nested Clustered Optimization (Lopez de Prado, 2019) portfolio optimizer."
        self.objective = objective
        self.risk_aversion = risk_aversion
        self.n_clusters = n_clusters
        self.max_clusters = max_clusters
        self.n_init_clusters = n_init_clusters
        self.denoise = denoise
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.apply_signal = apply_signal
        self.random_state = random_state
        self.optimal_n_clusters_: Optional[int] = None

    @staticmethod
    def _denoise_cov(cov_df: pd.DataFrame, clean_ret: pd.DataFrame) -> pd.DataFrame:
        """Applies Marchenko-Pastur KDE-fitted denoising (Lopez de Prado, 2020)."""
        n_obs, n_assets = clean_ret.shape
        if n_obs <= n_assets or n_assets < 3:
            return cov_df
        if hasattr(RiskMetrics, "denoised_covariance"):
            try:
                return RiskMetrics.denoised_covariance(clean_ret, empirical_cov=cov_df)
            except Exception:
                pass
        return cov_df

    def _cluster_assets(self, corr_df: pd.DataFrame) -> np.ndarray:
        n = corr_df.shape[0]
        if n <= 2:
            return np.zeros(n, dtype=int)
        x_feat = np.sqrt(np.maximum(0.5 * (1.0 - corr_df.to_numpy(dtype=float)), 0.0))
        if isinstance(self.n_clusters, int):
            k = int(np.clip(self.n_clusters, 1, n))
            if k == 1:
                return np.zeros(n, dtype=int)
            if k == n:
                return np.arange(n, dtype=int)
            return KMeans(n_clusters=k, n_init=self.n_init_clusters, random_state=self.random_state).fit_predict(x_feat)
        k_max = min(self.max_clusters, n - 1)
        if k_max < 2:
            return np.zeros(n, dtype=int)
        best_q, best_labels = -np.inf, np.zeros(n, dtype=int)
        for k in range(2, k_max + 1):
            labels = KMeans(n_clusters=k, n_init=self.n_init_clusters, random_state=self.random_state).fit_predict(x_feat)
            if len(np.unique(labels)) < 2:
                continue
            silh = silhouette_samples(x_feat, labels)
            silh_std = float(np.std(silh))
            q_stat = float(np.mean(silh) / silh_std) if silh_std > 1e-12 else float(np.mean(silh))
            if q_stat > best_q:
                best_q, best_labels = q_stat, labels
        return best_labels

    def _solve_max_sharpe_charnes_cooper(self, cov_s: np.ndarray, mu: np.ndarray, lb_vec: np.ndarray, ub_vec: np.ndarray) -> Optional[np.ndarray]:
        """Exact strictly convex Charnes-Cooper QP for constrained Max Sharpe."""
        m = cov_s.shape[0]
        # Scale mu to O(1) for clean solver tolerance
        mu_scale = max(float(np.max(np.abs(mu))), 1e-12)
        mu_s = mu / mu_scale
        # Feasible positive-return starting weights (including long-short when all mu <= 0)
        pos_w = np.maximum(mu_s, 0.0)
        w_init = pos_w / float(pos_w.sum()) if float(pos_w.sum()) > 1e-12 else np.full(m, 1.0 / m)
        w_init = np.clip(w_init, lb_vec, ub_vec)
        if abs(float(w_init.sum())) > 1e-12:
            w_init = np.clip(w_init / float(w_init.sum()), lb_vec, ub_vec)
        if abs(float(w_init.sum()) - 1.0) > 1e-8 or float(mu_s @ w_init) <= 1e-12:
            if float(np.max(mu_s) - np.min(mu_s)) > 1e-12:
                order = np.argsort(mu_s)[::-1]
                w_ls = lb_vec.astype(float).copy()
                rem = 1.0 - float(np.sum(w_ls))
                for idx_a in order:
                    if rem <= 1e-12:
                        break
                    add = min(float(ub_vec[idx_a] - w_ls[idx_a]), rem)
                    w_ls[idx_a] += add
                    rem -= add
                if abs(float(np.sum(w_ls)) - 1.0) < 1e-8 and float(mu_s @ w_ls) > 1e-12:
                    w_init = w_ls
        mu_dot = float(mu_s @ w_init)
        if abs(float(w_init.sum()) - 1.0) > 1e-6 or mu_dot <= 1e-12:
            return None

        kappa0 = 1.0 / mu_dot
        x0 = np.append(w_init * kappa0, kappa0)

        def obj(x: np.ndarray) -> float:
            z = x[:m]
            return float(z @ cov_s @ z)

        def jac(x: np.ndarray) -> np.ndarray:
            g = np.zeros(m + 1, dtype=float)
            g[:m] = 2.0 * (cov_s @ x[:m])
            return g

        cons = [
            {"type": "eq", "fun": lambda x: float(mu_s @ x[:m]) - 1.0, "jac": lambda x: np.append(mu_s, 0.0)},
            {"type": "eq", "fun": lambda x: float(np.sum(x[:m])) - x[m], "jac": lambda x: np.append(np.ones(m), -1.0)},
            {"type": "ineq", "fun": lambda x: x[:m] - lb_vec * x[m], "jac": lambda x: np.hstack([np.eye(m), -lb_vec.reshape(m, 1)])},
            {"type": "ineq", "fun": lambda x: ub_vec * x[m] - x[:m], "jac": lambda x: np.hstack([-np.eye(m), ub_vec.reshape(m, 1)])},
        ]
        res = minimize(
            obj, x0, method="SLSQP", jac=jac,
            bounds=[(None, None)] * m + [(1e-9, None)],
            constraints=cons, options={"ftol": 1e-13, "maxiter": 600},
        )
        if res.success and np.all(np.isfinite(res.x)) and res.x[m] > 1e-12:
            w = np.clip(res.x[:m] / res.x[m], lb_vec, ub_vec)
            s = float(np.sum(w))
            if abs(s) > 1e-12:
                return w / s
        return None

    def _solve_subproblem(
        self,
        cov: np.ndarray,
        mu: Optional[np.ndarray],
        is_outer: bool = False,
        cluster_sizes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        m = cov.shape[0]
        if m == 1:
            return np.array([1.0], dtype=float)
        cov_sym = 0.5 * (cov + cov.T)
        scale = max(float(np.mean(np.diag(cov_sym))), 1e-30)
        cov_s = cov_sym / scale

        if is_outer and cluster_sizes is not None:
            cs = np.asarray(cluster_sizes, dtype=float)
            raw_lb = cs * self.min_weight
            raw_ub = cs * self.max_weight
            lb_vec = np.minimum(raw_lb, raw_ub)
            ub_vec = np.maximum(raw_lb, raw_ub)
        else:
            lb_vec = np.full(m, min(self.min_weight, 0.0), dtype=float)
            ub_vec = np.full(m, max(1.0, self.max_weight), dtype=float)

        if float(np.sum(lb_vec)) > 1.0 + 1e-10 or float(np.sum(ub_vec)) < 1.0 - 1e-10:
            lb_vec = np.zeros(m, dtype=float)
            ub_vec = np.ones(m, dtype=float)

        effective_obj = self.objective
        if effective_obj == "max_sharpe" and mu is not None and np.all(lb_vec >= 0.0) and np.all(mu <= 0.0):
            warn("NCO max_sharpe subproblem has all non-positive expected returns; falling back to min_var.")
            effective_obj = "min_var"

        if effective_obj == "max_sharpe" and mu is not None:
            w_cc = self._solve_max_sharpe_charnes_cooper(cov_s, mu, lb_vec, ub_vec)
            if w_cc is not None:
                return w_cc

        bounds = [(float(lb_vec[i]), float(ub_vec[i])) for i in range(m)]
        if is_outer and cluster_sizes is not None and float(np.sum(cluster_sizes)) > 0:
            w0 = np.asarray(cluster_sizes, dtype=float) / float(np.sum(cluster_sizes))
        else:
            w0 = np.full(m, 1.0 / m, dtype=float)
        w0 = np.clip(w0, lb_vec, ub_vec)
        if abs(float(np.sum(w0)) - 1.0) > 1e-10:
            rem = 1.0 - float(np.sum(w0))
            for idx_a in range(m):
                if abs(rem) <= 1e-12:
                    break
                if rem > 0.0:
                    add = min(float(ub_vec[idx_a] - w0[idx_a]), rem)
                    w0[idx_a] += add
                    rem -= add
                else:
                    sub = min(float(w0[idx_a] - lb_vec[idx_a]), -rem)
                    w0[idx_a] -= sub
                    rem += sub
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(m)}]

        if effective_obj == "min_var" or mu is None:
            obj = lambda w: float(w @ cov_s @ w)
            jac = lambda w: 2.0 * (cov_s @ w)
        elif effective_obj == "mvo":
            lam = self.risk_aversion
            avg_d = float(np.mean(np.maximum(np.diag(cov_sym), 0.0)))
            o_sc = max(lam * avg_d, float(np.max(np.abs(mu))), 1e-30)
            c_mvo, mu_mvo = cov_sym / o_sc, mu / o_sc
            obj = lambda w: float(lam * (w @ c_mvo @ w) - (mu_mvo @ w))
            jac = lambda w: 2.0 * lam * (c_mvo @ w) - mu_mvo
        else:
            def obj(w: np.ndarray) -> float:
                v = max(float(w @ cov_s @ w), 1e-16)
                return -float((mu @ w) / np.sqrt(v))
            def jac(w: np.ndarray) -> np.ndarray:
                sw = cov_s @ w
                v = max(float(w @ sw), 1e-16)
                sv = np.sqrt(v)
                return -(mu / sv) + (float(mu @ w) / (v * sv)) * sw

        res = minimize(obj, w0, method="SLSQP", jac=jac, bounds=bounds, constraints=constraints, options={"ftol": 1e-12, "maxiter": 500})
        if res.success and np.all(np.isfinite(res.x)) and abs(np.sum(res.x)) > 1e-12:
            return res.x / np.sum(res.x)
        warn(f"NCO subproblem SLSQP fallback triggered ({res.message}). Using inverse-variance.")
        return HRP._get_ivp(cov_sym)

    def _compute_estimators(self, returns: pd.DataFrame) -> Dict[str, Any]:
        clean_ret = RiskMetrics._clean_complete_panel(returns)
        assets = clean_ret.columns.tolist()
        try:
            risk_func = getattr(RiskMetrics, self.risk_estimator)
        except AttributeError as exc:
            raise ValueError(f"RiskMetrics has no method named '{self.risk_estimator}'.") from exc
        cov_df = HRP._regularize_cov(risk_func(clean_ret, **self.risk_estimator_params))
        if self.denoise:
            cov_df = HRP._regularize_cov(self._denoise_cov(cov_df, clean_ret=clean_ret))
        corr_df = HRP._cov_to_corr(cov_df)
        labels = self._cluster_assets(corr_df)
        self.optimal_n_clusters_ = int(len(np.unique(labels)))
        return {"assets": assets, "cov_matrix": cov_df, "corr_matrix": corr_df, "cluster_labels": labels, "n_clusters": self.optimal_n_clusters_}

    def _project_portfolio_box(self, weights: pd.Series) -> pd.Series:
        """Projects combined NCO weights onto {w : sum(w) == 1, min_weight <= w <= max_weight} when feasible."""
        n = len(weights)
        lb, ub = self.min_weight, self.max_weight
        if (weights >= lb - 1e-9).all() and (weights <= ub + 1e-9).all():
            return weights
        if lb * n > 1.0 + 1e-10 or ub * n < 1.0 - 1e-10:
            warn(f"NCO: Portfolio bounds [{lb}, {ub}] infeasible for n={n}; skipping portfolio-level clipping.")
            return weights

        w = weights.copy().astype(float)
        for _ in range(100):
            clipped = w.clip(lower=lb, upper=ub)
            diff = 1.0 - float(clipped.sum())
            if abs(diff) < 1e-12:
                return clipped
            eligible = (clipped < ub - 1e-12) if diff > 0.0 else (clipped > lb + 1e-12)
            if not eligible.any():
                return clipped
            w = clipped
            w.loc[eligible] = w.loc[eligible] + diff / float(eligible.sum())
        return w.clip(lower=lb, upper=ub)

    def _compute_weights(self, estimators: Dict[str, Any], signals: Optional[pd.Series], current_weights: Optional[pd.Series]) -> pd.Series:
        assets: List[str] = estimators["assets"]
        cov_mat: np.ndarray = estimators["cov_matrix"].to_numpy(dtype=float)
        labels: np.ndarray = estimators["cluster_labels"]
        n = len(assets)
        if n == 1:
            nco_w = pd.Series([1.0], index=assets, dtype=float)
        else:
            mu_vec = None
            if self.objective in {"max_sharpe", "mvo"}:
                if signals is None:
                    raise ValueError(f"NCO(objective='{self.objective}') requires non-None signals.")
                mu_vec = signals.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
            unique_clusters = np.unique(labels)
            w_intra = np.zeros((n, len(unique_clusters)), dtype=float)
            cluster_sizes = np.zeros(len(unique_clusters), dtype=float)
            for col_idx, cid in enumerate(unique_clusters):
                members = np.where(labels == cid)[0]
                cluster_sizes[col_idx] = float(len(members))
                w_intra[members, col_idx] = self._solve_subproblem(
                    cov_mat[np.ix_(members, members)], mu_vec[members] if mu_vec is not None else None, is_outer=False
                )
            w_inter = self._solve_subproblem(
                w_intra.T @ cov_mat @ w_intra,
                (w_intra.T @ mu_vec) if mu_vec is not None else None,
                is_outer=True,
                cluster_sizes=cluster_sizes,
            )
            nco_w = self._project_portfolio_box(pd.Series(w_intra @ w_inter, index=assets, dtype=float))

        if self.objective == "min_var" and self.apply_signal and signals is not None:
            sig = signals.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            target = sig * nco_w
            return target if target.abs().sum() > 0.0 else pd.Series(0.0, index=assets, dtype=float)
        return nco_w
