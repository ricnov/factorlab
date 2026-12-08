"""
Fixed Maximum Diversification Optimizer for FactorLab:
    src/factorlab/portfolio/optimization/max_diversification.py

Reference
---------
Choueifaty, Y., & Coignard, Y. (2008). Toward Maximum Diversification.
Choueifaty, Y., Froidure, T., & Reynier, J. (2013). Properties of the Most
Diversified Portfolio. Journal of Investment Strategies.

Audit Passes 1-4 Fixes:
  - P0 Math (Pass 1): Strict equality `sum(y) == 1.0` + PSD correlation from `cov_reg`.
  - P0 Math (Pass 4): Scale-relative eigenvalue floor `max(1e-12, 1e-8 * avg_diag)`.
  - P0 Math (Pass 4): Exact Charnes-Cooper strictly convex QP for box-constrained MDP
    in BOTH CVXPY and SciPy SLSQP (with exact analytical Jacobians, zero non-convex
    local minima) + feasibility check when dropped NaN assets shrink `n_assets`.
"""

from typing import Any, Dict, List, Optional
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

from factorlab.portfolio.optimization.base import PortfolioOptimizerBase
from factorlab.risk.estimators.covariance import RiskMetrics


class MaxDiversification(PortfolioOptimizerBase):
    """Exact Convex Maximum Diversification Portfolio (Choueifaty & Coignard, 2008)."""

    def __init__(
        self,
        max_weight: float = 1.0,
        min_weight: float = 0.0,
        budget: float = 1.0,
        risk_estimator: str = "ledoit_wolf",
        apply_signal: bool = True,
        solver: Optional[str] = None,
        **kwargs: Any,
    ):
        if min_weight < 0.0 or min_weight > max_weight:
            raise ValueError("MaxDiversification requires 0.0 <= min_weight <= max_weight.")
        if budget <= 0.0:
            raise ValueError("MaxDiversification requires strictly positive budget.")

        kwargs.setdefault("risk_estimator_params", {})
        super().__init__(risk_estimator=risk_estimator, **kwargs)

        self.name = "MaxDiversificationOptimizer"
        self.description = "Maximizes the Choueifaty & Coignard (2008) Diversification Ratio."
        self.max_weight = float(max_weight)
        self.min_weight = float(min_weight)
        self.budget = float(budget)
        self.apply_signal = bool(apply_signal)
        self.solver = solver or "CLARABEL"

        self._n_assets: Optional[int] = None
        self._asset_names: Optional[List[str]] = None
        self.diversification_ratio_: Optional[float] = None

    @staticmethod
    def _regularize_cov_matrix(
        cov_matrix_np: np.ndarray, min_eigenvalue: Optional[float] = None
    ) -> np.ndarray:
        mat = 0.5 * (cov_matrix_np + cov_matrix_np.T)
        avg_diag = float(np.mean(np.maximum(np.diag(mat), 0.0)))
        floor = float(min_eigenvalue) if min_eigenvalue is not None else (1e-8 * avg_diag if avg_diag > 1e-30 else 1e-16)
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(mat)
        except np.linalg.LinAlgError:
            warn("Covariance matrix is numerically singular; applying scale-relative diagonal jitter.")
            return mat + np.eye(mat.shape[0]) * floor
        reg = eigenvectors @ np.diag(np.maximum(eigenvalues, floor)) @ eigenvectors.T
        return 0.5 * (reg + reg.T)

    @staticmethod
    def _cov_to_psd_corr(cov_np: np.ndarray, min_eigenvalue: float = 1e-8) -> np.ndarray:
        std = np.sqrt(np.maximum(np.diag(cov_np), 1e-30))
        corr = np.clip(0.5 * (cov_np / np.outer(std, std) + (cov_np / np.outer(std, std)).T), -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)
        eigvals, eigvecs = np.linalg.eigh(corr)
        if np.any(eigvals < min_eigenvalue):
            corr = eigvecs @ np.diag(np.maximum(eigvals, min_eigenvalue)) @ eigvecs.T
            d = np.sqrt(np.maximum(np.diag(corr), 1e-16))
            corr = np.clip(0.5 * (corr / np.outer(d, d) + (corr / np.outer(d, d)).T), -1.0, 1.0)
            np.fill_diagonal(corr, 1.0)
        return corr

    def _effective_bounds(self, n_assets: int) -> tuple:
        lb, ub = self.min_weight, self.max_weight
        if lb * n_assets > self.budget + 1e-10 or ub * n_assets < self.budget - 1e-10:
            warn(f"{self.name}: Box bounds [{lb}, {ub}] infeasible for n={n_assets}, budget={self.budget}; relaxing.")
            lb = min(lb, self.budget / n_assets)
            ub = max(ub, self.budget / n_assets)
        return lb, ub

    def _compute_estimators(self, returns: pd.DataFrame) -> Dict[str, Any]:
        returns = RiskMetrics._clean_complete_panel(returns)
        self._n_assets = returns.shape[1]
        self._asset_names = returns.columns.tolist()

        try:
            risk_func = getattr(RiskMetrics, self.risk_estimator)
        except AttributeError as exc:
            raise ValueError(f"RiskMetrics has no method named '{self.risk_estimator}'.") from exc

        cov_reg = self._regularize_cov_matrix(np.asarray(risk_func(returns, **self.risk_estimator_params), dtype=float))
        corr_reg = self._cov_to_psd_corr(cov_reg)
        cov_df = pd.DataFrame(cov_reg, index=self._asset_names, columns=self._asset_names)
        return {"assets": self._asset_names, "n_assets": self._n_assets, "cov_matrix": cov_df, "cov_matrix_np": cov_reg, "corr_matrix": corr_reg}

    def _solve_charnes_cooper_scipy(self, cov_np: np.ndarray, lb: float, ub: float) -> np.ndarray:
        """
        Exact strictly convex Charnes-Cooper QP for box-constrained MDP:
          min_{z, kappa > 0} z^T Cov_s z
          s.t. z^T sigma_s == 1,  sum(z) == budget * kappa,  lb * kappa <= z <= ub * kappa
        """
        n = cov_np.shape[0]
        scale = max(float(np.mean(np.diag(cov_np))), 1e-30)
        cov_s = cov_np / scale
        sigma_s = np.sqrt(np.maximum(np.diag(cov_s), 1e-16))
        B = self.budget

        kappa0 = 1.0 / max(B * float(np.mean(sigma_s)), 1e-12)
        z0 = np.full(n, (B / n) * kappa0, dtype=float)
        x0 = np.append(z0, kappa0)

        def obj(x: np.ndarray) -> float:
            z = x[:n]
            return float(z @ cov_s @ z)

        def jac(x: np.ndarray) -> np.ndarray:
            g = np.zeros(n + 1, dtype=float)
            g[:n] = 2.0 * (cov_s @ x[:n])
            return g

        cons = [
            {"type": "eq", "fun": lambda x: float(x[:n] @ sigma_s) - 1.0, "jac": lambda x: np.append(sigma_s, 0.0)},
            {"type": "eq", "fun": lambda x: float(np.sum(x[:n])) - B * x[n], "jac": lambda x: np.append(np.ones(n), -B)},
            {"type": "ineq", "fun": lambda x: x[:n] - lb * x[n], "jac": lambda x: np.hstack([np.eye(n), -np.full((n, 1), lb)])},
            {"type": "ineq", "fun": lambda x: ub * x[n] - x[:n], "jac": lambda x: np.hstack([-np.eye(n), np.full((n, 1), ub)])},
        ]
        res = minimize(
            obj, x0, method="SLSQP", jac=jac,
            bounds=[(0.0, None)] * n + [(1e-9, None)],
            constraints=cons, options={"ftol": 1e-14, "maxiter": 600},
        )
        if res.success and np.all(np.isfinite(res.x)) and res.x[n] > 1e-12:
            w = np.clip(res.x[:n] / res.x[n], lb, ub)
            return B * (w / float(np.sum(w)))

        warn(f"{self.name} Charnes-Cooper SLSQP fallback did not converge ({res.message}); using equal weights.")
        return np.full(n, B / n, dtype=float)

    def _solve_scipy(self, cov_np: np.ndarray, corr_np: np.ndarray, lb: float, ub: float) -> np.ndarray:
        n = cov_np.shape[0]
        sigma = np.sqrt(np.maximum(np.diag(cov_np), 1e-30))
        has_tight_box = (lb > 1e-9) or (ub < self.budget - 1e-9)

        if not has_tight_box:
            y0 = np.full(n, 1.0 / n, dtype=float)
            res = minimize(
                lambda y: float(y @ corr_np @ y), y0, method="SLSQP", jac=lambda y: 2.0 * (corr_np @ y),
                bounds=[(0.0, 1.0)] * n, constraints=[{"type": "eq", "fun": lambda y: np.sum(y) - 1.0, "jac": lambda y: np.ones(n)}],
                options={"ftol": 1e-13, "maxiter": 500},
            )
            if res.success and np.all(np.isfinite(res.x)):
                raw = np.maximum(res.x, 0.0) / sigma
                s = float(np.sum(raw))
                if s > 1e-12:
                    return self.budget * (raw / s)

        return self._solve_charnes_cooper_scipy(cov_np, lb, ub)

    def _compute_weights(
        self,
        estimators: Dict[str, Any],
        signals: Optional[pd.Series],
        current_weights: Optional[pd.Series],
    ) -> pd.Series:
        n_assets = estimators["n_assets"]
        asset_names = estimators["assets"]
        cov_np = estimators.get("cov_matrix_np", np.asarray(estimators["cov_matrix"], dtype=float))
        corr_np = estimators["corr_matrix"]
        sigma = np.sqrt(np.maximum(np.diag(cov_np), 1e-30))

        if n_assets == 1:
            md_weights = pd.Series([self.budget], index=asset_names, dtype=float)
            self.diversification_ratio_ = 1.0
        else:
            lb, ub = self._effective_bounds(n_assets)
            has_tight_box = (lb > 1e-9) or (ub < self.budget - 1e-9)
            optimal_weights = None

            if _HAS_CVXPY:
                try:
                    if not has_tight_box:
                        y = cp.Variable(n_assets)
                        prob = cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(0.5 * (corr_np + corr_np.T)))), [cp.sum(y) == 1.0, y >= 0.0])
                        prob.solve(solver=self.solver)
                        if y.value is not None and prob.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                            raw = np.maximum(np.asarray(y.value, dtype=float), 0.0) / sigma
                            s = float(np.sum(raw))
                            if s > 1e-12:
                                optimal_weights = self.budget * (raw / s)
                    else:
                        # Exact convex Charnes-Cooper QP in CVXPY!
                        scale = max(float(np.mean(np.diag(cov_np))), 1e-30)
                        cov_s = 0.5 * (cov_np + cov_np.T) / scale
                        sigma_s = np.sqrt(np.maximum(np.diag(cov_s), 1e-16))
                        z = cp.Variable(n_assets, nonneg=True)
                        kappa = cp.Variable(pos=True)
                        prob = cp.Problem(
                            cp.Minimize(cp.quad_form(z, cp.psd_wrap(cov_s))),
                            [sigma_s @ z == 1.0, cp.sum(z) == self.budget * kappa, z >= lb * kappa, z <= ub * kappa],
                        )
                        prob.solve(solver=self.solver)
                        if z.value is not None and kappa.value is not None and float(kappa.value) > 1e-12:
                            optimal_weights = np.asarray(z.value, dtype=float) / float(kappa.value)
                except Exception as exc:
                    warn(f"{self.name} CVXPY solve failed ({exc}); falling back to SciPy.")

            if optimal_weights is None:
                optimal_weights = self._solve_scipy(cov_np, corr_np, lb, ub)

            md_weights = pd.Series(optimal_weights, index=asset_names, dtype=float)
            port_vol = np.sqrt(max(float(optimal_weights @ cov_np @ optimal_weights), 1e-30))
            self.diversification_ratio_ = float((optimal_weights @ sigma) / port_vol)

        if self.apply_signal and signals is not None:
            sig = signals.reindex(asset_names).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            target = sig * md_weights
            return target if target.abs().sum() > 0.0 else pd.Series(0.0, index=asset_names, dtype=float)

        return md_weights
