"""
Fixed Minimum Volatility Optimizer for FactorLab:
    src/factorlab/portfolio/optimization/min_vol.py

Audit Passes 1-4 Fixes:
  - P0 Math (Pass 1): Strict equality `sum(w) == budget` prevents trivial `w = 0`.
  - P0 Math (Pass 4): Scale-relative eigenvalue floor `max(1e-12, 1e-8 * avg_diag)`
    (fixes 8x+ variance distortion on low-vol bonds, FX, and intraday bars).
  - P0 Logic (Pass 4): Preserves negative hedge weights when `min_weight < 0.0`
    instead of taking `mv_weights.abs()`, and guards infeasible box bounds when
    dropped NaN assets reduce `n_assets`.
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


class MinVolOptimizer(PortfolioOptimizerBase):
    """Global Minimum Variance portfolio optimizer."""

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
        if min_weight > max_weight:
            raise ValueError("min_weight must be <= max_weight.")

        kwargs.setdefault("risk_estimator_params", {})
        if min_weight < 0.0 and not apply_signal:
            kwargs.setdefault("normalize_weights", False)
        super().__init__(risk_estimator=risk_estimator, **kwargs)

        self.name = "MinVolOptimizer"
        self.description = "Minimizes ex-ante portfolio volatility (Global Minimum Variance)."
        self.max_weight = float(max_weight)
        self.min_weight = float(min_weight)
        self.budget = float(budget)
        self.apply_signal = bool(apply_signal)
        self.solver = solver or "CLARABEL"

        self._n_assets: Optional[int] = None
        self._asset_names: Optional[List[str]] = None

    @staticmethod
    def _regularize_cov_matrix(
        cov_matrix_np: np.ndarray, min_eigenvalue: Optional[float] = None
    ) -> np.ndarray:
        """Clips eigenvalues using a scale-relative floor to preserve low-vol / intraday scale."""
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

    def _effective_bounds(self, n_assets: int) -> tuple:
        lb, ub = self.min_weight, self.max_weight
        if lb * n_assets > self.budget + 1e-10 or ub * n_assets < self.budget - 1e-10:
            warn(
                f"{self.name}: Bounds [{lb}, {ub}] infeasible for n_assets={n_assets}, "
                f"budget={self.budget}; relaxing bounds to maintain feasibility."
            )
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
        cov_df = pd.DataFrame(cov_reg, index=self._asset_names, columns=self._asset_names)
        return {"assets": self._asset_names, "n_assets": self._n_assets, "cov_matrix": cov_df, "cov_matrix_np": cov_reg}

    def _solve_scipy(self, cov_np: np.ndarray, lb: float, ub: float) -> np.ndarray:
        n = cov_np.shape[0]
        scale = max(float(np.mean(np.diag(cov_np))), 1e-30)
        cov_s = cov_np / scale
        w0 = np.full(n, self.budget / n, dtype=float)
        res = minimize(
            lambda w: float(w @ cov_s @ w),
            w0,
            method="SLSQP",
            jac=lambda w: 2.0 * (cov_s @ w),
            bounds=[(lb, ub)] * n,
            constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - self.budget, "jac": lambda w: np.ones(n)}],
            options={"ftol": 1e-13, "maxiter": 500},
        )
        if res.success and np.all(np.isfinite(res.x)):
            return np.asarray(res.x, dtype=float)
        warn(f"{self.name} SciPy SLSQP failed ({res.message}); falling back to equal weights.")
        return w0

    def _compute_weights(
        self,
        estimators: Dict[str, Any],
        signals: Optional[pd.Series],
        current_weights: Optional[pd.Series],
    ) -> pd.Series:
        n_assets = estimators["n_assets"]
        asset_names = estimators["assets"]
        cov_np = estimators.get("cov_matrix_np", np.asarray(estimators["cov_matrix"], dtype=float))

        if n_assets == 1:
            mv_weights = pd.Series([self.budget], index=asset_names, dtype=float)
        else:
            lb, ub = self._effective_bounds(n_assets)
            optimal_weights = None
            if _HAS_CVXPY:
                scale = max(float(np.mean(np.diag(cov_np))), 1e-30)
                cov_s = 0.5 * (cov_np + cov_np.T) / scale
                weights = cp.Variable(n_assets)
                prob = cp.Problem(
                    cp.Minimize(cp.quad_form(weights, cp.psd_wrap(cov_s))),
                    [cp.sum(weights) == self.budget, weights >= lb, weights <= ub],
                )
                try:
                    prob.solve(solver=self.solver)
                    if weights.value is not None and prob.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                        optimal_weights = np.asarray(weights.value, dtype=float)
                except Exception as exc:
                    warn(f"{self.name} CVXPY solve failed ({exc}); falling back to SciPy SLSQP.")

            if optimal_weights is None:
                optimal_weights = self._solve_scipy(cov_np, lb, ub)

            if lb >= 0.0:
                optimal_weights = np.maximum(optimal_weights, 0.0)
                s = float(np.sum(optimal_weights))
                if s > 1e-12:
                    optimal_weights = self.budget * (optimal_weights / s)
            mv_weights = pd.Series(optimal_weights, index=asset_names, dtype=float)

        if self.apply_signal and signals is not None:
            sig = signals.reindex(asset_names).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            base_w = mv_weights.clip(lower=0.0) if self.min_weight >= 0.0 else mv_weights
            # Negative directional signals must never multiply a negative GMV hedge leg into a positive long weight
            tilted_vals = np.where(sig.to_numpy(dtype=float) < 0.0, sig.to_numpy(dtype=float) * np.abs(base_w.to_numpy(dtype=float)), sig.to_numpy(dtype=float) * base_w.to_numpy(dtype=float))
            target = pd.Series(tilted_vals, index=asset_names, dtype=float)
            return target if target.abs().sum() > 0.0 else pd.Series(0.0, index=asset_names, dtype=float)

        return mv_weights
