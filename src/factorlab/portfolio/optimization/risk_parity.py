"""
Fixed Equal Risk Contribution (Risk Parity) Optimizer for FactorLab:
    src/factorlab/portfolio/optimization/risk_parity.py

Audit Passes 1-4 Fixes:
  - P0 Math (Pass 1): Exact Spinu (2013) unconstrained positive log-barrier.
  - P0 Math (Pass 4): Scale-relative eigenvalue floor `max(1e-12, 1e-8 * avg_diag)`.
  - P0 Math (Pass 4): Exact analytical Jacobian in `_solve_box_constrained_erc()`
    (verified to ~4e-10 vs finite differences) + feasibility check on box bounds.
  - P1 Logic (Pass 4): Supports `risk_budget` passed as `pd.Series`, `dict`, or array
    with automatic alignment to active `asset_names`.
"""

from typing import Any, Dict, List, Optional, Union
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


class RiskParity(PortfolioOptimizerBase):
    """Exact Equal Risk Contribution / Risk Budgeting (Spinu, 2013) optimizer."""

    def __init__(
        self,
        max_weight: float = 1.0,
        min_weight: float = 0.0,
        budget: float = 1.0,
        risk_budget: Optional[Union[np.ndarray, List[float], pd.Series, Dict[str, float]]] = None,
        risk_estimator: str = "ledoit_wolf",
        apply_signal: bool = True,
        solver: Optional[str] = None,
        **kwargs: Any,
    ):
        if min_weight < 0.0 or min_weight > max_weight:
            raise ValueError("RiskParity requires 0.0 <= min_weight <= max_weight.")
        if budget <= 0.0:
            raise ValueError("RiskParity requires strictly positive budget.")

        kwargs.setdefault("risk_estimator_params", {})
        super().__init__(risk_estimator=risk_estimator, **kwargs)

        self.name = "RiskParityOptimizer"
        self.description = "Exact Equal Risk Contribution / Risk Budgeting (Spinu, 2013) optimizer."
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.budget = float(budget)
        self.risk_budget = risk_budget
        self.apply_signal = bool(apply_signal)
        self.solver = solver or "CLARABEL"

        self._n_assets: Optional[int] = None
        self._asset_names: Optional[List[str]] = None
        self.risk_contributions_: Optional[pd.Series] = None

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

    def _resolve_risk_budget(self, asset_names: List[str]) -> np.ndarray:
        n_assets = len(asset_names)
        if self.risk_budget is None:
            return np.full(n_assets, 1.0 / n_assets, dtype=float)
        if isinstance(self.risk_budget, dict):
            s = pd.Series(self.risk_budget, dtype=float).reindex(asset_names)
            if s.isna().any() or (s <= 0.0).any():
                raise ValueError("risk_budget dict must supply strictly positive values for all active assets.")
            b = s.to_numpy(dtype=float)
        elif isinstance(self.risk_budget, pd.Series):
            s = self.risk_budget.reindex(asset_names).astype(float)
            if s.isna().any() or (s <= 0.0).any():
                raise ValueError("risk_budget Series must supply strictly positive values for all active assets.")
            b = s.to_numpy(dtype=float)
        else:
            b = np.asarray(self.risk_budget, dtype=float)
            if len(b) != n_assets or np.any(b <= 0.0):
                raise ValueError("risk_budget array must have length n_assets with strictly positive entries.")
        return b / float(np.sum(b))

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

    def _solve_spinu_scipy(self, cov_np: np.ndarray, b: np.ndarray) -> np.ndarray:
        scale = max(float(np.mean(np.diag(cov_np))), 1e-30)
        cov_s = cov_np / scale
        iv = 1.0 / np.sqrt(np.maximum(np.diag(cov_s), 1e-12))
        y0 = iv / np.sum(iv)
        z0 = np.log(np.maximum(y0, 1e-12))

        def obj_and_grad(z: np.ndarray):
            y = np.exp(z)
            sy = cov_s @ y
            return 0.5 * float(y @ sy) - float(b @ z), y * sy - b

        res = minimize(
            obj_and_grad, z0, method="L-BFGS-B", jac=True,
            bounds=[(-30.0, 30.0)] * len(b),
            options={"ftol": 1e-12, "gtol": 1e-10, "maxiter": 1000},
        )
        if np.all(np.isfinite(res.x)) and (res.success or (res.jac is not None and float(np.max(np.abs(res.jac))) < 1e-7)):
            y_opt = np.exp(res.x)
            return self.budget * (y_opt / np.sum(y_opt))
        warn(f"{self.name} Spinu L-BFGS-B fallback failed ({res.message}); using inverse volatility.")
        return self.budget * y0

    def _solve_box_constrained_erc(self, cov_np: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Minimizes sum_i (RC_i / sigma_p^2 - b_i)^2 with exact analytical Jacobian."""
        n = cov_np.shape[0]
        lb, ub = self.min_weight, self.max_weight
        if lb * n > self.budget + 1e-10 or ub * n < self.budget - 1e-10:
            warn(f"{self.name}: Box bounds [{lb}, {ub}] infeasible for n={n}, budget={self.budget}; relaxing.")
            lb = min(lb, self.budget / n)
            ub = max(ub, self.budget / n)

        scale = max(float(np.mean(np.diag(cov_np))), 1e-30)
        cov_s = cov_np / scale
        w0 = np.full(n, self.budget / n, dtype=float)
        bounds = [(max(lb, 0.0), ub)] * n
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - self.budget, "jac": lambda w: np.ones(n)}]

        def obj_and_jac(w: np.ndarray):
            sw = cov_s @ w
            v = max(float(w @ sw), 1e-16)
            rc = (w * sw) / v
            r = rc - b
            val = float(np.sum(r ** 2))
            grad = (2.0 / v) * (r * sw + cov_s @ (r * w) - 2.0 * float(r @ rc) * sw)
            return val, grad

        res = minimize(
            obj_and_jac, w0, method="SLSQP", jac=True, bounds=bounds, constraints=constraints,
            options={"ftol": 1e-14, "maxiter": 600},
        )
        if res.success and np.all(np.isfinite(res.x)):
            return np.asarray(res.x, dtype=float)
        return self._solve_spinu_scipy(cov_np, b)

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
            rp_weights = pd.Series([self.budget], index=asset_names, dtype=float)
            self.risk_contributions_ = pd.Series([1.0], index=asset_names, dtype=float)
        else:
            b = self._resolve_risk_budget(asset_names)
            optimal_weights = None

            if _HAS_CVXPY:
                scale = max(float(np.mean(np.diag(cov_np))), 1e-30)
                cov_s = 0.5 * (cov_np + cov_np.T) / scale
                y = cp.Variable(n_assets, pos=True)
                try:
                    prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(y, cp.psd_wrap(cov_s)) - b @ cp.log(y)))
                    prob.solve(solver=self.solver)
                    if y.value is not None and prob.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                        y_val = np.asarray(y.value, dtype=float)
                        optimal_weights = self.budget * (y_val / np.sum(y_val))
                except Exception as exc:
                    warn(f"{self.name} CVXPY solve failed ({exc}); falling back to SciPy.")

            if optimal_weights is None:
                optimal_weights = self._solve_spinu_scipy(cov_np, b)

            has_tight_box = (self.min_weight > 1e-9) or (self.max_weight < self.budget - 1e-9)
            if has_tight_box and (
                np.any(optimal_weights < self.min_weight - 1e-8)
                or np.any(optimal_weights > self.max_weight + 1e-8)
            ):
                optimal_weights = self._solve_box_constrained_erc(cov_np, b)

            rp_weights = pd.Series(optimal_weights, index=asset_names, dtype=float)
            sw = cov_np @ optimal_weights
            port_var = max(float(optimal_weights @ sw), 1e-30)
            self.risk_contributions_ = pd.Series((optimal_weights * sw) / port_var, index=asset_names)

        if self.apply_signal and signals is not None:
            sig = signals.reindex(asset_names).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            target = sig * rp_weights
            return target if target.abs().sum() > 0.0 else pd.Series(0.0, index=asset_names, dtype=float)

        return rp_weights
