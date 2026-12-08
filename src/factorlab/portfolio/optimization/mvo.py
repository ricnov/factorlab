"""
Fixed & Enhanced Mean-Variance Optimizer (MVO) for FactorLab:
    src/factorlab/portfolio/optimization/mvo.py

Audit Passes 1-6 Fixes:
  - Labeled `pd.DataFrame` `cov_matrix`, L1 turnover penalty, dollar-neutral, `fully_invested`.
  - Pass 3: Smooth 4n split-variable SLSQP for simultaneous `dollar_neutral` + L1 turnover.
  - Pass 4: Scale-relative eigenvalue floor + feasibility guard.
  - Pass 6 P0 Numerical Conditioning Fix: Scales `(cov, mu, turnover_penalty)` jointly
    to O(1) inside `_solve_scipy()` AND supplies exact analytical constraint Jacobians
    across all 4 branches (eliminates ~2% SLSQP weight error on low-vol bonds/FX).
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


class MeanVarianceOptimizer(PortfolioOptimizerBase):
    """Mean-Variance Utility Optimizer with optional L1 turnover regularization."""

    def __init__(
        self,
        risk_aversion: float = 1.0,
        turnover_penalty: float = 0.0,
        max_weight: float = 1.0,
        min_weight: float = 0.0,
        budget: float = 1.0,
        dollar_neutral: bool = False,
        fully_invested: bool = False,
        risk_estimator: str = "ledoit_wolf",
        solver: Optional[str] = None,
        ic: Optional[float] = None,
        **kwargs: Any,
    ):
        if risk_aversion <= 0.0:
            raise ValueError("risk_aversion must be strictly positive.")
        if turnover_penalty < 0.0:
            raise ValueError("turnover_penalty must be >= 0.0.")
        if min_weight > max_weight:
            raise ValueError(f"min_weight ({min_weight}) must be <= max_weight ({max_weight}).")
        if dollar_neutral and min_weight >= 0.0:
            raise ValueError("dollar_neutral=True requires min_weight < 0.0.")
        if dollar_neutral and max_weight <= 0.0:
            raise ValueError("dollar_neutral=True requires max_weight > 0.0.")
        if ic is not None and (isinstance(ic, bool) or not np.isfinite(float(ic)) or float(ic) <= 0.0):
            raise ValueError("ic must be a finite positive float when specified.")

        kwargs.setdefault("risk_estimator_params", {})
        kwargs.setdefault("normalize_weights", False)
        super().__init__(risk_estimator=risk_estimator, **kwargs)

        self.name = "MeanVarianceOptimizer"
        self.description = "Mean-variance optimizer with optional L1 turnover penalty."
        self.risk_aversion = float(risk_aversion)
        self.turnover_penalty = float(turnover_penalty)
        self.max_weight = float(max_weight)
        self.min_weight = float(min_weight)
        self.budget = float(budget)
        self.dollar_neutral = bool(dollar_neutral)
        self.fully_invested = bool(fully_invested)
        self.solver = solver or "CLARABEL"
        self.ic = float(ic) if ic is not None else None

        self._n_assets: Optional[int] = None
        self._asset_names: Optional[List[str]] = None

    @staticmethod
    def _regularize_cov_matrix(cov_matrix_np: np.ndarray, min_eigenvalue: Optional[float] = None) -> np.ndarray:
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
        if not self.dollar_neutral:
            if self.fully_invested:
                if lb * n_assets > self.budget + 1e-10 or ub * n_assets < self.budget - 1e-10:
                    warn(f"{self.name}: Bounds [{lb}, {ub}] infeasible for fully_invested n={n_assets}; relaxing.")
                    lb = min(lb, self.budget / n_assets)
                    ub = max(ub, self.budget / n_assets)
            elif lb * n_assets > self.budget + 1e-10:
                warn(f"{self.name}: Lower bound {lb} infeasible for budget={self.budget} with n={n_assets}; relaxing.")
                lb = min(lb, self.budget / n_assets)
                ub = max(ub, lb)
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

    def _solve_scipy(self, cov_np: np.ndarray, exp_ret: np.ndarray, prev_w: Optional[np.ndarray], lb: float, ub: float) -> np.ndarray:
        n = len(exp_ret)
        use_to = self.turnover_penalty > 0.0 and prev_w is not None
        base_w = prev_w if use_to else np.zeros(n, dtype=float)

        # Joint objective scaling to O(1) for machine-precision convergence on low-vol assets
        avg_diag = float(np.mean(np.maximum(np.diag(cov_np), 0.0)))
        obj_scale = max(self.risk_aversion * avg_diag, float(np.max(np.abs(exp_ret))), self.turnover_penalty, 1e-30)
        cov_s = cov_np / obj_scale
        mu_s = exp_ret / obj_scale
        to_s = self.turnover_penalty / obj_scale

        ones_n = np.ones(n, dtype=float)
        eye_n = np.eye(n, dtype=float)

        if self.dollar_neutral and use_to:
            x0 = np.concatenate([np.maximum(base_w, 0.0), np.maximum(-base_w, 0.0), np.zeros(2 * n)])
            bounds = [(0.0, max(ub, 0.0))] * n + [(0.0, max(-lb, 0.0))] * n + [(0.0, None)] * (2 * n)
            def obj(x):
                w = x[:n] - x[n : 2 * n]
                return float(self.risk_aversion * (w @ cov_s @ w) - (mu_s @ w) + to_s * np.sum(x[2 * n :]))
            def jac(x):
                w = x[:n] - x[n : 2 * n]
                gw = 2.0 * self.risk_aversion * (cov_s @ w) - mu_s
                return np.concatenate([gw, -gw, np.full(2 * n, to_s)])
            j_net = np.concatenate([ones_n, -ones_n, np.zeros(2 * n)])
            j_to = np.hstack([eye_n, -eye_n, -eye_n, eye_n])
            j_gross = np.concatenate([-ones_n, -ones_n, np.zeros(2 * n)])
            constraints = [
                {"type": "eq", "fun": lambda x: float(np.sum(x[:n] - x[n : 2 * n])), "jac": lambda x: j_net},
                {"type": "eq", "fun": lambda x: (x[:n] - x[n : 2 * n]) - (x[2 * n : 3 * n] - x[3 * n :]) - base_w, "jac": lambda x: j_to},
                {"type": "ineq", "fun": lambda x: self.budget - float(np.sum(x[: 2 * n])), "jac": lambda x: j_gross},
            ]
            res = minimize(obj, x0, method="SLSQP", jac=jac, bounds=bounds, constraints=constraints, options={"ftol": 1e-13, "maxiter": 600})
            if res.success and np.all(np.isfinite(res.x)):
                return res.x[:n] - res.x[n : 2 * n]

        elif use_to:
            x0 = np.zeros(2 * n, dtype=float)
            def unpack(x): return base_w + x[:n] - x[n:]
            def obj(x):
                w = unpack(x)
                return float(self.risk_aversion * (w @ cov_s @ w) - (mu_s @ w) + to_s * np.sum(x))
            def jac(x):
                gw = 2.0 * self.risk_aversion * (cov_s @ unpack(x)) - mu_s
                return np.concatenate([gw + to_s, -gw + to_s])
            b_type = "eq" if self.fully_invested else "ineq"
            j_lb = np.hstack([eye_n, -eye_n])
            j_ub = np.hstack([-eye_n, eye_n])
            j_bud = np.concatenate([-ones_n, ones_n])
            constraints = [
                {"type": "ineq", "fun": lambda x: unpack(x) - lb, "jac": lambda x: j_lb},
                {"type": "ineq", "fun": lambda x: ub - unpack(x), "jac": lambda x: j_ub},
                {"type": b_type, "fun": lambda x: self.budget - float(np.sum(unpack(x))), "jac": lambda x: j_bud},
            ]
            res = minimize(obj, x0, method="SLSQP", jac=jac, bounds=[(0.0, None)] * (2 * n), constraints=constraints, options={"ftol": 1e-13, "maxiter": 600})
            if res.success and np.all(np.isfinite(res.x)):
                return unpack(res.x)

        elif self.dollar_neutral:
            x0 = np.zeros(2 * n, dtype=float)
            bounds = [(0.0, max(ub, 0.0))] * n + [(0.0, max(-lb, 0.0))] * n
            def obj(x):
                w = x[:n] - x[n:]
                return float(self.risk_aversion * (w @ cov_s @ w) - (mu_s @ w))
            def jac(x):
                gw = 2.0 * self.risk_aversion * (cov_s @ (x[:n] - x[n:])) - mu_s
                return np.concatenate([gw, -gw])
            j_net = np.concatenate([ones_n, -ones_n])
            j_gross = np.full(2 * n, -1.0)
            constraints = [
                {"type": "eq", "fun": lambda x: float(np.sum(x[:n] - x[n:])), "jac": lambda x: j_net},
                {"type": "ineq", "fun": lambda x: self.budget - float(np.sum(x)), "jac": lambda x: j_gross},
            ]
            res = minimize(obj, x0, method="SLSQP", jac=jac, bounds=bounds, constraints=constraints, options={"ftol": 1e-13, "maxiter": 600})
            if res.success and np.all(np.isfinite(res.x)):
                return res.x[:n] - res.x[n:]

        else:
            w0 = np.clip(np.full(n, self.budget / n, dtype=float), lb, ub)
            b_type = "eq" if self.fully_invested else "ineq"
            res = minimize(
                lambda w: float(self.risk_aversion * (w @ cov_s @ w) - (mu_s @ w)), w0, method="SLSQP",
                jac=lambda w: 2.0 * self.risk_aversion * (cov_s @ w) - mu_s,
                bounds=[(lb, ub)] * n,
                constraints=[{"type": b_type, "fun": lambda w: self.budget - float(np.sum(w)), "jac": lambda w: -ones_n}],
                options={"ftol": 1e-13, "maxiter": 600},
            )
            if res.success and np.all(np.isfinite(res.x)):
                return res.x

        warn("MVO SciPy fallback did not converge; falling back to equal weights.")
        return np.zeros(n, dtype=float) if self.dollar_neutral else np.full(n, self.budget / n, dtype=float)

    def _compute_weights(self, estimators: Dict[str, Any], signals: Optional[pd.Series], current_weights: Optional[pd.Series]) -> pd.Series:
        n_assets = estimators["n_assets"]
        asset_names = estimators["assets"]
        cov_np = estimators.get("cov_matrix_np", np.asarray(estimators["cov_matrix"], dtype=float))
        if signals is None:
            exp_ret = np.zeros(n_assets, dtype=float)
        else:
            raw_sig = signals.reindex(asset_names).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
            if self.ic is not None:
                sigma_vec = np.sqrt(np.maximum(np.diag(cov_np), 0.0))
                exp_ret = self.ic * sigma_vec * raw_sig
            else:
                exp_ret = raw_sig
        prev_w = (
            current_weights.reindex(asset_names).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
            if current_weights is not None else None
        )
        lb, ub = self._effective_bounds(n_assets)

        if _HAS_CVXPY:
            avg_diag = float(np.mean(np.maximum(np.diag(cov_np), 0.0)))
            obj_scale = max(self.risk_aversion * avg_diag, float(np.max(np.abs(exp_ret))), self.turnover_penalty, 1e-30)
            weights = cp.Variable(n_assets)
            cov_psd = cp.psd_wrap(0.5 * (cov_np + cov_np.T) / obj_scale)
            obj_expr = self.risk_aversion * cp.quad_form(weights, cov_psd) - ((exp_ret / obj_scale) @ weights)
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

        return pd.Series(self._solve_scipy(cov_np, exp_ret, prev_w, lb, ub), index=asset_names, dtype=float)
