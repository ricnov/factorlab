"""
V2 Conditional Value-at-Risk (CVaR / Expected Shortfall) Portfolio Optimizer
for FactorLab:
    src/factorlab/portfolio/optimization/cvar.py

Audit Passes 2 & 5 Fixes:
  - Pass 2: Rejects degenerate `(objective='min_cvar', dollar_neutral=True)`.
  - Pass 5: Adds `_effective_bounds(n_assets)` feasibility guard (prevents LP
    crash when NaN-dropped assets leave `max_weight * n < budget`) and populates
    `self.var_` / `self.cvar_` even in the 1-asset edge case.
"""

from typing import Any, Dict, List, Optional
from warnings import warn

import numpy as np
import pandas as pd
from scipy.optimize import linprog

try:
    import cvxpy as cp

    _HAS_CVXPY = True
except ImportError:
    cp = None
    _HAS_CVXPY = False

from factorlab.portfolio.optimization.base import PortfolioOptimizerBase
from factorlab.portfolio.optimization.hrp import HRP
from factorlab.risk.estimators.covariance import RiskMetrics


class CVaROptimizer(PortfolioOptimizerBase):
    """Exact Convex Conditional Value-at-Risk (Rockafellar & Uryasev, 2000) optimizer."""

    VALID_OBJECTIVES = {"min_cvar", "mean_cvar"}
    VALID_BACKENDS = {"auto", "cvxpy", "scipy"}

    def __init__(
        self,
        confidence_level: float = 0.95,
        objective: str = "min_cvar",
        risk_aversion: float = 1.0,
        turnover_penalty: float = 0.0,
        min_weight: float = 0.0,
        max_weight: float = 1.0,
        budget: float = 1.0,
        dollar_neutral: bool = False,
        apply_signal: bool = True,
        risk_estimator: str = "ledoit_wolf",
        backend: str = "auto",
        solver: Optional[str] = None,
        **kwargs: Any,
    ):
        if not (0.5 <= confidence_level < 1.0):
            raise ValueError("confidence_level must lie in [0.5, 1.0).")
        if objective not in self.VALID_OBJECTIVES:
            raise ValueError(f"Invalid objective '{objective}'.")
        if risk_aversion <= 0.0:
            raise ValueError("risk_aversion must be strictly positive.")
        if turnover_penalty < 0.0:
            raise ValueError("turnover_penalty must be >= 0.0.")
        if min_weight > max_weight:
            raise ValueError("min_weight must be <= max_weight.")
        if dollar_neutral and min_weight >= 0.0:
            raise ValueError("dollar_neutral=True requires min_weight < 0.0.")
        if dollar_neutral and objective == "min_cvar":
            raise ValueError(
                "dollar_neutral=True with objective='min_cvar' has trivial optimum w=0 (CVaR=0). "
                "Use objective='mean_cvar' with signals, or long-only min_cvar with signal overlay."
            )
        if backend not in self.VALID_BACKENDS:
            raise ValueError(f"Invalid backend '{backend}'.")

        kwargs.setdefault("risk_estimator_params", {})
        if objective == "mean_cvar" or dollar_neutral or not apply_signal:
            kwargs.setdefault("normalize_weights", False)
        super().__init__(risk_estimator=risk_estimator, **kwargs)

        self.name = "CVaROptimizer"
        self.description = "Exact convex Conditional Value-at-Risk (Rockafellar & Uryasev, 2000) optimizer."
        self.confidence_level = confidence_level
        self.objective = objective
        self.risk_aversion = risk_aversion
        self.turnover_penalty = turnover_penalty
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.budget = float(budget)
        self.dollar_neutral = bool(dollar_neutral)
        self.apply_signal = bool(apply_signal)
        self.backend = backend
        self.solver = solver or "CLARABEL"
        self.var_: Optional[float] = None
        self.cvar_: Optional[float] = None

    def _effective_bounds(self, n_assets: int) -> tuple:
        lb, ub = self.min_weight, self.max_weight
        if not self.dollar_neutral:
            if lb * n_assets > self.budget + 1e-10 or ub * n_assets < self.budget - 1e-10:
                warn(f"{self.name}: Bounds [{lb}, {ub}] infeasible for n={n_assets}, budget={self.budget}; relaxing.")
                lb = min(lb, self.budget / n_assets)
                ub = max(ub, self.budget / n_assets)
        return lb, ub

    def _compute_estimators(self, returns: pd.DataFrame) -> Dict[str, Any]:
        clean_ret = RiskMetrics._clean_complete_panel(returns)
        assets = clean_ret.columns.tolist()
        try:
            risk_func = getattr(RiskMetrics, self.risk_estimator)
        except AttributeError as exc:
            raise ValueError(f"RiskMetrics has no method named '{self.risk_estimator}'.") from exc
        cov_df = HRP._regularize_cov(risk_func(clean_ret, **self.risk_estimator_params))
        return {"assets": assets, "returns": clean_ret, "cov_matrix": cov_df}

    def _solve_cvxpy(self, ret_mat: np.ndarray, mu: Optional[np.ndarray], prev_w: Optional[np.ndarray], lb: float, ub: float) -> np.ndarray:
        t_obs, n_assets = ret_mat.shape
        risk_scale = self.risk_aversion if (self.objective == "mean_cvar" and mu is not None) else 1.0
        r_std = float(np.std(ret_mat))
        obj_scale = max(
            risk_scale * r_std,
            float(np.max(np.abs(mu))) if mu is not None else 0.0,
            self.turnover_penalty,
            1e-30,
        )
        ret_s = ret_mat / obj_scale
        mu_s = (mu / obj_scale) if mu is not None else None
        to_s = self.turnover_penalty / obj_scale

        w = cp.Variable(n_assets)
        alpha = cp.Variable()
        u = cp.Variable(t_obs, nonneg=True)
        cvar_expr = alpha + cp.sum(u) / ((1.0 - self.confidence_level) * t_obs)
        obj_expr = (self.risk_aversion * cvar_expr - mu_s @ w) if (self.objective == "mean_cvar" and mu_s is not None) else cvar_expr
        if to_s > 0.0 and prev_w is not None:
            obj_expr = obj_expr + to_s * cp.norm1(w - prev_w)
        constraints = [u >= -ret_s @ w - alpha, w >= lb, w <= ub]
        if self.dollar_neutral:
            constraints.extend([cp.sum(w) == 0.0, cp.norm1(w) <= self.budget])
        else:
            constraints.append(cp.sum(w) == self.budget)
        problem = cp.Problem(cp.Minimize(obj_expr), constraints)
        problem.solve(solver=self.solver)
        if w.value is None or problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            raise RuntimeError(f"CVXPY CVaR solve failed: {problem.status}")
        self.var_ = float(alpha.value) * obj_scale
        self.cvar_ = float(cvar_expr.value) * obj_scale
        return np.asarray(w.value, dtype=float)

    def _solve_scipy(self, ret_mat: np.ndarray, mu: Optional[np.ndarray], prev_w: Optional[np.ndarray], lb: float, ub: float) -> np.ndarray:
        t_obs, n = ret_mat.shape
        use_to = self.turnover_penalty > 0.0 and prev_w is not None
        use_dn = self.dollar_neutral

        idx_w, idx_alpha, idx_u = 0, n, n + 1
        next_idx = idx_u + t_obs
        idx_z = next_idx if use_to else None
        if use_to:
            next_idx += n
        idx_g = next_idx if use_dn else None
        if use_dn:
            next_idx += n
        n_vars = next_idx

        c = np.zeros(n_vars, dtype=float)
        risk_scale = self.risk_aversion if (self.objective == "mean_cvar" and mu is not None) else 1.0
        r_std = float(np.std(ret_mat))
        obj_scale = max(
            risk_scale * r_std,
            float(np.max(np.abs(mu))) if mu is not None else 0.0,
            self.turnover_penalty,
            1e-30,
        )
        ret_s = ret_mat / obj_scale
        mu_s = (mu / obj_scale) if mu is not None else None
        to_s = self.turnover_penalty / obj_scale

        c[idx_alpha] = risk_scale
        c[idx_u : idx_u + t_obs] = risk_scale / ((1.0 - self.confidence_level) * t_obs)
        if self.objective == "mean_cvar" and mu_s is not None:
            c[idx_w : idx_w + n] = -mu_s
        if use_to:
            c[idx_z : idx_z + n] = to_s

        a_ub_rows, b_ub_rows = [], []
        a_tail = np.zeros((t_obs, n_vars), dtype=float)
        a_tail[:, idx_w : idx_w + n] = -ret_s
        a_tail[:, idx_alpha] = -1.0
        a_tail[np.arange(t_obs), idx_u + np.arange(t_obs)] = -1.0
        a_ub_rows.append(a_tail); b_ub_rows.append(np.zeros(t_obs, dtype=float))

        if use_to:
            a_to1 = np.zeros((n, n_vars), dtype=float)
            a_to1[np.arange(n), idx_w + np.arange(n)] = 1.0
            a_to1[np.arange(n), idx_z + np.arange(n)] = -1.0
            a_ub_rows.append(a_to1); b_ub_rows.append(prev_w.copy())
            a_to2 = np.zeros((n, n_vars), dtype=float)
            a_to2[np.arange(n), idx_w + np.arange(n)] = -1.0
            a_to2[np.arange(n), idx_z + np.arange(n)] = -1.0
            a_ub_rows.append(a_to2); b_ub_rows.append(-prev_w.copy())

        if use_dn:
            a_g1 = np.zeros((n, n_vars), dtype=float)
            a_g1[np.arange(n), idx_w + np.arange(n)] = 1.0
            a_g1[np.arange(n), idx_g + np.arange(n)] = -1.0
            a_ub_rows.append(a_g1); b_ub_rows.append(np.zeros(n, dtype=float))
            a_g2 = np.zeros((n, n_vars), dtype=float)
            a_g2[np.arange(n), idx_w + np.arange(n)] = -1.0
            a_g2[np.arange(n), idx_g + np.arange(n)] = -1.0
            a_ub_rows.append(a_g2); b_ub_rows.append(np.zeros(n, dtype=float))
            a_gross = np.zeros((1, n_vars), dtype=float)
            a_gross[0, idx_g : idx_g + n] = 1.0
            a_ub_rows.append(a_gross); b_ub_rows.append(np.array([self.budget], dtype=float))

        A_eq = np.zeros((1, n_vars), dtype=float)
        A_eq[0, idx_w : idx_w + n] = 1.0
        b_eq = np.array([0.0 if use_dn else self.budget], dtype=float)

        bounds = [(lb, ub)] * n + [(None, None)] + [(0.0, None)] * t_obs
        if use_to:
            bounds.extend([(0.0, None)] * n)
        if use_dn:
            bounds.extend([(0.0, None)] * n)

        res = linprog(c, A_ub=np.vstack(a_ub_rows), b_ub=np.concatenate(b_ub_rows), A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success or res.x is None:
            raise RuntimeError(f"SciPy HiGHS CVaR LP failed: {res.message}")

        w_val = res.x[idx_w : idx_w + n]
        alpha_val = float(res.x[idx_alpha])
        u_val = res.x[idx_u : idx_u + t_obs]
        self.var_ = alpha_val * obj_scale
        self.cvar_ = float(alpha_val + u_val.sum() / ((1.0 - self.confidence_level) * t_obs)) * obj_scale
        return w_val

    def _compute_weights(self, estimators: Dict[str, Any], signals: Optional[pd.Series], current_weights: Optional[pd.Series]) -> pd.Series:
        assets: List[str] = estimators["assets"]
        ret_mat: np.ndarray = estimators["returns"].to_numpy(dtype=float)
        if len(assets) == 1:
            if self.dollar_neutral:
                self.var_, self.cvar_ = 0.0, 0.0
                return pd.Series([0.0], index=assets, dtype=float)
            losses = -(ret_mat[:, 0] * self.budget)
            v = losses[np.isfinite(losses)]
            n_v = len(v)
            k_tail = (1.0 - self.confidence_level) * n_v
            s_desc = np.sort(v)[::-1]
            m_int = int(np.floor(k_tail))
            rem = k_tail - m_int
            self.var_ = float(s_desc[min(m_int, n_v - 1)]) if n_v > 0 else np.nan
            tot = float(np.sum(s_desc[:m_int])) + (rem * float(s_desc[m_int]) if (m_int < n_v and rem > 0.0) else 0.0)
            self.cvar_ = float(tot / max(k_tail, 1e-12)) if n_v > 0 else np.nan
            cvar_w = pd.Series([self.budget], index=assets, dtype=float)
        else:
            lb, ub = self._effective_bounds(len(assets))
            mu_vec = None
            if self.objective == "mean_cvar":
                if signals is None:
                    raise ValueError("CVaROptimizer(objective='mean_cvar') requires non-None signals.")
                mu_vec = signals.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
            prev_w_vec = current_weights.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float) if current_weights is not None else None
            use_cvxpy = (self.backend == "cvxpy") or (self.backend == "auto" and _HAS_CVXPY)
            try:
                w_arr = self._solve_cvxpy(ret_mat, mu_vec, prev_w_vec, lb, ub) if use_cvxpy else self._solve_scipy(ret_mat, mu_vec, prev_w_vec, lb, ub)
            except Exception as exc:
                if self.backend == "auto" and use_cvxpy:
                    warn(f"CVXPY CVaR failed ({exc}); falling back to SciPy HiGHS.")
                    w_arr = self._solve_scipy(ret_mat, mu_vec, prev_w_vec, lb, ub)
                else:
                    raise
            cvar_w = pd.Series(w_arr, index=assets, dtype=float)

        if self.objective == "min_cvar" and not self.dollar_neutral and self.apply_signal and signals is not None:
            sig = signals.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            target = sig * cvar_w
            return target if target.abs().sum() > 0.0 else pd.Series(0.0, index=assets, dtype=float)
        return cvar_w
