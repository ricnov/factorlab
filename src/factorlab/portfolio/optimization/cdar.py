"""
Exact Convex Conditional Drawdown-at-Risk (CDaR) Portfolio Optimizer:
    src/factorlab/portfolio/optimization/cdar.py

Reference:
    Chekhlov, A., Uryasev, S., & Zabarankin, M. (2005). "Drawdown Measure in Portfolio
    Optimization." International Journal of Theoretical and Applied Finance, 8(1), 13-58.
"""

from __future__ import annotations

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


class CDaROptimizer(PortfolioOptimizerBase):
    """
    Chekhlov, Uryasev & Zabarankin (2005) exact convex Linear Programming optimizer for
    path-dependent Conditional Drawdown-at-Risk (`min_cdar`, `mean_cdar`) and Maximum Drawdown (`min_max_dd`).
    """

    VALID_OBJECTIVES = {"min_cdar", "mean_cdar", "min_max_dd"}
    VALID_BACKENDS = {"auto", "cvxpy", "scipy"}

    def __init__(
        self,
        confidence_level: float = 0.95,
        objective: str = "min_cdar",
        risk_aversion: float = 1.0,
        ic: Optional[float] = None,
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
        if not (0.5 <= float(confidence_level) < 1.0):
            raise ValueError("confidence_level must lie in [0.5, 1.0).")
        if objective not in self.VALID_OBJECTIVES:
            raise ValueError(f"Invalid objective {objective!r}. Choose from {sorted(self.VALID_OBJECTIVES)}.")
        if float(risk_aversion) <= 0.0:
            raise ValueError("risk_aversion must be strictly positive.")
        if float(turnover_penalty) < 0.0:
            raise ValueError("turnover_penalty must be >= 0.0.")
        if float(min_weight) > float(max_weight):
            raise ValueError("min_weight must be <= max_weight.")
        if dollar_neutral and float(min_weight) >= 0.0:
            raise ValueError("dollar_neutral=True requires min_weight < 0.0.")
        if dollar_neutral and float(max_weight) <= 0.0:
            raise ValueError("dollar_neutral=True requires max_weight > 0.0.")
        if dollar_neutral and objective in {"min_cdar", "min_max_dd"}:
            raise ValueError(
                f"dollar_neutral=True with objective={objective!r} has trivial optimum w=0 (drawdown=0). "
                "Use objective='mean_cdar' with signals, or long-only min_cdar/min_max_dd."
            )
        if ic is not None and (isinstance(ic, bool) or not np.isfinite(float(ic)) or float(ic) <= 0.0):
            raise ValueError("ic must be a finite positive float when specified.")
        if backend not in self.VALID_BACKENDS:
            raise ValueError(f"Invalid backend {backend!r}.")

        kwargs.setdefault("risk_estimator_params", {})
        if objective == "mean_cdar" or dollar_neutral or not apply_signal:
            kwargs.setdefault("normalize_weights", False)
        super().__init__(risk_estimator=risk_estimator, **kwargs)

        self.name = "CDaROptimizer"
        self.description = "Chekhlov-Uryasev-Zabarankin (2005) exact convex Conditional Drawdown-at-Risk optimizer."
        self.confidence_level = float(confidence_level)
        self.objective = objective
        self.risk_aversion = float(risk_aversion)
        self.ic = float(ic) if ic is not None else None
        self.turnover_penalty = float(turnover_penalty)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.budget = float(budget)
        self.dollar_neutral = bool(dollar_neutral)
        self.apply_signal = bool(apply_signal)
        self.backend = backend
        self.solver = solver or "CLARABEL"

        self.dar_: Optional[float] = None
        self.cdar_: Optional[float] = None
        self.max_dd_: Optional[float] = None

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

    def _record_path_diagnostics(self, cum_mat: np.ndarray, w: np.ndarray) -> None:
        y = cum_mat @ w
        peaks = np.maximum(0.0, np.maximum.accumulate(y))
        dd = np.maximum(peaks - y, 0.0)
        n_v = len(dd)
        if n_v == 0:
            self.dar_, self.cdar_, self.max_dd_ = np.nan, np.nan, np.nan
            return
        self.max_dd_ = float(np.max(dd))
        k_tail = (1.0 - self.confidence_level) * n_v
        s_desc = np.sort(dd)[::-1]
        m_int = int(np.floor(k_tail))
        rem = k_tail - m_int
        self.dar_ = float(s_desc[min(m_int, n_v - 1)])
        tot = float(np.sum(s_desc[:m_int])) + (rem * float(s_desc[m_int]) if (m_int < n_v and rem > 0.0) else 0.0)
        self.cdar_ = float(tot / max(k_tail, 1e-12))

    def _refresh_post_transform_diagnostics(self, final_weights: pd.Series) -> None:
        super()._refresh_post_transform_diagnostics(final_weights)
        ret_df = self.estimators.get("returns")
        if isinstance(ret_df, pd.DataFrame) and not ret_df.empty:
            ret_mat = ret_df.reindex(columns=final_weights.index, fill_value=0.0).to_numpy(dtype=float)
            cum_mat = np.cumsum(ret_mat, axis=0)
            self._record_path_diagnostics(cum_mat, final_weights.to_numpy(dtype=float))

    def _solve_cvxpy(
        self,
        cum_mat: np.ndarray,
        mu: Optional[np.ndarray],
        prev_w: Optional[np.ndarray],
        lb: float,
        ub: float,
    ) -> np.ndarray:
        t_obs, n_assets = cum_mat.shape
        risk_scale = self.risk_aversion if (self.objective == "mean_cdar" and mu is not None) else 1.0
        c_std = float(np.std(cum_mat))
        obj_scale = max(
            risk_scale * c_std,
            float(np.max(np.abs(mu))) if mu is not None else 0.0,
            self.turnover_penalty,
            1e-30,
        )
        cum_s = cum_mat / obj_scale
        mu_s = (mu / obj_scale) if mu is not None else None
        to_s = self.turnover_penalty / obj_scale

        w = cp.Variable(n_assets)
        u = cp.Variable(t_obs, nonneg=True)  # u_t >= u_0 = 0 guaranteed via nonneg=True
        cum_w = cum_s @ w
        dd_vec = u - cum_w

        constraints = [
            u >= cum_w,
            w >= lb,
            w <= ub,
        ]
        if t_obs >= 2:
            constraints.append(u[1:] >= u[:-1])

        if self.objective == "min_max_dd":
            m_dd = cp.Variable(nonneg=True)
            constraints.append(m_dd >= dd_vec)
            risk_expr = m_dd
        else:
            zeta = cp.Variable()
            z = cp.Variable(t_obs, nonneg=True)
            constraints.append(z >= dd_vec - zeta)
            risk_expr = zeta + cp.sum(z) / ((1.0 - self.confidence_level) * t_obs)

        obj_expr = (
            (self.risk_aversion * risk_expr - mu_s @ w)
            if (self.objective == "mean_cdar" and mu_s is not None)
            else risk_expr
        )
        if to_s > 0.0 and prev_w is not None:
            obj_expr = obj_expr + to_s * cp.norm1(w - prev_w)

        if self.dollar_neutral:
            constraints.extend([cp.sum(w) == 0.0, cp.norm1(w) <= self.budget])
        else:
            constraints.append(cp.sum(w) == self.budget)

        problem = cp.Problem(cp.Minimize(obj_expr), constraints)
        solve_kwargs: Dict[str, Any] = {}
        if str(self.solver).upper() == "CLARABEL":
            solve_kwargs.update({"tol_gap_abs": 1e-12, "tol_gap_rel": 1e-12, "tol_feas": 1e-12})
        problem.solve(solver=self.solver, **solve_kwargs)
        if w.value is None or problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            raise RuntimeError(f"CVXPY CDaR solve failed: {problem.status}")
        w_sol = np.asarray(w.value, dtype=float)
        self._record_path_diagnostics(cum_mat, w_sol)
        return w_sol

    def _solve_scipy(
        self,
        cum_mat: np.ndarray,
        mu: Optional[np.ndarray],
        prev_w: Optional[np.ndarray],
        lb: float,
        ub: float,
    ) -> np.ndarray:
        t_obs, n = cum_mat.shape
        use_to = self.turnover_penalty > 0.0 and prev_w is not None
        use_dn = self.dollar_neutral
        is_maxdd = self.objective == "min_max_dd"

        # Variable layout:
        # w (n), zeta_or_m (1), u (t_obs), [z (t_obs) if not is_maxdd], [to (n)], [gross (n)]
        idx_w = 0
        idx_zeta = n
        idx_u = n + 1
        next_idx = idx_u + t_obs
        idx_z = None if is_maxdd else next_idx
        if not is_maxdd:
            next_idx += t_obs
        idx_to = next_idx if use_to else None
        if use_to:
            next_idx += n
        idx_g = next_idx if use_dn else None
        if use_dn:
            next_idx += n
        n_vars = next_idx

        risk_scale = self.risk_aversion if (self.objective == "mean_cdar" and mu is not None) else 1.0
        c_std = float(np.std(cum_mat))
        obj_scale = max(
            risk_scale * c_std,
            float(np.max(np.abs(mu))) if mu is not None else 0.0,
            self.turnover_penalty,
            1e-30,
        )
        cum_s = cum_mat / obj_scale
        mu_s = (mu / obj_scale) if mu is not None else None
        to_s = self.turnover_penalty / obj_scale

        c = np.zeros(n_vars, dtype=float)
        c[idx_zeta] = risk_scale
        if not is_maxdd:
            c[idx_z : idx_z + t_obs] = risk_scale / ((1.0 - self.confidence_level) * t_obs)
        if self.objective == "mean_cdar" and mu_s is not None:
            c[idx_w : idx_w + n] = -mu_s
        if use_to:
            c[idx_to : idx_to + n] = to_s

        a_ub_rows, b_ub_rows = [], []
        t_rng = np.arange(t_obs)

        # 1. Peak lower bound: cum_s @ w - u <= 0
        a_pk = np.zeros((t_obs, n_vars), dtype=float)
        a_pk[:, idx_w : idx_w + n] = cum_s
        a_pk[t_rng, idx_u + t_rng] = -1.0
        a_ub_rows.append(a_pk)
        b_ub_rows.append(np.zeros(t_obs, dtype=float))

        # 2. Monotone peak: u_{t-1} - u_t <= 0 for t = 1..T-1
        if t_obs >= 2:
            a_mono = np.zeros((t_obs - 1, n_vars), dtype=float)
            r_m = np.arange(t_obs - 1)
            a_mono[r_m, idx_u + r_m] = 1.0
            a_mono[r_m, idx_u + r_m + 1] = -1.0
            a_ub_rows.append(a_mono)
            b_ub_rows.append(np.zeros(t_obs - 1, dtype=float))

        # 3. Drawdown excess: u_t - (cum_s @ w)_t - zeta - z_t <= 0 (or u_t - (cum_s @ w)_t - M <= 0)
        a_dd = np.zeros((t_obs, n_vars), dtype=float)
        a_dd[:, idx_w : idx_w + n] = -cum_s
        a_dd[:, idx_zeta] = -1.0
        a_dd[t_rng, idx_u + t_rng] = 1.0
        if not is_maxdd:
            a_dd[t_rng, idx_z + t_rng] = -1.0
        a_ub_rows.append(a_dd)
        b_ub_rows.append(np.zeros(t_obs, dtype=float))

        # 4. Optional L1 turnover penalty
        if use_to:
            n_rng = np.arange(n)
            a_to1 = np.zeros((n, n_vars), dtype=float)
            a_to1[n_rng, idx_w + n_rng] = 1.0
            a_to1[n_rng, idx_to + n_rng] = -1.0
            a_ub_rows.append(a_to1)
            b_ub_rows.append(prev_w.copy())

            a_to2 = np.zeros((n, n_vars), dtype=float)
            a_to2[n_rng, idx_w + n_rng] = -1.0
            a_to2[n_rng, idx_to + n_rng] = -1.0
            a_ub_rows.append(a_to2)
            b_ub_rows.append(-prev_w.copy())

        # 5. Optional dollar-neutral L1 budget
        if use_dn:
            n_rng = np.arange(n)
            a_g1 = np.zeros((n, n_vars), dtype=float)
            a_g1[n_rng, idx_w + n_rng] = 1.0
            a_g1[n_rng, idx_g + n_rng] = -1.0
            a_ub_rows.append(a_g1)
            b_ub_rows.append(np.zeros(n, dtype=float))

            a_g2 = np.zeros((n, n_vars), dtype=float)
            a_g2[n_rng, idx_w + n_rng] = -1.0
            a_g2[n_rng, idx_g + n_rng] = -1.0
            a_ub_rows.append(a_g2)
            b_ub_rows.append(np.zeros(n, dtype=float))

            a_gross = np.zeros((1, n_vars), dtype=float)
            a_gross[0, idx_g : idx_g + n] = 1.0
            a_ub_rows.append(a_gross)
            b_ub_rows.append(np.array([self.budget], dtype=float))

        A_eq = np.zeros((1, n_vars), dtype=float)
        A_eq[0, idx_w : idx_w + n] = 1.0
        b_eq = np.array([0.0 if use_dn else self.budget], dtype=float)

        zeta_bound = (0.0, None) if is_maxdd else (None, None)
        bounds = [(lb, ub)] * n + [zeta_bound] + [(0.0, None)] * t_obs
        if not is_maxdd:
            bounds.extend([(0.0, None)] * t_obs)
        if use_to:
            bounds.extend([(0.0, None)] * n)
        if use_dn:
            bounds.extend([(0.0, None)] * n)

        res = linprog(
            c,
            A_ub=np.vstack(a_ub_rows),
            b_ub=np.concatenate(b_ub_rows),
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
        )
        if not res.success or res.x is None:
            raise RuntimeError(f"SciPy HiGHS CDaR LP failed: {res.message}")

        w_sol = np.asarray(res.x[idx_w : idx_w + n], dtype=float)
        self._record_path_diagnostics(cum_mat, w_sol)
        return w_sol

    def _compute_weights(
        self,
        estimators: Dict[str, Any],
        signals: Optional[pd.Series],
        current_weights: Optional[pd.Series],
    ) -> pd.Series:
        assets: List[str] = estimators["assets"]
        ret_mat: np.ndarray = estimators["returns"].to_numpy(dtype=float)
        cum_mat = np.cumsum(ret_mat, axis=0)
        cov_np = np.asarray(estimators["cov_matrix"], dtype=float)

        if len(assets) == 1:
            if self.dollar_neutral:
                self.dar_, self.cdar_, self.max_dd_ = 0.0, 0.0, 0.0
                return pd.Series([0.0], index=assets, dtype=float)
            w_single = np.array([self.budget], dtype=float)
            self._record_path_diagnostics(cum_mat, w_single)
            cdar_w = pd.Series(w_single, index=assets, dtype=float)
        else:
            lb, ub = self._effective_bounds(len(assets))
            mu_vec = None
            if self.objective == "mean_cdar":
                if signals is None:
                    raise ValueError("CDaROptimizer(objective='mean_cdar') requires non-None signals.")
                raw_sig = (
                    signals.reindex(assets)
                    .astype(float)
                    .replace([np.inf, -np.inf], np.nan)
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
                if self.ic is not None:
                    # Scale implied cumulative path return over T bars proportionally to sqrt(T) * sigma_bar * IC * s
                    sigma_vec = np.sqrt(np.maximum(np.diag(cov_np), 0.0))
                    mu_vec = self.ic * np.sqrt(float(max(ret_mat.shape[0], 1))) * sigma_vec * raw_sig
                else:
                    mu_vec = raw_sig

            prev_w_vec = (
                current_weights.reindex(assets)
                .astype(float)
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
                .to_numpy(dtype=float)
                if current_weights is not None
                else None
            )
            use_cvxpy = (self.backend == "cvxpy") or (self.backend == "auto" and _HAS_CVXPY)
            try:
                w_arr = (
                    self._solve_cvxpy(cum_mat, mu_vec, prev_w_vec, lb, ub)
                    if use_cvxpy
                    else self._solve_scipy(cum_mat, mu_vec, prev_w_vec, lb, ub)
                )
            except Exception as exc:
                if self.backend == "auto" and use_cvxpy:
                    warn(f"CVXPY CDaR failed ({exc}); falling back to SciPy HiGHS.")
                    w_arr = self._solve_scipy(cum_mat, mu_vec, prev_w_vec, lb, ub)
                else:
                    raise
            cdar_w = pd.Series(w_arr, index=assets, dtype=float)

        if self.objective in {"min_cdar", "min_max_dd"} and not self.dollar_neutral and self.apply_signal and signals is not None:
            sig = signals.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            target = sig * cdar_w
            return target if target.abs().sum() > 0.0 else pd.Series(0.0, index=assets, dtype=float)
        return cdar_w
