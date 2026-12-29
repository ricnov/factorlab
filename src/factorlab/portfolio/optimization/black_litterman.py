"""
Bayesian Black-Litterman Factor-Views Portfolio Optimizer:
    src/factorlab/portfolio/optimization/black_litterman.py

References:
    - Black, F., & Litterman, R. (1992). "Global Portfolio Optimization."
      Financial Analysts Journal, 48(5), 28-43.
    - He, G., & Litterman, R. (1999). "The Intuition Behind Black-Litterman Model Portfolios."
    - Idzorek, T. M. (2005). "A Step-by-Step Guide to the Black-Litterman Model."
    - Walters, J. (2014). "The Black-Litterman Model in Detail."
    - Lee, Y. et al. (2025). "Calibrated View Uncertainty in Hybrid Black-Litterman Allocation."
      ACM ICAIF 2025.
    - Hornback, A., & Heston, S. (2026). "Foundation Models for Quantitative Finance:
      A Survey of Methods, Applications, and Open Problems." SSRN 7865040 (Sections 7.2 & 10).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from warnings import warn

import numpy as np
import pandas as pd

try:
    import cvxpy as cp

    _HAS_CVXPY = True
except ImportError:
    cp = None
    _HAS_CVXPY = False

from factorlab.portfolio.optimization.mvo import MeanVarianceOptimizer

__all__ = [
    "BlackLittermanOptimizer",
    "CalibratedViewUncertainty",
    "calibrate_bl_view_uncertainty",
    "GateDecision",
    "AdmissibilityGate",
]


@dataclass(frozen=True)
class CalibratedViewUncertainty:
    """
    Walk-forward calibrated Black-Litterman view-error covariance ``Omega_t``
    (Hornback & Heston 2026, Section 10.2, Eqs. 42-43).
    """

    omega: np.ndarray
    effective_confidence: np.ndarray
    calibration_slope: np.ndarray
    n_obs: int


def calibrate_bl_view_uncertainty(
    active_views: Union[np.ndarray, Sequence[Any]],
    realized_active_returns: Union[np.ndarray, Sequence[Any]],
    prior_view_var: Union[np.ndarray, Sequence[float]],
    *,
    base_confidence: float = 0.50,
    halflife: float = 21.0,
    prior_obs: float = 10.0,
    mode: str = "realized_error",
    min_confidence: float = 1e-4,
    max_confidence: float = 0.95,
) -> CalibratedViewUncertainty:
    """
    Causal Empirical-Bayes calibration of Black-Litterman view uncertainty ``Omega_t``
    from trailing realized view forecast outcomes.

    Maps the EWMA predictive slope between historical active views
    ``a_s = q_s - P_s Pi_s`` and realized active outcomes ``y_s = P_s r_{s+1} - P_s Pi_s``
    into effective Idzorek confidences ``kappa_t in [min_confidence, max_confidence]`` and
    ``Omega_t = diag(((1 - kappa_t) / kappa_t) * prior_view_var)``:

      - At ``0`` historical observations, recovers Idzorek (2005) ``base_confidence`` exactly.
      - When views lose out-of-sample predictive skill (zero or negative realized slope),
        ``kappa_t`` shrinks smoothly toward ``min_confidence`` (``Omega_t -> large``),
        pulling the posterior back to the equilibrium prior ``Pi_t`` and suppressing
        unrewarded turnover.
    """
    m = str(mode).strip().lower()
    if m not in {"realized_error", "adaptive_ic"}:
        raise ValueError(f"mode must be 'realized_error' or 'adaptive_ic', got {mode!r}.")
    if not (0.0 <= float(base_confidence) <= 1.0):
        raise ValueError(f"base_confidence must lie in [0, 1], got {base_confidence}.")
    if float(halflife) <= 0.0:
        raise ValueError("halflife must be > 0.")
    if float(prior_obs) < 0.0:
        raise ValueError("prior_obs must be >= 0.")
    if not (0.0 < float(min_confidence) < float(max_confidence) < 1.0):
        raise ValueError("Require 0 < min_confidence < max_confidence < 1.")

    v0 = np.maximum(np.asarray(prior_view_var, dtype=float).ravel(), 1e-30)
    k_views = len(v0)
    c0 = float(np.clip(base_confidence, min_confidence, max_confidence))

    A = np.asarray(active_views, dtype=float)
    Y = np.asarray(realized_active_returns, dtype=float)
    if A.size == 0 or Y.size == 0:
        eff = np.full(k_views, c0, dtype=float)
        omega = np.diag(((1.0 - eff) / eff) * v0)
        return CalibratedViewUncertainty(
            omega=omega,
            effective_confidence=eff,
            calibration_slope=eff.copy(),
            n_obs=0,
        )

    if A.ndim == 1:
        A = A[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]
    if A.shape[0] != Y.shape[0]:
        raise ValueError("active_views and realized_active_returns must have the same number of rows.")

    t_hist = A.shape[0]
    ages = np.arange(t_hist - 1, -1, -1, dtype=float)
    recency = np.power(0.5, ages / float(halflife))

    valid_pair = np.isfinite(A) & np.isfinite(Y)
    valid_rows = np.any(valid_pair, axis=1)
    n_obs = int(np.sum(valid_rows))
    if n_obs == 0:
        eff = np.full(k_views, c0, dtype=float)
        omega = np.diag(((1.0 - eff) / eff) * v0)
        return CalibratedViewUncertainty(
            omega=omega,
            effective_confidence=eff,
            calibration_slope=eff.copy(),
            n_obs=0,
        )

    A_clean = np.where(valid_pair, A, 0.0)
    Y_clean = np.where(valid_pair, Y, 0.0)

    # Strip common market-level shock within each cross-section when >= 3 views are active on a date
    row_counts = np.sum(valid_pair, axis=1)
    A_eval = A_clean.copy()
    Y_eval = Y_clean.copy()
    multi_mask = row_counts >= 3
    if np.any(multi_mask):
        cnt_m = row_counts[multi_mask, None].astype(float)
        a_mean = np.sum(A_clean[multi_mask], axis=1, keepdims=True) / cnt_m
        y_mean = np.sum(Y_clean[multi_mask], axis=1, keepdims=True) / cnt_m
        A_eval[multi_mask] = np.where(valid_pair[multi_mask], A_clean[multi_mask] - a_mean, 0.0)
        Y_eval[multi_mask] = np.where(valid_pair[multi_mask], Y_clean[multi_mask] - y_mean, 0.0)

    # Pooled cluster-robust EWMA predictive calibration slope across dates
    u_row = np.sum(A_eval * Y_eval, axis=1)
    d_row = np.sum(A_eval ** 2, axis=1)
    w_row = recency * valid_rows.astype(float)
    denom_pool = float(np.sum(w_row * d_row))
    if denom_pool > 1e-24:
        slope_pool = float(np.sum(w_row * u_row)) / denom_pool
        if n_obs >= 3:
            w_eff = (float(np.sum(w_row)) ** 2) / max(float(np.sum(w_row ** 2)), 1e-30)
            dof_corr = w_eff / max(w_eff - 1.0, 1.0)
            resid_row = u_row - slope_pool * d_row
            var_slope = dof_corr * float(np.sum((w_row ** 2) * (resid_row ** 2))) / (denom_pool ** 2)
            t_sq = (max(0.0, slope_pool) ** 2) / max(var_slope, 1e-30)
            eb_mult = max(0.0, 1.0 - 1.0 / max(t_sq, 1e-12))
        else:
            eb_mult = 1.0
        pos_pool = eb_mult * max(0.0, slope_pool)
    else:
        slope_pool = c0
        pos_pool = c0

    prior_w = float(np.exp(-float(n_obs) / float(prior_obs))) if float(prior_obs) > 0.0 else 0.0
    eta = 1.0 - prior_w

    if m == "adaptive_ic" or A.shape[1] != k_views:
        raw_slopes = np.full(k_views, float(slope_pool), dtype=float)
        blended = (1.0 - eta) * c0 + eta * pos_pool
        eff = np.full(k_views, float(np.clip(blended, min_confidence, max_confidence)), dtype=float)
    else:
        w_mat = recency[:, None] * valid_pair.astype(float)
        d_col = np.sum(w_mat * (A_eval ** 2), axis=0)
        u_col = np.sum(w_mat * A_eval * Y_eval, axis=0)
        raw_slopes = np.where(d_col > 1e-24, u_col / np.maximum(d_col, 1e-24), slope_pool)
        n_col = np.sum(valid_pair, axis=0).astype(float)

        resid_mat = (A_eval * Y_eval) - raw_slopes[None, :] * (A_eval ** 2)
        var_col = np.sum((w_mat ** 2) * (resid_mat ** 2), axis=0) / np.maximum(d_col ** 2, 1e-30)
        t_sq_col = (np.maximum(0.0, raw_slopes) ** 2) / np.maximum(var_col, 1e-30)
        crit_sq = 1.0 + float(np.log(max(k_views, 1)))
        eb_col = np.where(n_col >= 3.0, np.maximum(0.0, 1.0 - crit_sq / np.maximum(t_sq_col, 1e-12)), 1.0)
        shrunk_col = eb_col * np.maximum(0.0, raw_slopes)

        # Hierarchical shrinkage of individual view slopes toward pooled cross-sectional slope
        tau_hier = n_col / (n_col + max(float(prior_obs), 10.0))
        pos_col = tau_hier * shrunk_col + (1.0 - tau_hier) * pos_pool
        eta_col = 1.0 - np.exp(-n_col / float(prior_obs)) if float(prior_obs) > 0.0 else np.ones_like(n_col)
        eta_eff = np.where(n_col > 0.0, eta_col, eta)
        blended_vec = (1.0 - eta_eff) * c0 + eta_eff * pos_col
        eff = np.clip(blended_vec, float(min_confidence), float(max_confidence))

    alpha_vec = (1.0 - eff) / eff
    omega = np.diag(alpha_vec * v0)
    return CalibratedViewUncertainty(
        omega=omega,
        effective_confidence=eff,
        calibration_slope=raw_slopes,
        n_obs=n_obs,
    )


@dataclass(frozen=True)
class GateDecision:
    """
    Structured audit record of :class:`AdmissibilityGate` (Hornback & Heston 2026, Eq. 46):
    ``G_t = G_info * G_type * G_fin * G_num * G_auth in {0, 1}``.
    """

    passed: bool
    g_info: bool
    g_type: bool
    g_fin: bool
    g_num: bool
    g_auth: bool
    reasons: Tuple[str, ...] = ()
    active_l1: float = 0.0


class AdmissibilityGate:
    """
    Fail-closed 5-stage admissibility and governance gate for upstream ML/FM/external
    views and candidate portfolio weights (Hornback & Heston 2026, Section 10.4, Eqs. 46-47):

      1. ``G_info``: ``signal_as_of <= decision_time`` (no look-ahead) and optional
         ``decision_time - signal_as_of <= max_staleness``.
      2. ``G_type``: numeric schema, minimum universe coverage ``min_coverage``, and
         optional strict rejection of ``Inf`` / ``NaN`` corruption (``disallow_nonfinite``).
      3. ``G_fin``: bounded signal magnitudes (``|signal| <= max_abs_signal``) and
         symmetric PSD covariance (``min_eig >= -psd_tol``).
      4. ``G_num``: finite covariance condition number (``cond <= max_cond``) and
         strictly positive variance trace.
      5. ``G_auth``: bounded active weight authority ``||w_cand - w_base||_1 <= max_active_l1``,
         applying either strict fail-closed fallback (``authority_action="fallback"``) or
         convex L1 trust-region scaling (``authority_action="clip"``).
    """

    def __init__(
        self,
        *,
        max_staleness: Optional[Any] = None,
        min_coverage: float = 0.50,
        disallow_nonfinite: bool = False,
        max_abs_signal: float = 50.0,
        max_cond: float = 1e10,
        psd_tol: float = 1e-8,
        max_active_l1: Optional[float] = None,
        authority_action: str = "fallback",
    ):
        if not 0.0 < float(min_coverage) <= 1.0:
            raise ValueError("min_coverage must lie in (0, 1].")
        if float(max_abs_signal) <= 0.0:
            raise ValueError("max_abs_signal must be > 0.")
        if float(max_cond) <= 1.0:
            raise ValueError("max_cond must be > 1.")
        if max_active_l1 is not None and float(max_active_l1) < 0.0:
            raise ValueError("max_active_l1 must be >= 0 when specified.")
        act = str(authority_action).strip().lower()
        if act not in {"fallback", "clip"}:
            raise ValueError(f"authority_action must be 'fallback' or 'clip', got {authority_action!r}.")

        self.max_staleness = max_staleness
        self.min_coverage = float(min_coverage)
        self.disallow_nonfinite = bool(disallow_nonfinite)
        self.max_abs_signal = float(max_abs_signal)
        self.max_cond = float(max_cond)
        self.psd_tol = float(psd_tol)
        self.max_active_l1 = None if max_active_l1 is None else float(max_active_l1)
        self.authority_action = act

    def validate_inputs(
        self,
        signals: Any,
        assets: Sequence[str],
        *,
        cov_matrix: Optional[np.ndarray] = None,
        decision_time: Optional[Any] = None,
        signal_as_of: Optional[Any] = None,
    ) -> GateDecision:
        reasons: List[str] = []
        g_info = True
        g_type = True
        g_fin = True
        g_num = True

        # 1. Information-set causality & freshness check (G_info)
        as_of = signal_as_of
        if as_of is None and isinstance(signals, pd.Series):
            as_of = signals.attrs.get("as_of", None)
        if decision_time is not None and as_of is not None:
            try:
                if isinstance(decision_time, (pd.Timestamp, str)) or isinstance(as_of, (pd.Timestamp, str)):
                    dt_dec = pd.Timestamp(decision_time)
                    dt_sig = pd.Timestamp(as_of)
                    if dt_sig > dt_dec:
                        g_info = False
                        reasons.append(f"G_info: signal_as_of ({dt_sig}) exceeds decision_time ({dt_dec}).")
                    elif self.max_staleness is not None:
                        stale_lim = (
                            pd.Timedelta(self.max_staleness)
                            if not isinstance(self.max_staleness, pd.Timedelta)
                            else self.max_staleness
                        )
                        if (dt_dec - dt_sig) > stale_lim:
                            g_info = False
                            reasons.append(f"G_info: signal staleness ({dt_dec - dt_sig}) exceeds {stale_lim}.")
                else:
                    if float(as_of) > float(decision_time):
                        g_info = False
                        reasons.append(f"G_info: signal_as_of ({as_of}) exceeds decision_time ({decision_time}).")
                    elif self.max_staleness is not None and (float(decision_time) - float(as_of)) > float(self.max_staleness):
                        g_info = False
                        reasons.append("G_info: numeric signal staleness exceeds max_staleness.")
            except Exception as exc:
                g_info = False
                reasons.append(f"G_info: unparseable timestamp metadata ({exc}).")

        # 2. Schema, finiteness & universe coverage check (G_type)
        n_assets = len(assets)
        arr: Optional[np.ndarray] = None
        if signals is None:
            g_type = False
            reasons.append("G_type: signals is None.")
        else:
            try:
                if isinstance(signals, pd.Series):
                    raw_vals = signals.reindex(list(assets)).to_numpy(dtype=float)
                else:
                    raw_vals = np.asarray(signals, dtype=float).ravel()
                if len(raw_vals) != n_assets:
                    g_type = False
                    reasons.append(f"G_type: signal length ({len(raw_vals)}) != n_assets ({n_assets}).")
                else:
                    arr = raw_vals
                    if np.any(np.isinf(arr)):
                        g_type = False
                        reasons.append("G_type: signal contains +/-Inf.")
                    if self.disallow_nonfinite and not np.all(np.isfinite(arr)):
                        g_type = False
                        reasons.append("G_type: non-finite signal entries disallowed.")
                    coverage = float(np.mean(np.isfinite(arr))) if n_assets > 0 else 0.0
                    if coverage < self.min_coverage:
                        g_type = False
                        reasons.append(f"G_type: coverage ({coverage:.2%}) < min_coverage ({self.min_coverage:.2%}).")
            except (TypeError, ValueError) as exc:
                g_type = False
                reasons.append(f"G_type: non-numeric signal payload ({exc}).")

        # 3. Financial domain & PSD bounds (G_fin) and 4. Numerical conditioning (G_num)
        if arr is not None and np.any(np.isfinite(arr)):
            max_abs = float(np.max(np.abs(arr[np.isfinite(arr)])))
            if max_abs > self.max_abs_signal:
                g_fin = False
                reasons.append(f"G_fin: max(|signal|)={max_abs:.4g} exceeds max_abs_signal={self.max_abs_signal:.4g}.")

        if cov_matrix is not None:
            cov = np.asarray(cov_matrix, dtype=float)
            if cov.shape != (n_assets, n_assets) or not np.all(np.isfinite(cov)):
                g_num = False
                reasons.append("G_num: covariance matrix has invalid shape or non-finite entries.")
            else:
                sym_err = float(np.max(np.abs(cov - cov.T)))
                scale = max(float(np.mean(np.abs(np.diag(cov)))), 1e-30)
                if sym_err > 1e-5 * scale:
                    g_fin = False
                    reasons.append("G_fin: covariance matrix is asymmetric.")
                eigs = np.linalg.eigvalsh(0.5 * (cov + cov.T))
                min_eig, max_eig = float(eigs[0]), float(eigs[-1])
                if min_eig < -self.psd_tol * scale:
                    g_fin = False
                    reasons.append(f"G_fin: covariance matrix is non-PSD (min_eig={min_eig:.3e}).")
                if max_eig <= 0.0:
                    g_num = False
                    reasons.append("G_num: covariance matrix has non-positive maximum eigenvalue.")
                else:
                    cond = max_eig / max(min_eig, 1e-30 * max_eig)
                    if cond > self.max_cond:
                        g_num = False
                        reasons.append(f"G_num: covariance condition number ({cond:.3e}) > max_cond ({self.max_cond:.3e}).")

        passed = g_info and g_type and g_fin and g_num
        return GateDecision(
            passed=passed,
            g_info=g_info,
            g_type=g_type,
            g_fin=g_fin,
            g_num=g_num,
            g_auth=True,
            reasons=tuple(reasons),
            active_l1=0.0,
        )

    def apply_weights(
        self,
        candidate_weights: pd.Series,
        fallback_weights: pd.Series,
        *,
        pre_decision: Optional[GateDecision] = None,
    ) -> Tuple[pd.Series, GateDecision]:
        """
        Enforce decision-authority gate ``G_auth`` and combine with ``pre_decision``:
        returns ``(admitted_weights, final_decision)``.
        """
        base = fallback_weights.astype(float).copy()
        cand = candidate_weights.reindex(base.index).astype(float)

        reasons = list(pre_decision.reasons) if pre_decision is not None else []
        g_info = True if pre_decision is None else pre_decision.g_info
        g_type = True if pre_decision is None else pre_decision.g_type
        g_fin = True if pre_decision is None else pre_decision.g_fin
        g_num = True if pre_decision is None else pre_decision.g_num
        g_auth = True

        if not np.all(np.isfinite(cand.to_numpy(dtype=float))):
            g_num = False
            reasons.append("G_num: candidate weights contain non-finite values.")
            dec = GateDecision(
                passed=False,
                g_info=g_info,
                g_type=g_type,
                g_fin=g_fin,
                g_num=g_num,
                g_auth=g_auth,
                reasons=tuple(reasons),
                active_l1=float("nan"),
            )
            return base, dec

        if not (g_info and g_type and g_fin and g_num):
            dec = GateDecision(
                passed=False,
                g_info=g_info,
                g_type=g_type,
                g_fin=g_fin,
                g_num=g_num,
                g_auth=True,
                reasons=tuple(reasons),
                active_l1=0.0,
            )
            return base, dec

        diff = cand - base
        act_l1 = float(np.sum(np.abs(diff.to_numpy(dtype=float))))
        out_w = cand
        if self.max_active_l1 is not None and act_l1 > self.max_active_l1 + 1e-12:
            if self.authority_action == "fallback":
                g_auth = False
                reasons.append(
                    f"G_auth: active L1 deviation ({act_l1:.4f}) exceeds max_active_l1 ({self.max_active_l1:.4f}); "
                    "failing closed to baseline weights."
                )
                out_w = base
            else:
                scale = self.max_active_l1 / act_l1
                out_w = base + scale * diff
                act_l1 = float(np.sum(np.abs((out_w - base).to_numpy(dtype=float))))
                reasons.append(
                    f"G_auth: clipped active L1 deviation to max_active_l1 ({self.max_active_l1:.4f})."
                )

        passed = g_info and g_type and g_fin and g_num and g_auth
        return out_w, GateDecision(
            passed=passed,
            g_info=g_info,
            g_type=g_type,
            g_fin=g_fin,
            g_num=g_num,
            g_auth=g_auth,
            reasons=tuple(reasons),
            active_l1=act_l1,
        )


class BlackLittermanOptimizer(MeanVarianceOptimizer):
    """
    Bayesian Black-Litterman Optimizer combining reverse-optimized equilibrium prior returns
    `Pi = delta * Sigma * w_eq` with cross-sectional alpha signal views `(P, Q, Omega)` via
    Woodbury-exact posterior mean & covariance `(mu_BL, Sigma_BL)` under Idzorek (2005) or
    walk-forward calibrated view uncertainty (`omega_mode="realized_error" | "adaptive_ic"`)
    and an optional fail-closed :class:`AdmissibilityGate`.

    Utility optimized:
        max_w  w' mu_BL - (delta / 2) * w' Sigma_BL w - turnover_penalty * ||w - w_{t-1}||_1
    so zero views (`signals=None` or `view_confidence -> 0`) with `use_posterior_cov=False`
    analytically recovers `w* = w_eq` under unconstrained optimization.
    """

    VALID_VIEW_MODES = {"absolute", "factor_characteristic"}
    VALID_OMEGA_MODES = {"idzorek", "realized_error", "adaptive_ic"}

    def __init__(
        self,
        risk_aversion: float = 2.5,
        tau: float = 0.05,
        view_confidence: float = 0.50,
        ic: Optional[float] = 0.05,
        view_mode: str = "absolute",
        prior_weights: Optional[Union[str, pd.Series, Dict[str, float]]] = "equal",
        use_posterior_cov: bool = True,
        omega_mode: str = "idzorek",
        omega_halflife: float = 21.0,
        omega_prior_obs: float = 10.0,
        admissibility_gate: Optional[AdmissibilityGate] = None,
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
        if omega_mode not in self.VALID_OMEGA_MODES:
            raise ValueError(f"omega_mode must be one of {sorted(self.VALID_OMEGA_MODES)}, got {omega_mode!r}.")
        if float(omega_halflife) <= 0.0:
            raise ValueError("omega_halflife must be > 0.")
        if float(omega_prior_obs) < 0.0:
            raise ValueError("omega_prior_obs must be >= 0.")
        if isinstance(prior_weights, str) and prior_weights not in {"equal", "inverse_vol"}:
            raise ValueError("String prior_weights must be 'equal' or 'inverse_vol'.")
        if admissibility_gate is not None and not isinstance(admissibility_gate, AdmissibilityGate):
            raise TypeError("admissibility_gate must be an AdmissibilityGate instance or None.")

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
            "Bayesian Black-Litterman optimizer with Idzorek/walk-forward calibrated view confidence and posterior covariance."
        )
        self.tau = float(tau)
        self.view_confidence = float(view_confidence)
        self.view_mode = view_mode
        self.prior_weights = prior_weights
        self.use_posterior_cov = bool(use_posterior_cov)
        self.omega_mode = omega_mode
        self.omega_halflife = float(omega_halflife)
        self.omega_prior_obs = float(omega_prior_obs)
        self.admissibility_gate = admissibility_gate

        self.equilibrium_weights_: Optional[pd.Series] = None
        self.prior_returns_: Optional[pd.Series] = None
        self.posterior_returns_: Optional[pd.Series] = None
        self.posterior_cov_: Optional[pd.DataFrame] = None
        self.calibrated_omega_: Optional[np.ndarray] = None
        self.effective_view_confidence_: Optional[Union[float, pd.Series]] = None
        self.last_gate_decision_: Optional[GateDecision] = None

        # Causal walk-forward view-error memory: strictly filtered by realized_date <= current decision_date
        self._completed_view_records: List[Dict[str, Any]] = []
        self._pending_views: List[Dict[str, Any]] = []
        self._current_decision_time: Optional[Any] = None

    def reset_view_history(self) -> None:
        """Clear walk-forward view calibration state."""
        self._completed_view_records.clear()
        self._pending_views.clear()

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

    def _build_views(
        self,
        cov_np: np.ndarray,
        pi: np.ndarray,
        asset_names: List[str],
        signals: pd.Series,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]]:
        n = len(asset_names)
        sig_s = signals.reindex(asset_names).astype(float).replace([np.inf, -np.inf], np.nan)
        valid_mask = sig_s.notna().to_numpy(dtype=bool)
        if not np.any(valid_mask):
            return None

        raw_sig = sig_s.fillna(0.0).to_numpy(dtype=float)
        sigma_vec = np.sqrt(np.maximum(np.diag(cov_np), 0.0))

        if self.view_mode == "factor_characteristic":
            s_act = raw_sig.copy()
            s_centered = np.where(valid_mask, s_act - float(np.mean(s_act[valid_mask])), 0.0)
            l1_norm = float(np.sum(np.abs(s_centered)))
            scale_ref = max(1.0, float(np.sum(np.abs(s_act[valid_mask]))))
            if l1_norm <= 1e-14 * scale_ref:
                return None
            p_row = (2.0 * s_centered / l1_norm).reshape(1, n)
            p_mat = p_row
            if self.ic is not None:
                port_sd = float(np.sqrt(max(float((p_row @ cov_np @ p_row.T).item()), 0.0)))
                q_vec = np.array([float((p_row @ pi).item()) + float(self.ic) * port_sd], dtype=float)
            else:
                q_vec = np.array([float((p_row @ (pi + raw_sig)).item())], dtype=float)
            view_labels = ["factor_characteristic"]
        else:
            p_mat = np.eye(n, dtype=float)[valid_mask, :]
            if self.ic is not None:
                q_vec = pi[valid_mask] + float(self.ic) * sigma_vec[valid_mask] * raw_sig[valid_mask]
            else:
                q_vec = pi[valid_mask] + raw_sig[valid_mask]
            view_labels = [asset_names[i] for i, ok in enumerate(valid_mask) if ok]

        active_q = q_vec - (p_mat @ pi)
        return p_mat, q_vec, active_q, view_labels

    def _harvest_causal_view_outcomes(
        self,
        returns: pd.DataFrame,
        cov_np: np.ndarray,
        asset_names: List[str],
        signal_history: Optional[pd.DataFrame] = None,
    ) -> None:
        if returns.empty:
            return
        curr_time = returns.index[-1]
        self._current_decision_time = curr_time

        # Enforce strict rewind causality if fit() is called on an earlier window
        try:
            self._completed_view_records = [
                rec for rec in self._completed_view_records if rec["realized_time"] <= curr_time
            ]
            self._pending_views = [
                pv for pv in self._pending_views if pv["decision_time"] < curr_time
            ]
        except TypeError:
            # Non-comparable index types: reset safely
            self._completed_view_records.clear()
            self._pending_views.clear()

        if signal_history is not None and isinstance(signal_history, pd.DataFrame) and not signal_history.empty:
            # Rebuild completed history directly from explicit causal signal_history up to curr_time
            self._completed_view_records.clear()
            w_eq = self._resolve_prior_weights(asset_names, cov_np)
            pi = self.risk_aversion * (cov_np @ w_eq)
            ret_aligned = returns.reindex(columns=asset_names)
            ret_idx = ret_aligned.index
            for sig_date, sig_row in signal_history.iterrows():
                pos = int(ret_idx.searchsorted(sig_date, side="right"))
                if pos >= len(ret_idx):
                    continue
                real_date = ret_idx[pos]
                if real_date > curr_time:
                    continue
                built = self._build_views(cov_np, pi, asset_names, sig_row)
                if built is None:
                    continue
                p_mat, _, active_q, labels = built
                r_next = ret_aligned.iloc[pos].to_numpy(dtype=float)
                if not np.all(np.isfinite(r_next)):
                    continue
                real_active = (p_mat @ r_next) - (p_mat @ pi)
                self._completed_view_records.append(
                    {
                        "decision_time": sig_date,
                        "realized_time": real_date,
                        "labels": labels,
                        "active_q": active_q,
                        "realized_active": real_active,
                    }
                )
            return

        # Harvest any pending sequential views whose post-decision returns are now realized in `returns`
        still_pending: List[Dict[str, Any]] = []
        for pv in self._pending_views:
            dec_t = pv["decision_time"]
            try:
                after_mask = returns.index > dec_t
            except TypeError:
                continue
            if not np.any(after_mask):
                still_pending.append(pv)
                continue
            sub_ret = returns.loc[after_mask].reindex(columns=pv["assets"])
            mean_bar_ret = sub_ret.mean(axis=0).to_numpy(dtype=float)
            if np.all(np.isfinite(mean_bar_ret)):
                p_mat = pv["p_mat"]
                pi_old = pv["pi"]
                real_active = (p_mat @ mean_bar_ret) - (p_mat @ pi_old)
                self._completed_view_records.append(
                    {
                        "decision_time": dec_t,
                        "realized_time": sub_ret.index[-1],
                        "labels": pv["labels"],
                        "active_q": pv["active_q"],
                        "realized_active": real_active,
                    }
                )
        self._pending_views = still_pending

    def fit(
        self,
        returns: pd.DataFrame,
        signal_history: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> "BlackLittermanOptimizer":
        super().fit(returns, **kwargs)
        self.estimators["decision_time"] = returns.index[-1] if len(returns.index) > 0 else None
        if self.omega_mode != "idzorek":
            self._harvest_causal_view_outcomes(
                returns,
                self.estimators["cov_matrix_np"],
                self.estimators["assets"],
                signal_history=signal_history,
            )
        return self

    def _compute_calibrated_omega(
        self,
        prior_view_var: np.ndarray,
        view_labels: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        k = len(view_labels)
        if not self._completed_view_records:
            c_eff = min(max(self.view_confidence, 1e-12), 1.0)
            alpha_idz = (1.0 - c_eff) / c_eff
            return np.diag(alpha_idz * prior_view_var), np.full(k, c_eff, dtype=float)

        t_h = len(self._completed_view_records)
        label_to_pos = {lbl: j for j, lbl in enumerate(view_labels)}
        A_hist = np.full((t_h, k), np.nan, dtype=float)
        Y_hist = np.full((t_h, k), np.nan, dtype=float)
        for row_i, rec in enumerate(self._completed_view_records):
            for lbl, aq, ry in zip(rec["labels"], rec["active_q"], rec["realized_active"]):
                j = label_to_pos.get(lbl)
                if j is not None:
                    A_hist[row_i, j] = aq
                    Y_hist[row_i, j] = ry

        cal = calibrate_bl_view_uncertainty(
            A_hist,
            Y_hist,
            prior_view_var,
            base_confidence=self.view_confidence,
            halflife=self.omega_halflife,
            prior_obs=self.omega_prior_obs,
            mode=self.omega_mode,
        )
        return cal.omega, cal.effective_confidence

    def compute_posterior(
        self,
        cov_np: np.ndarray,
        asset_names: List[str],
        signals: Optional[pd.Series],
        *,
        record_pending: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes exact Black-Litterman posterior `(mu_BL, Sigma_BL)` via Kalman/Woodbury update
        (singularity-free across the entire Idzorek confidence domain `view_confidence in [0, 1]`).
        """
        w_eq = self._resolve_prior_weights(asset_names, cov_np)
        pi = self.risk_aversion * (cov_np @ w_eq)
        sigma_0 = self.tau * cov_np

        self.equilibrium_weights_ = pd.Series(w_eq, index=asset_names, name="w_eq", dtype=float)
        self.prior_returns_ = pd.Series(pi, index=asset_names, name="pi_prior", dtype=float)

        # Pure prior limit when signals are absent or view_confidence == 0 (in static Idzorek mode)
        if signals is None or (self.omega_mode == "idzorek" and self.view_confidence <= 1e-12):
            mu_post = pi.copy()
            cov_post = (cov_np + sigma_0) if self.use_posterior_cov else cov_np.copy()
            cov_post = self._regularize_cov_matrix(cov_post)
            self.posterior_returns_ = pd.Series(mu_post, index=asset_names, name="mu_bl", dtype=float)
            self.posterior_cov_ = pd.DataFrame(cov_post, index=asset_names, columns=asset_names)
            self.calibrated_omega_ = None
            self.effective_view_confidence_ = 0.0
            return mu_post, cov_post

        built = self._build_views(cov_np, pi, asset_names, signals)
        if built is None:
            mu_post = pi.copy()
            cov_post = self._regularize_cov_matrix((cov_np + sigma_0) if self.use_posterior_cov else cov_np)
            self.posterior_returns_ = pd.Series(mu_post, index=asset_names, name="mu_bl", dtype=float)
            self.posterior_cov_ = pd.DataFrame(cov_post, index=asset_names, columns=asset_names)
            self.calibrated_omega_ = None
            self.effective_view_confidence_ = 0.0
            return mu_post, cov_post

        p_mat, q_vec, active_q, view_labels = built
        p_s0_pt = p_mat @ sigma_0 @ p_mat.T
        prior_view_var = np.maximum(np.diag(p_s0_pt), 1e-30)

        if self.omega_mode == "idzorek":
            c_eff = min(max(self.view_confidence, 1e-12), 1.0)
            alpha_idz = (1.0 - c_eff) / c_eff
            omega = np.diag(alpha_idz * prior_view_var)
            self.effective_view_confidence_ = float(c_eff)
        else:
            omega, eff_vec = self._compute_calibrated_omega(prior_view_var, view_labels)
            if len(view_labels) == 1:
                self.effective_view_confidence_ = float(eff_vec[0])
            else:
                self.effective_view_confidence_ = pd.Series(
                    eff_vec, index=view_labels, name="effective_view_confidence", dtype=float
                )
        self.calibrated_omega_ = omega

        if (
            record_pending
            and self.omega_mode != "idzorek"
            and self._current_decision_time is not None
        ):
            # Replace any duplicate pending snapshot at the same decision timestamp
            self._pending_views = [
                pv for pv in self._pending_views if pv["decision_time"] != self._current_decision_time
            ]
            self._pending_views.append(
                {
                    "decision_time": self._current_decision_time,
                    "assets": list(asset_names),
                    "p_mat": p_mat,
                    "pi": pi.copy(),
                    "active_q": active_q,
                    "labels": view_labels,
                }
            )

        # Kalman / Woodbury update: S_v = P * Sigma_0 * P' + Omega
        s_v = 0.5 * (p_s0_pt + p_s0_pt.T) + omega
        # Scale-relative jitter for exact invertibility even at c = 1.0 (Omega = 0)
        sv_trace = float(np.mean(np.maximum(np.diag(s_v), 0.0)))
        s_v_reg = s_v + np.eye(s_v.shape[0]) * max(1e-14 * sv_trace, 1e-24)

        s0_pt = sigma_0 @ p_mat.T
        kalman_gain = np.linalg.solve(s_v_reg, s0_pt.T).T  # Sigma_0 * P' * S_v^{-1}

        mu_post = pi + kalman_gain @ active_q
        m_post = sigma_0 - kalman_gain @ (p_mat @ sigma_0)
        m_post = 0.5 * (m_post + m_post.T)
        cov_post = (cov_np + m_post) if self.use_posterior_cov else cov_np.copy()
        cov_post = self._regularize_cov_matrix(cov_post)

        self.posterior_returns_ = pd.Series(mu_post, index=asset_names, name="mu_bl", dtype=float)
        self.posterior_cov_ = pd.DataFrame(cov_post, index=asset_names, columns=asset_names)
        return mu_post, cov_post

    def _solve_mvo_given_moments(
        self,
        mu_bl: np.ndarray,
        cov_bl: np.ndarray,
        asset_names: List[str],
        prev_w: Optional[np.ndarray],
        lb: float,
        ub: float,
    ) -> pd.Series:
        n_assets = len(asset_names)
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

        orig_ra = self.risk_aversion
        try:
            self.risk_aversion = half_delta
            w_scipy = self._solve_scipy(cov_bl, mu_bl, prev_w, lb, ub)
        finally:
            self.risk_aversion = orig_ra
        return pd.Series(w_scipy, index=asset_names, dtype=float)

    def _compute_weights(
        self,
        estimators: Dict[str, Any],
        signals: Optional[pd.Series],
        current_weights: Optional[pd.Series],
    ) -> pd.Series:
        n_assets = estimators["n_assets"]
        asset_names = estimators["assets"]
        cov_np = estimators.get("cov_matrix_np", np.asarray(estimators["cov_matrix"], dtype=float))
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

        if self.admissibility_gate is not None:
            pre_dec = self.admissibility_gate.validate_inputs(
                signals,
                asset_names,
                cov_matrix=cov_np,
                decision_time=estimators.get("decision_time", self._current_decision_time),
            )
            # Compute conventional equilibrium fallback weights (zero views)
            mu_base, cov_base = self.compute_posterior(cov_np, asset_names, None, record_pending=False)
            w_base = self._solve_mvo_given_moments(mu_base, cov_base, asset_names, prev_w, lb, ub)
            if not pre_dec.passed:
                self.last_gate_decision_ = pre_dec
                return w_base

            mu_bl, cov_bl = self.compute_posterior(cov_np, asset_names, signals, record_pending=True)
            w_cand = self._solve_mvo_given_moments(mu_bl, cov_bl, asset_names, prev_w, lb, ub)
            w_final, final_dec = self.admissibility_gate.apply_weights(w_cand, w_base, pre_decision=pre_dec)
            self.last_gate_decision_ = final_dec
            return w_final

        self.last_gate_decision_ = None
        mu_bl, cov_bl = self.compute_posterior(cov_np, asset_names, signals, record_pending=True)
        return self._solve_mvo_given_moments(mu_bl, cov_bl, asset_names, prev_w, lb, ub)
