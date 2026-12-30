"""
Decision-Focused & Dual-Governed Portfolio Machine Learning (`RPM` + `GovE2E`).

Synthesizes four asset-pricing and portfolio-learning components into a single scikit-learn-compatible
estimator layer:

1. **GLS Idiosyncratic-Precision Weighting** (Wang, Gao, Harvey, Liu & Tao 2026, *NBER w34861*,
   "Machine Learning Meets Markowitz"; Paleologo 2025, *Elements of Quantitative Investing*):
   weights stock-day regression residuals by idiosyncratic precision ``w_{i,t} = 1 / (gamma * d_{i,t})``
   (with optional horizon-amortized quadratic cost ``(c_{i,t} / H)^2`` only when standalone unoptimized
   ranking is requested, defaulting ``cost_aversion=0.0`` to prevent double-counting with downstream
   optimizers).
2. **Risk-Weighted Gradient Outer Product (`RWGOP`)** (Fan, Kelly, Malamud & Zhang 2026, *SSRN 6615198*,
   "Recursive Portfolio Machines"): learns nonlinear feature subspaces inside
   :class:`~factorlab.learning.rfm.RecursiveFeatureMachineRegressor` under GLS idiosyncratic precision.
3. **Dual-Space Style Orthogonality Governance** (Wang, Stefanidis, Jiang & Su 2026, *arXiv:2612.12578*,
   `GovE2E`; Lee & Stefek 2008): removes spanned style/factor beta chasing via precision-weighted
   projection ``P_perp = I - style_governance * B (B' W B + eps I)^-1 B' W``.
4. **Primal Error-Budget Scale Governance** (Wang, Stefanidis, Jiang & Su 2026, *arXiv:2612.12578*):
   calibrates prediction tilt intensity ``theta* >= 0`` on a strictly chronological out-of-fold
   validation slice under ``||theta * f_perp - y_perp||_W^2 <= error_budget * ||y_perp||_W^2``.
"""
from __future__ import annotations

import inspect
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone

from factorlab.learning.rfm import RecursiveFeatureMachineRegressor

__all__ = [
    "DualGovernedPortfolioLearner",
    "compute_implementable_precision",
    "project_out_exposures",
]


def compute_implementable_precision(
    specific_variance: Optional[Any],
    n_samples: int,
    transaction_cost: Optional[Any] = None,
    risk_aversion: float = 2.5,
    cost_aversion: float = 0.0,
    holding_period: float = 21.0,
    floor_quantile: float = 0.02,
) -> np.ndarray:
    """
    Compute mean-1 normalized GLS idiosyncratic precision weights
    ``w_i proportional to 1 / (risk_aversion * d_i + cost_aversion * (c_i^2 / holding_period))``.

    Notes
    -----
    * Under GLS regression ``(f(X) - y)' W (f(X) - y)``, weighting residuals by ``d_i^-1`` yields the
      minimum-variance *unbiased* conditional mean forecast ``E[y_i | x_i]`` without dividing point
      forecasts by ``d_i``, avoiding ``d_i^-2`` double-penalization when forecasts feed a downstream
      Markowitz or Gârleanu-Pedersen optimizer.
    * ``cost_aversion`` defaults to ``0.0`` so proportional spreads, asymmetric European FTT, and
      short-borrow holding costs are charged once in the downstream portfolio optimizer rather than
      double-counted in both learner and optimizer. When ``cost_aversion > 0`` is enabled for
      standalone unoptimized ranking over an ``H``-bar horizon (where cumulative variance is ``H * d_i``
      against squared round-trip cost ``c_i^2``), dividing by ``H`` once gives homogeneous per-bar
      variance units ``c_i^2 / holding_period`` matching ``d_i``.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1.")
    gamma = float(risk_aversion)
    tau = float(cost_aversion)
    hp = max(float(holding_period), 1.0)
    if (not np.isfinite(gamma)) or gamma <= 0.0:
        raise ValueError(f"risk_aversion must be finite and > 0, got {risk_aversion!r}.")
    if (not np.isfinite(tau)) or tau < 0.0:
        raise ValueError(f"cost_aversion must be finite and >= 0, got {cost_aversion!r}.")

    if specific_variance is None:
        d_vec = np.ones(n_samples, dtype=float)
    else:
        d_raw = np.asarray(specific_variance, dtype=float).ravel()
        if d_raw.shape[0] != n_samples:
            raise ValueError(f"specific_variance length mismatch: {d_raw.shape[0]} vs {n_samples}.")
        fin_d = np.isfinite(d_raw) & (d_raw > 0.0)
        med_d = float(np.median(d_raw[fin_d])) if np.any(fin_d) else 1.0
        d_vec = np.where(fin_d, d_raw, med_d)

    if transaction_cost is None or tau <= 0.0:
        c_term = np.zeros(n_samples, dtype=float)
    else:
        c_raw = np.asarray(transaction_cost, dtype=float).ravel()
        if c_raw.shape[0] != n_samples:
            raise ValueError(f"transaction_cost length mismatch: {c_raw.shape[0]} vs {n_samples}.")
        fin_c = np.isfinite(c_raw) & (c_raw >= 0.0)
        med_c = float(np.median(c_raw[fin_c])) if np.any(fin_c) else 0.0
        c_clean = np.where(fin_c, c_raw, med_c)
        # Match cumulative H-bar variance (H * d_i) vs squared round-trip cost (c_i^2) => c_i^2 / H per bar
        c_term = tau * (c_clean * c_clean) / hp

    denom = gamma * d_vec + c_term
    q_clip = float(np.clip(floor_quantile, 0.0, 0.49))
    floor_val = max(float(np.quantile(denom, q_clip)) if n_samples > 1 else float(denom[0]), 1e-18)
    inv_w = 1.0 / np.maximum(denom, floor_val)
    mean_w = float(np.mean(inv_w))
    return inv_w / max(mean_w, 1e-18)


def project_out_exposures(
    values: np.ndarray,
    exposures: Optional[np.ndarray],
    weights: Optional[np.ndarray] = None,
    groups: Optional[np.ndarray] = None,
    strength: float = 1.0,
    ridge: float = 1e-8,
) -> np.ndarray:
    """
    Precision-weighted cross-sectional style projection:
        ``v_perp = v - strength * B (B' W B + ridge * I)^-1 B' W v``
    applied date-by-date when ``groups`` is supplied, or across the single cross-section otherwise.
    """
    arr = np.asarray(values, dtype=float).ravel()
    lam = float(np.clip(strength, 0.0, 1.0))
    if exposures is None or lam <= 0.0:
        return arr.copy()
    b_mat = np.asarray(exposures, dtype=float)
    if b_mat.ndim == 1:
        b_mat = b_mat[:, None]
    if b_mat.shape[0] != arr.shape[0]:
        raise ValueError(f"exposures row mismatch: {b_mat.shape[0]} vs {arr.shape[0]}.")
    if b_mat.shape[1] == 0:
        return arr.copy()

    w_vec = np.ones(arr.shape[0], dtype=float) if weights is None else np.asarray(weights, dtype=float).ravel()
    out = arr.copy()

    def _proj_block(idx: np.ndarray) -> None:
        v_b = out[idx]
        b_b = np.where(np.isfinite(b_mat[idx]), b_mat[idx], 0.0)
        w_b = np.where(np.isfinite(w_vec[idx]) & (w_vec[idx] > 0.0), w_vec[idx], 0.0)
        ok = np.isfinite(v_b) & (w_b > 0.0)
        k_cols = b_b.shape[1]
        if int(np.sum(ok)) <= k_cols:
            return
        bo = b_b[ok]
        wo = w_b[ok]
        vo = v_b[ok]
        root_w = np.sqrt(wo)
        u_svd, s_svd, vt_svd = np.linalg.svd(bo * root_w[:, None], full_matrices=False)
        if s_svd.size == 0 or float(s_svd[0]) <= 1e-30:
            return
        tol = max(float(ridge), 1e-11) * float(s_svd[0])
        keep = s_svd > tol
        if not np.any(keep):
            return
        # Fit W-weighted GLS coefficients beta so we can project all finite rows in idx (including zero-weight rows)
        u_k = u_svd[:, keep]
        s_k = s_svd[keep]
        vt_k = vt_svd[keep, :]
        vw = vo * root_w
        proj_1 = u_k.T @ vw
        vw_rem = vw - u_k @ proj_1
        proj_2 = u_k.T @ vw_rem
        beta = vt_k.T @ ((proj_1 + proj_2) / s_k)
        res = v_b - lam * (b_b @ beta)
        out[idx] = np.where(np.isfinite(v_b), res, np.nan)

    if groups is None:
        _proj_block(np.arange(arr.shape[0], dtype=int))
    else:
        g_ser = pd.Series(groups)
        for _, grp_idx in g_ser.groupby(g_ser, sort=False).groups.items():
            _proj_block(np.asarray(grp_idx, dtype=int))
    return out


def _calibrate_gove2e_scale(
    pred_val: np.ndarray,
    y_val: np.ndarray,
    w_val: np.ndarray,
    error_budget: float = 1.0,
    shrinkage_df: float = 1.0,
    max_scale: float = 5.0,
) -> Tuple[float, Dict[str, float]]:
    """
    Solve the closed-form GovE2E primal error-budget scale problem on out-of-fold validation predictions:
        minimize_theta>=0  -2 theta <f, y>_W + theta^2 ||f||_W^2
        subject to         ||theta f - y||_W^2 <= error_budget * ||y||_W^2.

    Applies finite-sample Empirical-Bayes degrees-of-freedom shrinkage ``max(0, 1 - shrinkage_df / t_stat^2)``
    when ``error_budget == 1.0`` so noisy positive correlations do not trigger spurious tilt activation.
    """
    ok = np.isfinite(pred_val) & np.isfinite(y_val) & np.isfinite(w_val) & (w_val > 0.0)
    n_eff = int(np.sum(ok))
    if n_eff < 4:
        return 0.0, {"theta_gls": 0.0, "theta_max_budget": 0.0, "val_ic_w": 0.0, "mse_ratio": 1.0, "n_val": float(n_eff)}

    f = pred_val[ok]
    y = y_val[ok]
    w = w_val[ok]
    w = w / max(float(np.mean(w)), 1e-18)

    a = float(np.sum(w * f * f))
    c = float(np.sum(w * y * y))
    b = float(np.sum(w * f * y))
    if a <= 1e-24 or c <= 1e-24:
        return 0.0, {"theta_gls": 0.0, "theta_max_budget": 0.0, "val_ic_w": 0.0, "mse_ratio": 1.0, "n_val": float(n_eff)}

    corr_w = float(b / np.sqrt(a * c))
    tau_b = max(float(error_budget), 1.0)
    disc = b * b + (tau_b - 1.0) * a * c
    if disc < 0.0 or (b <= 0.0 and tau_b <= 1.0 + 1e-12):
        return 0.0, {"theta_gls": 0.0, "theta_max_budget": 0.0, "val_ic_w": corr_w, "mse_ratio": 1.0, "n_val": float(n_eff)}

    theta_max_budget = max(0.0, float((b + np.sqrt(max(disc, 0.0))) / a))
    theta_gls = max(0.0, float(b / a))

    # Finite-sample t-stat shrinkage against noise inflation
    resid = y - theta_gls * f
    s2 = float(np.sum(w * resid * resid)) / max(float(n_eff - 1), 1.0)
    se_theta = float(np.sqrt(max(s2 / a, 1e-30)))
    t_stat = theta_gls / se_theta if se_theta > 0.0 else 0.0
    eb_mult = max(0.0, 1.0 - float(shrinkage_df) / max(t_stat * t_stat, 1e-12)) if float(shrinkage_df) > 0.0 else 1.0

    theta_star = float(np.clip(theta_gls * eb_mult, 0.0, min(theta_max_budget, float(max_scale))))
    mse_ratio = float(np.sum(w * ((theta_star * f - y) ** 2)) / c)
    return theta_star, {
        "theta_gls": theta_gls,
        "theta_max_budget": theta_max_budget,
        "t_stat_val": float(t_stat),
        "eb_shrinkage": float(eb_mult),
        "val_ic_w": corr_w,
        "mse_ratio": mse_ratio,
        "n_val": float(n_eff),
    }


class DualGovernedPortfolioLearner(BaseEstimator, RegressorMixin):
    """
    Dual-Governed Precision Portfolio Learner (`RPM-RWGOP` + `GovE2E` Dual-Space Governance).

    Wraps any base regressor (defaulting to :class:`RecursiveFeatureMachineRegressor` with
    ``metric="rwgop"``) so that feature learning, target orthogonalization, and out-of-sample tilt
    intensity all align with the downstream portfolio optimizer's specific-risk & transaction-cost
    precision operator while strictly bounding prediction scale drift and covert style exposure.

    Parameters
    ----------
    base_estimator : estimator, optional
        Scikit-learn-compatible regressor. Defaults to
        ``RecursiveFeatureMachineRegressor(metric="rwgop", n_iters=3, ridge=0.08)``.
    risk_aversion : float, default 2.5
        Risk aversion ``gamma > 0`` in the GLS idiosyncratic precision metric.
    cost_aversion : float, default 0.0
        Optional quadratic cost multiplier ``tau_tc >= 0`` on ``(c_i / holding_period)^2``. Defaults
        to ``0.0`` so transaction costs are charged once in the downstream portfolio optimizer rather
        than double-counted across learner and optimizer.
    holding_period : float, default 21.0
        Horizon in bars over which ``transaction_cost`` is amortized when ``cost_aversion > 0``.
    error_budget : float, default 1.0
        Primal ``GovE2E`` weighted MSE budget ratio ``>= 1.0`` relative to the zero forecast on the
        chronological validation tail. ``1.0`` guarantees calibrated forecasts never exceed the
        zero-prediction weighted MSE on validation data.
    style_governance : float, default 1.0
        Dual ``GovE2E`` style-orthogonality strength in ``[0, 1]``. ``1.0`` enforces exact
        precision-weighted orthogonality ``B' W alpha_perp = 0`` against supplied style exposures ``B``.
    holdout_frac : float, default 0.20
        Chronological tail share ``in (0, 0.5]`` of training observations (or dates when ``groups`` /
        ``MultiIndex`` dates are present) reserved for out-of-fold ``GovE2E`` scale calibration before
        refitting the base learner on 100% of the training window.
    shrinkage_df : float, default 1.0
        Empirical-Bayes degrees-of-freedom threshold ``c^2`` in ``(1 - c^2 / t^2)_+`` on the validation
        tilt intensity ``theta*`` (``0.0`` disables James-Stein shrinkage while keeping ``error_budget``).
    max_scale : float, default 5.0
        Hard upper cap on ``theta*``.
    """

    def __init__(
        self,
        base_estimator: Optional[Any] = None,
        risk_aversion: float = 2.5,
        cost_aversion: float = 0.0,
        holding_period: float = 21.0,
        error_budget: float = 1.0,
        style_governance: float = 1.0,
        holdout_frac: float = 0.20,
        shrinkage_df: float = 1.0,
        max_scale: float = 5.0,
    ):
        self.base_estimator = base_estimator
        self.risk_aversion = risk_aversion
        self.cost_aversion = cost_aversion
        self.holding_period = holding_period
        self.error_budget = error_budget
        self.style_governance = style_governance
        self.holdout_frac = holdout_frac
        self.shrinkage_df = shrinkage_df
        self.max_scale = max_scale

    def _make_estimator(self) -> Any:
        if self.base_estimator is None:
            return RecursiveFeatureMachineRegressor(metric="rwgop", n_iters=3, ridge=0.08)
        return clone(self.base_estimator)

    @staticmethod
    def _supports_sample_weight(estimator: Any) -> bool:
        try:
            sig = inspect.signature(estimator.fit)
        except (TypeError, ValueError):
            return False
        return "sample_weight" in sig.parameters

    @staticmethod
    def _extract_groups(X: Any, groups: Optional[Any]) -> Optional[np.ndarray]:
        if groups is not None:
            return np.asarray(groups)
        if isinstance(X, (pd.DataFrame, pd.Series)) and isinstance(X.index, pd.MultiIndex) and X.index.nlevels >= 2:
            return np.asarray(X.index.get_level_values(0))
        return None

    def _fit_base(self, est: Any, X_arr: np.ndarray, y_arr: np.ndarray, w_arr: np.ndarray) -> Any:
        if self._supports_sample_weight(est):
            est.fit(X_arr, y_arr, sample_weight=w_arr)
        else:
            est.fit(X_arr, y_arr)
        return est

    def fit(
        self,
        X: Any,
        y: Any,
        specific_variance: Optional[Any] = None,
        transaction_cost: Optional[Any] = None,
        exposures: Optional[Any] = None,
        groups: Optional[Any] = None,
        sample_weight: Optional[Any] = None,
    ) -> "DualGovernedPortfolioLearner":
        if float(self.error_budget) < 1.0 or not np.isfinite(float(self.error_budget)):
            raise ValueError(f"error_budget must be finite and >= 1.0, got {self.error_budget!r}.")
        if not (0.0 <= float(self.style_governance) <= 1.0):
            raise ValueError(f"style_governance must lie in [0.0, 1.0], got {self.style_governance!r}.")
        h_frac = float(self.holdout_frac)
        if not (0.0 <= h_frac <= 0.5):
            raise ValueError(f"holdout_frac must lie in [0.0, 0.5], got {self.holdout_frac!r}.")

        grp = self._extract_groups(X, groups)
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            x_arr = X.to_numpy(dtype=float)
        else:
            x_arr = np.asarray(X, dtype=float)
            if x_arr.ndim == 1:
                x_arr = x_arr[:, None]
        y_arr = np.asarray(y, dtype=float).ravel()
        n = int(x_arr.shape[0])
        if y_arr.shape[0] != n or n < 8:
            raise ValueError(f"DualGovernedPortfolioLearner requires matching X, y with at least 8 rows (got {n}).")
        self.n_features_in_ = int(x_arr.shape[1])

        if sample_weight is not None:
            w_raw = np.asarray(sample_weight, dtype=float).ravel()
            if w_raw.shape[0] != n:
                raise ValueError("sample_weight length mismatch.")
            w_arr = np.where(np.isfinite(w_raw) & (w_raw > 0.0), w_raw, 0.0)
            w_mean = float(np.mean(w_arr[w_arr > 0.0])) if np.any(w_arr > 0.0) else 1.0
            w_arr = w_arr / max(w_mean, 1e-18)
        else:
            w_arr = compute_implementable_precision(
                specific_variance=specific_variance,
                n_samples=n,
                transaction_cost=transaction_cost,
                risk_aversion=float(self.risk_aversion),
                cost_aversion=float(self.cost_aversion),
                holding_period=float(self.holding_period),
            )

        b_arr: Optional[np.ndarray] = None
        if exposures is not None:
            b_arr = exposures.to_numpy(dtype=float) if isinstance(exposures, pd.DataFrame) else np.asarray(exposures, dtype=float)
            if b_arr.ndim == 1:
                b_arr = b_arr[:, None]
            if b_arr.shape[0] != n:
                raise ValueError(f"exposures row mismatch: {b_arr.shape[0]} vs {n}.")

        y_perp = project_out_exposures(
            y_arr, b_arr, weights=w_arr, groups=grp, strength=float(self.style_governance)
        )
        valid = np.isfinite(y_perp) & np.isfinite(w_arr) & (w_arr > 0.0)
        if int(np.sum(valid)) < 8:
            raise ValueError("DualGovernedPortfolioLearner requires at least 8 finite positive-precision observations.")

        xv = x_arr[valid]
        yv = y_perp[valid]
        wv = w_arr[valid]
        bv = b_arr[valid] if b_arr is not None else None
        gv = grp[valid] if grp is not None else None
        nv = len(yv)

        # Step 1: Out-of-fold chronological calibration of GovE2E primal error-budget tilt scale theta*
        theta_star = 1.0
        gov_diag: Dict[str, float] = {}
        if h_frac > 0.0 and nv >= 16:
            if gv is not None:
                uniq_g = pd.unique(gv)
                if len(uniq_g) >= 5:
                    n_val_g = max(1, int(round(len(uniq_g) * h_frac)))
                    val_set = set(uniq_g[-n_val_g:])
                    is_val = np.isin(gv, list(val_set))
                else:
                    split_at = max(4, int(round(nv * (1.0 - h_frac))))
                    is_val = np.arange(nv) >= split_at
            else:
                split_at = max(4, int(round(nv * (1.0 - h_frac))))
                is_val = np.arange(nv) >= split_at

            if int(np.sum(~is_val)) >= 6 and int(np.sum(is_val)) >= 4:
                pilot = self._fit_base(self._make_estimator(), xv[~is_val], yv[~is_val], wv[~is_val])
                raw_val = np.asarray(pilot.predict(xv[is_val]), dtype=float).ravel()
                perp_val = project_out_exposures(
                    raw_val,
                    bv[is_val] if bv is not None else None,
                    weights=wv[is_val],
                    groups=gv[is_val] if gv is not None else None,
                    strength=float(self.style_governance),
                )
                theta_star, gov_diag = _calibrate_gove2e_scale(
                    perp_val,
                    yv[is_val],
                    wv[is_val],
                    error_budget=float(self.error_budget),
                    shrinkage_df=float(self.shrinkage_df),
                    max_scale=float(self.max_scale),
                )
            else:
                pilot = self._fit_base(self._make_estimator(), xv, yv, wv)
                raw_in = np.asarray(pilot.predict(xv), dtype=float).ravel()
                theta_star, gov_diag = _calibrate_gove2e_scale(
                    raw_in, yv, wv, float(self.error_budget), float(self.shrinkage_df), float(self.max_scale)
                )
        else:
            pilot = self._fit_base(self._make_estimator(), xv, yv, wv)
            raw_in = np.asarray(pilot.predict(xv), dtype=float).ravel()
            theta_star, gov_diag = _calibrate_gove2e_scale(
                raw_in, yv, wv, float(self.error_budget), float(self.shrinkage_df), float(self.max_scale)
            )

        # Step 2: Refit base estimator on full training set under implementable precision metric
        self.estimator_ = self._fit_base(self._make_estimator(), xv, yv, wv)
        self.tilt_scale_ = float(theta_star)
        self.governance_diagnostics_ = gov_diag
        self.precision_weights_ = w_arr
        if hasattr(self.estimator_, "feature_importances_"):
            self.feature_importances_ = np.asarray(self.estimator_.feature_importances_, dtype=float)
        if hasattr(self.estimator_, "rwgop_matrix_"):
            self.rwgop_matrix_ = np.asarray(self.estimator_.rwgop_matrix_, dtype=float)
        return self

    def predict(
        self,
        X: Any,
        exposures: Optional[Any] = None,
        specific_variance: Optional[Any] = None,
        transaction_cost: Optional[Any] = None,
        groups: Optional[Any] = None,
    ) -> np.ndarray:
        if not hasattr(self, "estimator_"):
            raise ValueError("DualGovernedPortfolioLearner is not fitted yet.")
        grp = self._extract_groups(X, groups)
        x_arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr[:, None]
        raw = np.asarray(self.estimator_.predict(x_arr), dtype=float).ravel()
        if exposures is not None and float(self.style_governance) > 0.0:
            b_arr = exposures.to_numpy(dtype=float) if isinstance(exposures, pd.DataFrame) else np.asarray(exposures, dtype=float)
            w_pred = compute_implementable_precision(
                specific_variance=specific_variance,
                n_samples=x_arr.shape[0],
                transaction_cost=transaction_cost,
                risk_aversion=float(self.risk_aversion),
                cost_aversion=float(self.cost_aversion),
                holding_period=float(self.holding_period),
            )
            raw = project_out_exposures(
                raw, b_arr, weights=w_pred, groups=grp, strength=float(self.style_governance)
            )
        return float(self.tilt_scale_) * raw
