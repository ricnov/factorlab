"""
Capital Fund Management (CFM) Agnostic Risk Parity (ARP) & Fractional Eigen-Precision Continuum.

References
----------
* Benichou, R., Lempérière, Y., Sérié, E., Kockelkoren, J., Seager, P., Bouchaud, J.-P., &
  Potters, M. (2017). "Agnostic Risk Parity: Taming Known and Unknown-Unknowns."
  *Journal of Portfolio Management*, 43(3), 72-85.
* Reigneron, P.-A., Nguyen, V., Ciliberti, S., Seager, P., & Bouchaud, J.-P. (2019).
  "Principal Regression Analysis and the Index Skew." *Wilmott*, 2020(105), 48-57.
* Seager, P., & Bouchaud, J.-P. (2019). "The Case for Long-Only Agnostic Allocation Portfolios."
  *arXiv:1906.05187*.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union
from warnings import warn

import numpy as np
import pandas as pd

from factorlab.portfolio.optimization.mvo import MeanVarianceOptimizer

__all__ = [
    "DEFAULT_EIGEN_EXPONENT_GRID",
    "EigenExponentSelection",
    "AgnosticRiskParityOptimizer",
    "fractional_eigen_covariance",
    "eigen_regularize_expected_returns",
    "agnostic_risk_parity_weights",
    "eigenrisk_contributions",
    "select_eigen_exponent",
]

DEFAULT_EIGEN_EXPONENT_GRID: Tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)
_RCOND = 1e-10
_SYMMETRY_TOL = 1e-8


class EigenExponentSelection(NamedTuple):
    """Causal walk-forward selection result of :func:`select_eigen_exponent`."""

    exponent: pd.Series
    returns: pd.Series
    grid_returns: pd.DataFrame


def _check_psi(psi: Any, name: str = "psi") -> float:
    if isinstance(psi, bool) or not isinstance(psi, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a finite float in [0, 1], got {psi!r}.")
    val = float(psi)
    if (not np.isfinite(val)) or val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {psi!r}.")
    return val


def _decompose_cov_corr(cov: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[pd.Index]]:
    """
    Validate symmetric PSD covariance ``cov`` and return ``(sigma_vec, evals, evecs, cov_np, labels)``
    where ``cov_np = diag(sigma) @ (evecs @ diag(evals) @ evecs.T) @ diag(sigma)``.
    """
    labels: Optional[pd.Index] = None
    if isinstance(cov, pd.DataFrame):
        if not cov.index.equals(cov.columns):
            raise ValueError("cov DataFrame must have identical row and column labels.")
        labels = cov.index
    mat = np.asarray(cov, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] == 0:
        raise ValueError(f"cov must be a non-empty square 2-D matrix, got shape {mat.shape}.")
    if not np.all(np.isfinite(mat)):
        raise ValueError("cov contains NaN or infinite entries.")
    scale = float(np.max(np.abs(mat)))
    if float(np.max(np.abs(mat - mat.T))) > _SYMMETRY_TOL * max(scale, 1e-300):
        raise ValueError("cov is not symmetric.")
    sym = 0.5 * (mat + mat.T)
    diag_v = np.diag(sym)
    if np.any(diag_v <= 0.0):
        raise ValueError("cov must have strictly positive diagonal variances.")
    sigma = np.sqrt(diag_v)
    corr = (sym / sigma[:, None]) / sigma[None, :]
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    evals, evecs = np.linalg.eigh(corr)
    floor = _RCOND * max(float(evals[-1]), 1.0)
    evals_pos = np.maximum(evals, floor)
    return sigma, evals_pos, evecs, sym, labels


def fractional_eigen_covariance(cov: Any, psi: float = 0.5) -> Union[np.ndarray, pd.DataFrame]:
    """
    Compute the Fractional Eigen-Precision covariance operator:
        ``Sigma_opt(psi) = D_sigma @ C^psi @ D_sigma = D_sigma @ (U @ Lambda^psi @ U') @ D_sigma``
    for ``psi in [0, 1]``.

    Exact Special Cases
    -------------------
    * ``psi = 1.0``: Classical Markowitz covariance ``Sigma = D_sigma C D_sigma``.
    * ``psi = 0.5``: CFM **Agnostic Risk Parity (ARP)** metric ``D_sigma C^(1/2) D_sigma``, whose
      unconstrained optimizer ``Sigma_opt(0.5)^-1 mu = D_sigma^-1 C^(-1/2) p`` equalizes expected
      risk across all principal components under an isotropic predictor prior (Benichou et al. 2017).
    * ``psi = 0.0``: Diagonal variance operator ``D_sigma^2``, yielding volatility-normalized signal
      weights ``D_sigma^-1 p``.
    """
    p_val = _check_psi(psi, "psi")
    sigma, evals, evecs, sym, labels = _decompose_cov_corr(cov)
    if abs(p_val - 1.0) <= 1e-14:
        return pd.DataFrame(sym.copy(), index=labels, columns=labels) if labels is not None else sym.copy()
    if p_val <= 1e-14:
        out_diag = np.diag(sigma * sigma)
        return pd.DataFrame(out_diag, index=labels, columns=labels) if labels is not None else out_diag
    c_pow = (evecs * (evals ** p_val)[None, :]) @ evecs.T
    out = (sigma[:, None] * c_pow) * sigma[None, :]
    out = 0.5 * (out + out.T)
    return pd.DataFrame(out, index=labels, columns=labels) if labels is not None else out


def eigen_regularize_expected_returns(
    expected_returns: Any,
    cov: Any,
    psi: float = 0.5,
) -> Union[np.ndarray, pd.Series]:
    """
    Dual expected-return transformation ``mu_tilde(psi) = D_sigma @ C^(1 - psi) @ D_sigma^-1 @ mu``
    satisfying the exact Markowitz-to-ARP identity:
        ``Sigma^-1 mu_tilde(psi) == Sigma_opt(psi)^-1 mu == D_sigma^-1 C^(-psi) p``
    while keeping the physical covariance ``Sigma`` untouched inside sparse factor-form risk cones
    and tracking-error / volatility constraints.
    """
    p_val = _check_psi(psi, "psi")
    is_series = isinstance(expected_returns, pd.Series)
    sigma, evals, evecs, _, labels = _decompose_cov_corr(cov)
    if is_series and labels is not None:
        mu = expected_returns.reindex(labels).fillna(0.0).to_numpy(dtype=float)
        idx = labels
    else:
        mu = np.asarray(expected_returns, dtype=float).ravel()
        idx = expected_returns.index if is_series else labels
    if mu.shape[0] != sigma.shape[0]:
        raise ValueError(f"expected_returns length {mu.shape[0]} does not match cov dimension {sigma.shape[0]}.")
    mu_clean = np.where(np.isfinite(mu), mu, 0.0)
    if abs(p_val - 1.0) <= 1e-14:
        return pd.Series(mu_clean, index=idx) if is_series else mu_clean
    p_scores = mu_clean / sigma
    c_dual = (evecs * (evals ** (1.0 - p_val))[None, :]) @ evecs.T
    mu_tilde = sigma * (c_dual @ p_scores)
    return pd.Series(mu_tilde, index=idx) if is_series else mu_tilde


def agnostic_risk_parity_weights(
    signal: Optional[Any],
    cov: Any,
    psi: float = 0.5,
    signal_cov: Optional[Any] = None,
    target_vol: Optional[float] = None,
    gross_leverage: Optional[float] = None,
    dollar_neutral: bool = False,
    ann_factor: int = 252,
) -> Union[np.ndarray, pd.Series]:
    """
    Closed-form CFM Agnostic Risk Parity (``psi=0.5``) and Fractional Eigen-Precision weights
    (Benichou et al. 2017, Eqs. 10-11):
        ``w proportional to D_sigma^-1 @ C^(-psi) @ Q^(-1/2) @ p``

    Parameters
    ----------
    signal : array-like or pd.Series, optional
        Standardized cross-sectional predictor vector ``p`` (dimensionless Sharpe scores). When
        ``None``, uses the equal-Sharpe agnostic prior ``p = 1`` (Seager & Bouchaud 2019).
    cov : 2-D array or pd.DataFrame
        Asset return covariance matrix ``Sigma = D_sigma C D_sigma`` (per bar).
    psi : float, default 0.5
        Eigen-precision exponent ``in [0, 1]`` (``0.5`` = exact ARP; ``1.0`` = Markowitz; ``0.0`` = InvVol).
    signal_cov : 2-D array or pd.DataFrame, optional
        Predictor cross-correlation/covariance matrix ``Q = E[p p']`` for signal whitening ``Q^(-1/2) p``
        (Benichou et al. 2017, Eq. 3). When ``None``, ``Q = I``.
    target_vol : float, optional
        Annualized ex-ante target volatility evaluated under the **physical** covariance ``cov``.
    gross_leverage : float, optional
        Target L1 gross exposure ``sum_i |w_i|`` when ``target_vol is None`` (defaults to ``1.0``).
    dollar_neutral : bool, default False
        If ``True``, projects the resulting weights to zero net exposure before scaling.
    ann_factor : int, default 252
        Bars per year used with ``target_vol``.
    """
    p_val = _check_psi(psi, "psi")
    sigma, evals, evecs, sym, labels = _decompose_cov_corr(cov)
    n = sigma.shape[0]
    want_series = isinstance(cov, pd.DataFrame) or isinstance(signal, pd.Series)

    if signal is None:
        p_vec = np.ones(n, dtype=float)
    elif isinstance(signal, pd.Series) and labels is not None:
        p_vec = signal.reindex(labels).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
    else:
        p_vec = np.asarray(signal, dtype=float).ravel()
        if p_vec.shape[0] != n:
            raise ValueError(f"signal length {p_vec.shape[0]} does not match cov dimension {n}.")
        p_vec = np.where(np.isfinite(p_vec), p_vec, 0.0)

    if signal_cov is not None:
        q_mat = (
            signal_cov.reindex(index=labels, columns=labels).to_numpy(dtype=float)
            if (isinstance(signal_cov, pd.DataFrame) and labels is not None)
            else np.asarray(signal_cov, dtype=float)
        )
        if q_mat.shape != (n, n):
            raise ValueError(f"signal_cov must have shape ({n}, {n}), got {q_mat.shape}.")
        q_sym = 0.5 * (q_mat + q_mat.T)
        qe, qv = np.linalg.eigh(q_sym)
        q_floor = _RCOND * max(float(qe[-1]), 1e-18)
        q_inv_sqrt = (qv * (1.0 / np.sqrt(np.maximum(qe, q_floor)))[None, :]) @ qv.T
        p_vec = q_inv_sqrt @ p_vec

    if float(np.linalg.norm(p_vec)) <= 1e-18:
        zeros = np.zeros(n, dtype=float)
        idx = labels if labels is not None else (signal.index if isinstance(signal, pd.Series) else None)
        return pd.Series(zeros, index=idx) if (want_series and idx is not None) else zeros

    c_inv_psi = (evecs * (evals ** (-p_val))[None, :]) @ evecs.T
    w_raw = (c_inv_psi @ p_vec) / sigma
    if dollar_neutral:
        w_raw = w_raw - float(np.mean(w_raw))

    if target_vol is not None:
        tv = float(target_vol)
        if (not np.isfinite(tv)) or tv <= 0.0:
            raise ValueError(f"target_vol must be finite and > 0, got {target_vol!r}.")
        port_var = float(w_raw @ sym @ w_raw) * float(ann_factor)
        if port_var > 1e-30:
            w_out = w_raw * (tv / float(np.sqrt(port_var)))
        else:
            w_out = np.zeros(n, dtype=float)
    else:
        g_target = 1.0 if gross_leverage is None else float(gross_leverage)
        if (not np.isfinite(g_target)) or g_target <= 0.0:
            raise ValueError(f"gross_leverage must be finite and > 0, got {gross_leverage!r}.")
        l1 = float(np.sum(np.abs(w_raw)))
        w_out = w_raw * (g_target / l1) if l1 > 1e-30 else np.zeros(n, dtype=float)

    idx = labels if labels is not None else (signal.index if isinstance(signal, pd.Series) else None)
    return pd.Series(w_out, index=idx) if (want_series and idx is not None) else w_out


def eigenrisk_contributions(weights: Any, cov: Any) -> pd.Series:
    """
    Fraction of portfolio variance ``w' Sigma w`` carried by each principal component of the
    correlation matrix ``C`` (ordered from largest eigenvalue ``PC_1`` to smallest ``PC_N``),
    summing to ``1.0``.

    Under an isotropic signal prior ``E[p p'] = I``, CFM Agnostic Risk Parity (``psi = 0.5``)
    yields expected eigenrisk ``1 / N`` on every principal component ("Eigenrisk Parity").
    """
    sigma, evals, evecs, sym, labels = _decompose_cov_corr(cov)
    if isinstance(weights, pd.Series) and labels is not None:
        w = weights.reindex(labels).fillna(0.0).to_numpy(dtype=float)
    else:
        w = np.asarray(weights, dtype=float).ravel()
    if w.shape[0] != sigma.shape[0]:
        raise ValueError("weights and cov dimension mismatch.")
    # Order eigenvalues descending: PC_1 (market/largest) .. PC_N (smallest)
    order = np.argsort(evals)[::-1]
    ev_desc = evals[order]
    u_desc = evecs[:, order]
    vol_w = sigma * w
    loadings = u_desc.T @ vol_w
    pc_vars = ev_desc * (loadings * loadings)
    total_var = float(np.sum(pc_vars))
    shares = pc_vars / total_var if total_var > 1e-30 else np.zeros_like(pc_vars)
    names = [f"PC_{k + 1}" for k in range(len(shares))]
    return pd.Series(shares, index=names, name="eigenrisk_share")


def select_eigen_exponent(
    signals: pd.DataFrame,
    returns: pd.DataFrame,
    covariances: Union[Mapping[Any, Any], Callable[[Any], Any]],
    grid: Sequence[float] = DEFAULT_EIGEN_EXPONENT_GRID,
    min_periods: int = 60,
    window: Optional[int] = None,
    initial_psi: float = 0.5,
    cost_bps: float = 0.0,
    target_vol: Optional[float] = 0.10,
    dollar_neutral: bool = True,
    ann_factor: int = 252,
) -> EigenExponentSelection:
    """
    Causal walk-forward selector for the Fractional Eigen-Precision exponent ``psi_t in [0, 1]``.

    At each rebalance date ``t``, evaluates the realized net-of-cost Sharpe ratio strictly prior to
    ``t`` of every candidate ``psi in grid`` and selects the highest-Sharpe exponent for period
    ``t -> t+1`` (defaulting to CFM's ``initial_psi = 0.5`` before ``min_periods`` observations).
    """
    if not isinstance(signals, pd.DataFrame) or not isinstance(returns, pd.DataFrame):
        raise TypeError("signals and returns must be wide DataFrames (dates x assets).")
    psi_grid = tuple(_check_psi(g, "grid entry") for g in grid)
    if len(psi_grid) == 0:
        raise ValueError("grid must contain at least one exponent in [0, 1].")
    init_p = _check_psi(initial_psi, "initial_psi")
    c_dec = max(float(cost_bps), 0.0) / 1e4

    dates = signals.index.intersection(returns.index).sort_values()
    if len(dates) < 2:
        raise ValueError("signals and returns must share at least 2 dates.")

    cols = list(signals.columns.intersection(returns.columns))
    sig_al = signals.reindex(index=dates, columns=cols)
    ret_al = returns.reindex(index=dates, columns=cols)

    k_grid = len(psi_grid)
    grid_ret = np.full((len(dates), k_grid), np.nan, dtype=float)
    chosen_ret = np.full(len(dates), np.nan, dtype=float)
    chosen_psi = np.full(len(dates), np.nan, dtype=float)
    prev_w = [np.zeros(len(cols), dtype=float) for _ in range(k_grid)]
    prev_live_w = np.zeros(len(cols), dtype=float)

    get_cov = covariances if callable(covariances) else (lambda dt: covariances.get(dt))

    for t in range(len(dates) - 1):
        dt = dates[t]
        cov_t = get_cov(dt)
        if cov_t is None:
            continue
        if isinstance(cov_t, pd.DataFrame):
            sub_cols = [c for c in cols if c in cov_t.index]
            if len(sub_cols) < 2:
                continue
            cov_mat = cov_t.reindex(index=sub_cols, columns=sub_cols)
        else:
            sub_cols = cols
            cov_mat = cov_t

        s_row = sig_al.loc[dt, sub_cols]
        r_next = ret_al.iloc[t + 1][sub_cols].to_numpy(dtype=float)
        if not np.isfinite(r_next).any():
            continue
        r_next_clean = np.where(np.isfinite(r_next), r_next, 0.0)
        col_pos = [cols.index(c) for c in sub_cols]

        # Choose psi_t strictly from realized returns up to bar t
        lo = 0 if window is None else max(0, t + 1 - int(window))
        past = grid_ret[lo : t + 1]
        valid_cnt = int(np.isfinite(past).all(axis=1).sum()) if past.shape[0] > 0 else 0
        if valid_cnt >= int(min_periods):
            means = np.nanmean(past, axis=0)
            stds = np.nanstd(past, axis=0, ddof=1)
            sharpes = np.where(stds > 1e-15, (means / stds) * np.sqrt(float(ann_factor)), -np.inf)
            best_k = int(np.argmax(sharpes))
            psi_t = psi_grid[best_k]
        else:
            best_k = -1
            psi_t = init_p
        chosen_psi[t] = psi_t

        # Compute candidate weights and next-bar net returns
        w_chosen_full = np.zeros(len(cols), dtype=float)
        for k, g_psi in enumerate(psi_grid):
            wk = agnostic_risk_parity_weights(
                s_row,
                cov_mat,
                psi=g_psi,
                target_vol=target_vol,
                dollar_neutral=dollar_neutral,
                ann_factor=ann_factor,
            )
            wk_np = wk.to_numpy(dtype=float) if isinstance(wk, pd.Series) else np.asarray(wk, dtype=float)
            w_full = np.zeros(len(cols), dtype=float)
            w_full[col_pos] = wk_np
            tc_k = c_dec * float(np.sum(np.abs(w_full - prev_w[k])))
            grid_ret[t + 1, k] = float(np.dot(wk_np, r_next_clean)) - tc_k
            prev_w[k] = w_full
            if k == best_k:
                w_chosen_full = w_full

        if best_k < 0:
            w0 = agnostic_risk_parity_weights(
                s_row,
                cov_mat,
                psi=psi_t,
                target_vol=target_vol,
                dollar_neutral=dollar_neutral,
                ann_factor=ann_factor,
            )
            w0_np = w0.to_numpy(dtype=float) if isinstance(w0, pd.Series) else np.asarray(w0, dtype=float)
            w_chosen_full[col_pos] = w0_np

        tc_live = c_dec * float(np.sum(np.abs(w_chosen_full - prev_live_w)))
        chosen_ret[t + 1] = float(np.dot(w_chosen_full[col_pos], r_next_clean)) - tc_live
        prev_live_w = w_chosen_full

    grid_cols = [f"psi_{g:.2f}" for g in psi_grid]
    return EigenExponentSelection(
        exponent=pd.Series(chosen_psi, index=dates, name="eigen_exponent"),
        returns=pd.Series(chosen_ret, index=dates, name="arp_selected_return"),
        grid_returns=pd.DataFrame(grid_ret, index=dates, columns=grid_cols),
    )


class AgnosticRiskParityOptimizer(MeanVarianceOptimizer):
    """
    CFM Agnostic Risk Parity & Long-Only Agnostic Allocation Optimizer
    (Benichou et al. 2017, *JPM*; Seager & Bouchaud 2019).

    Solves the constrained/unconstrained portfolio problem under the Fractional Eigen-Precision
    covariance metric ``Sigma_opt(psi) = D_sigma C^psi D_sigma`` (default ``psi = 0.5``):

    * With active cross-sectional ``signals`` (scores multiplied by ``ic * sigma_i`` when ``ic`` is
      set, or expected returns when ``ic=None``), ``psi = 0.5`` yields the constrained/unconstrained
      **Agnostic Risk Parity** portfolio ``D_sigma^-1 C^(-1/2) p``.
    * With ``signals=None`` and ``agnostic_prior=True`` (default), assumes an equal-Sharpe prior
      ``p = 1`` across all assets (``mu_i = sigma_i``), recovering Seager & Bouchaud's (2019)
      **Long-Only Agnostic Allocation Portfolio** under ``min_weight=0.0, fully_invested=True``!
    * Volatility targeting (``vol_target``) is always evaluated on the **true physical covariance**
      ``Sigma = D_sigma C D_sigma`` rather than ``Sigma_opt(psi)``.
    """

    def __init__(
        self,
        psi: float = 0.5,
        risk_aversion: float = 1.0,
        turnover_penalty: float = 0.0,
        max_weight: float = 1.0,
        min_weight: float = 0.0,
        budget: float = 1.0,
        dollar_neutral: bool = False,
        fully_invested: bool = True,
        agnostic_prior: bool = True,
        risk_estimator: str = "ledoit_wolf",
        solver: Optional[str] = None,
        ic: Optional[float] = 0.05,
        **kwargs: Any,
    ):
        self.psi = _check_psi(psi, "psi")
        self.agnostic_prior = bool(agnostic_prior)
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
        self.name = "AgnosticRiskParityOptimizer"
        self.description = "CFM Agnostic Risk Parity and Fractional Eigen-Precision portfolio optimizer."

    def _compute_estimators(self, returns: pd.DataFrame) -> Dict[str, Any]:
        est = super()._compute_estimators(returns)
        phys_cov = est["cov_matrix_np"]
        arp_cov_np = np.asarray(fractional_eigen_covariance(phys_cov, psi=self.psi), dtype=float)
        arp_cov_reg = self._regularize_cov_matrix(arp_cov_np)
        # Keep physical covariance in `cov_matrix` so PortfolioOptimizerBase.vol_target scales true ex-ante vol!
        est["physical_cov_np"] = phys_cov
        est["arp_cov_np"] = arp_cov_reg
        return est

    def _compute_weights(
        self,
        estimators: Dict[str, Any],
        signals: Optional[pd.Series],
        current_weights: Optional[pd.Series],
    ) -> pd.Series:
        asset_names = estimators["assets"]
        phys_cov = estimators.get("physical_cov_np", estimators["cov_matrix_np"])
        arp_cov = estimators.get("arp_cov_np", phys_cov)

        eff_signals = signals
        if eff_signals is None and self.agnostic_prior and not self.dollar_neutral:
            # Seager & Bouchaud (2019) Long-Only Agnostic Allocation equal-Sharpe prior p = 1
            if self.ic is not None:
                eff_signals = pd.Series(1.0, index=asset_names, dtype=float)
            else:
                sigma_vec = np.sqrt(np.maximum(np.diag(phys_cov), 0.0))
                eff_signals = pd.Series(sigma_vec, index=asset_names, dtype=float)

        # Solve MVO with physical asset volatilities for `ic * sigma * score` and `arp_cov` for quadratic risk
        sigma_phys = np.sqrt(np.maximum(np.diag(phys_cov), 0.0))
        if eff_signals is not None and self.ic is not None:
            raw_sig = (
                eff_signals.reindex(asset_names)
                .astype(float)
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            mu_series = pd.Series(self.ic * sigma_phys * raw_sig, index=asset_names, dtype=float)
            saved_ic = self.ic
            try:
                self.ic = None
                sub_est = dict(estimators, cov_matrix_np=arp_cov)
                return super()._compute_weights(sub_est, mu_series, current_weights)
            finally:
                self.ic = saved_ic

        sub_est = dict(estimators, cov_matrix_np=arp_cov)
        return super()._compute_weights(sub_est, eff_signals, current_weights)
