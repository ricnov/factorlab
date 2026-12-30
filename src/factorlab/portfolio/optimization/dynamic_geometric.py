"""
Non-Commuting Multi-Period Dynamic Trading, Kubo-Ando Geometric-Mean Effective Covariance,
and Endogenous Agnostic Risk Parity (Theorem 1).

Solves the infinite-horizon linear-quadratic multi-period trading problem when the quadratic
market-impact matrix ``Lambda_tc`` does *not* commute with the return covariance matrix ``Sigma``
and alpha evolves across ``K`` interacting horizon sleeves via ``E_t[F_{t+1}] = F_t (I_K - Phi)^T``:

    max_{w_t} E_0 sum_{t>=0} (1 - rho)^t [ w_t^T F_t e - (gamma / 2) w_t^T Sigma w_t
                                           - (1 / 2) (w_t - w_{t-1})^T Lambda_tc (w_t - w_{t-1}) ]

Key structural consequences implemented and verifiable here:
1. **Riccati-Free Spectral Decoupling**: Simultaneous diagonalization in impact-whitened coordinates
   ``H = Lambda_tc^(-1/2) Sigma Lambda_tc^(-1/2) = V diag(mu_k) V^T`` decouples the ``N x N``
   non-commuting matrix Riccati system into ``N`` closed-form scalar trading speeds ``a_k in (0, 1)``
   and ``N`` tiny ``K x K`` sleeve solves ``(I_K + tau_k Phi)^(-1)`` without ``solve_discrete_are``.
2. **Dynamic Kubo-Ando Geometric-Mean Law**: For ``K = 1`` (``Phi = phi > 0``), the exact aim
   portfolio is ``(1 / gamma) Sigma_dyn(Sigma, Lambda_tc, phi)^(-1) alpha_t``, whose ergodic
   (``rho -> 0``) low-eigenvalue limit expands via the Kubo-Ando matrix geometric mean
   ``Lambda_tc # Sigma = Lambda_tc^(1/2) (Lambda_tc^(-1/2) Sigma Lambda_tc^(-1/2))^(1/2) Lambda_tc^(1/2)``:
       ``Sigma_dyn ~= (1 - phi / 2) Sigma + (phi / sqrt(gamma)) (Lambda_tc # Sigma)``.
   Under diagonal volatility-squared stock impact ``Lambda_tc = kappa D_sigma^2``, ``Lambda_tc # Sigma``
   equals ``sqrt(kappa) D_sigma C^(1/2) D_sigma``, recovering CFM's Agnostic Risk Parity
   (``C^(-1/2)``) endogenously without any Bayesian prior on signal correlations.
3. **Double-Regularization Trap Diagnostic**: Pre-shrinking signals by static ARP (``C^(-1/2)``)
   before feeding a diagonal-cost dynamic optimizer inverts low-eigenvalue relative-value holdings
   to ``lambda_k^(+1/2)``, suppressing statistical-arbitrage spreads.

References
----------
* Gârleanu, N., & Pedersen, L. H. (2013). "Dynamic Trading with Predictable Returns and Transaction
  Costs." *Journal of Finance*, 68(6), 2309-2340.
* Kubo, F., & Ando, T. (1980). "Means of positive linear operators." *Mathematische Annalen*, 246, 205-224.
* Benichou, R., Lempérière, Y., Sérié, E., Kockelkoren, J., Seager, P., Bouchaud, J.-P., & Potters, M.
  (2017). "Agnostic Risk Parity: Taming Known and Unknown-Unknowns." *Journal of Portfolio Management*, 43(3).
* Almgren, R., & Chriss, N. (2000). "Optimal execution of portfolio transactions." *Journal of Risk*, 3, 5-39.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

__all__ = [
    "DynamicGeometricStepResult",
    "almgren_chriss_impact_diagonal",
    "aum_calibrated_impact_diagonal",
    "critical_crossover_eigenvalue",
    "dynamic_effective_covariance",
    "dynamic_geometric_gp_step",
    "kubo_ando_effective_covariance_approx",
    "kubo_ando_geometric_mean",
    "riccati_trading_rate",
    "stationary_spectral_gain",
]


@dataclass(frozen=True)
class DynamicGeometricStepResult:
    """Detailed modal decomposition returned when ``return_details=True`` in :func:`dynamic_geometric_gp_step`."""

    w_next: np.ndarray
    w_aim: np.ndarray
    a: np.ndarray
    mu: np.ndarray
    tau: np.ndarray
    eigenvectors: np.ndarray
    effective_gamma: float = 5.0
    continuation_factor: Optional[np.ndarray] = None
    reference_weights: Optional[np.ndarray] = None
    trade_operator: Optional[np.ndarray] = None
    alpha_scale: float = 1.0


def _householder_zero_sum_vector(n: int) -> np.ndarray:
    """
    Unit Householder vector ``v in R^N`` without cancellation such that ``H = I - 2 v v^T`` satisfies
    ``H e_1 = -(1 / sqrt(N)) 1_N`` and ``Q_0 = H[:, 1:]`` is an exact ``N x (N - 1)`` orthonormal basis
    for ``{u in R^N : 1_N^T u = 0}``.
    """
    inv_root = 1.0 / float(np.sqrt(n))
    y = np.full(n, inv_root, dtype=float)
    y[0] += 1.0
    return y / float(np.sqrt(2.0 * y[0]))


def _q0_t_apply(v: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute ``Q_0^T x`` in ``O(N * m)`` operations."""
    if x.ndim == 1:
        vx = float(np.dot(v, x))
        return x[1:] - (2.0 * vx) * v[1:]
    vx_row = v @ x  # (m,)
    return x[1:, :] - 2.0 * np.outer(v[1:], vx_row)


def _q0_apply(v: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Compute ``Q_0 z`` in ``O(N * m)`` operations."""
    v1 = v[1:]
    if z.ndim == 1:
        vz = float(np.dot(v1, z))
        out = (-2.0 * vz) * v
        out[1:] = out[1:] + z
        return out
    vz_row = v1 @ z  # (m,)
    out = -2.0 * np.outer(v, vz_row)
    out[1:, :] = out[1:, :] + z
    return out


def _q0_sandwich_sym(v: np.ndarray, mat_or_diag: np.ndarray) -> np.ndarray:
    """Compute ``Q_0^T M Q_0`` in ``O(N^2)`` operations for 1-D diagonal or 2-D symmetric ``M``."""
    v1 = v[1:]
    if mat_or_diag.ndim == 1:
        dv = mat_or_diag * v
        c = float(np.dot(v, dv))
        dv1 = dv[1:]
        sub = (
            np.diag(mat_or_diag[1:])
            - 2.0 * np.outer(v1, dv1)
            - 2.0 * np.outer(dv1, v1)
            + (4.0 * c) * np.outer(v1, v1)
        )
        return 0.5 * (sub + sub.T)
    z = mat_or_diag @ v
    c = float(np.dot(v, z))
    z1 = z[1:]
    sub = (
        mat_or_diag[1:, 1:]
        - 2.0 * np.outer(v1, z1)
        - 2.0 * np.outer(z1, v1)
        + (4.0 * c) * np.outer(v1, v1)
    )
    return 0.5 * (sub + sub.T)


def _impact_sqrt_ops(
    lambda_tc: np.ndarray,
    eig_floor: float = 1e-12,
) -> Tuple[bool, np.ndarray, np.ndarray]:
    """
    Return ``(is_diag, L_sqrt, L_inv_sqrt)`` for 1-D diagonal or 2-D symmetric positive-definite ``lambda_tc``.
    """
    arr = np.asarray(lambda_tc, dtype=float)
    if arr.ndim == 1:
        if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError("1-D diagonal Lambda_tc must contain strictly positive finite entries.")
        clamped = np.maximum(arr, eig_floor)
        l_sqrt = np.sqrt(clamped)
        return True, l_sqrt, 1.0 / l_sqrt
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise ValueError(f"Lambda_tc must be 1-D (N,) or square 2-D (N, N), got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("2-D Lambda_tc contains non-finite values.")
    sym = 0.5 * (arr + arr.T)
    eig_l, u_l = np.linalg.eigh(sym)
    if float(np.min(eig_l)) <= 0.0:
        raise ValueError(f"2-D Lambda_tc must be strictly positive definite (min eigenvalue={np.min(eig_l):.3e}).")
    eig_safe = np.maximum(eig_l, eig_floor)
    sqrt_e = np.sqrt(eig_safe)
    l_sqrt = (u_l * sqrt_e[None, :]) @ u_l.T
    l_inv_sqrt = (u_l * (1.0 / sqrt_e)[None, :]) @ u_l.T
    return False, 0.5 * (l_sqrt + l_sqrt.T), 0.5 * (l_inv_sqrt + l_inv_sqrt.T)


def riccati_trading_rate(
    chi: Union[float, np.ndarray],
    rho: float = 1e-4,
) -> Union[float, np.ndarray]:
    """
    Cancellation- and overflow-free positive root ``R(chi) in [0, 1]`` of the scalar Riccati quadratic
    ``(1 - rho) a^2 + (chi + rho) a - chi = 0`` for ``chi >= 0`` and discount rate ``rho in [0, 1]``.

    Uses rationalized forms on ``chi <= 1`` and ``chi > 1`` so ``rho = 0`` (ergodic limit),
    ``rho = 1`` (myopic 1-period limit ``chi / (1 + chi)``), ``chi -> 0`` (``sqrt(chi / (1 - rho))``),
    and ``chi -> inf`` (``a -> 1``) evaluate without ``0 / 0`` cancellation or floating-point overflow.
    """
    rho_f = float(rho)
    if (not np.isfinite(rho_f)) or rho_f < 0.0 or rho_f > 1.0:
        raise ValueError(f"rho (discount rate) must lie in [0, 1], got {rho!r}.")
    beta = 1.0 - rho_f
    is_scalar = np.ndim(chi) == 0
    c_arr = np.atleast_1d(np.asarray(chi, dtype=float))
    if np.any(~np.isfinite(c_arr)) or np.any(c_arr < 0.0):
        raise ValueError("chi must be finite and >= 0.")

    out = np.zeros_like(c_arr, dtype=float)
    lo = (c_arr > 0.0) & (c_arr <= 1.0)
    hi = c_arr > 1.0

    if np.any(lo):
        cl = c_arr[lo]
        b_lo = cl + rho_f
        denom_lo = b_lo + np.sqrt(b_lo * b_lo + 4.0 * beta * cl)
        out[lo] = (2.0 * cl) / np.maximum(denom_lo, 1e-300)

    if np.any(hi):
        ch = c_arr[hi]
        inv_c = 1.0 / ch
        u_hi = 1.0 + rho_f * inv_c
        denom_hi = u_hi + np.sqrt(u_hi * u_hi + 4.0 * beta * inv_c)
        out[hi] = 2.0 / denom_hi

    out = np.clip(out, 0.0, 1.0)
    return float(out[0]) if is_scalar else out


def kubo_ando_geometric_mean(
    A: Union[np.ndarray, pd.Series, pd.DataFrame],
    B: Union[np.ndarray, pd.DataFrame],
    alpha: float = 0.5,
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Riemannian / Kubo-Ando weighted operator geometric mean ``A #_alpha B`` (Kubo & Ando 1980):

        ``A #_alpha B := A^(1/2) (A^(-1/2) B A^(-1/2))^alpha A^(1/2)``,   ``alpha in [0, 1]``.

    At ``alpha = 0.5`` (default), returns the symmetric geometric mean ``A # B == B # A``.
    ``A`` may be a 1-D positive diagonal vector/Series (e.g. stock-specific impact ``eta``) or a 2-D
    SPD matrix/DataFrame; ``B`` is a 2-D SPD matrix/DataFrame (e.g. return covariance ``Sigma``).
    """
    p_val = float(alpha)
    if (not np.isfinite(p_val)) or p_val < 0.0 or p_val > 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha!r}.")

    labels: Optional[pd.Index] = None
    is_df = False
    if isinstance(B, pd.DataFrame):
        labels = B.index
        is_df = True
    elif isinstance(A, pd.DataFrame):
        labels = A.index
        is_df = True
    elif isinstance(A, pd.Series):
        labels = A.index
        is_df = True

    b_mat = np.asarray(B, dtype=float)
    if b_mat.ndim != 2 or b_mat.shape[0] != b_mat.shape[1] or b_mat.shape[0] == 0:
        raise ValueError(f"B must be a square 2-D SPD matrix, got shape {b_mat.shape}.")
    n = b_mat.shape[0]
    b_sym = 0.5 * (b_mat + b_mat.T)

    if isinstance(A, pd.Series) and labels is not None:
        a_in = A.reindex(labels).to_numpy(dtype=float)
    elif isinstance(A, pd.DataFrame) and labels is not None:
        a_in = A.reindex(index=labels, columns=labels).to_numpy(dtype=float)
    else:
        a_in = np.asarray(A, dtype=float)

    if a_in.ndim == 1 and a_in.shape[0] != n:
        raise ValueError(f"1-D A length {a_in.shape[0]} does not match B shape {b_mat.shape}.")
    if a_in.ndim == 2 and a_in.shape != (n, n):
        raise ValueError(f"2-D A shape {a_in.shape} does not match B shape {b_mat.shape}.")

    is_diag, a_sqrt, a_inv_sqrt = _impact_sqrt_ops(a_in)
    if p_val == 0.0:
        res = np.diag(np.asarray(a_in, dtype=float)) if is_diag else 0.5 * (a_in + a_in.T)
        return pd.DataFrame(res, index=labels, columns=labels) if (is_df and labels is not None) else res
    if p_val == 1.0:
        return pd.DataFrame(b_sym, index=labels, columns=labels) if (is_df and labels is not None) else b_sym

    if is_diag:
        h_mat = (b_sym * a_inv_sqrt[:, None]) * a_inv_sqrt[None, :]
    else:
        h_mat = a_inv_sqrt @ b_sym @ a_inv_sqrt
    h_mat = 0.5 * (h_mat + h_mat.T)

    evals_h, v_h = np.linalg.eigh(h_mat)
    if float(np.min(evals_h)) <= 0.0:
        raise ValueError(f"B must be strictly positive definite (min generalized eigenvalue={np.min(evals_h):.3e}).")
    h_pow = (v_h * (np.maximum(evals_h, 1e-15) ** p_val)[None, :]) @ v_h.T

    if is_diag:
        res = (h_pow * a_sqrt[:, None]) * a_sqrt[None, :]
    else:
        res = a_sqrt @ h_pow @ a_sqrt
    res = 0.5 * (res + res.T)
    return pd.DataFrame(res, index=labels, columns=labels) if (is_df and labels is not None) else res


def dynamic_effective_covariance(
    Sigma: Union[np.ndarray, pd.DataFrame],
    Lambda_tc: Union[np.ndarray, pd.Series, pd.DataFrame],
    phi: float,
    gamma: float = 5.0,
    rho: float = 1e-4,
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Exact single-sleeve (``K = 1``, decay ``phi >= 0``) Dynamic Effective Covariance Operator
    from Theorem 1:

        ``Sigma_dyn(Sigma, Lambda_tc, phi) = Sigma + ((1 - rho) * phi / gamma) * Lambda^(1/2) R(gamma H) Lambda^(1/2)``

    so that the unconstrained multi-period aim portfolio satisfies
    ``w_t^aim = (1 / gamma) Sigma_dyn^(-1) alpha_t`` identically.
    """
    phi_f = float(phi)
    gamma_f = float(gamma)
    if (not np.isfinite(phi_f)) or phi_f < 0.0:
        raise ValueError(f"phi must be finite and >= 0, got {phi!r}.")
    if (not np.isfinite(gamma_f)) or gamma_f <= 0.0:
        raise ValueError(f"gamma must be finite and > 0, got {gamma!r}.")

    is_df = isinstance(Sigma, pd.DataFrame)
    labels = Sigma.index if is_df else None
    sig = np.asarray(Sigma, dtype=float)
    if sig.ndim != 2 or sig.shape[0] != sig.shape[1] or sig.shape[0] == 0:
        raise ValueError(f"Sigma must be a non-empty square 2-D matrix, got shape {sig.shape}.")
    sig_sym = 0.5 * (sig + sig.T)

    if isinstance(Lambda_tc, pd.Series) and labels is not None:
        lam_in = Lambda_tc.reindex(labels).to_numpy(dtype=float)
    elif isinstance(Lambda_tc, pd.DataFrame) and labels is not None:
        lam_in = Lambda_tc.reindex(index=labels, columns=labels).to_numpy(dtype=float)
    else:
        lam_in = np.asarray(Lambda_tc, dtype=float)

    is_diag, l_sqrt, l_inv_sqrt = _impact_sqrt_ops(lam_in)
    if is_diag:
        h_mat = (sig_sym * l_inv_sqrt[:, None]) * l_inv_sqrt[None, :]
    else:
        h_mat = l_inv_sqrt @ sig_sym @ l_inv_sqrt
    h_mat = 0.5 * (h_mat + h_mat.T)

    mu, v_mat = np.linalg.eigh(h_mat)
    mu = np.maximum(mu, 1e-12)
    a_rates = np.asarray(riccati_trading_rate(gamma_f * mu, rho=rho), dtype=float)
    r_op = (v_mat * a_rates[None, :]) @ v_mat.T

    if is_diag:
        friction_cov = (r_op * l_sqrt[:, None]) * l_sqrt[None, :]
    else:
        friction_cov = l_sqrt @ r_op @ l_sqrt

    dyn_cov = sig_sym + ((1.0 - float(rho)) * phi_f / gamma_f) * friction_cov
    dyn_cov = 0.5 * (dyn_cov + dyn_cov.T)
    return pd.DataFrame(dyn_cov, index=labels, columns=labels) if (is_df and labels is not None) else dyn_cov


def kubo_ando_effective_covariance_approx(
    Sigma: Union[np.ndarray, pd.DataFrame],
    Lambda_tc: Union[np.ndarray, pd.Series, pd.DataFrame],
    phi: float,
    gamma: float = 5.0,
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Ergodic (``rho -> 0``) low-eigenvalue Kubo-Ando geometric-mean approximation of ``Sigma_dyn``:

        ``Sigma_KA = (1 - phi / 2) * Sigma + (phi / sqrt(gamma)) * (Lambda_tc # Sigma)``.
    """
    phi_f = float(phi)
    gamma_f = float(gamma)
    if (not np.isfinite(gamma_f)) or gamma_f <= 0.0:
        raise ValueError(f"gamma must be finite and > 0, got {gamma!r}.")
    geo = kubo_ando_geometric_mean(Lambda_tc, Sigma, alpha=0.5)
    if isinstance(Sigma, pd.DataFrame):
        geo_df = geo if isinstance(geo, pd.DataFrame) else pd.DataFrame(geo, index=Sigma.index, columns=Sigma.columns)
        return (1.0 - 0.5 * phi_f) * Sigma + (phi_f / np.sqrt(gamma_f)) * geo_df
    return (1.0 - 0.5 * phi_f) * np.asarray(Sigma, dtype=float) + (phi_f / np.sqrt(gamma_f)) * np.asarray(geo, dtype=float)


def _solve_modal_aim_given_gamma(
    gamma_val: float,
    mu: np.ndarray,
    rho_f: float,
    s_alpha: np.ndarray,
    phi_alpha: np.ndarray,
    e_alpha: np.ndarray,
    z_static_offset: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Evaluate ``(z_aim, a_rates, tau, active_aim_var)`` in ``O(N * K^3)`` operations without matrix multiplies."""
    beta = 1.0 - rho_f
    chi = gamma_val * mu
    a_rates = np.asarray(riccati_trading_rate(chi, rho=rho_f), dtype=float)
    tau = (beta * a_rates) / chi
    k_a = phi_alpha.shape[0]
    m_n = mu.shape[0]
    if k_a == 0 or s_alpha.size == 0:
        z_alpha = np.zeros(m_n, dtype=float)
    elif k_a == 1:
        phi_scalar = float(phi_alpha[0, 0])
        w_k = (e_alpha[0] / np.maximum(1.0 + tau * phi_scalar, 1e-12))[:, None]
        z_alpha = np.sum(s_alpha * w_k, axis=1) / chi
    else:
        i_k = np.eye(k_a, dtype=float)[None, :, :]
        a_sleeve = i_k + tau[:, None, None] * phi_alpha.T[None, :, :]
        rhs = np.broadcast_to(e_alpha, (m_n, k_a))[..., None]
        w_k = np.linalg.solve(a_sleeve, rhs).squeeze(-1)
        z_alpha = np.sum(s_alpha * w_k, axis=1) / chi
    active_var = float(np.sum(mu * (z_alpha * z_alpha)))
    z_tot = z_alpha if z_static_offset is None else (z_alpha + z_static_offset)
    return z_tot, a_rates, tau, active_var


def _calibrate_adaptive_gamma_for_target_vol(
    gamma_init: float,
    target_active_var: float,
    mu: np.ndarray,
    rho_f: float,
    s_alpha: np.ndarray,
    phi_alpha: np.ndarray,
    e_alpha: np.ndarray,
    gamma_bounds: Tuple[float, float],
) -> float:
    """
    Fast safeguarded secant/bisection in ``log(gamma)`` solving ``Var(w_aim_active(gamma_t)) == target_active_var``
    in ``O(N * K^3)`` operations using cached generalized eigenvalues ``mu``.
    """
    g_min = max(float(gamma_bounds[0]), 1e-12)
    g_max = max(float(gamma_bounds[1]), g_min * 10.0)
    if target_active_var <= 1e-30:
        return g_max
    _, _, _, v_init = _solve_modal_aim_given_gamma(gamma_init, mu, rho_f, s_alpha, phi_alpha, e_alpha)
    if v_init <= 1e-30:
        return gamma_init
    if abs(v_init - target_active_var) <= 1e-10 * target_active_var:
        return gamma_init

    # Asymptotic variance scales between gamma^(-2) (fast modes) and gamma^(-1) (impact-stiff modes)
    g_guess = float(np.clip(gamma_init * np.sqrt(v_init / target_active_var), g_min, g_max))
    _, _, _, v_min = _solve_modal_aim_given_gamma(g_min, mu, rho_f, s_alpha, phi_alpha, e_alpha)
    if v_min <= target_active_var:
        return g_min
    _, _, _, v_max = _solve_modal_aim_given_gamma(g_max, mu, rho_f, s_alpha, phi_alpha, e_alpha)
    if v_max >= target_active_var:
        return g_max

    lo_ln, hi_ln = float(np.log(g_min)), float(np.log(g_max))
    f_lo = float(np.log(v_min / target_active_var))  # > 0
    f_hi = float(np.log(v_max / target_active_var))  # < 0
    cur_ln = float(np.clip(np.log(g_guess), lo_ln + 1e-6, hi_ln - 1e-6))

    for _ in range(28):
        g_cur = float(np.exp(cur_ln))
        _, _, _, v_cur = _solve_modal_aim_given_gamma(g_cur, mu, rho_f, s_alpha, phi_alpha, e_alpha)
        if v_cur <= 1e-30:
            hi_ln = cur_ln
            cur_ln = 0.5 * (lo_ln + hi_ln)
            continue
        f_cur = float(np.log(v_cur / target_active_var))
        if abs(f_cur) <= 1e-10 or (hi_ln - lo_ln) <= 1e-11:
            return g_cur
        if f_cur > 0.0:
            lo_ln, f_lo = cur_ln, f_cur
        else:
            hi_ln, f_hi = cur_ln, f_cur
        # Safeguarded regula-falsi / secant step in log-log coordinates (near-linear!)
        denom = f_lo - f_hi
        if abs(denom) > 1e-15:
            sec_ln = lo_ln + (f_lo / denom) * (hi_ln - lo_ln)
            margin = 0.10 * (hi_ln - lo_ln)
            if (lo_ln + margin) < sec_ln < (hi_ln - margin):
                cur_ln = sec_ln
            else:
                cur_ln = 0.5 * (lo_ln + hi_ln)
        else:
            cur_ln = 0.5 * (lo_ln + hi_ln)
    return float(np.exp(0.5 * (lo_ln + hi_ln)))


def dynamic_geometric_gp_step(
    w_prev: Union[np.ndarray, pd.Series],
    F_t: Union[np.ndarray, pd.Series, pd.DataFrame],
    Sigma: Union[np.ndarray, pd.DataFrame],
    Lambda_tc: Union[np.ndarray, pd.Series, pd.DataFrame],
    Phi: Union[float, np.ndarray, pd.DataFrame],
    gamma: float = 5.0,
    rho: float = 1e-4,
    sleeve_weights: Optional[np.ndarray] = None,
    *,
    dollar_neutral: bool = False,
    budget: Optional[float] = None,
    target_vol: Optional[float] = None,
    target_vol_mode: str = "gamma",
    gamma_bounds: Tuple[float, float] = (1e-6, 1e8),
    return_details: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray, np.ndarray], DynamicGeometricStepResult]:
    """
    Exact Riccati-free solver for non-commuting ``(Sigma, Lambda_tc, Phi)`` dynamic multi-period trading
    (Theorem 1).

    Parameters
    ----------
    w_prev : (N,) array-like
        Current physical portfolio weights ``w_{t-1}``.
    F_t : (N, K) or (N,) array-like
        Current alpha sleeves in expected-return units per period (``alpha_t = F_t @ e``).
    Sigma : (N, N) SPD matrix
        Asset return covariance matrix.
    Lambda_tc : (N,) positive diagonal vector or (N, N) SPD matrix
        Quadratic market-impact matrix in ``(1 / 2) * dw^T Lambda_tc dw``.
    Phi : float or (K, K) matrix
        Multi-sleeve mean-reversion decay / transition matrix ``E_t[F_{t+1}] = F_t @ (I_K - Phi)^T``.
    gamma : float, default 5.0
        Risk-aversion parameter in ``(gamma / 2) * w^T Sigma w`` (used as initial guess when
        ``target_vol_mode="gamma"``, or held fixed at ``gamma`` when ``target_vol_mode="alpha_scale"``).
    rho : float, default 1e-4
        Per-period discount rate ``rho in [0, 1]`` (discount factor ``beta = 1 - rho``).
    sleeve_weights : (K,) array-like, optional
        Linear combination vector ``e`` combining the ``K`` sleeves (defaults to ``ones(K)``).
    dollar_neutral : bool, default False
        When ``True`` (or when ``budget`` is specified), solves the exact infinite-horizon equality-
        constrained Bellman problem satisfying ``1_N^T w_t = B`` at every period ``t >= 0`` on the
        ``(N - 1)``-dimensional zero-sum Householder subspace ``Q_0`` without post-hoc distortion.
    budget : float, optional
        Optional exact net exposure constraint ``1_N^T w_t = budget`` (``0.0`` when ``dollar_neutral=True``).
    target_vol : float, optional
        Optional per-period ex-ante target volatility ``sigma_* > 0`` for ``w_t^aim``.
    target_vol_mode : {"gamma", "alpha_scale"}, default "gamma"
        Controls how ``target_vol`` is achieved without post-hoc state scaling (``s_t === 1`` on ``w_prev``):
        * ``"gamma"``: calibrates adaptive ``gamma_t > 0`` in ``O(N * K^3)`` flops on cached generalized
          eigenvalues (optimal when ``F_t`` are MSE-calibrated conditional expected returns).
        * ``"alpha_scale"``: keeps risk aversion fixed at ``gamma`` (preserving modal trading speeds
          ``a_k(gamma)`` and horizons ``tau_k(gamma)`` invariant to alpha-prior amplitude miscalibration)
          and scales ``F_t <- theta_t * F_t`` in closed form via the Pythagorean active-variance identity.
    gamma_bounds : (float, float), default (1e-6, 1e8)
        Bracketing interval for adaptive ``gamma_t`` when ``target_vol`` is active and ``target_vol_mode="gamma"``.
    return_details : bool, default False
        When ``True``, returns a :class:`DynamicGeometricStepResult` including generalized eigenvalues
        ``mu``, endogenous modal horizons ``tau``, ``eigenvectors``, ``effective_gamma``, ``alpha_scale``,
        and Bellman continuation factor ``G_cont`` (where ``P_w = G_cont @ G_cont.T``).

    Returns
    -------
    (w_next, w_aim, a) : tuple of 1-D np.ndarray (or DynamicGeometricStepResult if return_details=True)
    """
    gamma_f = float(gamma)
    rho_f = float(rho)
    if (not np.isfinite(gamma_f)) or gamma_f <= 0.0:
        raise ValueError(f"gamma must be finite and > 0, got {gamma!r}.")
    if (not np.isfinite(rho_f)) or rho_f < 0.0 or rho_f > 1.0:
        raise ValueError(f"rho must lie in [0, 1], got {rho!r}.")
    if target_vol is not None and ((not np.isfinite(float(target_vol))) or float(target_vol) <= 0.0):
        raise ValueError(f"target_vol must be finite and > 0 when provided, got {target_vol!r}.")
    v_mode = str(target_vol_mode).strip().lower()
    if v_mode not in {"gamma", "alpha_scale"}:
        raise ValueError(f"target_vol_mode must be 'gamma' or 'alpha_scale', got {target_vol_mode!r}.")

    w0 = np.asarray(w_prev, dtype=float).ravel()
    n = w0.shape[0]
    if n == 0:
        raise ValueError("w_prev must be non-empty.")

    f_arr = np.asarray(F_t, dtype=float)
    if f_arr.ndim == 1:
        f_mat = f_arr.reshape(n, 1)
    elif f_arr.ndim == 2 and f_arr.shape[0] == n:
        f_mat = f_arr
    else:
        raise ValueError(f"F_t must have shape ({n},) or ({n}, K), got {f_arr.shape}.")
    k_dim = f_mat.shape[1]

    e_vec = np.ones(k_dim, dtype=float) if sleeve_weights is None else np.asarray(sleeve_weights, dtype=float).ravel()
    if e_vec.shape[0] != k_dim:
        raise ValueError(f"sleeve_weights length {e_vec.shape[0]} must match K={k_dim}.")

    if np.ndim(Phi) == 0:
        if k_dim != 1:
            raise ValueError(f"Scalar Phi requires K=1 sleeve, got K={k_dim}.")
        phi_mat = np.array([[float(Phi)]], dtype=float)
    else:
        phi_mat = np.asarray(Phi, dtype=float)
        if phi_mat.shape != (k_dim, k_dim):
            raise ValueError(f"Phi must have shape ({k_dim}, {k_dim}), got {phi_mat.shape}.")

    sig = np.asarray(Sigma, dtype=float)
    if sig.shape != (n, n):
        raise ValueError(f"Sigma must have shape ({n}, {n}), got {sig.shape}.")
    sig_sym = 0.5 * (sig + sig.T)
    lam_arr = np.asarray(Lambda_tc, dtype=float)

    # Exact infinite-horizon equality-constrained Bellman reduction onto {w : 1^T w = target_budget}
    target_b: Optional[float] = 0.0 if dollar_neutral else (float(budget) if budget is not None else None)
    if target_b is not None:
        if n == 1:
            w_trivial = np.array([target_b], dtype=float)
            z_a = np.zeros(0, dtype=float)
            if return_details:
                return DynamicGeometricStepResult(
                    w_trivial,
                    w_trivial.copy(),
                    z_a,
                    z_a,
                    z_a,
                    np.zeros((1, 0)),
                    gamma_f,
                    np.zeros((1, 0)),
                    w_trivial.copy(),
                    np.zeros((1, 1)),
                    1.0,
                )
            return w_trivial, w_trivial.copy(), z_a

        v_hh = _householder_zero_sum_vector(n)
        is_diag_full, _, _ = _impact_sqrt_ops(lam_arr)
        # Minimum-impact reference anchor w_ref satisfying 1^T w_ref = target_b:
        # choosing w_ref = (target_b / (1^T Lambda^-1 1)) Lambda^-1 1 eliminates cross-terms dw^T Lambda (w_{t-1} - w_ref)!
        if is_diag_full:
            lam_inv_one = 1.0 / lam_arr
            lam_sub = _q0_sandwich_sym(v_hh, lam_arr)
        else:
            lam_sym_full = 0.5 * (lam_arr + lam_arr.T)
            lam_inv_one = np.linalg.solve(lam_sym_full, np.ones(n, dtype=float))
            lam_sub = _q0_sandwich_sym(v_hh, lam_sym_full)
        denom_one = float(np.sum(lam_inv_one))
        w_ref = (target_b / max(denom_one, 1e-30)) * lam_inv_one

        w_prev_sub = _q0_t_apply(v_hh, w0 - w_ref)
        sig_sub = _q0_sandwich_sym(v_hh, sig_sym)
        f_sub = _q0_t_apply(v_hh, f_mat)

        # Solve reduced (N - 1)-dimensional generalized eigenproblem via Cholesky L L^T = lam_sub
        # (1 Cholesky + 1 eigh instead of 2 dense eighs; mathematically identical to 1e-14 and >2x faster)
        lam_sub_reg = 0.5 * (lam_sub + lam_sub.T)
        diag_fl = max(1e-12 * float(np.mean(np.diag(lam_sub_reg))), 1e-15)
        l_chol = np.linalg.cholesky(lam_sub_reg + diag_fl * np.eye(n - 1, dtype=float))
        # H_chol = L^(-1) sig_sub L^(-T) shares exact generalized eigenvalues mu_sub with lam_sub^(-1/2) sig_sub lam_sub^(-1/2)
        l_inv_sig = np.linalg.solve(l_chol, sig_sub)
        h_sub = np.linalg.solve(l_chol, l_inv_sig.T).T
        h_sub = 0.5 * (h_sub + h_sub.T)
        mu_sub, v_sub = np.linalg.eigh(h_sub)
        mu_sub = np.maximum(mu_sub, 1e-12)
        z_prev_sub = v_sub.T @ (l_chol.T @ w_prev_sub)
        s_sub = v_sub.T @ np.linalg.solve(l_chol, f_sub)

        z_static_sub: Optional[np.ndarray] = None
        minvar_floor_var = 0.0
        if abs(target_b) > 1e-15:
            q0_t_sig_wref = _q0_t_apply(v_hh, sig_sym @ w_ref)
            g_ref = v_sub.T @ np.linalg.solve(l_chol, q0_t_sig_wref)
            z_static_sub = -g_ref / mu_sub
            minvar_floor_var = max(0.0, float(w_ref @ sig_sym @ w_ref) - float(np.sum((g_ref * g_ref) / mu_sub)))

        eff_gamma = gamma_f
        alpha_scale = 1.0
        if target_vol is not None:
            target_var_active = max((float(target_vol) ** 2) - minvar_floor_var, 0.0)
            if v_mode == "gamma":
                eff_gamma = _calibrate_adaptive_gamma_for_target_vol(
                    gamma_f, target_var_active, mu_sub, rho_f, s_sub, phi_mat, e_vec, gamma_bounds
                )
                z_aim_sub, a_sub, tau_sub, _ = _solve_modal_aim_given_gamma(
                    eff_gamma, mu_sub, rho_f, s_sub, phi_mat, e_vec, z_static_offset=z_static_sub
                )
            else:
                z_act_sub, a_sub, tau_sub, v_act = _solve_modal_aim_given_gamma(
                    gamma_f, mu_sub, rho_f, s_sub, phi_mat, e_vec, z_static_offset=None
                )
                alpha_scale = (
                    float(np.sqrt(target_var_active / v_act))
                    if (v_act > 1e-30 and target_var_active > 0.0)
                    else 0.0
                )
                z_aim_sub = (
                    alpha_scale * z_act_sub
                    if z_static_sub is None
                    else (alpha_scale * z_act_sub + z_static_sub)
                )
        else:
            z_aim_sub, a_sub, tau_sub, _ = _solve_modal_aim_given_gamma(
                eff_gamma, mu_sub, rho_f, s_sub, phi_mat, e_vec, z_static_offset=z_static_sub
            )

        z_next_sub = (1.0 - a_sub) * z_prev_sub + a_sub * z_aim_sub
        w_aim_sub = np.linalg.solve(l_chol.T, v_sub @ z_aim_sub)
        w_next_sub = np.linalg.solve(l_chol.T, v_sub @ z_next_sub)
        w_aim_full = w_ref + _q0_apply(v_hh, w_aim_sub)
        w_next_full = w_ref + _q0_apply(v_hh, w_next_sub)

        if return_details:
            g_cont_sub = l_chol @ (v_sub * np.sqrt(a_sub)[None, :])
            g_cont_full = _q0_apply(v_hh, g_cont_sub)
            v_a_lt = ((v_sub * a_sub[None, :]) @ v_sub.T) @ l_chol.T
            a_op_sub = np.linalg.solve(l_chol.T, v_a_lt)
            a_op_full = _q0_apply(v_hh, _q0_apply(v_hh, a_op_sub.T).T)
            return DynamicGeometricStepResult(
                w_next=w_next_full,
                w_aim=w_aim_full,
                a=a_sub,
                mu=mu_sub,
                tau=tau_sub,
                eigenvectors=_q0_apply(v_hh, v_sub),
                effective_gamma=eff_gamma,
                continuation_factor=g_cont_full,
                reference_weights=w_ref,
                trade_operator=a_op_full,
                alpha_scale=alpha_scale,
            )
        return w_next_full, w_aim_full, a_sub

    # 1. Impact-whitening operator Lambda^(-1/2) and Lambda^(1/2)
    is_diag, l_sqrt, l_inv_sqrt = _impact_sqrt_ops(lam_arr)
    if is_diag:
        h_mat = (sig_sym * l_inv_sqrt[:, None]) * l_inv_sqrt[None, :]
    else:
        h_mat = l_inv_sqrt @ sig_sym @ l_inv_sqrt
    h_mat = 0.5 * (h_mat + h_mat.T)

    # 2. Exact spectral decomposition of H = Lambda^(-1/2) Sigma Lambda^(-1/2)
    mu, v_mat = np.linalg.eigh(h_mat)
    mu = np.maximum(mu, 1e-12)

    # 3. Transform state and sleeves to generalized eigen-coordinates
    if is_diag:
        z_prev = v_mat.T @ (l_sqrt * w0)
        s_mat = v_mat.T @ (l_inv_sqrt[:, None] * f_mat)
    else:
        z_prev = v_mat.T @ (l_sqrt @ w0)
        s_mat = v_mat.T @ (l_inv_sqrt @ f_mat)

    # 4. Optional O(N * K^3) target_vol control ("gamma" root-find or closed-form "alpha_scale")
    eff_gamma = gamma_f
    alpha_scale = 1.0
    if target_vol is not None:
        t_var = float(target_vol) ** 2
        if v_mode == "gamma":
            eff_gamma = _calibrate_adaptive_gamma_for_target_vol(
                gamma_f, t_var, mu, rho_f, s_mat, phi_mat, e_vec, gamma_bounds
            )
            z_aim, a_rates, tau, _ = _solve_modal_aim_given_gamma(
                eff_gamma, mu, rho_f, s_mat, phi_mat, e_vec
            )
        else:
            z_act, a_rates, tau, v_act = _solve_modal_aim_given_gamma(
                gamma_f, mu, rho_f, s_mat, phi_mat, e_vec
            )
            alpha_scale = float(np.sqrt(t_var / v_act)) if v_act > 1e-30 else 0.0
            z_aim = alpha_scale * z_act
    else:
        z_aim, a_rates, tau, _ = _solve_modal_aim_given_gamma(
            eff_gamma, mu, rho_f, s_mat, phi_mat, e_vec
        )
    z_next = (1.0 - a_rates) * z_prev + a_rates * z_aim

    # 6. Map back to physical portfolio weights
    if is_diag:
        w_aim = l_inv_sqrt * (v_mat @ z_aim)
        w_next = l_inv_sqrt * (v_mat @ z_next)
    else:
        w_aim = l_inv_sqrt @ (v_mat @ z_aim)
        w_next = l_inv_sqrt @ (v_mat @ z_next)

    if return_details:
        v_root_a = v_mat * np.sqrt(a_rates)[None, :]
        g_cont = (l_sqrt[:, None] * v_root_a) if is_diag else (l_sqrt @ v_root_a)
        v_a = (v_mat * a_rates[None, :]) @ v_mat.T
        a_op = ((v_a * l_inv_sqrt[:, None]) * l_sqrt[None, :]) if is_diag else (l_inv_sqrt @ v_a @ l_sqrt)
        return DynamicGeometricStepResult(
            w_next=w_next,
            w_aim=w_aim,
            a=a_rates,
            mu=mu,
            tau=tau,
            eigenvectors=v_mat,
            effective_gamma=eff_gamma,
            continuation_factor=g_cont,
            reference_weights=np.zeros(n, dtype=float),
            trade_operator=a_op,
            alpha_scale=alpha_scale,
        )
    return w_next, w_aim, a_rates


def critical_crossover_eigenvalue(
    kappa: float,
    gamma: float,
    phi: float,
    nu: float = 0.0,
) -> float:
    """
    Analytical correlation-eigenvalue spectral crossover ``lambda_*(phi) = ((kappa / gamma) * phi^2)^(1 / (1 - nu))``
    under the EigenLiquidity cross-impact family ``Lambda = kappa D_sigma C^nu D_sigma`` (``nu in [0, 1)``).

    Modes with ``lambda_k >> lambda_*`` obey classical Markowitz scaling ``lambda_k^(-1)``; modes with
    ``lambda_k << lambda_*`` cross over into the Kubo-Ando geometric-mean scaling ``lambda_k^(-(1 + nu) / 2)``
    (recovering Agnostic Risk Parity ``lambda_k^(-1/2)`` at ``nu = 0``). Returns ``0.0`` at ``nu = 1``
    (proportional Gârleanu-Pedersen impact, where no spectral crossover exists).
    """
    nu_f = float(nu)
    if (not np.isfinite(nu_f)) or nu_f < 0.0 or nu_f > 1.0:
        raise ValueError(f"nu must lie in [0, 1], got {nu!r}.")
    if abs(1.0 - nu_f) <= 1e-12 or float(kappa) <= 0.0 or float(phi) <= 0.0:
        return 0.0
    base = (float(kappa) / max(float(gamma), 1e-15)) * (float(phi) ** 2)
    return float(base ** (1.0 / (1.0 - nu_f)))


def stationary_spectral_gain(
    evals_corr: Union[np.ndarray, pd.Series],
    kappa: float,
    gamma: float = 5.0,
    phi: float = 0.10,
    nu: float = 0.0,
    rho: float = 0.0,
    *,
    pre_shrunk_arp: bool = False,
) -> pd.DataFrame:
    """
    Exact modal aim gain and stationary held gain ``E[w_hat_{k,t} | p_hat_{k,t}] / p_hat_{k,t}``
    across correlation eigenvalues ``lambda_k > 0`` under ``Lambda = kappa D_sigma C^nu D_sigma``
    and AR(1) decay ``phi in (0, 1]`` (Theorem 1, Sections 3 & 4).

    When ``pre_shrunk_arp=True``, evaluates the **Double-Regularization Trap**: pre-shrinking signals by
    static ARP ``C^(-1/2)`` (equivalent to implied alpha ``C^(+1/2) p_t``) before running diagonal-cost
    GP multiplies both gains by ``lambda_k^(+1/2)``, inverting low-eigenvalue stat-arb holdings to ``-> 0``.
    """
    lam = np.asarray(evals_corr, dtype=float).ravel()
    if np.any(~np.isfinite(lam)) or np.any(lam <= 0.0):
        raise ValueError("evals_corr must contain strictly positive finite correlation eigenvalues.")
    kappa_f = float(kappa)
    gamma_f = float(gamma)
    phi_f = float(phi)
    nu_f = float(nu)
    rho_f = float(rho)
    if kappa_f <= 0.0 or gamma_f <= 0.0 or phi_f < 0.0 or not (0.0 <= nu_f <= 1.0):
        raise ValueError("Require kappa > 0, gamma > 0, phi >= 0, and nu in [0, 1].")

    mu = (lam ** (1.0 - nu_f)) / kappa_f
    chi = gamma_f * mu
    a = np.asarray(riccati_trading_rate(chi, rho=rho_f), dtype=float)
    beta = 1.0 - rho_f

    # Exact single-mode aim gain in volatility-normalized coordinates:
    # z_k = sqrt(kappa) lambda_k^(nu/2) w_hat_k, s_k = kappa^(-1/2) lambda_k^(-nu/2) p_hat_k
    # => w_hat_k^aim / p_hat_k = 1 / (kappa * lambda_k^nu * (gamma * mu_k + beta * phi * a_k))
    #                          = 1 / (gamma * lambda_k + beta * phi * kappa * lambda_k^nu * a_k)
    aim_gain = 1.0 / (gamma_f * lam + beta * phi_f * kappa_f * (lam ** nu_f) * a)
    # Stationary AR(1) filter attenuation E[z_{k,t} | z_{k,t}^aim]: sum_{j>=0} (1-a)^j a (1-phi)^j = a / (a + phi*(1-a))
    filter_transfer = a / np.maximum(a + phi_f * (1.0 - a), 1e-30)
    held_expectation_gain = aim_gain * filter_transfer
    # Quadratic value-relevant gain G_held(lambda_k) from Section 4 when rho -> 0
    quadratic_held_gain = (1.0 / (gamma_f * lam)) * (filter_transfer ** 2)

    if pre_shrunk_arp:
        arp_factor = np.sqrt(lam)
        aim_gain = aim_gain * arp_factor
        held_expectation_gain = held_expectation_gain * arp_factor
        quadratic_held_gain = quadratic_held_gain * lam

    idx = evals_corr.index if isinstance(evals_corr, pd.Series) else pd.RangeIndex(len(lam))
    return pd.DataFrame(
        {
            "eigenvalue": lam,
            "generalized_mu": mu,
            "trade_rate": a,
            "aim_gain": aim_gain,
            "held_gain": held_expectation_gain,
            "quadratic_held_gain": quadratic_held_gain,
        },
        index=idx,
    )


def almgren_chriss_impact_diagonal(
    volatility: Union[np.ndarray, pd.Series],
    adv_dollars: Union[np.ndarray, pd.Series],
    *,
    base_kappa: float = 5.0,
    power_adv: float = 1.0,
    min_adv_multiple: float = 0.05,
    max_adv_multiple: float = 50.0,
) -> Union[np.ndarray, pd.Series]:
    """
    Causal stock-specific quadratic market-impact diagonal ``eta_i = base_kappa * sigma_i^2 * (median(ADV) / ADV_i)^p``.

    Models dealer inventory-variance & order-book illiquidity friction ``(1 / 2) * sum_i eta_i (dw_i)^2``
    with median stock cost matched to ``base_kappa * sigma_i^2`` so ``Lambda = diag(eta)`` can be compared
    on identical average friction scale against proportional cost ``kappa * Sigma`` and homogeneous
    diagonal cost ``kappa * D_sigma^2``.
    """
    if float(base_kappa) <= 0.0 or not np.isfinite(float(base_kappa)):
        raise ValueError(f"base_kappa must be finite and > 0, got {base_kappa!r}.")
    is_ser = isinstance(volatility, pd.Series) or isinstance(adv_dollars, pd.Series)
    idx = volatility.index if isinstance(volatility, pd.Series) else (adv_dollars.index if isinstance(adv_dollars, pd.Series) else None)

    vol_arr = np.asarray(volatility, dtype=float).ravel()
    if isinstance(adv_dollars, pd.Series) and idx is not None:
        adv_arr = adv_dollars.reindex(idx).to_numpy(dtype=float).ravel()
    else:
        adv_arr = np.asarray(adv_dollars, dtype=float).ravel()
    if vol_arr.shape != adv_arr.shape or vol_arr.size == 0:
        raise ValueError("volatility and adv_dollars must have identical non-empty 1-D length.")

    fin_v = np.isfinite(vol_arr) & (vol_arr > 0.0)
    med_v = float(np.median(vol_arr[fin_v])) if np.any(fin_v) else 0.02
    v_clean = np.where(fin_v, vol_arr, med_v)

    fin_a = np.isfinite(adv_arr) & (adv_arr > 0.0)
    med_a = float(np.median(adv_arr[fin_a])) if np.any(fin_a) else 1.0
    a_clean = np.where(fin_a, adv_arr, med_a)

    rel_illiquidity = np.clip(med_a / np.maximum(a_clean, 1e-18), float(min_adv_multiple), float(max_adv_multiple))
    eta = float(base_kappa) * (v_clean * v_clean) * (rel_illiquidity ** float(power_adv))
    return pd.Series(eta, index=idx, name="impact_diagonal") if (is_ser and idx is not None) else eta


def aum_calibrated_impact_diagonal(
    step_volatility: Union[np.ndarray, pd.Series],
    adv_dollars: Union[np.ndarray, pd.Series],
    *,
    nav_dollars: float = 100_000_000.0,
    bars_per_step: float = 1.0,
    spread_kappa: float = 10.0,
    impact_coeff: float = 0.75,
    min_impact: float = 1e-6,
    max_impact: float = 50.0,
) -> Union[np.ndarray, pd.Series]:
    """
    AUM-calibrated physical quadratic market-impact diagonal combining a risk-proportional spread/inventory
    floor with dollar Almgren-Chriss order-book participation impact:

        ``Lambda_i(NAV) = spread_kappa * sigma_{i,step}^2 + impact_coeff * sigma_{i,daily} * (NAV / (bars_per_step * ADV_i))``

    At small-to-moderate AUM in liquid large caps (e.g., ``$1M-$250M`` in S&P 500), ``Lambda_i(NAV)`` stays
    close to ``spread_kappa * sigma_{i,step}^2`` (preventing artificial mega-cap churn and preserving mid-cap
    alpha), while transitioning endogenously toward ``1 / ADV_i`` liquidity-weighted ARP as ``NAV`` scales
    into the billions or when trading small/mid-cap universes where quadratic market impact rivals spreads.
    """
    nav_f = float(nav_dollars)
    bars_f = max(float(bars_per_step), 1e-6)
    sk_f = float(spread_kappa)
    ic_f = float(impact_coeff)
    if (not np.isfinite(nav_f)) or nav_f < 0.0:
        raise ValueError(f"nav_dollars must be finite and >= 0, got {nav_dollars!r}.")
    if (not np.isfinite(sk_f)) or sk_f < 0.0:
        raise ValueError(f"spread_kappa must be finite and >= 0, got {spread_kappa!r}.")
    if (not np.isfinite(ic_f)) or ic_f < 0.0:
        raise ValueError(f"impact_coeff must be finite and >= 0, got {impact_coeff!r}.")
    if sk_f == 0.0 and (ic_f == 0.0 or nav_f == 0.0):
        raise ValueError("Require spread_kappa > 0 or (impact_coeff > 0 and nav_dollars > 0) for SPD impact.")

    is_ser = isinstance(step_volatility, pd.Series) or isinstance(adv_dollars, pd.Series)
    idx = (
        step_volatility.index
        if isinstance(step_volatility, pd.Series)
        else (adv_dollars.index if isinstance(adv_dollars, pd.Series) else None)
    )
    vol_arr = np.asarray(step_volatility, dtype=float).ravel()
    if isinstance(adv_dollars, pd.Series) and idx is not None:
        adv_arr = adv_dollars.reindex(idx).to_numpy(dtype=float).ravel()
    else:
        adv_arr = np.asarray(adv_dollars, dtype=float).ravel()
    if vol_arr.shape != adv_arr.shape or vol_arr.size == 0:
        raise ValueError("step_volatility and adv_dollars must have identical non-empty 1-D length.")

    fin_v = np.isfinite(vol_arr) & (vol_arr > 0.0)
    med_v = float(np.median(vol_arr[fin_v])) if np.any(fin_v) else 0.02
    v_step = np.where(fin_v, vol_arr, med_v)
    v_daily = v_step / np.sqrt(bars_f)

    fin_a = np.isfinite(adv_arr) & (adv_arr > 0.0)
    med_a = float(np.median(adv_arr[fin_a])) if np.any(fin_a) else 1e7
    a_clean = np.maximum(np.where(fin_a, adv_arr, med_a), 1e3)

    floor_term = sk_f * (v_step * v_step)
    phys_term = ic_f * v_daily * (nav_f / (bars_f * a_clean))
    eta = np.clip(floor_term + phys_term, float(min_impact), float(max_impact))
    return pd.Series(eta, index=idx, name="aum_impact_diagonal") if (is_ser and idx is not None) else eta

