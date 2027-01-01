"""
Random Matrix Theory (RMT) Rotationally Invariant Estimators (RIE) for Covariance and
Asymmetric Cross-Covariance Matrices (Capital Fund Management / Bouchaud-Potters).

References
----------
* Bun, J., Bouchaud, J.-P., & Potters, M. (2016/2017).
  "Cleaning large correlation matrices: tools from random matrix theory."
  *Physics Reports*, 666, 1-109.
* Benaych-Georges, F., Bouchaud, J.-P., & Potters, M. (2023).
  "Optimal cleaning for singular values of cross-covariance matrices."
  *Annals of Applied Probability*, 33(2), 1295-1326.
* Manolakis, D., & Bongiorno, C. (2026).
  "Cleaning high-dimensional covariance and cross-covariance matrices."
  *arXiv:2601.07687*.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional, Tuple, Union

import numpy as np
import pandas as pd

__all__ = [
    "BBPCrossCleanResult",
    "bbp_singular_value_edge",
    "bbp_clean_cross_covariance",
    "bbp_clean_subspace_cross_covariance",
    "rie_correlation",
    "rie_covariance",
    "structured_characteristic_rie_covariance",
]


@dataclass(frozen=True)
class BBPCrossCleanResult:
    """Result of :func:`bbp_clean_cross_covariance`."""

    cleaned: Union[np.ndarray, pd.DataFrame]
    raw_singular_values: np.ndarray
    cleaned_singular_values: np.ndarray
    bulk_edge: float
    noise_scale: float
    n_retained: int


def bbp_singular_value_edge(q1: float, q2: float, noise_scale: float = 1.0) -> float:
    """
    Exact free-probability upper bulk singular-value edge ``s_+(q1, q2)`` of an empirical
    cross-covariance matrix ``(1 / T) Y' X`` formed from two independent white-noise matrices
    ``Y`` (``T x N1``) and ``X`` (``T x N2``) with aspect ratios ``q1 = N1 / T`` and
    ``q2 = N2 / T`` (Benaych-Georges, Bouchaud & Potters 2023).

    Derived from the Voiculescu S-transform of the dual free multiplicative product
    ``S_{AB}(z) = 1 / ((q1 + z)(q2 + z))``: the unique positive root ``z* in (0, sqrt(q1 * q2))``
    of ``2 z^3 + (1 + q1 + q2) z^2 - q1 q2 = 0`` yields
        ``lambda_+(q1, q2) = (1 + z*)(q1 + z*)(q2 + z*) / z*``,
        ``s_+(q1, q2) = noise_scale * sqrt(lambda_+(q1, q2))``.

    Exact Analytical Limits Verified
    --------------------------------
    * ``q1, q2 -> 0``: ``s_+(q1, q2) -> sqrt(q1) + sqrt(q2)`` (Marchenko-Pastur sum).
    * ``q1 = q2 = 1``: ``z* = 1/2``, ``lambda_+ = 27 / 4``, ``s_+ = 3 * sqrt(3) / 2`` (Fuss-Catalan).
    * ``q2 -> inf``: ``s_+(q1, q2) -> sqrt(q2) * (1 + sqrt(q1))``.
    """
    c1 = float(q1)
    c2 = float(q2)
    scale = float(noise_scale)
    if (not np.isfinite(c1)) or (not np.isfinite(c2)) or c1 < 0.0 or c2 < 0.0:
        raise ValueError(f"q1 and q2 must be finite and >= 0, got q1={q1!r}, q2={q2!r}.")
    if (not np.isfinite(scale)) or scale < 0.0:
        raise ValueError(f"noise_scale must be finite and >= 0, got {noise_scale!r}.")
    if c1 <= 1e-18 or c2 <= 1e-18 or scale <= 0.0:
        return 0.0

    prod = c1 * c2
    a_coef = 1.0 + c1 + c2
    # Strictly convex monotonically increasing cubic on z > 0 with root in (0, sqrt(c1 * c2))
    z = float(np.sqrt(prod / a_coef))
    if z <= 0.0:
        z = 1e-12
    for _ in range(16):
        f_val = 2.0 * (z ** 3) + a_coef * (z ** 2) - prod
        df_val = 6.0 * (z ** 2) + 2.0 * a_coef * z
        if df_val <= 1e-30:
            break
        step = f_val / df_val
        z_next = max(z - step, 1e-15)
        if abs(z_next - z) <= 1e-14 * max(z_next, 1e-12):
            z = z_next
            break
        z = z_next

    lam_plus = ((1.0 + z) * (c1 + z) * (c2 + z)) / z
    return float(scale * np.sqrt(max(lam_plus, 0.0)))


@lru_cache(maxsize=512)
def _white_cross_quantile(q1: float, q2: float, prob: float = 0.5, grid: int = 4096) -> float:
    """
    Quantile ``prob`` of the non-zero singular values of ``(1 / T) Y' X`` for independent white ``Y`` and ``X`` of unit
    variance, in the limit of large matrices.

    The squared singular values ``lambda`` follow the free product whose S-transform :func:`bbp_singular_value_edge`
    already uses. For each ``lambda`` the function ``psi`` solves the cubic ``(1 + psi)(q1 + psi)(q2 + psi) = lambda psi``
    and the density is ``|Im psi| / (pi lambda)`` on ``(0, lambda_+)``. That density has mass ``min(1, q1, q2)`` among
    ``T`` values, which are the ``min(T, N1, N2)`` singular values that are not zero. It is integrated on a grid that
    is finer near zero, where the density is steep when a side has as many series as there are observations.
    """
    edge = bbp_singular_value_edge(q1, q2)
    if edge <= 0.0:
        return 0.0
    u = (np.arange(int(grid)) + 0.5) / float(grid)
    s = edge * u ** 2
    lam = s ** 2
    a = 1.0 + q1 + q2
    b = q1 + q2 + q1 * q2 - lam
    p_coef = b - a * a / 3.0
    q_coef = 2.0 * a ** 3 / 27.0 - a * b / 3.0 + q1 * q2
    disc = (q_coef / 2.0) ** 2 + (p_coef / 3.0) ** 3
    root = np.sqrt(np.clip(disc, 0.0, None))
    imag = (np.sqrt(3.0) / 2.0) * np.abs(np.cbrt(-q_coef / 2.0 + root) - np.cbrt(-q_coef / 2.0 - root))
    # Density in s is 2 s times the density in lambda, and ds is 2 edge u du: the constants cancel in the ratio.
    weight = np.where(disc > 0.0, imag / lam * s * u, 0.0)
    total = float(weight.sum())
    if not np.isfinite(total) or total <= 0.0:
        return 0.0
    return float(np.interp(float(prob), np.cumsum(weight) / total, s))


def _estimate_cross_noise_scale(singular_values: np.ndarray, q1: float, q2: float) -> float:
    """
    Noise scale ``sigma_Y * sigma_X``: the median of the non-zero singular values over the median of the white-noise law.

    The median reads the bulk, so a true mode moves it only by its share of the number of values, whatever its size
    (the rule of Gavish and Donoho 2014 for a single matrix, with the law of a cross-covariance in place of the
    Marchenko-Pastur law). On white noise the estimate reads 0.99 to 1.01 on average with 20 or more series a side,
    with a spread of 1% to 2% at 100 series a side and 7% at 20; it reads 2% low at 10 by 10 and 4% low at 5 by 5.
    With a quarter of the values true modes it reads 10% to 25% high.

    Two rules stood here before. The first also took the median, against a ratio of median to edge interpolated between
    three known cases: on white noise it read from 45% too low to 9% too high with the shape (11% to 37% too low on
    square problems with ``N / T`` between 0.2 and 1.2, where it kept 1 to 29 modes of pure noise in every sample). The
    second took the second moment of all the values, which is unbiased on noise and counts the true modes as noise:
    a mode was kept only if it held more than about ``4 / N`` of the sum of squares, so three modes in a 10 by 10
    matrix were lost, and more so the longer the sample.
    """
    sv = np.asarray(singular_values, dtype=float)
    sv = np.sort(sv[np.isfinite(sv)])[::-1]
    q_min = min(float(q1), float(q2))
    if sv.size == 0 or q_min <= 1e-18 or sv[0] <= 0.0:
        return 1.0
    # (1 / T) Y'X has rank T at most: with more series than observations on both sides the values past it are zero
    # and stand outside the law. ``sv.size / q_min`` is T.
    rank = int(min(sv.size, max(np.floor(sv.size / q_min + 1e-9), 1.0)))
    reference = _white_cross_quantile(float(q1), float(q2))
    edge = bbp_singular_value_edge(q1, q2)
    if reference <= 0.0 or edge <= 0.0:
        return 1.0
    # A matrix of exact low rank has a median of zero: the floor keeps rounding error below the edge and no more.
    return max(float(np.median(sv[:rank])) / reference, 1e-10 * float(sv[0]) / edge, 1e-300)


def bbp_clean_cross_covariance(
    cross_cov: Any,
    n_obs: int,
    *,
    noise_scale: Optional[float] = None,
    mode: str = "optimal",
    max_rank: Optional[int] = None,
) -> BBPCrossCleanResult:
    """
    Clean an empirical ``N1 x N2`` cross-covariance or cross-predictability matrix
    ``Pi_hat = (1 / T) Y' X`` via Benaych-Georges, Bouchaud & Potters (2023) rotational-invariant
    singular-value shrinkage.

    Parameters
    ----------
    cross_cov : 2-D array or pd.DataFrame of shape (N1, N2)
        Sample cross-covariance / cross-correlation matrix ``(1 / T) Y' X``.
    n_obs : int
        Effective sample size ``T >= 2``.
    noise_scale : float, optional
        Product of marginal noise standard deviations ``sigma_Y * sigma_X``. Pass ``1.0`` for a cross-correlation
        matrix of series standardised in the sample, or the product of the root-mean-square standard deviations of
        the two sides for raw series, whenever they are known. When ``None`` (default), it is estimated from the
        median of the singular values against the median of the exact white-noise law
        (:func:`_estimate_cross_noise_scale`), which reads 1.00 on white noise and rises with the number of true
        modes, not with their size: with a quarter of the values true modes it reads 10% to 25% high and the weakest
        are lost.
    mode : {"optimal", "hard"}, default "optimal"
        ``"optimal"`` shrinks a singular value above the edge to ``s_k * max(0, 1 - (s_+ / s_k)^2)``, a simple
        continuous rule that vanishes at the edge (not the estimator that is optimal in Frobenius norm);
        ``"hard"`` keeps it as it is.
    max_rank : int, optional
        Optional cap on the number of retained super-critical singular modes.

    Notes
    -----
    The edge is that of white noise: independent observations, one variance for all the series of a side, and series
    that are uncorrelated with each other inside each side. Standardise each series in the sample before forming the
    matrix. What passes the edge without any link between the two sides (share of samples of pure noise that keep a
    mode with the default noise scale, 20 to 300 series a side):

    * White Gaussian noise: 12% to 25%, from the spread of the largest value and of the estimated scale (7% to 16%
      with the true scale). ``"optimal"`` shrinks such a value to almost nothing; ``"hard"`` keeps it.
    * Raw series of unequal variances (standard deviations spread by a factor of 1.6 either way): every sample, 4 to
      22 modes on average. The median then reads 25% to 42% below the root-mean-square scale; with that scale
      given, 1 to 6 modes still pass.
    * Fat tails: Student-t(4) entries in 39% to 91%, rising with the number of series per observation. Dividing by a
      volatility forecast does not change it; standardising each series in the sample brings it back to the Gaussian
      rate.
    * A volatility common to the series of one side, with a log standard deviation of 0.5: half of the samples at 20
      series a side, every sample at 100 or more (a quarter to all of them with 0.25). Standardising in the sample
      does nothing for it; dividing each series by a volatility forecast first is the remedy. Returns need both steps.
    * A common factor inside one side gives one mode two to three times the edge in every sample, and two modes when
      both sides have one, with no lead-lag at all. Remove the common factors or whiten each side first
      (:func:`bbp_clean_subspace_cross_covariance` whitens on its compressed path only).

    The default scale needs the bulk of the values to be noise: when half of them or more are true modes, the median
    reads the modes and none is kept. A matrix of exact low rank is returned as it is.
    """
    if int(n_obs) < 2:
        raise ValueError(f"n_obs must be >= 2, got {n_obs!r}.")
    clean_mode = str(mode).lower().strip()
    if clean_mode not in {"optimal", "hard"}:
        raise ValueError(f"mode must be 'optimal' or 'hard', got {mode!r}.")

    is_df = isinstance(cross_cov, pd.DataFrame)
    row_idx = cross_cov.index if is_df else None
    col_idx = cross_cov.columns if is_df else None
    mat = np.asarray(cross_cov, dtype=float)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"cross_cov must be a non-empty 2-D matrix, got shape {mat.shape}.")
    mat_clean = np.where(np.isfinite(mat), mat, 0.0)

    n1, n2 = mat_clean.shape
    t_eff = float(n_obs)
    q1, q2 = float(n1) / t_eff, float(n2) / t_eff

    u, sv, vt = np.linalg.svd(mat_clean, full_matrices=False)
    est_scale = (
        _estimate_cross_noise_scale(sv, q1, q2)
        if noise_scale is None
        else max(float(noise_scale), 0.0)
    )
    edge = bbp_singular_value_edge(q1, q2, noise_scale=est_scale)

    above = sv > edge
    if clean_mode == "optimal":
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio2 = np.where(above & (sv > 1e-30), (edge / np.maximum(sv, 1e-30)) ** 2, 1.0)
            sv_shrunk = np.where(above, sv * np.maximum(1.0 - ratio2, 0.0), 0.0)
    else:
        sv_shrunk = np.where(above, sv, 0.0)

    if max_rank is not None:
        k_cap = max(int(max_rank), 0)
        if k_cap < len(sv_shrunk):
            sv_shrunk = sv_shrunk.copy()
            sv_shrunk[k_cap:] = 0.0

    n_ret = int(np.sum(sv_shrunk > 0.0))
    if n_ret > 0:
        reconstructed = (u[:, :n_ret] * sv_shrunk[:n_ret][None, :]) @ vt[:n_ret, :]
    else:
        reconstructed = np.zeros_like(mat_clean)

    out_obj: Union[np.ndarray, pd.DataFrame] = (
        pd.DataFrame(reconstructed, index=row_idx, columns=col_idx) if is_df else reconstructed
    )
    return BBPCrossCleanResult(
        cleaned=out_obj,
        raw_singular_values=sv,
        cleaned_singular_values=sv_shrunk,
        bulk_edge=float(edge),
        noise_scale=float(est_scale),
        n_retained=n_ret,
    )


def bbp_clean_subspace_cross_covariance(
    x_past: Any,
    y_next: Any,
    *,
    basis: Optional[Any] = None,
    max_subspace_dim: int = 20,
    max_aspect_ratio: float = 0.15,
    mode: str = "optimal",
    max_rank: Optional[int] = None,
) -> BBPCrossCleanResult:
    """
    Subspace-compressed BBP cross-covariance cleaning for high-dimensional panels where ``N / T`` is large.

    On raw ``N x N`` equity panels (e.g. ``N = 500, T = 252 => q = 1.98``), the BBP phase-transition
    threshold ``sigma_crit = sqrt(N / T) ~= 1.41`` requires an unrealistic single-day residual RMS IC
    above ``1 / sqrt(T) ~= 0.063``, shrinking realistic lead-lag modes to exact zero. Projecting returns
    onto ``K <= min(max_subspace_dim, floor(max_aspect_ratio * T))`` orthonormal basis portfolios
    ``Q_K`` (``N x K``) constructed *strictly* from ``basis`` or from ``x_past`` alone (never peeking at
    ``y_next``, so null independence is preserved without selection bias) lowers the effective aspect
    ratio to ``q_K = K / T <= max_aspect_ratio`` before applying :func:`bbp_clean_cross_covariance` and
    lifting the cleaned operator back to ``Q_K @ Pi_{K, BBP} @ Q_K.T``.

    Parameters
    ----------
    x_past : 2-D array or pd.DataFrame of shape (T, N)
        Lagged predictor / return matrix (rows = observations, columns = assets).
    y_next : 2-D array or pd.DataFrame of shape (T, N)
        Forward target return matrix aligned row-by-row with ``x_past``.
    basis : 2-D array or pd.DataFrame of shape (N, K), optional
        Exogenous structural basis (e.g. 13F embeddings, characteristics, or industry dummies). When
        ``None``, uses the top-``K`` right singular vectors of ``x_past`` (measurable strictly w.r.t.
        ``x_past`` so independent ``y_next`` obeys the exact ``K x K`` Marchenko-Pastur/BBP null).
    max_subspace_dim : int, default 20
        Maximum basis dimension ``K``.
    max_aspect_ratio : float, default 0.15
        Target ceiling on ``q_K = K / T`` when ``N / T > max_aspect_ratio``.
    mode : {"optimal", "hard"}, default "optimal"
        BBP singular-value shrinkage mode.
    max_rank : int, optional
        Optional cap on retained singular modes inside the ``K x K`` subspace.

    Returns
    -------
    BBPCrossCleanResult
        ``cleaned`` has shape ``(N, N)`` representing ``(1 / T) x_past.T @ y_next`` after subspace BBP
        cleaning (matching row = predictor asset ``i``, col = target asset ``j``).
    """
    is_df = isinstance(x_past, pd.DataFrame) or isinstance(y_next, pd.DataFrame)
    labels = (
        x_past.columns
        if isinstance(x_past, pd.DataFrame)
        else (y_next.columns if isinstance(y_next, pd.DataFrame) else None)
    )
    x_arr = np.where(np.isfinite(np.asarray(x_past, dtype=float)), np.asarray(x_past, dtype=float), 0.0)
    y_arr = np.where(np.isfinite(np.asarray(y_next, dtype=float)), np.asarray(y_next, dtype=float), 0.0)
    if x_arr.ndim != 2 or y_arr.ndim != 2 or x_arr.shape != y_arr.shape:
        raise ValueError(f"x_past and y_next must be 2-D matrices of identical (T, N) shape; got {x_arr.shape} vs {y_arr.shape}.")
    t_obs, n_assets = x_arr.shape
    if t_obs < 4 or n_assets < 2:
        raise ValueError(f"Requires T >= 4 and N >= 2, got T={t_obs}, N={n_assets}.")

    # Standardize columns of x_past and y_next to zero mean
    xc = x_arr - x_arr.mean(axis=0, keepdims=True)
    yc = y_arr - y_arr.mean(axis=0, keepdims=True)

    k_budget = min(
        int(max_subspace_dim),
        n_assets,
        max(2, int(np.floor(max(float(max_aspect_ratio), 0.02) * float(t_obs)))),
    )

    # When N is already small enough relative to T and no explicit basis is given, clean directly in N x N
    if basis is None and (float(n_assets) / float(t_obs)) <= float(max_aspect_ratio) and n_assets <= int(max_subspace_dim):
        sx = np.where(xc.std(axis=0) > 1e-12, xc.std(axis=0), 1.0)
        sy = np.where(yc.std(axis=0) > 1e-12, yc.std(axis=0), 1.0)
        cross_direct = ((xc / sx[None, :]).T @ (yc / sy[None, :])) / float(t_obs)
        if is_df and labels is not None:
            cross_direct = pd.DataFrame(cross_direct, index=labels, columns=labels)
        return bbp_clean_cross_covariance(cross_direct, n_obs=t_obs, noise_scale=1.0, mode=mode, max_rank=max_rank)

    t_df = max(t_obs - 1, 2)
    sx_col = xc.std(axis=0, ddof=1)
    sy_col = yc.std(axis=0, ddof=1)
    xc_std = np.where(sx_col[None, :] > 1e-12, xc / np.maximum(sx_col[None, :], 1e-12), 0.0)
    yc_std = np.where(sy_col[None, :] > 1e-12, yc / np.maximum(sy_col[None, :], 1e-12), 0.0)

    if basis is not None:
        b_arr = np.where(np.isfinite(np.asarray(basis, dtype=float)), np.asarray(basis, dtype=float), 0.0)
        if b_arr.ndim != 2 or b_arr.shape[0] != n_assets:
            raise ValueError(f"basis must have shape ({n_assets}, K), got {b_arr.shape}.")
        u_b, s_b, _ = np.linalg.svd(b_arr, full_matrices=False)
        keep_b = s_b > 1e-10 * max(float(s_b[0]) if s_b.size else 0.0, 1e-30)
        q_basis = u_b[:, keep_b][:, :k_budget]
    else:
        _, s_x, vt_x = np.linalg.svd(xc_std, full_matrices=False)
        keep_x = s_x > 1e-10 * max(float(s_x[0]) if s_x.size else 0.0, 1e-30)
        q_basis = vt_x[keep_x, :][:k_budget, :].T  # (N, K), measurable strictly w.r.t. x_past

    k_eff = int(q_basis.shape[1])
    if k_eff < 2:
        zeros = np.zeros((n_assets, n_assets), dtype=float)
        out_z: Union[np.ndarray, pd.DataFrame] = pd.DataFrame(zeros, index=labels, columns=labels) if (is_df and labels is not None) else zeros
        return BBPCrossCleanResult(out_z, np.zeros(0), np.zeros(0), 0.0, 1.0, 0)

    ux = xc_std @ q_basis  # (T, K)
    uy = yc_std @ q_basis  # (T, K)

    def _zca_whiten_and_cov_sqrt(u_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
        cov_u = (u_mat.T @ u_mat) / float(t_df)
        cov_u = 0.5 * (cov_u + cov_u.T)
        ev_u, vec_u = np.linalg.eigh(cov_u)
        ev_max = float(np.max(ev_u)) if ev_u.size else 0.0
        if ev_max <= 1e-24:
            return np.zeros_like(u_mat), np.eye(u_mat.shape[1], dtype=float), 0
        keep_u = ev_u > (1e-10 * ev_max)
        if not np.any(keep_u):
            return np.zeros_like(u_mat), np.eye(u_mat.shape[1], dtype=float), 0
        v_pos = vec_u[:, keep_u]
        ev_pos = ev_u[keep_u]
        root_ev = np.sqrt(ev_pos)
        inv_root = 1.0 / root_ev
        w_zca = (v_pos * inv_root[None, :]) @ v_pos.T
        cov_sqrt = (v_pos * root_ev[None, :]) @ v_pos.T
        return u_mat @ w_zca, cov_sqrt, int(ev_pos.size)

    # Full K x K symmetric ZCA / Mahalanobis whitening turns (ux_std, uy_std) / sqrt(T - 1) into
    # two orthonormal Stiefel frames (Canonical Correlation Analysis), eliminating off-diagonal factor
    # correlations on arbitrary exogenous bases (e.g., 13F or sector clusters).
    ux_std, cov_sqrt_x, rx = _zca_whiten_and_cov_sqrt(ux)
    uy_std, cov_sqrt_y, ry = _zca_whiten_and_cov_sqrt(uy)

    cross_k = (ux_std.T @ uy_std) / float(t_df)
    # Exact Wachter (1980) / BBP (2017, Eq. 4.35) MANOVA/CCA upper singular-value edge for ZCA-whitened frames
    p1 = min(float(max(rx, 1)) / float(t_df), 0.499)
    p2 = min(float(max(ry, 1)) / float(t_df), 0.499)
    wachter_edge = float(np.sqrt(p1 * (1.0 - p2)) + np.sqrt(p2 * (1.0 - p1)))
    # Johnstone (2008, AoS) 99.5% Tracy-Widom F_1 cube-root guard 1.25 * (K * T)^(-1/3) around Wachter CCA edge
    tw_pad = 1.0 + 1.25 / float((max(k_eff, 2) * max(t_df, 4)) ** (1.0 / 3.0))
    q_sub = float(k_eff) / float(t_df)
    mp_unit_edge = max(bbp_singular_value_edge(q_sub, q_sub, noise_scale=1.0), 1e-12)
    cca_scale = min(wachter_edge * tw_pad, 0.999) / mp_unit_edge
    res_k = bbp_clean_cross_covariance(cross_k, n_obs=t_df, noise_scale=cca_scale, mode=mode, max_rank=max_rank)
    if res_k.n_retained > 0:
        # Exact algebraic unwhitening: cov_sqrt_x @ R_clean @ cov_sqrt_y recovers the cleaned subspace cross-covariance
        # (and minimum-MSE conditional expectation slope after Sigma_{U_X}^(-1)) without extra (1 - rho^2)^(-1/2) inflation.
        unwhitened_k = cov_sqrt_x @ np.asarray(res_k.cleaned, dtype=float) @ cov_sqrt_y
        lifted = q_basis @ unwhitened_k @ q_basis.T
    else:
        lifted = np.zeros((n_assets, n_assets), dtype=float)

    out_lifted: Union[np.ndarray, pd.DataFrame] = (
        pd.DataFrame(lifted, index=labels, columns=labels) if (is_df and labels is not None) else lifted
    )
    return BBPCrossCleanResult(
        cleaned=out_lifted,
        raw_singular_values=res_k.raw_singular_values,
        cleaned_singular_values=res_k.cleaned_singular_values,
        bulk_edge=res_k.bulk_edge,
        noise_scale=res_k.noise_scale,
        n_retained=res_k.n_retained,
    )


def _pav_isotonic_increasing(values: np.ndarray) -> np.ndarray:
    """Pool-Adjacent-Violators (PAV) monotonic non-decreasing projection in ``O(M)`` operations."""
    if values.size <= 1:
        return values.copy()
    blocks: list[list[float]] = []
    for val in values:
        v_f = float(val)
        blocks.append([v_f, 1.0])
        while len(blocks) >= 2 and blocks[-2][0] > blocks[-1][0]:
            b_prev = blocks[-2]
            b_curr = blocks.pop()
            w_tot = b_prev[1] + b_curr[1]
            b_prev[0] = (b_prev[0] * b_prev[1] + b_curr[0] * b_curr[1]) / w_tot
            b_prev[1] = w_tot
    return np.concatenate([np.full(int(cnt), avg, dtype=float) for avg, cnt in blocks])


def rie_correlation(
    corr_or_returns: Any,
    n_obs: Optional[int] = None,
    *,
    is_returns: bool = False,
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Bun-Bouchaud-Potters (2016/2017) & Ledoit-Wolf (2020) Analytical Nonlinear Rotationally Invariant
    Estimator (RIE) for cleaning a large ``N x N`` sample correlation matrix across both non-singular
    (``q = N / T < 1``) and singular (``q = N / T >= 1``) regimes.

    Uses the companion Stieltjes transform ``m_tilde(z_i)`` over positive eigenvalues at Ledoit & Wolf
    (2020, *Annals of Statistics*, Eq. 2.11-2.12) scale-proportional bandwidth ``z_i = lambda_i (1 + i h)``
    (``h = m_+^(-0.35)``) with Pool-Adjacent-Violators isotonic ordering, analytical nullspace shrinkage
    ``xi_0 = 1 / ((q - 1) m_tilde(0))`` on singular zero modes (``q > 1``), and ``O(1 / T)`` Inverse-Wishart
    finite-sample prior regularization (Bun, Bouchaud & Potters 2017, Eq. 5.18).

    Parameters
    ----------
    corr_or_returns : 2-D array or pd.DataFrame
        Sample correlation matrix ``(N x N)`` when ``is_returns=False`` (requires ``n_obs``), or
        return panel ``(T x N)`` when ``is_returns=True``.
    n_obs : int, optional
        Effective number of observations ``T`` when ``is_returns=False``.
    is_returns : bool, default False
        Whether ``corr_or_returns`` is a ``(T x N)`` return matrix.
    """
    is_df = isinstance(corr_or_returns, pd.DataFrame)
    if is_returns:
        arr = np.asarray(corr_or_returns, dtype=float)
        if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 1:
            raise ValueError("Return matrix must be 2-D with at least 3 rows and 1 column.")
        labels = corr_or_returns.columns if is_df else None
        t_eff = int(arr.shape[0])
        xc = np.where(np.isfinite(arr), arr, 0.0)
        xc = xc - np.mean(xc, axis=0, keepdims=True)
        stds = np.std(xc, axis=0, ddof=1)
        safe_stds = np.where(stds > 1e-15, stds, 1.0)
        z_mat = xc / safe_stds[None, :]
        c_mat = (z_mat.T @ z_mat) / float(max(t_eff - 1, 1))
        np.fill_diagonal(c_mat, 1.0)
    else:
        if n_obs is None or int(n_obs) < 2:
            raise ValueError("n_obs >= 2 is required when passing a correlation matrix.")
        t_eff = int(n_obs)
        labels = corr_or_returns.index if is_df else None
        c_mat = np.asarray(corr_or_returns, dtype=float)
        if c_mat.ndim != 2 or c_mat.shape[0] != c_mat.shape[1]:
            raise ValueError("Correlation matrix must be square 2-D.")

    n = int(c_mat.shape[0])
    if n <= 1:
        one = np.ones((n, n), dtype=float)
        return pd.DataFrame(one, index=labels, columns=labels) if (is_df and labels is not None) else one

    sym = 0.5 * (c_mat + c_mat.T)
    diag_s = np.sqrt(np.maximum(np.diag(sym), 1e-15))
    sym = (sym / diag_s[:, None]) / diag_s[None, :]
    sym = 0.5 * (sym + sym.T)
    np.fill_diagonal(sym, 1.0)

    evals, evecs = np.linalg.eigh(sym)
    evals = np.maximum(evals, 0.0)
    df_t = max(t_eff - 1, 1)

    # Identify structural rank ceiling min(N, df_t) and strictly positive sample eigenvalues
    n_struct_null = max(0, n - df_t)
    pos_mask = np.zeros(n, dtype=bool)
    pos_mask[n_struct_null:] = evals[n_struct_null:] > 1e-9
    pos_evals = evals[pos_mask]
    m_pos = int(pos_evals.size)
    if m_pos == 0:
        eye = np.eye(n, dtype=float)
        return pd.DataFrame(eye, index=labels, columns=labels) if (is_df and labels is not None) else eye

    c_ratio = float(n) / float(m_pos)
    h_bw = float(max(m_pos, 4)) ** (-0.35)
    z_pos = pos_evals[:, None] * (1.0 + 1j * h_bw)
    diff_pos = pos_evals[None, :] - z_pos
    m_tilde = np.sum(1.0 / diff_pos, axis=1) / float(m_pos)
    d_pos_raw = 1.0 / np.maximum(pos_evals * (np.abs(m_tilde) ** 2), 1e-12)
    d_pos = _pav_isotonic_increasing(d_pos_raw)

    xi_clean = np.zeros(n, dtype=float)
    xi_clean[pos_mask] = d_pos
    if not np.all(pos_mask):
        # Ledoit & Wolf (2020, Eq. 2.12) analytical nullspace shrinkage xi_0 = 1 / ((c - 1) * m_tilde(0)).
        # Guard m_tilde(0) against isolated near-collinear share-class pairs (e.g., GOOG/GOOGL) via 5%-quantile edge floor.
        lam_edge_floor = max(float(np.quantile(pos_evals, 0.05)), 1e-4)
        m_tilde_zero = float(np.mean(1.0 / np.maximum(pos_evals, lam_edge_floor)))
        iw_lower = 1.0 / (1.0 + max(c_ratio, 1.0)) * 0.5
        if c_ratio > 1.0 + 1e-6 and m_tilde_zero > 1e-12:
            d_null = 1.0 / ((c_ratio - 1.0) * m_tilde_zero)
            d_null = float(np.clip(d_null, iw_lower, float(d_pos[0])))
        else:
            d_null = max(float(d_pos[0]), iw_lower)
        xi_clean[~pos_mask] = d_null

    # O(1 / T) Inverse-Wishart finite-sample regularization (Bun, Bouchaud & Potters 2017, Eq. 5.18)
    alpha_iw = 1.0 / float(max(df_t, 10))
    xi_clean = (1.0 - alpha_iw) * xi_clean + alpha_iw * 1.0

    # Restore exact trace N
    xi_sum = float(np.sum(xi_clean))
    if xi_sum > 1e-15:
        xi_clean = xi_clean * (float(n) / xi_sum)

    cleaned = (evecs * xi_clean[None, :]) @ evecs.T
    cleaned = 0.5 * (cleaned + cleaned.T)
    d_inv = 1.0 / np.sqrt(np.maximum(np.diag(cleaned), 1e-15))
    cleaned = (cleaned * d_inv[:, None]) * d_inv[None, :]
    cleaned = 0.5 * (cleaned + cleaned.T)
    np.fill_diagonal(cleaned, 1.0)
    return pd.DataFrame(cleaned, index=labels, columns=labels) if (is_df and labels is not None) else cleaned


def rie_covariance(
    returns_or_cov: Any,
    n_obs: Optional[int] = None,
    *,
    is_returns: bool = True,
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Bun-Bouchaud-Potters (2016/2017) Rotationally Invariant Estimator (RIE) covariance matrix:
    combines sample marginal volatilities ``D_sigma`` with RIE-cleaned correlation ``C_RIE``.
    """
    is_df = isinstance(returns_or_cov, pd.DataFrame)
    if is_returns:
        arr = np.asarray(returns_or_cov, dtype=float)
        if arr.ndim != 2 or arr.shape[0] < 3:
            raise ValueError("Return matrix must be 2-D with at least 3 rows.")
        labels = returns_or_cov.columns if is_df else None
        xc = np.where(np.isfinite(arr), arr, 0.0)
        stds = np.std(xc, axis=0, ddof=1)
        stds = np.where(stds > 1e-15, stds, 1e-8)
        c_rie = np.asarray(rie_correlation(xc, is_returns=True), dtype=float)
    else:
        if n_obs is None or int(n_obs) < 2:
            raise ValueError("n_obs >= 2 is required when is_returns=False.")
        labels = returns_or_cov.index if is_df else None
        cov_in = np.asarray(returns_or_cov, dtype=float)
        stds = np.sqrt(np.maximum(np.diag(cov_in), 1e-16))
        corr_in = (cov_in / stds[:, None]) / stds[None, :]
        np.fill_diagonal(corr_in, 1.0)
        c_rie = np.asarray(rie_correlation(corr_in, n_obs=int(n_obs), is_returns=False), dtype=float)

    cov_out = (stds[:, None] * c_rie) * stds[None, :]
    cov_out = 0.5 * (cov_out + cov_out.T)
    return pd.DataFrame(cov_out, index=labels, columns=labels) if (is_df and labels is not None) else cov_out


def structured_characteristic_rie_covariance(
    returns: Any,
    exposures: Any,
    *,
    add_intercept: bool = True,
    gls: bool = True,
    factor_halflife: Optional[float] = None,
    residual_rie: bool = True,
    ridge: float = 1e-5,
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Structured Barra-style characteristic + Ledoit-Wolf (2020) RIE residual covariance estimator:

        ``Sigma_t = B_t @ Omega_F @ B_t.T + Sigma_{epsilon, RIE}``

    Why this resolves sub-critical characteristic variance underestimation:
    At ``q = N / T > 1`` (e.g., ``N = 475, T = 252 => lambda_crit = 1 + sqrt(q) ~= 2.37``), cross-sectional
    equity style/characteristic factors (value, profitability, momentum, reversal, 13F spillover) typically
    explain ``0.4%-1.0%`` of total variance (``lambda_true in [1.8, 4.5]``), sitting inside or near the
    Marchenko-Pastur bulk edge. Unsupervised rotationally invariant estimators shrink those bulk directions
    toward ``~1.0``, underestimating the variance of active characteristic-tilted portfolios by ``1.6x-2.0x``.
    Projecting ``returns`` cross-sectionally onto observable ``exposures`` ``B_t`` estimates the ``M x M``
    (``M << T``) factor covariance ``Omega_F`` explicitly without bulk shrinkage, while cleaning the
    remaining ``N x N`` residual covariance via :func:`rie_covariance` (or diagonal specific risk).
    """
    is_df = isinstance(returns, pd.DataFrame)
    labels = returns.columns if is_df else None
    r_raw = np.asarray(returns, dtype=float)
    if r_raw.ndim != 2 or r_raw.shape[0] < 4:
        raise ValueError("returns must be a 2-D matrix with at least 4 observations.")
    t_obs, n_assets = r_raw.shape
    r_clean = np.where(np.isfinite(r_raw), r_raw, 0.0)
    rc = r_clean - np.mean(r_clean, axis=0, keepdims=True)

    if isinstance(exposures, pd.Series):
        b_df = exposures.reindex(labels).to_frame() if (is_df and labels is not None) else exposures.to_frame()
        b_mat = b_df.to_numpy(dtype=float)
    elif isinstance(exposures, pd.DataFrame):
        b_df = exposures.reindex(labels) if (is_df and labels is not None) else exposures
        b_mat = b_df.to_numpy(dtype=float)
    else:
        b_arr = np.asarray(exposures, dtype=float)
        b_mat = b_arr.reshape(n_assets, 1) if b_arr.ndim == 1 else b_arr
    if b_mat.ndim != 2 or b_mat.shape[0] != n_assets:
        raise ValueError(f"exposures must have {n_assets} rows matching returns columns; got {b_mat.shape}.")
    b_clean = np.where(np.isfinite(b_mat), b_mat, 0.0)

    if add_intercept:
        ones = np.ones((n_assets, 1), dtype=float)
        if b_clean.shape[1] == 0:
            b_design = ones
        else:
            proj_err = ones - b_clean @ np.linalg.lstsq(b_clean, ones, rcond=None)[0]
            b_design = np.hstack([ones, b_clean]) if float(np.linalg.norm(proj_err)) > 1e-4 * np.sqrt(n_assets) else b_clean
    else:
        b_design = b_clean

    m_fac = b_design.shape[1]
    if m_fac == 0:
        return rie_covariance(returns, is_returns=True)

    eye_m = np.eye(m_fac, dtype=float)
    reg_m = max(float(ridge), 1e-12) * max(
        float(np.mean(np.sum(b_design * b_design, axis=0))) / max(float(n_assets), 1.0), 1e-6
    )
    bt_b = b_design.T @ b_design + reg_m * eye_m
    f_ols = np.linalg.solve(bt_b, (rc @ b_design).T).T  # (T, M)
    eps = rc - f_ols @ b_design.T

    if gls and n_assets > m_fac + 2:
        s2_0 = np.var(eps, axis=0, ddof=1)
        pos_s2 = s2_0[s2_0 > 1e-18]
        med_s2 = float(np.median(pos_s2)) if pos_s2.size else 1.0
        s2_floor = np.clip(s2_0, 0.10 * med_s2, 10.0 * med_s2)
        w_gls = 1.0 / np.maximum(s2_floor, 1e-18)
        w_gls = w_gls / max(float(np.mean(w_gls)), 1e-18)
        bw = b_design * w_gls[:, None]
        bt_w_b = b_design.T @ bw + reg_m * eye_m
        f_hat = np.linalg.solve(bt_w_b, (rc @ bw).T).T
        eps = rc - f_hat @ b_design.T
    else:
        f_hat = f_ols

    fc = f_hat - np.mean(f_hat, axis=0, keepdims=True)
    if factor_halflife is not None and float(factor_halflife) > 0.0:
        lam_ew = float(np.exp(-np.log(2.0) / float(factor_halflife)))
        pows = np.arange(t_obs - 1, -1, -1, dtype=float)
        w_t = lam_ew ** pows
        w_t = w_t / float(np.sum(w_t))
        denom_ew = max(1.0 - float(np.sum(w_t * w_t)), 1e-6)
        omega_f = ((fc * w_t[:, None]).T @ fc) / denom_ew
        eps_c = eps - np.sum(eps * w_t[:, None], axis=0, keepdims=True)
        res_stds = np.sqrt(np.maximum(np.sum((eps_c * eps_c) * w_t[:, None], axis=0) / denom_ew, 1e-16))
    else:
        omega_f = (fc.T @ fc) / float(max(t_obs - 1, 1))
        res_stds = np.maximum(np.std(eps, axis=0, ddof=1), 1e-8)
    omega_f = 0.5 * (omega_f + omega_f.T)

    if residual_rie and n_assets >= 3:
        c_eps_rie = np.asarray(rie_correlation(eps, is_returns=True), dtype=float)
        cov_eps = (res_stds[:, None] * c_eps_rie) * res_stds[None, :]
    else:
        cov_eps = np.diag(res_stds * res_stds)

    cov_total = b_design @ omega_f @ b_design.T + cov_eps
    cov_total = 0.5 * (cov_total + cov_total.T)
    return pd.DataFrame(cov_total, index=labels, columns=labels) if (is_df and labels is not None) else cov_total

