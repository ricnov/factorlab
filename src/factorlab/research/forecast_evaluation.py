"""
Multi-model forecast inference and structural asset-pricing evaluation
======================================================================

Implements the ``E3`` model-comparison and structural pricing-error tests
highlighted in Hornback & Heston (2026, Sections 10.2 & 11.2-11.3):

1. :func:`model_confidence_set` — Hansen, Lunde & Nason (*Econometrica* 2011)
   sequential block-bootstrap elimination identifying the ``(1 - alpha)``
   superior set of competing risk models or alpha combiners under any loss.
2. :func:`campbell_thompson_oos_r2` — Campbell & Thompson (*RFS* 2008)
   out-of-sample predictive :math:`R^2_{\\text{OOS}}`.
3. :func:`diebold_mariano_test` — Diebold & Mariano (*JBES* 1995) with the
   Harvey, Leybourne & Newbold (1997) finite-sample multi-horizon correction.
4. :func:`clark_west_nested_test` — Clark & West (*J. Econometrics* 2007)
   MSPE-adjusted test for nested / hybrid forecast specifications.
5. :func:`grs_spanning_test` — Gibbons, Ross & Shanken (*Econometrica* 1989)
   exact finite-sample joint :math:`F`-test of multi-asset pricing intercepts.
6. :func:`hansen_jagannathan_distance` — Hansen & Jagannathan (*J. Finance*
   1997) model-invariant SDF pricing-error distance with Jagannathan & Wang
   (1996) asymptotic weighted-:math:`\\chi^2` inference.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "MCSResult",
    "model_confidence_set",
    "campbell_thompson_oos_r2",
    "diebold_mariano_test",
    "clark_west_nested_test",
    "grs_spanning_test",
    "hansen_jagannathan_distance",
]


def _default_nw_lags(n: int, horizon: int = 1) -> int:
    auto = int(np.floor(4.0 * (max(n, 1) / 100.0) ** (2.0 / 9.0)))
    return min(max(int(horizon) - 1, auto, 0), max(n - 2, 0))


def _hac_variance_1d(x: np.ndarray, lags: int, kernel: str = "bartlett") -> float:
    n = len(x)
    xc = x - float(np.mean(x))
    gamma0 = float(xc @ xc) / float(n)
    if lags <= 0 or gamma0 <= 0.0:
        return max(gamma0, 0.0)
    l_eff = min(int(lags), n - 1)
    var = gamma0
    for k in range(1, l_eff + 1):
        g_k = float(xc[k:] @ xc[:-k]) / float(n)
        w = 1.0 if kernel == "rectangular" else (1.0 - float(k) / float(l_eff + 1))
        var += 2.0 * w * g_k
    if var <= 0.0 and kernel == "rectangular":
        return _hac_variance_1d(x, lags, kernel="bartlett")
    return max(var, 1e-15 * gamma0)


def _hac_covariance_matrix(U: np.ndarray, lags: int) -> np.ndarray:
    """Bartlett Newey-West HAC covariance matrix of zero-mean residual matrix U (T x N)."""
    n = U.shape[0]
    Uc = U - U.mean(axis=0, keepdims=True)
    S = (Uc.T @ Uc) / float(n)
    l_eff = min(max(int(lags), 0), max(n - 1, 0))
    for k in range(1, l_eff + 1):
        w = 1.0 - float(k) / float(l_eff + 1)
        gamma_k = (Uc[k:].T @ Uc[:-k]) / float(n)
        S = S + w * (gamma_k + gamma_k.T)
    return 0.5 * (S + S.T)


def _stationary_bootstrap_means(
    L: np.ndarray,
    n_boot: int,
    block_len: float,
    rng: np.random.Generator,
    chunk_size: int = 256,
) -> np.ndarray:
    """Memory-efficient Politis-Romano stationary circular block-bootstrap column means (n_boot x M)."""
    n, m = L.shape
    p = min(max(1.0 / max(float(block_len), 1.0), 1e-6), 1.0)
    out = np.empty((n_boot, m), dtype=float)
    done = 0
    while done < n_boot:
        b = min(chunk_size, n_boot - done)
        starts = rng.integers(0, n, size=(b, n))
        jumps = rng.random((b, n)) < p
        jumps[:, 0] = True
        idx = np.empty((b, n), dtype=int)
        idx[:, 0] = starts[:, 0]
        for t in range(1, n):
            idx[:, t] = np.where(jumps[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
        out[done : done + b] = L[idx].mean(axis=1)
        done += b
    return out


@dataclass(frozen=True)
class MCSResult:
    """
    Outcome of :func:`model_confidence_set` (Hansen, Lunde & Nason 2011).

    Attributes
    ----------
    table : pd.DataFrame
        Indexed by model (sorted by ``mean_loss`` ascending): ``mean_loss``,
        ``mcs_pvalue``, ``elimination_rank`` (``1`` = eliminated first), and
        ``in_mcs`` (``bool``).
    included : list of str
        Models retained in the ``(1 - alpha)`` Model Confidence Set.
    eliminated : list of str
        Models eliminated before the stopping threshold, in elimination order.
    alpha : float
        Significance level used to form ``included``.
    statistic : str
        ``"max"`` (:math:`T_{\\max, \\mathcal{M}}`) or ``"range"`` (:math:`T_{R, \\mathcal{M}}`).
    n_obs : int
        Complete loss observations used.
    """

    table: pd.DataFrame
    included: List[str]
    eliminated: List[str]
    alpha: float
    statistic: str
    n_obs: int


def model_confidence_set(
    losses: Union[pd.DataFrame, Mapping[str, Any]],
    *,
    alpha: float = 0.10,
    statistic: str = "max",
    block_len: Optional[float] = None,
    n_boot: int = 2000,
    random_state: int = 0,
) -> MCSResult:
    """
    Hansen, Lunde & Nason (*Econometrica* 2011) Model Confidence Set (MCS).

    Sequentially eliminates worst-performing candidate models until the null
    hypothesis of Equal Predictive Ability (EPA) across surviving models cannot
    be rejected at level ``alpha``. Lower values in ``losses`` mean better
    forecast accuracy (e.g. ``QLIKE``, ``Fissler-Ziegel VaR-ES``, ``MSE``,
    ``pinball``, or ``-net_returns``).
    """
    a = float(alpha)
    if not 0.0 < a < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    stat = str(statistic).strip().lower()
    if stat not in {"max", "range"}:
        raise ValueError(f"statistic must be 'max' or 'range', got {statistic!r}.")
    if int(n_boot) < 100:
        raise ValueError("n_boot must be >= 100.")

    df = losses.copy() if isinstance(losses, pd.DataFrame) else pd.DataFrame(losses)
    if df.shape[1] < 1:
        raise ValueError("losses must contain at least 1 candidate model column.")
    df = df.astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="any")
    n_obs, m_total = df.shape
    if n_obs < 5:
        raise ValueError(f"At least 5 complete loss rows are required, got {n_obs}.")

    names = [str(c) for c in df.columns]
    L = df.to_numpy(dtype=float)
    sample_means = L.mean(axis=0)

    if m_total == 1:
        tbl = pd.DataFrame(
            {"mean_loss": sample_means, "mcs_pvalue": [1.0], "elimination_rank": [1], "in_mcs": [True]},
            index=pd.Index(names, name="model"),
        )
        return MCSResult(table=tbl, included=list(names), eliminated=[], alpha=a, statistic=stat, n_obs=n_obs)

    b_len = float(max(1.0, np.floor(n_obs ** (1.0 / 3.0)))) if block_len is None else float(block_len)
    rng = np.random.default_rng(int(random_state))
    boot_means = _stationary_bootstrap_means(L, int(n_boot), b_len, rng)
    centered_boot = boot_means - sample_means[None, :]

    active: List[int] = list(range(m_total))
    mcs_p = np.ones(m_total, dtype=float)
    elim_rank = np.zeros(m_total, dtype=int)
    elim_order_all: List[int] = []
    running_max_p = 0.0
    step = 0

    while len(active) > 1:
        step += 1
        m = len(active)
        mu = sample_means[active]
        delta_b = centered_boot[:, active]  # (B, m)

        if stat == "max":
            d_bar = mu - float(np.mean(mu))
            d_boot = delta_b - np.mean(delta_b, axis=1, keepdims=True)
            sd = np.sqrt(np.mean(d_boot ** 2, axis=0))
            pos_sd = sd > 1e-15
            t_vec = np.zeros(m, dtype=float)
            t_boot = np.zeros_like(d_boot)
            t_vec[pos_sd] = d_bar[pos_sd] / sd[pos_sd]
            # If two models have zero variance difference but distinct mean, break cleanly
            t_vec[~pos_sd] = np.where(d_bar[~pos_sd] > 1e-15, np.inf, 0.0)
            t_boot[:, pos_sd] = d_boot[:, pos_sd] / sd[None, pos_sd]

            t_obs = float(np.max(t_vec))
            t_b_max = np.max(t_boot, axis=1)
            p_step = float(np.mean(t_b_max >= t_obs - 1e-12)) if np.isfinite(t_obs) else 0.0
            # Tie-break elimination by higher raw mean loss
            order_candidates = np.lexsort((mu, t_vec))
            worst_local = int(order_candidates[-1])
        else:
            d_mat = mu[:, None] - mu[None, :]  # (m, m)
            d_boot_mat = delta_b[:, :, None] - delta_b[:, None, :]  # (B, m, m)
            sd_mat = np.sqrt(np.mean(d_boot_mat ** 2, axis=0))
            pos_sd = sd_mat > 1e-15
            t_mat = np.zeros((m, m), dtype=float)
            t_boot_mat = np.zeros_like(d_boot_mat)
            t_mat[pos_sd] = d_mat[pos_sd] / sd_mat[pos_sd]
            t_mat[~pos_sd] = np.where(d_mat[~pos_sd] > 1e-15, np.inf, 0.0)
            t_boot_mat[:, pos_sd] = d_boot_mat[:, pos_sd] / sd_mat[None, pos_sd]

            t_obs = float(np.max(t_mat))
            t_b_max = np.max(t_boot_mat, axis=(1, 2))
            p_step = float(np.mean(t_b_max >= t_obs - 1e-12)) if np.isfinite(t_obs) else 0.0
            worst_scores = np.max(t_mat, axis=1)
            order_candidates = np.lexsort((mu, worst_scores))
            worst_local = int(order_candidates[-1])

        running_max_p = max(running_max_p, p_step)
        worst_global = active.pop(worst_local)
        mcs_p[worst_global] = running_max_p
        elim_rank[worst_global] = step
        elim_order_all.append(worst_global)

    last_global = active[0]
    mcs_p[last_global] = 1.0
    elim_rank[last_global] = m_total

    in_mcs = mcs_p >= a
    tbl = pd.DataFrame(
        {
            "mean_loss": sample_means,
            "mcs_pvalue": mcs_p,
            "elimination_rank": elim_rank,
            "in_mcs": in_mcs,
        },
        index=pd.Index(names, name="model"),
    ).sort_values(["mean_loss", "mcs_pvalue"], ascending=[True, False])

    included = [str(idx) for idx in tbl.index[tbl["in_mcs"]]]
    eliminated = [names[i] for i in elim_order_all if not in_mcs[i]]
    return MCSResult(
        table=tbl,
        included=included,
        eliminated=eliminated,
        alpha=a,
        statistic=stat,
        n_obs=n_obs,
    )


def campbell_thompson_oos_r2(
    y_true: Any,
    y_pred: Any,
    benchmark: Any = "expanding_mean",
) -> float:
    """
    Campbell & Thompson (*RFS* 2008) out-of-sample :math:`R^2_{\\text{OOS}}` (Eq. 22):

        ``1 - sum((y_t - y_hat_t)^2) / sum((y_t - y_bench_t)^2)``

    ``benchmark`` may be ``"expanding_mean"`` (strictly causal historical average
    ``mean(y[:t])`` up to ``t - 1``), ``"zero"`` (standard zero-excess-return benchmark
    of Gu, Kelly & Xiu 2020 and Rahimikia et al. 2025), or an explicit series/array/float.
    """
    if isinstance(y_true, pd.Series) and isinstance(y_pred, pd.Series):
        idx = y_true.index.intersection(y_pred.index, sort=False)
        yt = y_true.reindex(idx).to_numpy(dtype=float).ravel()
        yp = y_pred.reindex(idx).to_numpy(dtype=float).ravel()
        if isinstance(benchmark, pd.Series):
            yb_raw: Optional[np.ndarray] = benchmark.reindex(idx).to_numpy(dtype=float).ravel()
        else:
            yb_raw = None
    else:
        yt, yp = (arr.ravel() for arr in np.broadcast_arrays(np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)))
        yb_raw = None

    if isinstance(benchmark, str):
        b_mode = benchmark.strip().lower()
        if b_mode == "expanding_mean":
            ok_y = np.isfinite(yt)
            yb = np.full(len(yt), np.nan, dtype=float)
            running_sum = 0.0
            running_cnt = 0
            for i in range(len(yt)):
                if running_cnt > 0:
                    yb[i] = running_sum / float(running_cnt)
                if ok_y[i]:
                    running_sum += yt[i]
                    running_cnt += 1
        elif b_mode == "zero":
            yb = np.zeros(len(yt), dtype=float)
        else:
            raise ValueError(f"String benchmark must be 'expanding_mean' or 'zero', got {benchmark!r}.")
    elif yb_raw is not None:
        yb = yb_raw
    else:
        yb = np.broadcast_to(np.asarray(benchmark, dtype=float), yt.shape).ravel()

    ok = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(yb)
    if int(np.sum(ok)) < 2:
        raise ValueError("At least 2 complete (y_true, y_pred, benchmark) observations are required.")

    sse_model = float(np.sum((yt[ok] - yp[ok]) ** 2))
    sse_bench = float(np.sum((yt[ok] - yb[ok]) ** 2))
    if sse_bench <= 0.0:
        return float("nan")
    return float(1.0 - sse_model / sse_bench)


def diebold_mariano_test(
    loss_candidate: Any,
    loss_benchmark: Any,
    *,
    horizon: int = 1,
    alternative: str = "less",
) -> Dict[str, float]:
    """
    Diebold & Mariano (1995) equal-predictive-accuracy test with the Harvey,
    Leybourne & Newbold (1997) finite-sample ``horizon`` correction.

    Tests ``d_t = loss_candidate[t] - loss_benchmark[t]``. With ``alternative="less"``
    (default), a small p-value means ``loss_candidate`` is significantly lower
    (better) than ``loss_benchmark``.
    """
    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be >= 1.")
    alt = str(alternative).strip().lower()
    if alt not in {"less", "two-sided", "greater"}:
        raise ValueError(f"alternative must be 'less', 'two-sided', or 'greater', got {alternative!r}.")

    if isinstance(loss_candidate, pd.Series) and isinstance(loss_benchmark, pd.Series):
        idx = loss_candidate.index.intersection(loss_benchmark.index, sort=False)
        lc = loss_candidate.reindex(idx).to_numpy(dtype=float).ravel()
        lb = loss_benchmark.reindex(idx).to_numpy(dtype=float).ravel()
    else:
        lc, lb = (
            arr.ravel()
            for arr in np.broadcast_arrays(np.asarray(loss_candidate, dtype=float), np.asarray(loss_benchmark, dtype=float))
        )

    ok = np.isfinite(lc) & np.isfinite(lb)
    n = int(np.sum(ok))
    if n < max(4, h + 2):
        raise ValueError(f"Insufficient finite loss pairs ({n}) for horizon={h}.")

    d = lc[ok] - lb[ok]
    d_bar = float(np.mean(d))
    lrv = _hac_variance_1d(d, lags=h - 1, kernel="rectangular")
    if lrv <= 0.0:
        return {
            "dm_stat": 0.0,
            "p_value": 1.0,
            "mean_loss_diff": d_bar,
            "n_obs": float(n),
        }

    raw_dm = d_bar / np.sqrt(lrv / float(n))
    hln_num = float(n + 1 - 2 * h + (h * (h - 1)) / float(n))
    hln_factor = float(np.sqrt(max(hln_num / float(n), 1.0 / float(n))))
    dm_stat = float(raw_dm * hln_factor)

    dof = n - 1
    if alt == "less":
        pval = float(stats.t.cdf(dm_stat, df=dof))
    elif alt == "greater":
        pval = float(stats.t.sf(dm_stat, df=dof))
    else:
        pval = float(2.0 * stats.t.sf(abs(dm_stat), df=dof))

    return {
        "dm_stat": dm_stat,
        "p_value": pval,
        "mean_loss_diff": d_bar,
        "n_obs": float(n),
    }


def clark_west_nested_test(
    y_true: Any,
    y_restricted: Any,
    y_unrestricted: Any,
    *,
    horizon: int = 1,
    lags: Optional[int] = None,
) -> Dict[str, float]:
    """
    Clark & West (*J. Econometrics* 2007) nested out-of-sample forecast test
    (Hornback & Heston 2026, Eq. 48).

    Adjusts the MSPE difference for the upward finite-sample noise penalty of
    estimating zero-under-the-null parameters in the nesting model ``y_unrestricted``:

        ``f_t = (y_t - y_0t)^2 - [(y_t - y_1t)^2 - (y_0t - y_1t)^2]``

    Tests ``H_0: E[f_t] <= 0`` against the one-sided alternative ``H_1: E[f_t] > 0``
    that the unrestricted/hybrid forecast contains genuine incremental signal.
    """
    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be >= 1.")

    if all(isinstance(s, pd.Series) for s in (y_true, y_restricted, y_unrestricted)):
        idx = y_true.index.intersection(y_restricted.index, sort=False).intersection(y_unrestricted.index, sort=False)
        yt = y_true.reindex(idx).to_numpy(dtype=float).ravel()
        y0 = y_restricted.reindex(idx).to_numpy(dtype=float).ravel()
        y1 = y_unrestricted.reindex(idx).to_numpy(dtype=float).ravel()
    else:
        yt, y0, y1 = (
            arr.ravel()
            for arr in np.broadcast_arrays(
                np.asarray(y_true, dtype=float),
                np.asarray(y_restricted, dtype=float),
                np.asarray(y_unrestricted, dtype=float),
            )
        )

    ok = np.isfinite(yt) & np.isfinite(y0) & np.isfinite(y1)
    n = int(np.sum(ok))
    if n < 5:
        raise ValueError(f"At least 5 complete observations are required, got {n}.")

    e0 = yt[ok] - y0[ok]
    e1 = yt[ok] - y1[ok]
    adj = (y0[ok] - y1[ok]) ** 2
    f = (e0 ** 2) - (e1 ** 2) + adj

    nw_lags = _default_nw_lags(n, h) if lags is None else int(lags)
    lrv = _hac_variance_1d(f, lags=nw_lags, kernel="bartlett")
    se = float(np.sqrt(lrv / float(n)))
    f_bar = float(np.mean(f))
    cw_stat = float(f_bar / se) if se > 0.0 else 0.0
    p_val = float(stats.norm.sf(cw_stat)) if se > 0.0 else 1.0

    mspe0 = float(np.mean(e0 ** 2))
    mspe1 = float(np.mean(e1 ** 2))
    oos_r2 = float(1.0 - mspe1 / mspe0) if mspe0 > 0.0 else float("nan")

    return {
        "cw_stat": cw_stat,
        "p_value": p_val,
        "oos_r2": oos_r2,
        "mspe_restricted": mspe0,
        "mspe_unrestricted": mspe1,
        "mean_adjustment": float(np.mean(adj)),
        "n_obs": float(n),
    }


def _align_return_panels(
    test_excess_returns: Union[pd.DataFrame, np.ndarray],
    factor_returns: Union[pd.DataFrame, pd.Series, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    if isinstance(factor_returns, pd.Series):
        factor_returns = factor_returns.to_frame()

    if isinstance(test_excess_returns, pd.DataFrame) and isinstance(factor_returns, pd.DataFrame):
        common_idx = test_excess_returns.index.intersection(factor_returns.index, sort=False)
        R_df = test_excess_returns.reindex(common_idx).astype(float)
        F_df = factor_returns.reindex(common_idx).astype(float)
        asset_names = [str(c) for c in R_df.columns]
        factor_names = [str(c) for c in F_df.columns]
        R_raw = R_df.to_numpy(dtype=float)
        F_raw = F_df.to_numpy(dtype=float)
    else:
        R_raw = np.asarray(test_excess_returns, dtype=float)
        F_raw = np.asarray(factor_returns, dtype=float)
        if R_raw.ndim == 1:
            R_raw = R_raw[:, None]
        if F_raw.ndim == 1:
            F_raw = F_raw[:, None]
        if R_raw.shape[0] != F_raw.shape[0]:
            raise ValueError("test_excess_returns and factor_returns must have the same number of rows.")
        asset_names = [f"asset_{j}" for j in range(R_raw.shape[1])]
        factor_names = [f"factor_{k}" for k in range(F_raw.shape[1])]

    ok = np.isfinite(R_raw).all(axis=1) & np.isfinite(F_raw).all(axis=1)
    return R_raw[ok], F_raw[ok], asset_names, factor_names


def grs_spanning_test(
    test_excess_returns: Union[pd.DataFrame, np.ndarray],
    factor_returns: Union[pd.DataFrame, pd.Series, np.ndarray],
) -> Dict[str, Any]:
    """
    Gibbons, Ross & Shanken (*Econometrica* 1989) exact finite-sample joint :math:`F`-test
    that ``K`` traded factors price ``N`` test assets with zero intercepts (``alpha == 0``):

        ``F_GRS = ((T - N - K) / N) * (alpha' Sigma_mle^{-1} alpha) / (1 + f_bar' Omega_mle^{-1} f_bar)``

    distributed exactly as :math:`F_{N, T - N - K}` under i.i.d. Gaussian residuals.
    """
    R, F, asset_names, _ = _align_return_panels(test_excess_returns, factor_returns)
    t_obs, n_assets = R.shape
    k_factors = F.shape[1]
    if n_assets < 1 or k_factors < 1:
        raise ValueError("Need at least 1 test asset and 1 factor.")
    if t_obs <= n_assets + k_factors + 1:
        raise ValueError(
            f"GRS test requires T > N + K + 1; got T={t_obs}, N={n_assets}, K={k_factors}."
        )

    X = np.column_stack([np.ones(t_obs, dtype=float), F])
    coef, *_ = np.linalg.lstsq(X, R, rcond=None)
    alphas = coef[0]  # (N,)
    resid = R - X @ coef  # (T, N)

    # Exact Hotelling T^2 -> F scaling uses MLE residual & factor covariances (1 / T)
    sigma_mle = (resid.T @ resid) / float(t_obs)
    sigma_unb = (resid.T @ resid) / float(t_obs - k_factors - 1)
    f_bar = F.mean(axis=0)
    Fc = F - f_bar[None, :]
    omega_mle = (Fc.T @ Fc) / float(t_obs)

    theta2_f = float(f_bar @ np.linalg.pinv(omega_mle) @ f_bar)
    delta_theta2 = float(alphas @ np.linalg.pinv(sigma_mle) @ alphas)
    delta_theta2 = max(delta_theta2, 0.0)
    theta2_f = max(theta2_f, 0.0)

    df1 = n_assets
    df2 = t_obs - n_assets - k_factors
    grs_stat = float((float(df2) / float(df1)) * (delta_theta2 / (1.0 + theta2_f)))
    p_val = float(stats.f.sf(grs_stat, dfn=df1, dfd=df2))

    # Individual OLS t-statistics for per-asset diagnostics
    xtx_inv_00 = float(np.linalg.pinv(X.T @ X)[0, 0])
    se_alpha = np.sqrt(np.maximum(np.diag(sigma_unb) * xtx_inv_00, 1e-30))
    t_alphas = alphas / se_alpha

    return {
        "grs_stat": grs_stat,
        "p_value": p_val,
        "df1": df1,
        "df2": df2,
        "factor_sharpe_sq": theta2_f,
        "tangency_sharpe_sq": theta2_f + delta_theta2,
        "mean_abs_alpha": float(np.mean(np.abs(alphas))),
        "alphas": pd.Series(alphas, index=asset_names, name="alpha", dtype=float),
        "alpha_tstats": pd.Series(t_alphas, index=asset_names, name="alpha_t", dtype=float),
        "n_obs": t_obs,
    }


def hansen_jagannathan_distance(
    test_excess_returns: Union[pd.DataFrame, np.ndarray],
    factor_returns: Union[pd.DataFrame, pd.Series, np.ndarray],
    *,
    lags: Optional[int] = None,
    n_sim: int = 5000,
    random_state: int = 0,
) -> Dict[str, Any]:
    """
    Hansen & Jagannathan (*J. Finance* 1997) model-invariant SDF pricing-error
    distance :math:`\\delta_{\\text{HJ}}` for linear candidate SDF
    :math:`m_t(b) = 1 - (f_t - \\bar{f})' b` on excess returns :math:`R^e_t`,
    with Jagannathan & Wang (*J. Finance* 1996) asymptotic weighted-:math:`\\chi^2`
    p-value for :math:`H_0: \\delta_{\\text{HJ}} = 0`.
    """
    if int(n_sim) < 500:
        raise ValueError("n_sim must be >= 500.")
    R, F, asset_names, factor_names = _align_return_panels(test_excess_returns, factor_returns)
    t_obs, n_assets = R.shape
    k_factors = F.shape[1]
    if n_assets <= k_factors:
        raise ValueError(
            f"Hansen-Jagannathan overidentification requires N > K; got N={n_assets}, K={k_factors}."
        )
    if t_obs <= n_assets + 5:
        raise ValueError(f"Need T > N + 5 complete observations; got T={t_obs}, N={n_assets}.")

    G = (R.T @ R) / float(t_obs)
    G = 0.5 * (G + G.T)
    eig_g, vec_g = np.linalg.eigh(G)
    max_eig = float(np.max(eig_g))
    if max_eig <= 0.0:
        raise ValueError("Second-moment matrix G_T of test excess returns is zero.")
    g_floor = 1e-10 * max_eig
    G_inv = vec_g @ np.diag(1.0 / np.maximum(eig_g, g_floor)) @ vec_g.T
    G_inv = 0.5 * (G_inv + G_inv.T)

    Fc = F - F.mean(axis=0, keepdims=True)
    D = (R.T @ Fc) / float(t_obs)  # (N, K)
    r_bar = R.mean(axis=0)  # (N,)

    dt_ginv = D.T @ G_inv
    bread = np.linalg.pinv(dt_ginv @ D)
    b_hat = bread @ (dt_ginv @ r_bar)  # (K,)
    pricing_errors = r_bar - D @ b_hat  # (N,)
    hj_sq = float(max(pricing_errors @ G_inv @ pricing_errors, 0.0))
    hj_dist = float(np.sqrt(hj_sq))

    # Jagannathan & Wang (1996, Theorem 1) asymptotic weighted chi-square distribution
    sdf = 1.0 - Fc @ b_hat  # (T,)
    moment_series = (R * sdf[:, None]) - pricing_errors[None, :]
    nw_lags = _default_nw_lags(t_obs, 1) if lags is None else int(lags)
    S_hac = _hac_covariance_matrix(moment_series, lags=nw_lags)

    P_perp = G_inv - (G_inv @ D) @ bread @ dt_ginv
    P_perp = 0.5 * (P_perp + P_perp.T)
    eig_p, vec_p = np.linalg.eigh(P_perp)
    pos_p = np.maximum(eig_p, 0.0)
    P_half = vec_p @ np.diag(np.sqrt(pos_p)) @ vec_p.T
    A = P_half @ S_hac @ P_half
    A = 0.5 * (A + A.T)
    weights = np.sort(np.maximum(np.linalg.eigvalsh(A), 0.0))[::-1][: n_assets - k_factors]

    stat_t = float(t_obs) * hj_sq
    if float(np.sum(weights)) <= 1e-18:
        p_val = 1.0 if stat_t <= 1e-15 else 0.0
    else:
        rng = np.random.default_rng(int(random_state))
        chi2_draws = (rng.standard_normal((int(n_sim), len(weights))) ** 2) @ weights
        p_val = float((np.sum(chi2_draws >= stat_t) + 1.0) / (int(n_sim) + 1.0))

    return {
        "hj_distance": hj_dist,
        "hj_stat": stat_t,
        "p_value": p_val,
        "sdf_loadings": pd.Series(b_hat, index=factor_names, name="b_hj", dtype=float),
        "pricing_errors": pd.Series(pricing_errors, index=asset_names, name="pricing_error", dtype=float),
        "mean_sdf": float(np.mean(sdf)),
        "sdf_vol": float(np.std(sdf, ddof=1)),
        "df": n_assets - k_factors,
        "n_obs": t_obs,
    }
