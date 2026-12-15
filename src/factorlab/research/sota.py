"""
2022-2026 State-of-the-Art Quantitative Research Extensions for FactorLab:
  1. Quadratic-Inverse Shrinkage (QIS), Linear-Inverse Shrinkage (LIS), and
     Geometric-Inverse Shrinkage (GIS) — Ledoit & Wolf (2022, Bernoulli).
  2. Minimum Track Record Length (MinTRL) & CSCV Probability of Backtest
     Overfitting (PBO) — Bailey & Lopez de Prado (2014, 2017).
  3. Crypto C-4 + Regime-Adaptive Funding Carry Factor Suite (2022-2026).

Audit Pass 5 Fixes:
  - Smart NaN panel cleaning (drops NaN rows before dropping columns) so scattered
    missing dates never wipe out the entire asset universe.
  - Scale-relative eigenvalue floor `max(1e-12, 1e-8 * avg_diag)` when
    `min_eigenvalue=None`, preserving exact conditioning on low-vol bonds/FX/intraday.
"""

from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import norm


def _pava_nondecreasing(y: np.ndarray) -> np.ndarray:
    n = len(y)
    blocks = [[float(y[i]), 1] for i in range(n)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            w = blocks[i][1] + blocks[i + 1][1]
            v = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / w
            blocks[i] = [v, w]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    out = np.empty(n, dtype=float)
    pos = 0
    for val, cnt in blocks:
        out[pos : pos + cnt] = val
        pos += cnt
    return out


def _pava_nonincreasing(y: np.ndarray) -> np.ndarray:
    return -_pava_nondecreasing(-y)


def _lw2022_spectrum(
    returns: pd.DataFrame, assume_centered: bool = False
) -> Tuple[pd.Index, np.ndarray, np.ndarray, int, int, float]:
    """Extracts ascending sample eigenvalues/eigenvectors on NaN-cleaned returns."""
    if not isinstance(returns, pd.DataFrame) or returns.empty:
        raise ValueError("returns must be a non-empty pd.DataFrame.")
    df = returns.astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="all").dropna(how="all", axis=1)
    min_col_obs = 1 if assume_centered else 2
    valid_col_mask = df.notna().sum(axis=0) >= min_col_obs
    df = df.loc[:, valid_col_mask]
    if df.shape[0] < 2 or df.shape[1] < 1:
        raise ValueError("Insufficient valid observations for Ledoit-Wolf 2022 shrinkage.")

    if not df.isna().any().any():
        x = df.to_numpy(dtype=float)
        t_obs, p = x.shape
        if not assume_centered:
            x = x - x.mean(axis=0, keepdims=True)
            n = t_obs - 1
        else:
            n = t_obs
    else:
        min_keep = max(2, df.shape[0] // 2)
        row_clean = df.dropna(how="any")
        if row_clean.shape[0] >= min_keep:
            df = row_clean
            x = df.to_numpy(dtype=float)
            t_obs, p = x.shape
            if not assume_centered:
                x = x - x.mean(axis=0, keepdims=True)
                n = t_obs - 1
            else:
                n = t_obs
        else:
            # Retain all columns with >= min_col_obs valid observations using variance-preserving PSD Gram centering
            raw = df.to_numpy(dtype=float)
            t_obs, p = raw.shape
            obs_mask = np.isfinite(raw)
            obs_counts = obs_mask.sum(axis=0).astype(float)
            if not assume_centered:
                col_means = np.nanmean(raw, axis=0, keepdims=True)
                centered = np.where(obs_mask, raw - col_means, 0.0)
                n = t_obs - 1
                scale = np.sqrt(float(max(n, 1)) / np.maximum(obs_counts - 1.0, 1.0))
            else:
                centered = np.where(obs_mask, raw, 0.0)
                n = t_obs
                scale = np.sqrt(float(max(n, 1)) / np.maximum(obs_counts, 1.0))
            x = centered * scale[None, :]

    sample = (x.T @ x) / float(max(n, 1))
    sample = 0.5 * (sample + sample.T)
    avg_diag = float(np.mean(np.maximum(np.diag(sample), 0.0)))
    # Scale to unit average variance for exact machine-precision scale equivariance
    sample_unit = sample / avg_diag if avg_diag > 1e-30 else sample
    eigvals, eigvecs = np.linalg.eigh(sample_unit)
    order = np.argsort(eigvals)
    return df.columns, np.maximum(eigvals[order], 0.0), eigvecs[:, order], n, p, avg_diag


def _qis_eigs(lam: np.ndarray, n: int, p: int, avg_diag: float) -> np.ndarray:
    c = float(p) / float(n)
    h = (min(c ** 2, 1.0 / (c ** 2)) ** 0.35) / (float(p) ** 0.35)
    start = max(0, p - n)
    lam_nz = np.maximum(lam[start:], 1e-12)
    inv_lam = 1.0 / lam_nz
    diff = inv_lam[:, None] - inv_lam[None, :]
    h_row = h * inv_lam[None, :]
    denom_mat = diff ** 2 + h_row ** 2
    theta = np.mean((-diff * inv_lam[None, :]) / np.maximum(denom_mat, 1e-30), axis=1)
    a_term = np.mean((h_row * inv_lam[None, :]) / np.maximum(denom_mat, 1e-30), axis=1)

    if p <= n:
        inv_delta = (
            ((1.0 - c) ** 2) * inv_lam
            + 2.0 * c * (1.0 - c) * inv_lam * theta
            + (c ** 2) * inv_lam * (theta ** 2 + a_term ** 2)
        )
        d_hat = 1.0 / np.maximum(_pava_nonincreasing(inv_delta), 1e-30)
    else:
        delta0 = 1.0 / max(max(c - 1.0, 1e-6) * float(np.mean(inv_lam)), 1e-30)
        d_pos = 1.0 / np.maximum(_pava_nonincreasing(inv_lam * (theta ** 2 + a_term ** 2)), 1e-30)
        d_hat = _pava_nondecreasing(np.concatenate([np.full(start, delta0), d_pos]))

    raw_tr, shrunk_tr = float(np.sum(lam)), float(np.sum(d_hat))
    return d_hat * (raw_tr / shrunk_tr) if (raw_tr > 0.0 and shrunk_tr > 0.0) else d_hat


def _lis_eigs(lam: np.ndarray, n: int, p: int, avg_diag: float) -> np.ndarray:
    if p >= n:
        return _qis_eigs(lam, n, p, avg_diag)
    c = float(p) / float(n)
    lam_nz = np.maximum(lam, 1e-12)
    h = (min(c ** 2, 1.0 / (c ** 2)) ** 0.35) / (float(p) ** 0.35)
    inv_lam = 1.0 / lam_nz
    diff = inv_lam[:, None] - inv_lam[None, :]
    h_row = h * inv_lam[None, :]
    theta = np.mean((-diff * inv_lam[None, :]) / np.maximum(diff ** 2 + h_row ** 2, 1e-30), axis=1)

    inv_delta = _pava_nonincreasing((1.0 - c) * inv_lam + 2.0 * c * inv_lam * theta)
    min_pos = float(np.min(inv_delta[inv_delta > 0.0])) if np.any(inv_delta > 0.0) else 1e-12
    d_hat = 1.0 / np.maximum(inv_delta, min_pos)
    raw_tr, shrunk_tr = float(np.sum(lam)), float(np.sum(d_hat))
    return d_hat * (raw_tr / shrunk_tr) if (raw_tr > 0.0 and shrunk_tr > 0.0) else d_hat


def qis_covariance(returns: pd.DataFrame, assume_centered: bool = False, min_eigenvalue: Optional[float] = None) -> pd.DataFrame:
    """Quadratic-Inverse Shrinkage (QIS) covariance matrix (Ledoit & Wolf, 2022)."""
    cols, lam, u, n, p, avg_diag = _lw2022_spectrum(returns, assume_centered=assume_centered)
    if avg_diag <= 1e-30:
        fz = float(min_eigenvalue) if min_eigenvalue is not None else 1e-12
        return pd.DataFrame(np.eye(p) * fz, index=cols, columns=cols)
    floor = float(min_eigenvalue) if min_eigenvalue is not None else (1e-8 * avg_diag)
    d_unit = lam if (p == 1 or n <= 2) else _qis_eigs(lam, n, p, 1.0)
    d_hat = np.maximum(d_unit * avg_diag, floor)
    cov = u @ np.diag(d_hat) @ u.T
    return pd.DataFrame(0.5 * (cov + cov.T), index=cols, columns=cols)


def lis_covariance(returns: pd.DataFrame, assume_centered: bool = False, min_eigenvalue: Optional[float] = None) -> pd.DataFrame:
    """Linear-Inverse Shrinkage (LIS) covariance matrix (Ledoit & Wolf, 2022)."""
    cols, lam, u, n, p, avg_diag = _lw2022_spectrum(returns, assume_centered=assume_centered)
    if avg_diag <= 1e-30:
        fz = float(min_eigenvalue) if min_eigenvalue is not None else 1e-12
        return pd.DataFrame(np.eye(p) * fz, index=cols, columns=cols)
    floor = float(min_eigenvalue) if min_eigenvalue is not None else (1e-8 * avg_diag)
    d_unit = lam if (p == 1 or n <= 2) else _lis_eigs(lam, n, p, 1.0)
    d_hat = np.maximum(d_unit * avg_diag, floor)
    cov = u @ np.diag(d_hat) @ u.T
    return pd.DataFrame(0.5 * (cov + cov.T), index=cols, columns=cols)


def gis_covariance(returns: pd.DataFrame, assume_centered: bool = False, min_eigenvalue: Optional[float] = None) -> pd.DataFrame:
    """Geometric-Inverse Shrinkage (GIS) on shared sample eigenbasis `u`."""
    cols, lam, u, n, p, avg_diag = _lw2022_spectrum(returns, assume_centered=assume_centered)
    if avg_diag <= 1e-30:
        fz = float(min_eigenvalue) if min_eigenvalue is not None else 1e-12
        return pd.DataFrame(np.eye(p) * fz, index=cols, columns=cols)
    floor = float(min_eigenvalue) if min_eigenvalue is not None else (1e-8 * avg_diag)
    if p == 1 or n <= 2:
        cov = u @ np.diag(np.maximum(lam * avg_diag, floor)) @ u.T
        return pd.DataFrame(0.5 * (cov + cov.T), index=cols, columns=cols)
    d_q = np.maximum(_qis_eigs(lam, n, p, 1.0), 1e-12)
    d_l = np.maximum(_lis_eigs(lam, n, p, 1.0), 1e-12)
    d_g = np.sqrt(d_q * d_l)
    raw_tr, shrunk_tr = float(np.sum(lam)), float(np.sum(d_g))
    if raw_tr > 0.0 and shrunk_tr > 0.0:
        d_g = d_g * (raw_tr / shrunk_tr)
    cov = u @ np.diag(np.maximum(d_g * avg_diag, floor)) @ u.T
    return pd.DataFrame(0.5 * (cov + cov.T), index=cols, columns=cols)


def minimum_track_record_length(returns: Union[pd.Series, pd.DataFrame], benchmark_sr: float = 0.0, confidence: float = 0.95, ann_factor: int = 365) -> pd.Series:
    if not (0.5 < float(confidence) < 1.0):
        raise ValueError(f"confidence must lie strictly in (0.5, 1.0), got {confidence}.")
    df = returns.to_frame() if isinstance(returns, pd.Series) else returns
    sr_star = float(benchmark_sr) / np.sqrt(ann_factor)
    z_alpha = float(norm.ppf(confidence))
    out = {}
    for col in df.columns:
        r = df[col].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        std = float(r.std(ddof=1)) if len(r) > 2 else 0.0
        if std <= 1e-12:
            out[col] = np.inf
            continue
        sr_hat = float(r.mean()) / std
        if sr_hat <= sr_star:
            out[col] = np.inf
            continue
        g3 = float(r.skew()) if len(r) >= 3 else 0.0
        g4 = (float(r.kurt()) + 3.0) if len(r) >= 4 else 3.0
        var_factor = max(1.0 - g3 * sr_hat + ((g4 - 1.0) / 4.0) * (sr_hat ** 2), 1e-12)
        out[col] = float(1.0 + var_factor * ((z_alpha / (sr_hat - sr_star)) ** 2))
    return pd.Series(out, name="min_trl_periods")


def probability_of_backtest_overfitting(returns_matrix: pd.DataFrame, n_splits: int = 8, ann_factor: int = 365, max_combinations: int = 20_000, random_state: int = 42) -> Dict[str, Union[float, np.ndarray]]:
    from itertools import combinations
    from math import comb
    from scipy.stats import spearmanr

    if n_splits < 4 or n_splits % 2 != 0:
        raise ValueError("n_splits must be an even integer >= 4.")
    mat = returns_matrix.sort_index().astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="any").to_numpy(dtype=float)
    t_obs, m_strats = mat.shape
    if m_strats < 2 or t_obs < n_splits * 4:
        raise ValueError("Need >= 2 strategies and >= 4*n_splits observations.")

    blocks = np.array_split(mat, n_splits, axis=0)
    half = n_splits // 2
    all_ids = set(range(n_splits))
    logits, is_best_srs, oos_best_srs = [], [], []

    def _sharpes(arr: np.ndarray) -> np.ndarray:
        sd = arr.std(axis=0, ddof=1)
        safe_sd = np.where(sd > 1e-12, sd, 1.0)
        return np.where(sd > 1e-12, (arr.mean(axis=0) / safe_sd) * np.sqrt(ann_factor), 0.0)

    total_combs = comb(n_splits, half)
    if total_combs <= max_combinations:
        combo_iter = combinations(range(n_splits), half)
    else:
        rng = np.random.default_rng(random_state)
        seen = set()
        combo_iter = []
        while len(combo_iter) < max_combinations:
            pick = tuple(sorted(rng.choice(n_splits, size=half, replace=False).tolist()))
            if pick not in seen:
                seen.add(pick)
                combo_iter.append(pick)
    for train_ids in combo_iter:
        test_ids = sorted(all_ids - set(train_ids))
        sr_is = _sharpes(np.vstack([blocks[i] for i in train_ids]))
        sr_oos = _sharpes(np.vstack([blocks[i] for i in test_ids]))
        n_star = int(np.argmax(sr_is))
        is_best_srs.append(float(sr_is[n_star]))
        oos_best_srs.append(float(sr_oos[n_star]))
        rank_pos = float(np.sum(sr_oos < sr_oos[n_star]) + 0.5 * np.sum(sr_oos == sr_oos[n_star]))
        omega_bar = np.clip((rank_pos + 0.5) / (m_strats + 1.0), 1e-6, 1.0 - 1e-6)
        logits.append(float(np.log(omega_bar / (1.0 - omega_bar))))

    logits_arr = np.asarray(logits, dtype=float)
    if len(logits_arr) > 2 and float(np.std(is_best_srs)) > 1e-12 and float(np.std(oos_best_srs)) > 1e-12:
        corr, _ = spearmanr(is_best_srs, oos_best_srs)
    else:
        corr = np.nan
    tie_tol = 1e-12
    pbo_weights = np.where(logits_arr < -tie_tol, 1.0, np.where(logits_arr <= tie_tol, 0.5, 0.0))
    return {
        "pbo": float(np.mean(pbo_weights)),
        "logits": logits_arr,
        "n_combinations": len(logits_arr),
        "is_oos_rank_corr": float(corr) if np.isfinite(corr) else np.nan,
    }


class CryptoC4FactorSuite:
    """Academic C-4 Crypto Cross-Sectional Factor Suite + Regime-Adaptive Funding Carry."""

    @staticmethod
    def _cs_zscore(s: pd.Series, clip: float = 3.0) -> pd.Series:
        def _z(x: pd.Series) -> pd.Series:
            sd = x.std(ddof=1)
            if np.isfinite(sd) and sd > 1e-12:
                return ((x - x.mean()) / sd).clip(-clip, clip)
            return pd.Series(np.where(x.isna(), np.nan, 0.0), index=x.index)
        return s.groupby(level=0, group_keys=False).apply(_z)

    @classmethod
    def compute(cls, panel: pd.DataFrame) -> pd.DataFrame:
        df = panel.sort_index().copy()
        g = df.groupby(level=1, group_keys=False)
        pos_close = df["close"].astype(float).where(df["close"].astype(float) > 0.0, np.nan)
        log_ret = np.log(pos_close / pos_close.groupby(level=1).shift(1))
        vol_30 = log_ret.groupby(level=1, group_keys=False).apply(lambda s: s.rolling(30, min_periods=10).std())
        mom_14 = log_ret.groupby(level=1, group_keys=False).apply(lambda s: s.rolling(14, min_periods=7).sum())
        df["cmom_14"] = cls._cs_zscore(mom_14 / vol_30.replace(0.0, np.nan))
        if "mkt_cap" in df.columns:
            pos_mcap = df["mkt_cap"].astype(float).where(df["mkt_cap"].astype(float) > 0.0, np.nan)
            df["csize"] = cls._cs_zscore(-np.log(pos_mcap))
        addr_col = "add_new" if "add_new" in df.columns else ("add_act" if "add_act" in df.columns else None)
        if addr_col is not None and "mkt_cap" in df.columns:
            pos_addr = df[addr_col].astype(float).where(df[addr_col].astype(float) > 0.0, np.nan)
            pos_mcap = df["mkt_cap"].astype(float).where(df["mkt_cap"].astype(float) > 0.0, np.nan)
            df["cvalue"] = cls._cs_zscore(np.log(pos_addr / pos_mcap))
        if "funding_rate" in df.columns:
            smooth_f = g["funding_rate"].apply(lambda s: s.ewm(span=7, min_periods=3).mean())
            # Market-wide per-date dispersion & expanding median (identical across all tickers on date t)
            date_disp = smooth_f.groupby(level=0).std()
            date_med = date_disp.expanding(min_periods=15).median()
            date_scale = (date_disp / date_med.replace(0.0, np.nan)).clip(0.25, 1.5).fillna(1.0)
            regime_scale = df.index.get_level_values(0).map(date_scale).to_numpy(dtype=float)
            df["ccarry_adaptive"] = cls._cs_zscore(-smooth_f) * regime_scale
        return df.reindex(panel.index)


def _prepare_wide_returns_for_comovement(returns: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Validates wide `(T x p)` single-index return DataFrame and extracts clean array + per-asset sample stds."""
    if not isinstance(returns, pd.DataFrame) or returns.empty:
        raise ValueError("returns must be a non-empty wide (dates x tickers) pd.DataFrame.")
    if isinstance(returns.index, pd.MultiIndex):
        raise ValueError("Expected a wide single-index DataFrame (dates x tickers), got MultiIndex.")

    df = returns.astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="all").dropna(how="all", axis=1)
    valid_cols = df.columns[df.notna().sum(axis=0) >= 2]
    df = df.loc[:, valid_cols]
    if df.shape[0] < 2 or df.shape[1] < 1:
        raise ValueError("Insufficient valid observations (need >= 2 rows and >= 1 valid asset column).")

    min_keep = max(2, df.shape[0] // 2)
    row_clean = df.dropna(how="any")
    if row_clean.shape[0] >= min_keep:
        df = row_clean

    arr = df.to_numpy(dtype=float)
    p = arr.shape[1]
    stds = np.zeros(p, dtype=float)
    means = np.zeros(p, dtype=float)
    eps_tol = 64.0 * float(np.finfo(float).eps)
    for j in range(p):
        col_v = arr[:, j]
        fin = np.isfinite(col_v)
        n_fin = int(np.sum(fin))
        if n_fin >= 1:
            vals = col_v[fin]
            max_abs = float(np.max(np.abs(vals)))
            ptp = float(np.max(vals) - np.min(vals))
            if n_fin >= 2 and max_abs > 0.0 and ptp > eps_tol * max_abs:
                stds[j] = float(np.std(vals, ddof=1))
                means[j] = float(np.mean(vals))
            else:
                stds[j] = 0.0
                means[j] = float(vals[0])
    return df, stds, means


def gerber_statistic(
    returns: pd.DataFrame,
    threshold: float = 0.5,
    variant: str = "gs2",
    demean: bool = True,
) -> pd.DataFrame:
    """
    Positive-Semidefinite Gerber Co-Movement Matrix (Gerber, Markowitz, Ernst et al., 2022 JPM & 2023 PSD Proofs).

    Parameters
    ----------
    returns : pd.DataFrame
        Wide `(T x p)` asset return matrix.
    threshold : float, default 0.5
        Noise-filtering threshold multiplier `c` in `H_k = c * sigma_k` (`0 < threshold < 2.5`).
    variant : {'gs2', 'gs1', 'gs0'}, default 'gs2'
        - `'gs2'`: Gerber Statistic 2 (`G^(2)_{ij} = (F'F)_{ij} / (T - (P'P)_{ij})`), provably PSD via
          Neumann expansion & Schur Product Theorem (employed in Gerber & Markowitz, 2022).
        - `'gs1'`: Gerber Statistic 1 (`G^(1) = J' (F'F) J`), provably PSD Gram congruence.
        - `'gs0'`: Original concordance-to-active ratio projected onto the PSD correlation cone.
    demean : bool, default True
        If True, centers thresholds around each asset's sample mean `mu_k +/- c * sigma_k`.
    """
    if not (0.0 < float(threshold) < 2.5):
        raise ValueError(f"threshold must lie strictly in (0.0, 2.5), got {threshold}.")
    v = str(variant).lower()
    if v not in {"gs2", "gs1", "gs0"}:
        raise ValueError(f"variant must be 'gs2', 'gs1', or 'gs0', got {variant!r}.")

    df, stds, means = _prepare_wide_returns_for_comovement(returns)
    arr = df.to_numpy(dtype=float)
    t_obs, p = arr.shape
    cols = df.columns

    centered = arr - (means[None, :] if demean else 0.0)
    h_thresh = float(threshold) * stds
    finite_mask = np.isfinite(centered) & (stds[None, :] > 0.0)

    u_mat = np.where(finite_mask & (centered >= h_thresh[None, :]), 1.0, 0.0)
    d_mat = np.where(finite_mask & (centered <= -h_thresh[None, :]), 1.0, 0.0)
    f_mat = u_mat - d_mat  # in {-1, 0, +1}, 0 on missing/neutral bars

    gram_f = f_mat.T @ f_mat
    diag_f = np.diag(gram_f)
    active = diag_f > 0.5

    g_mat = np.eye(p, dtype=float)
    # Zero-variance degenerate columns have 0 self-correlation before covariance scaling
    for j in range(p):
        if stds[j] <= 0.0:
            g_mat[j, j] = 0.0

    if int(np.sum(active)) >= 1:
        f_act = f_mat[:, active]
        gf_act = f_act.T @ f_act
        if v == "gs1":
            h_vec = np.sqrt(np.diag(gf_act))
            g_act = gf_act / np.outer(h_vec, h_vec)
        elif v == "gs2":
            p_act = 1.0 - np.abs(f_act)  # in {0, 1}; missing entries have f=0 -> p=1 preserving PSD Gram X = P'P / T
            denom = float(t_obs) - (p_act.T @ p_act)
            g_act = gf_act / np.maximum(denom, 1.0)
        else:
            abs_act = np.abs(f_act)
            denom0 = np.maximum(abs_act.T @ abs_act, 1.0)
            raw0 = gf_act / denom0
            raw0 = 0.5 * (raw0 + raw0.T)
            np.fill_diagonal(raw0, 1.0)
            evals, evecs = np.linalg.eigh(raw0)
            clipped = evecs @ np.diag(np.maximum(evals, 1e-8)) @ evecs.T
            d_inv = 1.0 / np.sqrt(np.maximum(np.diag(clipped), 1e-12))
            g_act = clipped * np.outer(d_inv, d_inv)

        g_act = 0.5 * (g_act + g_act.T)
        g_act = np.clip(g_act, -1.0, 1.0)
        np.fill_diagonal(g_act, 1.0)
        g_mat[np.ix_(active, active)] = g_act

    return pd.DataFrame(g_mat, index=cols, columns=cols)


def gerber_covariance(
    returns: pd.DataFrame,
    threshold: float = 0.5,
    variant: str = "gs2",
    demean: bool = True,
    min_eigenvalue: Optional[float] = None,
) -> pd.DataFrame:
    """
    Positive-Semidefinite Gerber Covariance Matrix `Sigma_G = diag(sigma) * G * diag(sigma)`
    with scale-equivariant eigenvalue floor (`gerber_covariance(a * R) == a^2 * gerber_covariance(R)`).
    """
    df, stds, _ = _prepare_wide_returns_for_comovement(returns)
    g_df = gerber_statistic(df, threshold=threshold, variant=variant, demean=demean)
    p = len(stds)
    cols = df.columns

    avg_var = float(np.mean(stds ** 2))
    if not np.isfinite(avg_var) or avg_var <= 0.0:
        fz = float(min_eigenvalue) if min_eigenvalue is not None else 1e-12
        return pd.DataFrame(np.eye(p) * fz, index=cols, columns=cols)

    g_mat = g_df.to_numpy(dtype=float)
    floor = float(min_eigenvalue) if min_eigenvalue is not None else (1e-8 * avg_var)
    cov_psd = np.zeros((p, p), dtype=float)
    np.fill_diagonal(cov_psd, floor)

    act = stds > 0.0
    if int(np.sum(act)) >= 1:
        std_unit = stds[act] / np.sqrt(avg_var)
        cov_unit = g_mat[np.ix_(act, act)] * np.outer(std_unit, std_unit)
        cov_unit = 0.5 * (cov_unit + cov_unit.T)
        floor_unit = floor / avg_var
        evals, evecs = np.linalg.eigh(cov_unit)
        sub_psd = (evecs @ np.diag(np.maximum(evals, floor_unit)) @ evecs.T) * avg_var
        cov_psd[np.ix_(act, act)] = 0.5 * (sub_psd + sub_psd.T)

    return pd.DataFrame(cov_psd, index=cols, columns=cols)


def tail_dependence_matrix(
    returns: pd.DataFrame,
    quantile: float = 0.10,
    tail: str = "lower",
) -> pd.DataFrame:
    """
    Empirical Pairwise Tail Co-Exceedance / Tail-Dependence Matrix (Sibuya, 1960; Schmidt & Stadtmuller, 2006).

    Computes symmetric PSD Gram-normalized tail co-exceedance probabilities in `[0, 1]` at quantile `q`:
        Lambda_{ij}(q) = sum_t I_{t,i} I_{t,j} / sqrt((sum_t I_{t,i}) * (sum_t I_{t,j}))
    capturing nonlinear crash contagion (`tail='lower'`) or upside tail co-jumps (`tail='upper'`).
    """
    if not (0.0 < float(quantile) <= 0.5):
        raise ValueError(f"quantile must lie in (0.0, 0.5], got {quantile}.")
    t_mode = str(tail).lower()
    if t_mode not in {"lower", "upper", "both"}:
        raise ValueError(f"tail must be 'lower', 'upper', or 'both', got {tail!r}.")

    df, stds, _ = _prepare_wide_returns_for_comovement(returns)
    arr = df.to_numpy(dtype=float)
    t_obs, p = arr.shape
    cols = df.columns

    ind = np.zeros((t_obs, p), dtype=float)
    for j in range(p):
        col_v = arr[:, j]
        fin = np.isfinite(col_v)
        n_fin = int(np.sum(fin))
        if n_fin < 2 or stds[j] <= 0.0:
            continue
        vals = col_v[fin]
        if t_mode == "lower":
            cut = float(np.quantile(vals, float(quantile)))
            ind[:, j] = np.where(fin & (col_v <= cut), 1.0, 0.0)
        elif t_mode == "upper":
            cut = float(np.quantile(vals, 1.0 - float(quantile)))
            ind[:, j] = np.where(fin & (col_v >= cut), 1.0, 0.0)
        else:
            q_half = 0.5 * float(quantile)
            cut_lo = float(np.quantile(vals, q_half))
            cut_hi = float(np.quantile(vals, 1.0 - q_half))
            ind[:, j] = np.where(fin & ((col_v <= cut_lo) | (col_v >= cut_hi)), 1.0, 0.0)

    gram = ind.T @ ind
    counts = np.diag(gram)
    lam = np.eye(p, dtype=float)
    act = counts > 0.5
    if int(np.sum(act)) >= 1:
        c_sqrt = np.sqrt(counts[act])
        sub = gram[np.ix_(act, act)] / np.outer(c_sqrt, c_sqrt)
        sub = np.clip(0.5 * (sub + sub.T), 0.0, 1.0)
        np.fill_diagonal(sub, 1.0)
        lam[np.ix_(act, act)] = sub
    for j in range(p):
        if not act[j]:
            lam[j, j] = 0.0
    return pd.DataFrame(lam, index=cols, columns=cols)


def romano_wolf_stepdown(
    returns_matrix: pd.DataFrame,
    benchmark_sr: float = 0.0,
    n_boot: int = 500,
    block_mean_len: int = 10,
    ann_factor: int = 252,
    random_state: int = 42,
    allow_missing: bool = False,
) -> pd.DataFrame:
    """
    Romano & Wolf (2005, 2016) Studentized Stationary Block-Bootstrap Stepdown FWER Multiple-Testing
    and Harvey, Liu & Zhu (2016) / Benjamini-Hochberg-Yekutieli (2001) FDR Discovery Table.

    Jointly tests `H_{0,m}: SR_m <= benchmark_sr` across `M` correlated strategies while preserving
    both cross-sectional dependence and time-series serial correlation (Politis & Romano, 1994).
    """
    if not isinstance(returns_matrix, pd.DataFrame) or returns_matrix.empty:
        raise ValueError("returns_matrix must be a non-empty wide DataFrame of strategy returns.")
    if int(n_boot) < 20:
        raise ValueError(f"n_boot must be >= 20, got {n_boot}.")
    if int(block_mean_len) < 1:
        raise ValueError(f"block_mean_len must be >= 1, got {block_mean_len}.")

    base = returns_matrix.sort_index().astype(float).replace([np.inf, -np.inf], np.nan)
    if allow_missing:
        clean = base.dropna(how="all")
        keep_cols = clean.notna().sum(axis=0) >= 8
        clean = clean.loc[:, keep_cols]
    else:
        clean = base.dropna(how="any")
    t_obs, m_strats = clean.shape
    if t_obs < 8 or m_strats < 1:
        raise ValueError(f"Need >= 8 aligned rows and >= 1 strategy for Romano-Wolf stepdown, got {clean.shape}.")

    mat = clean.to_numpy(dtype=float)
    has_na = bool(np.isnan(mat).any())
    sqrt_ann = np.sqrt(float(ann_factor))
    eps_tol = 64.0 * float(np.finfo(float).eps)

    def _sr_and_se(x_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not has_na:
            n_t = x_mat.shape[0]
            max_abs = np.max(np.abs(x_mat), axis=0)
            ptp = np.ptp(x_mat, axis=0)
            non_const = (max_abs > 0.0) & (ptp > eps_tol * max_abs)
            mu = np.mean(x_mat, axis=0)
            xc = np.where(non_const[None, :], x_mat - mu[None, :], 0.0)
            var = np.sum(xc * xc, axis=0) / float(max(n_t - 1, 1))
            sd = np.sqrt(np.maximum(var, 0.0))
            active = non_const & (sd > 0.0)
            safe_sd = np.where(active, sd, 1.0)
            sr_per = np.where(active, mu / safe_sd, 0.0)
            sr_ann = sr_per * sqrt_ann
            z = np.where(active[None, :], xc / safe_sd[None, :], 0.0)
            skew = np.where(active, np.mean(z ** 3, axis=0), 0.0)
            kurt = np.where(active, np.mean(z ** 4, axis=0), 3.0)
            se_var = np.maximum(1.0 - skew * sr_per + 0.25 * (kurt - 1.0) * (sr_per ** 2), 1e-6) / float(max(n_t - 1, 1))
            se_ann = np.sqrt(se_var) * sqrt_ann
            return sr_ann, np.maximum(se_ann, 1e-8)

        fin = np.isfinite(x_mat)
        n_col = fin.sum(axis=0).astype(float)
        n_safe = np.maximum(n_col, 1.0)
        x0 = np.where(fin, x_mat, 0.0)
        max_abs = np.max(np.abs(x0), axis=0)
        x_hi = np.max(np.where(fin, x_mat, -np.inf), axis=0)
        x_lo = np.min(np.where(fin, x_mat, np.inf), axis=0)
        ptp = np.where(n_col >= 2.0, x_hi - x_lo, 0.0)
        non_const = (n_col >= 3.0) & (max_abs > 0.0) & (ptp > eps_tol * max_abs)
        mu = x0.sum(axis=0) / n_safe
        xc = np.where(fin & non_const[None, :], x_mat - mu[None, :], 0.0)
        var = np.sum(xc * xc, axis=0) / np.maximum(n_col - 1.0, 1.0)
        sd = np.sqrt(np.maximum(var, 0.0))
        active = non_const & (sd > 0.0)
        safe_sd = np.where(active, sd, 1.0)
        sr_per = np.where(active, mu / safe_sd, 0.0)
        sr_ann = sr_per * sqrt_ann
        z = np.where(fin & active[None, :], xc / safe_sd[None, :], 0.0)
        skew = np.where(active, (z ** 3).sum(axis=0) / n_safe, 0.0)
        kurt = np.where(active, (z ** 4).sum(axis=0) / n_safe, 3.0)
        se_var = np.maximum(1.0 - skew * sr_per + 0.25 * (kurt - 1.0) * (sr_per ** 2), 1e-6) / np.maximum(n_col - 1.0, 1.0)
        se_ann = np.sqrt(se_var) * sqrt_ann
        return sr_ann, np.maximum(se_ann, 1e-8)

    obs_sr, obs_se = _sr_and_se(mat)
    t_obs_stat = (obs_sr - float(benchmark_sr)) / obs_se

    # Politis & Romano (1994) circular Stationary Block Bootstrap index matrix (n_boot x t_obs)
    rng = np.random.default_rng(int(random_state))
    p_restart = 1.0 / float(block_mean_len)
    b_cnt = int(n_boot)
    boot_idx = np.empty((b_cnt, t_obs), dtype=np.int64)
    boot_idx[:, 0] = rng.integers(0, t_obs, size=b_cnt)
    restarts = rng.random((b_cnt, t_obs - 1)) < p_restart
    rand_starts = rng.integers(0, t_obs, size=(b_cnt, t_obs - 1))
    for tau in range(1, t_obs):
        boot_idx[:, tau] = np.where(restarts[:, tau - 1], rand_starts[:, tau - 1], (boot_idx[:, tau - 1] + 1) % t_obs)

    t_boot = np.empty((b_cnt, m_strats), dtype=float)
    for b in range(b_cnt):
        sr_b, se_b = _sr_and_se(mat[boot_idx[b], :])
        t_boot[b, :] = (sr_b - obs_sr) / se_b

    # Individual one-sided bootstrap p-values
    indiv_p = (1.0 + np.sum(t_boot >= t_obs_stat[None, :], axis=0)) / float(b_cnt + 1)

    # Romano-Wolf stepdown FWER p-values
    order = np.argsort(-t_obs_stat)
    rw_sorted = np.empty(m_strats, dtype=float)
    for j in range(m_strats):
        rem_cols = order[j:]
        max_stat_b = np.max(t_boot[:, rem_cols], axis=1)
        raw_p = float(1 + int(np.sum(max_stat_b >= t_obs_stat[order[j]]))) / float(b_cnt + 1)
        rw_sorted[j] = raw_p if j == 0 else max(rw_sorted[j - 1], raw_p)
    rw_p = np.empty(m_strats, dtype=float)
    rw_p[order] = np.clip(rw_sorted, 0.0, 1.0)

    # Holm-Bonferroni FWER & Benjamini-Hochberg-Yekutieli (BHY, Harvey-Liu-Zhu 2016) FDR q-values
    p_ord = np.argsort(indiv_p)
    p_sorted = indiv_p[p_ord]
    holm_sorted = np.maximum.accumulate(np.minimum(1.0, p_sorted * (m_strats - np.arange(m_strats))))
    holm_p = np.empty(m_strats, dtype=float)
    holm_p[p_ord] = holm_sorted

    c_m = float(np.sum(1.0 / np.arange(1, m_strats + 1)))
    ranks_1m = np.arange(1, m_strats + 1, dtype=float)
    bhy_raw = np.minimum(1.0, p_sorted * (float(m_strats) * c_m) / ranks_1m)
    bhy_sorted = np.minimum.accumulate(bhy_raw[::-1])[::-1]
    bhy_q = np.empty(m_strats, dtype=float)
    bhy_q[p_ord] = bhy_sorted

    return pd.DataFrame(
        {
            "sharpe_ratio": obs_sr,
            "sr_std_error": obs_se,
            "t_stat": t_obs_stat,
            "p_val_naive": indiv_p,
            "p_val_romano_wolf": rw_p,
            "p_val_holm": holm_p,
            "q_val_bhy_hlz": bhy_q,
        },
        index=clean.columns,
    )

