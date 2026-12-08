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
