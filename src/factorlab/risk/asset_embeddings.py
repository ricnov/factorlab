"""
Asset embeddings learned from point-in-time SEC Form 13F institutional holdings.

Gabaix, Koijen, Richmond and Yogo (2025, "Asset Embeddings", NBER Working Paper 33651) show that
treating institutional portfolio holdings as revealed-preference data yields low-dimensional stock
embeddings that outperform text embeddings (10-Ks, news, earnings calls) for explaining return
comovement and cross-sectional relative valuation.

In their reduced-form demand specification (Section 2.1), active log portfolio weights satisfy:

    log(w_{i,t}(a) / w_{mkt,t}(a)) = delta_{i,t} + delta_{a,t} + theta_{i,t}' x_{a,t} + eps_{i,a,t}

where ``delta_{i,t}`` is a manager fixed effect (concentration / coverage), ``delta_{a,t}`` is an asset
fixed effect (unconditional institutional popularity beyond market cap), ``theta_{i,t}`` is the manager's
taste vector and ``x_{a,t}`` is the ``K``-dimensional asset embedding.

This module computes ``x_{a,t}`` directly from :class:`~factorlab.data.sources.sec_13f.FundBooks`, aligns
embedding axes across quarters via orthogonal Procrustes rotation (so exposures do not flip sign from
one filing quarter to the next), and projects them onto ``(date, asset)`` equity panels strictly after
each quarter's 45-day SEC reporting deadline (:func:`~factorlab.data.sources.sec_13f.filing_deadline_13f`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from factorlab.data.sources.sec_13f import FundBooks, filing_deadline_13f, focused_managers

__all__ = [
    "AssetEmbeddingsResult",
    "holdings_asset_embeddings",
    "asset_embedding_panel",
    "embedding_peer_similarity",
    "embedding_implied_valuation",
]


@dataclass
class AssetEmbeddingsResult:
    """
    Quarterly 13F asset embeddings and diagnostics.

    Attributes
    ----------
    embeddings : pd.DataFrame
        Indexed by ``(period, asset)`` with columns ``asset_emb_1 .. asset_emb_K`` and
        ``asset_popularity`` (the asset fixed effect ``delta_{a,t}``).
    investor_embeddings : Dict[pd.Timestamp, pd.DataFrame]
        Quarter-end timestamp -> ``managers x K`` taste matrix ``theta_{i,t}``.
    explained_variance_ratio : pd.Series
        Share of double-centered active log-holding variance explained by the ``K`` dimensions per quarter.
    n_components : int
        Embedding dimension ``K``.
    """

    embeddings: pd.DataFrame
    investor_embeddings: Dict[pd.Timestamp, pd.DataFrame]
    explained_variance_ratio: pd.Series
    n_components: int

    @property
    def embedding_columns(self) -> List[str]:
        return [f"asset_emb_{k + 1}" for k in range(self.n_components)]


def _double_center_sparse(
    rows: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    n_rows: int,
    n_cols: int,
    n_iter: int = 8,
    ridge: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Alternating ridge-regularized fixed-effects removal ``vals ~ delta_row[rows] + delta_col[cols]``
    on observed positive holdings entries only.
    """
    d_row = np.zeros(n_rows, dtype=float)
    d_col = np.zeros(n_cols, dtype=float)
    row_counts = np.bincount(rows, minlength=n_rows).astype(float) + float(ridge)
    col_counts = np.bincount(cols, minlength=n_cols).astype(float) + float(ridge)
    for _ in range(int(n_iter)):
        res_r = vals - d_col[cols]
        d_row = np.bincount(rows, weights=res_r, minlength=n_rows) / row_counts
        res_c = vals - d_row[rows]
        d_col = np.bincount(cols, weights=res_c, minlength=n_cols) / col_counts
    centered = vals - d_row[rows] - d_col[cols]
    return centered, d_row, d_col


def _procrustes_align(current: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Orthogonal rotation ``R`` (``R'R = I``) minimizing ``||current @ R - reference||_F`` on overlapping rows.
    """
    cross = current.T @ reference
    u, _, vt = np.linalg.svd(cross, full_matrices=False)
    rot = u @ vt
    return rot


def holdings_asset_embeddings(
    books: FundBooks,
    n_components: int = 8,
    *,
    focused_only: bool = False,
    focused: Optional[pd.DataFrame] = None,
    min_positions: int = 10,
    min_holders: int = 3,
    fe_ridge: float = 1.0,
    svd_shrinkage: float = 1.0,
    em_iters: int = 5,
) -> AssetEmbeddingsResult:
    """
    Learn ``K``-dimensional point-in-time asset embeddings from quarterly Form 13F books
    (Gabaix, Koijen, Richmond & Yogo 2025).

    Parameters
    ----------
    books : FundBooks
        Cleaned quarterly 13F holdings from :func:`~factorlab.data.sources.sec_13f.fund_books`.
    n_components : int, default 8
        Embedding dimension ``K >= 1``.
    focused_only : bool, default False
        If True, restrict to active hedge-fund-like managers (:func:`focused_managers`); by default uses
        all timely reporting managers with at least ``min_positions`` stocks, matching Gabaix et al.'s
        broad institutional demand cross-section.
    focused : pd.DataFrame, optional
        Precomputed boolean ``quarters x managers`` mask (implies ``focused_only=True``).
    min_positions : int, default 10
        Minimum distinct stocks in a manager's report to enter that quarter's embedding fit.
    min_holders : int, default 3
        Minimum active institutional holders required for a stock to receive an embedding that quarter.
    fe_ridge : float, default 1.0
        Shrinkage toward zero on manager and asset fixed effects for thinly held names.
    svd_shrinkage : float, default 1.0
        Singular-value ridge penalty ``sigma_k^2 / (sigma_k^2 + svd_shrinkage)`` suppressing noise modes.
    em_iters : int, default 5
        Damped EM-SVD iterations completing unobserved entries of the active log-weight matrix.

    Returns
    -------
    AssetEmbeddingsResult
    """
    k_dim = int(n_components)
    if k_dim < 1:
        raise ValueError("n_components must be >= 1.")
    if int(min_positions) < 1 or int(min_holders) < 1:
        raise ValueError("min_positions and min_holders must be >= 1.")
    if float(fe_ridge) < 0.0 or float(svd_shrinkage) < 0.0 or int(em_iters) < 1:
        raise ValueError("fe_ridge >= 0, svd_shrinkage >= 0 and em_iters >= 1 are required.")

    use_focus = focused_only or (focused is not None)
    if use_focus:
        focus_mask = (
            focused_managers(books, min_positions=min_positions)
            if focused is None
            else focused.reindex(index=books.periods, columns=books.managers).fillna(False).astype(bool)
        )
    else:
        focus_mask = None

    emb_cols = [f"asset_emb_{j + 1}" for j in range(k_dim)]
    all_cols = [*emb_cols, "asset_popularity"]
    quarterly_tables: List[pd.DataFrame] = []
    inv_tables: Dict[pd.Timestamp, pd.DataFrame] = {}
    evr_map: Dict[pd.Timestamp, float] = {}

    ref_emb_df: Optional[pd.DataFrame] = None
    ref_decay = 0.65

    for period in books.periods:
        table = pd.DataFrame(np.nan, index=books.assets, columns=all_cols, dtype=float)
        caps = books.cap.loc[period].to_numpy(dtype=float)
        listed = np.isfinite(caps) & (caps > 0.0)

        mgr_ok = books.filed.loc[period].to_numpy(dtype=bool) & (
            books.positions.loc[period].fillna(0.0).to_numpy(dtype=float) >= float(min_positions)
        )
        if focus_mask is not None:
            mgr_ok &= focus_mask.loc[period].to_numpy(dtype=bool)
        mgr_idx = np.flatnonzero(mgr_ok)

        if mgr_idx.size < max(k_dim + 1, 3) or int(listed.sum()) < max(k_dim + 1, 3):
            quarterly_tables.append(table)
            evr_map[period] = float("nan")
            continue

        w_sub: sparse.csr_matrix = books.weight[period][mgr_idx].tocsr()
        holders_per_asset = np.asarray((w_sub > 0.0).sum(axis=0)).ravel()
        asset_ok = listed & (holders_per_asset >= int(min_holders))
        asset_idx = np.flatnonzero(asset_ok)

        if asset_idx.size < max(k_dim + 1, 3):
            quarterly_tables.append(table)
            evr_map[period] = float("nan")
            continue

        w_active = w_sub[:, asset_idx].tocoo()
        if w_active.nnz < max(k_dim * 2, 6):
            quarterly_tables.append(table)
            evr_map[period] = float("nan")
            continue

        cap_sub = caps[asset_idx]
        mkt_w = cap_sub / float(cap_sub.sum())
        r_idx = w_active.row.astype(np.int64)
        c_idx = w_active.col.astype(np.int64)
        pos_w = np.maximum(w_active.data.astype(float), 1e-12)
        log_rel = np.log(pos_w / np.maximum(mkt_w[c_idx], 1e-12))

        n_m, n_a = mgr_idx.size, asset_idx.size
        centered, _, delta_asset = _double_center_sparse(r_idx, c_idx, log_rel, n_m, n_a, ridge=fe_ridge)

        # Damped EM-SVD on the (n_m x n_a) active residual matrix so zero holdings aren't treated as -inf
        mat = np.zeros((n_m, n_a), dtype=float)
        mat[r_idx, c_idx] = centered
        k_eff = min(k_dim, min(n_m, n_a) - 1)
        if k_eff < 1:
            quarterly_tables.append(table)
            evr_map[period] = float("nan")
            continue

        u_k = np.zeros((n_m, k_eff), dtype=float)
        s_k = np.zeros(k_eff, dtype=float)
        vt_k = np.zeros((k_eff, n_a), dtype=float)
        total_sq = float(np.sum(centered ** 2))

        for _ in range(int(em_iters)):
            u, s, vt = np.linalg.svd(mat, full_matrices=False)
            u_k = u[:, :k_eff]
            s_raw = s[:k_eff]
            shrink = (s_raw ** 2) / (s_raw ** 2 + float(svd_shrinkage))
            s_k = s_raw * shrink
            vt_k = vt[:k_eff, :]
            recon = (u_k * s_k[None, :]) @ vt_k
            # Keep observed centered log-weights anchored; fill unobserved cells with damped low-rank expectation
            mat = 0.5 * recon
            mat[r_idx, c_idx] = centered

        # Asset embeddings x_a: columns scaled to unit cross-sectional variance (or padded with 0 if k_eff < k_dim)
        x_raw = np.zeros((n_a, k_dim), dtype=float)
        theta_raw = np.zeros((n_m, k_dim), dtype=float)
        # Scale by sqrt(singular values) so distance reflects demand-covariance importance
        x_active = vt_k.T * np.sqrt(np.maximum(s_k, 0.0))[None, :]
        t_active = u_k * np.sqrt(np.maximum(s_k, 0.0))[None, :]
        col_sd = np.std(x_active, axis=0, ddof=0)
        safe_sd = np.where(col_sd > 1e-12, col_sd, 1.0)
        x_raw[:, :k_eff] = x_active / safe_sd[None, :]
        theta_raw[:, :k_eff] = t_active * safe_sd[None, :]

        col_weight = np.ones(k_dim, dtype=float)
        col_weight[:k_eff] = np.maximum(s_k, 1e-6)

        # Deterministic sign anchor on first quarter, singular-value-weighted Procrustes alignment on subsequent quarters
        cur_assets = books.assets[asset_idx]
        if ref_emb_df is not None:
            overlap = cur_assets.intersection(ref_emb_df.dropna(how="any").index)
            if len(overlap) >= k_dim + 2:
                cur_pos = cur_assets.get_indexer(overlap)
                ref_mat = ref_emb_df.loc[overlap, emb_cols].to_numpy(dtype=float)
                rot = _procrustes_align(x_raw[cur_pos] * col_weight[None, :], ref_mat * col_weight[None, :])
                x_raw = x_raw @ rot
                theta_raw = theta_raw @ rot
            else:
                signs = np.where(x_raw.sum(axis=0) < 0.0, -1.0, 1.0)
                x_raw *= signs[None, :]
                theta_raw *= signs[None, :]
        else:
            signs = np.where(x_raw.sum(axis=0) < 0.0, -1.0, 1.0)
            x_raw *= signs[None, :]
            theta_raw *= signs[None, :]

        table.loc[cur_assets, emb_cols] = x_raw
        table.loc[cur_assets, "asset_popularity"] = delta_asset
        cur_emb = table[emb_cols].copy()
        if ref_emb_df is None:
            ref_emb_df = cur_emb
        else:
            blended = ref_decay * ref_emb_df + (1.0 - ref_decay) * cur_emb
            ref_emb_df = blended.combine_first(cur_emb).combine_first(ref_emb_df)

        recon_obs = np.sum(theta_raw[r_idx, :k_eff] * (x_raw[c_idx, :k_eff] * safe_sd[None, :]), axis=1)
        # Explained variance share on observed active log holdings
        obs_pred = ((u_k * s_k[None, :]) @ vt_k)[r_idx, c_idx]
        evr = float(np.clip(1.0 - np.sum((centered - obs_pred) ** 2) / max(total_sq, 1e-12), 0.0, 1.0))
        evr_map[period] = evr
        inv_tables[period] = pd.DataFrame(theta_raw, index=books.managers[mgr_idx], columns=emb_cols)
        quarterly_tables.append(table)

    full_emb = pd.concat(quarterly_tables, keys=books.periods, names=["period", "asset"])
    evr_series = pd.Series(evr_map, name="explained_variance_ratio")
    return AssetEmbeddingsResult(
        embeddings=full_emb,
        investor_embeddings=inv_tables,
        explained_variance_ratio=evr_series,
        n_components=k_dim,
    )


def asset_embedding_panel(
    panel_index: pd.MultiIndex,
    embeddings: AssetEmbeddingsResult | pd.DataFrame,
    max_age_days: int = 150,
) -> pd.DataFrame:
    """
    Point-in-time projection of quarterly 13F asset embeddings onto a ``(date, asset)`` equity panel.

    Exactly as in :func:`~factorlab.data.sources.sec_13f.fund_ownership_panel`, quarter ``q`` enters ONLY
    from the first trading session strictly after ``filing_deadline_13f(q)`` (45 days post quarter-end),
    so no holding is ever read before its SEC filing deadline.
    """
    if not isinstance(panel_index, pd.MultiIndex) or panel_index.nlevels != 2:
        raise TypeError("panel_index must be a 2-level (date, asset) MultiIndex.")
    table = embeddings.embeddings if isinstance(embeddings, AssetEmbeddingsResult) else embeddings
    if not isinstance(table, pd.DataFrame) or not isinstance(table.index, pd.MultiIndex) or table.index.nlevels != 2:
        raise TypeError("embeddings must be an AssetEmbeddingsResult or a (period, asset) DataFrame.")

    dates = panel_index.get_level_values(0)
    assets = panel_index.get_level_values(1)
    sessions = pd.DatetimeIndex(dates.unique()).sort_values()
    periods = pd.DatetimeIndex(table.index.get_level_values(0).unique()).sort_values()
    deadlines = pd.DatetimeIndex([filing_deadline_13f(p) for p in periods])

    # side="left": session must be strictly > deadline (if session == deadline, deadline can arrive after close)
    latest = deadlines.searchsorted(sessions, side="left") - 1
    fresh = (latest >= 0) & ((sessions - deadlines[np.clip(latest, 0, None)]).days <= int(max_age_days))
    row = latest[sessions.get_indexer(dates)]
    valid = fresh[sessions.get_indexer(dates)]
    period_for_row = np.where(valid, periods.to_numpy()[np.clip(row, 0, None)], np.datetime64("NaT", "ns"))

    cols = list(table.columns)
    reindexed = table[cols].reindex(pd.MultiIndex.from_arrays([pd.DatetimeIndex(period_for_row), assets]))
    out = pd.DataFrame(reindexed.to_numpy(dtype=float), index=panel_index, columns=cols)
    out["embedding_period"] = pd.DatetimeIndex(period_for_row)
    return out


def embedding_peer_similarity(
    embeddings: AssetEmbeddingsResult | pd.DataFrame,
    period: Optional[pd.Timestamp] = None,
    top_k: int = 10,
) -> pd.DataFrame:
    """
    Top-``k`` closest institutional-holdings peers per stock by cosine similarity of their 13F embeddings.

    Returns a DataFrame with columns ``asset``, ``peer``, ``similarity`` and ``rank``.
    """
    table = embeddings.embeddings if isinstance(embeddings, AssetEmbeddingsResult) else embeddings
    emb_cols = [c for c in table.columns if c.startswith("asset_emb_")]
    if not emb_cols:
        raise ValueError("No 'asset_emb_*' columns found in embeddings.")
    periods = pd.DatetimeIndex(table.index.get_level_values(0).unique()).sort_values()
    chosen_p = periods[-1] if period is None else pd.Timestamp(period)
    if chosen_p not in periods:
        idx = int(periods.searchsorted(chosen_p, side="right")) - 1
        if idx < 0:
            raise ValueError(f"No embedding quarter on or before {chosen_p}.")
        chosen_p = periods[idx]

    sub = table.xs(chosen_p, level=0)[emb_cols].dropna(how="any")
    if len(sub) < 2:
        return pd.DataFrame(columns=["asset", "peer", "similarity", "rank"])

    mat = sub.to_numpy(dtype=float)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    unit = mat / np.where(norms > 1e-12, norms, 1.0)
    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)

    k = min(int(top_k), len(sub) - 1)
    rows = []
    names = list(sub.index)
    for i, asset in enumerate(names):
        top_idx = np.argsort(-sim[i])[:k]
        for r_pos, j in enumerate(top_idx, start=1):
            rows.append({"asset": asset, "peer": names[int(j)], "similarity": float(sim[i, j]), "rank": r_pos})
    return pd.DataFrame(rows)


def embedding_implied_valuation(
    panel: pd.DataFrame,
    valuation_col: str,
    embedding_cols: Optional[Sequence[str]] = None,
    ridge: float = 1.0,
) -> pd.DataFrame:
    """
    Cross-sectional valuation predicted by 13F asset embeddings and the relative-valuation mispricing
    residual ``actual - predicted`` on each date (Gabaix, Koijen, Richmond & Yogo 2025, Section 4).

    When ``valuation_col`` is a yield (e.g. ``be_me``, ``ebitda_mev`` where higher = cheaper), a positive
    ``valuation_residual`` indicates the stock is cheaper than institutional-holdings peers with similar
    investor clientele.
    """
    if not isinstance(panel, pd.DataFrame) or not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
        raise TypeError("panel must be a DataFrame indexed by (date, asset).")
    if valuation_col not in panel.columns:
        raise ValueError(f"panel has no column {valuation_col!r}.")
    e_cols = list(embedding_cols) if embedding_cols is not None else [c for c in panel.columns if c.startswith("asset_emb_")]
    if not e_cols:
        raise ValueError("No embedding columns ('asset_emb_*') found in panel.")
    lam = float(ridge)
    if lam < 0.0:
        raise ValueError("ridge must be >= 0.")

    k = len(e_cols)
    pred = np.full(len(panel), np.nan, dtype=float)
    resid = np.full(len(panel), np.nan, dtype=float)

    y_all = pd.to_numeric(panel[valuation_col], errors="coerce").to_numpy(dtype=float)
    x_all = panel[e_cols].to_numpy(dtype=float)
    dates = panel.index.get_level_values(0)

    # Group row indices by date for fast cross-sectional ridge regressions
    _, inv = np.unique(dates, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    sorted_inv = inv[order]
    splits = np.flatnonzero(np.diff(sorted_inv)) + 1
    groups = np.split(order, splits) if len(order) else []

    reg = np.diag([0.0, *([lam] * k)])
    for idx in groups:
        y = y_all[idx]
        x = x_all[idx]
        ok = np.isfinite(y) & np.isfinite(x).all(axis=1)
        if int(ok.sum()) < k + 3:
            continue
        xo = np.column_stack([np.ones(int(ok.sum())), x[ok]])
        yo = y[ok]
        beta = np.linalg.solve((xo.T @ xo) / len(yo) + reg, (xo.T @ yo) / len(yo))
        yh = xo @ beta
        valid_rows = idx[ok]
        pred[valid_rows] = yh
        resid[valid_rows] = yo - yh

    return pd.DataFrame(
        {"embedding_implied_valuation": pred, "embedding_valuation_residual": resid},
        index=panel.index,
    )
